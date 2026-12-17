from __future__ import annotations

from math import prod
from types import SimpleNamespace
from types import SimpleNamespace as SN
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch as th

from pymarlzooplus.components.buffers.episode_storage import insert_episodes
from pymarlzooplus.components.buffers.replay_storage import EpisodeStore
from pymarlzooplus.utils.torch_utils import to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor, device

    from pymarlzooplus.components.data_processing.transforms import Transform


def image_replay_scheme(
    args: SimpleNamespace, scheme: Dict[str, Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    """Adapt legacy float32 rollout schemas to compact, learner-compatible replay.

    Args:
        args: Training capacity, horizon, agent count and raw pixel budget in MiB.
        scheme: Rollout schema with CHW observations and identical stacked state.

    Returns:
        A replay-only schema. Rollouts and learner-facing samples retain float32.

    Raises:
        ValueError: State layout differs or the estimated pixel allocation exceeds
            the configured budget. Model and optimizer allocations are additional.
    """
    shape = scheme["obs"]["vshape"]
    if tuple(scheme["state"]["vshape"]) != (args.n_agents, *shape):
        raise ValueError("Raw image replay requires state to stack agent observations")
    # Keep one byte per pixel in replay. During learning the live collection
    # contains two float32 fields and a sample needs one decoded stack.
    pixels = (args.episode_limit + 1) * args.n_agents * prod(shape)
    required = pixels * (args.buffer_size + 8 * args.batch_size_run + 4 * args.batch_size)
    limit = args.image_memory_limit_mib
    if type(limit) is not int or limit <= 0 or required > limit * 1024**2:
        raise ValueError(
            f"Raw pixels need at least {required / 1024**2:.1f} MiB across replay, "
            f"collection and sampling (image_memory_limit_mib={limit}). Reduce buffer_size, "
            "batch_size_run or batch_size, use a frozen encoder, or explicitly raise the limit."
        )
    return {**scheme, "obs": {**scheme["obs"], "compact_pixels": True}}


class EpisodeBatch:
    """Store typed episode data according to a PyMARL scheme.

    Each field specifies a value shape and optionally a group size or an
    episode-constant flag. ``filled`` marks written transition positions. The
    training setup allocates episode_limit + 1 positions so the last observation
    is available for bootstrapped targets. Image batches store the ordered agent
    observations once and expose a stacked or flattened state view. Pixel batches
    retain uint8 through sampling. Legacy float rollouts still decode on sampling.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
            number of cooperating agents.
        batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
            batch.
        max_seq_length (int): Number of stored time positions. Complete episode batches
            include one additional bootstrap observation.
        data (Optional[SimpleNamespace]): Existing transition/episode storage, or field
            values to copy into the selected batch positions. Defaults to ``None``.
        preprocess (Optional[Dict[str, Tuple[str, Sequence[Transform]]]]): Mapping from
            source fields to a derived field name and the transforms applied when the source
            is written. Defaults to ``None``.
        device (Union[str, device]): Device on which tensors or model parameters are stored,
            for example cpu or cuda:0. Defaults to ``'cpu'``.
    """

    def __init__(
        self,
        scheme: Dict[str, Dict[str, Any]],
        groups: Dict[str, int],
        batch_size: int,
        max_seq_length: int,
        data: Optional[SimpleNamespace] = None,
        preprocess: Optional[Dict[str, Tuple[str, Sequence[Transform]]]] = None,
        device: Union[str, device] = "cpu",
    ) -> None:
        """Create batch storage or wrap existing sliced data.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Field metadata including ``vshape``, optional
                ``dtype`` and ``group``.
            groups (Dict[str, int]): Mapping from group names to member counts, usually agent
                count.
            batch_size (int): Number of episodes represented by the leading tensor axis.
            max_seq_length (int): Number of stored time positions, including any final state.
            data (Optional[SimpleNamespace]): Existing transition/episode storage to wrap
                instead of allocating. Defaults to ``None``.
            preprocess (Optional[Dict[str, Tuple[str, Sequence[Transform]]]]): Source fields
                mapped to derived fields and transform sequences. Defaults to ``None``.
            device (Union[str, device]): Device on which newly allocated tensors are stored.
                Defaults to ``'cpu'``.

        Returns:
            None: Initializes the instance in place.
        """

        self.scheme = scheme.copy()
        self.image_layout = scheme.get("obs", {}).get("image_layout")
        self.store: Optional[EpisodeStore] = None
        options = scheme.get("obs", {}).get("replay_store")
        self.stored_fields: Tuple[str, ...] = ()
        if options is not None:
            self.scheme["obs"] = self.scheme["obs"].copy()
            del self.scheme["obs"]["replay_store"]
            self.stored_fields = ("obs",) if self.image_layout else ("obs", "state")
        self._compact_pixels = data is None and scheme.get("obs", {}).get("compact_pixels", False)
        if self._compact_pixels:
            # Drop the replay-only marker before handing the schema to the MAC.
            self.scheme["obs"] = self.scheme["obs"].copy()
            del self.scheme["obs"]["compact_pixels"]
        self.groups = groups
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.preprocess = {} if preprocess is None else preprocess
        self.device = device

        if data is not None:
            self.data = data
        else:
            self.data = SN()
            self.data.transition_data = {}
            self.data.episode_data = {}
            self._setup_data(self.scheme, self.groups, batch_size, max_seq_length, self.preprocess)
            if options is not None:
                self.store = EpisodeStore(options)

    def close(self) -> None:
        """Release any private replay files and background IO worker, idempotently."""
        if self.store is not None:
            self.store.close()

    def _state_view(self, obs: Tensor) -> Tensor:
        """Expose the same bytes as a stacked image or a concatenated team feature vector."""
        return obs.flatten(start_dim=2) if self.image_layout == "features" else obs

    def _shared(self) -> bool:
        """Check whether state can be rebuilt after a slice or device transfer."""
        fields = self.data.transition_data
        return "obs" in fields and "state" in fields and (
            self.image_layout is not None or fields["state"] is fields["obs"]
        )

    def _setup_data(
        self,
        scheme: Dict[str, Dict[str, Any]],
        groups: Dict[str, int],
        batch_size: int,
        max_seq_length: int,
        preprocess: Dict[str, Tuple[str, Sequence[Transform]]],
        reserve_mask: bool = True,
    ) -> None:
        """Expand preprocessing metadata, reserve the filled mask, and allocate field tensors.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
                number of cooperating agents.
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.
            max_seq_length (int): Number of stored time positions. Complete episode batches
                include one additional bootstrap observation.
            preprocess (Dict[str, Tuple[str, Sequence[Transform]]]): Mapping from source fields
                to a derived field name and the transforms applied when the source is written.
            reserve_mask: Allocate the filled mask only for a new batch.

        Returns:
            None: No value is returned.
        """
        if preprocess is not None:
            for k in preprocess:
                assert k in scheme
                new_k = preprocess[k][0]
                transforms = preprocess[k][1]

                vshape = self.scheme[k]["vshape"]
                dtype = self.scheme[k]["dtype"]
                for transform in transforms:
                    vshape, dtype = transform.infer_output_info(vshape, dtype)

                self.scheme[new_k] = {"vshape": vshape, "dtype": dtype}
                if "group" in self.scheme[k]:
                    self.scheme[new_k]["group"] = self.scheme[k]["group"]
                if "episode_const" in self.scheme[k]:
                    self.scheme[new_k]["episode_const"] = self.scheme[k]["episode_const"]

        assert "filled" not in scheme, '"filled" is a reserved key for masking.'
        if reserve_mask:
            scheme["filled"] = {"vshape": (1,), "dtype": th.long}

        for field_key, field_info in scheme.items():
            assert "vshape" in field_info, "Scheme must define vshape for {}".format(field_key)
            vshape = field_info["vshape"]
            episode_const = field_info.get("episode_const", False)
            group = field_info.get("group", None)
            dtype = field_info.get("dtype", th.float32)
            if (self._compact_pixels or self.image_layout) and field_key == "state":
                continue
            if field_key == "obs":
                vshape = field_info.get("storage_shape", vshape)
                if self._compact_pixels:
                    dtype = th.uint8

            if isinstance(vshape, int):
                vshape = (vshape,)

            if group:
                assert group in groups, (
                    "Group {} must have its number of members defined in _groups_".format(group)
                )
                shape = (groups[group], *vshape)
            else:
                shape = vshape

            # Only transition fields have a time axis. Keeping this distinction in
            # the scheme lets the same batch API carry per-episode latent variables.
            if episode_const:
                self.data.episode_data[field_key] = th.zeros(
                    (batch_size, *shape), dtype=dtype, device=self.device
                )
            else:
                # External records use a zero-row template, never a dense shadow ring.
                rows = 0 if field_key in self.stored_fields else batch_size
                self.data.transition_data[field_key] = th.zeros(
                    (rows, max_seq_length, *shape), dtype=dtype, device=self.device
                )

        if (self._compact_pixels or self.image_layout) and "obs" in scheme:
            self.data.transition_data["state"] = self._state_view(self.data.transition_data["obs"])

    def extend(
        self, scheme: Dict[str, Dict[str, Any]], groups: Optional[Dict[str, int]] = None
    ) -> None:
        """Request additional field allocation using the existing batch and sequence dimensions.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            groups (Optional[Dict[str, int]]): Sizes of named entity groups; the agents group
                contains the number of cooperating agents. Defaults to ``None``.

        Returns:
            None: Allocate new fields without disturbing existing values or transforms.

        Raises:
            ValueError: A new field or group conflicts with the existing schema.
        """
        if self.scheme.keys() & scheme.keys():
            raise ValueError("Cannot replace existing episode fields")
        combined = self.groups.copy()
        for key, size in (groups or {}).items():
            if key in combined and combined[key] != size:
                raise ValueError(f"Cannot resize group {key}")
            combined[key] = size
        self._setup_data(
            scheme,
            combined,
            self.batch_size,
            self.max_seq_length,
            {},
            reserve_mask=False,
        )
        self.scheme.update(scheme)
        self.groups = combined

    def to(self, device: Union[str, device]) -> None:
        """Move all stored tensors to device in place and update the batch device marker.

        Args:
            device (Union[str, device]): Device on which tensors or model parameters are stored,
                for example cpu or cuda:0.

        Returns:
            None: No value is returned.
        """
        transitions = self.data.transition_data
        shared = self._shared()
        for k, v in transitions.items():
            if k != "state" or not shared:
                transitions[k] = to_cuda(v, device)
        if shared:
            transitions["state"] = self._state_view(transitions["obs"])
        for k, v in self.data.episode_data.items():
            self.data.episode_data[k] = to_cuda(v, device)
        self.device = device

    def update(
        self,
        data: Dict[str, Any],
        bs: Union[int, slice, Sequence[int], ndarray, Tensor] = slice(None),
        ts: Union[int, slice, Sequence[int], ndarray, Tensor] = slice(None),
        mark_filled: bool = True,
    ) -> None:
        """Write fields into batch/time slices and compute configured derived fields.

        ``bs`` selects episodes and ``ts`` selects time positions. Episode-constant
        fields use only the episode selector. With ``mark_filled=True``, writing a
        transition field marks the selected time positions as present; copying
        existing replay data disables this to preserve the original padding mask.
        Values must be safely viewable as their destination tensors.

        Args:
            data (Dict[str, Any]): Existing transition/episode storage, or field values to copy
                into the selected batch positions.
            bs (Union[int, slice, Sequence[int], ndarray, Tensor]): Index, contiguous slice, or
                explicit index collection selecting batch/time entries. Defaults to
                ``slice(None)``.
            ts (Union[int, slice, Sequence[int], ndarray, Tensor]): Index, contiguous slice, or
                explicit index collection selecting batch/time entries. Defaults to
                ``slice(None)``.
            mark_filled (bool): Whether writing these fields marks the selected time positions
                as populated. Defaults to ``True``.

        Returns:
            None: No value is returned.
        """
        slices = self._parse_slices((bs, ts))
        for k, v in data.items():
            if k in self.data.transition_data:
                target = self.data.transition_data
                if mark_filled:
                    # A written position is present even if its reward or observation is zero;
                    # learners must use this mask rather than infer padding from tensor values.
                    if "filled" in target:
                        target["filled"][slices] = 1
                    mark_filled = False
                _slices = slices
            elif k in self.data.episode_data:
                target = self.data.episode_data
                _slices = slices[0]
            else:
                raise KeyError("{} not found in transition or episode data".format(k))

            if k in self.stored_fields or (k == "state" and self._shared() and "obs" in data):
                continue
            dtype = self.scheme[k].get("dtype", th.float32)
            if isinstance(v, list):
                # Crop on the host before transfer. Sending the padded tensor to
                # CUDA first would defeat the bandwidth savings during collection.
                if k == "obs" and self.image_layout == "pixels":
                    v = th.from_numpy(np.asarray(v))
                else:
                    v = th.tensor(np.array(v), dtype=dtype, device=self.device)

            if k == "obs" and self.image_layout == "pixels":
                height, width = target[k].shape[-2:]
                if v.shape[-2:] != (height, width):
                    # Only discard the known constant border produced by PadIfNeeded.
                    if tuple(v.shape[-3:]) != tuple(self.scheme[k]["vshape"]):
                        raise ValueError("Unexpected raw observation shape")
                    y = (v.shape[-2] - height) // 2
                    x = (v.shape[-1] - width) // 2
                    v = v[..., y : y + height, x : x + width].contiguous()
                v = to_cuda(v, self.device)
            self._check_safe_view(v, target[k][_slices], k)
            target[k][_slices] = v.view_as(target[k][_slices])

            if k in self.preprocess:
                new_k = self.preprocess[k][0]
                v = target[k][_slices]
                for transform in self.preprocess[k][1]:
                    v = transform.transform(v)
                target[new_k][_slices] = v.view_as(target[new_k][_slices])

    def _check_safe_view(self, v: Tensor, dest: Tensor, k: str) -> None:
        """Reject reshaping a field when non-singleton destination dimensions do not match its
        values.

        Args:
            v (Tensor): Source value or destination storage slice whose dimensions must be
                compatible.
            dest (Tensor): Source value or destination storage slice whose dimensions must be
                compatible.
            k (str): Episode-field name included in shape-validation error messages.

        Returns:
            None: No value is returned.
        """
        idx = len(v.shape) - 1
        for s in dest.shape[::-1]:
            if v.shape[idx] != s:
                if s != 1:
                    raise ValueError(
                        "Unsafe reshape of {} to {} with key={}".format(v.shape, dest.shape, k)
                    )
            else:
                idx -= 1

    def __getitem__(
        self, item: Union[str, int, slice, Tuple[Any, ...], Sequence[int], ndarray, Tensor]
    ) -> Union[Tensor, int, str, device, EpisodeBatch]:
        """Read a field, select named fields, or slice episode/time dimensions.

        String keys return stored tensors or supported batch metadata. A tuple of
        field names returns a batch containing those fields. Numeric/slice indexing
        returns another EpisodeBatch while retaining leading batch and time axes.

        Args:
            item (Union[str, int, slice, Tuple[Any, ...], Sequence[int], ndarray, Tensor]): Field
                name, field-name tuple, or batch/time selection. Time selections must remain
                contiguous.

        Returns:
            Union[Tensor, int, str, device, EpisodeBatch]: Read a field, select named fields, or
                slice episode/time dimensions.
        """
        if self.store is not None and isinstance(item, (str, tuple)):
            keys = (item,) if isinstance(item, str) else item
            if any(isinstance(k, str) and k in ("state", "obs") for k in keys):
                raise ValueError("Select replay episodes before reading external image fields")
        if isinstance(item, str):
            if item in self.data.episode_data:
                return self.data.episode_data[item]
            elif item in self.data.transition_data:
                return self.data.transition_data[item]
            elif item == "batch_size":
                return self.batch_size
            elif item == "max_seq_length":
                return self.max_seq_length
            elif item == "device":
                return self.device
            else:
                raise ValueError
        elif isinstance(item, tuple) and all([isinstance(it, str) for it in item]):
            new_data = self._new_data_sn()
            for key in item:
                if key in self.data.transition_data:
                    new_data.transition_data[key] = self.data.transition_data[key]
                elif key in self.data.episode_data:
                    new_data.episode_data[key] = self.data.episode_data[key]
                else:
                    raise KeyError("Unrecognised key {}".format(key))

            # Update the scheme to only have the requested keys
            new_scheme = {key: self.scheme[key] for key in item}
            new_groups = {
                self.scheme[key]["group"]: self.groups[self.scheme[key]["group"]]
                for key in item
                if "group" in self.scheme[key]
            }
            ret = EpisodeBatch(
                new_scheme,
                new_groups,
                self.batch_size,
                self.max_seq_length,
                data=new_data,
                preprocess={
                    key: rule
                    for key, rule in self.preprocess.items()
                    if key in item and rule[0] in item
                },
                device=self.device,
            )
            return ret
        else:
            item = self._parse_slices(item)
            new_data = self._new_data_sn()
            transitions = self.data.transition_data
            shared = self._shared()
            for k, v in transitions.items():
                if k == "state" and shared:
                    continue
                if k in self.stored_fields:
                    rows = item[0]
                    if isinstance(rows, th.Tensor):
                        rows = rows.detach().cpu().numpy()
                    indices = np.arange(self.batch_size)[rows].tolist()
                    new_data.transition_data[k] = self.store.gather(k, indices, item[1], v)
                else:
                    new_data.transition_data[k] = v[item]
            if shared:
                # Decode only selected episodes. Keep the 0..255 scale and the shared
                # stack when a learner trims its float32 sample to the filled horizon.
                if self._compact_pixels:
                    new_data.transition_data["obs"] = new_data.transition_data["obs"].float()
                new_data.transition_data["state"] = self._state_view(
                    new_data.transition_data["obs"]
                )
            for k, v in self.data.episode_data.items():
                new_data.episode_data[k] = v[item[0]]

            if new_data.transition_data:
                ret_bs, ret_max_t = next(iter(new_data.transition_data.values())).shape[:2]
            else:
                ret_bs = next(iter(new_data.episode_data.values())).shape[0]
                ret_max_t = len(range(self.max_seq_length)[item[1]])
            return EpisodeBatch(
                self.scheme,
                self.groups,
                ret_bs,
                ret_max_t,
                data=new_data,
                preprocess=self.preprocess,
                device=self.device,
            )

    def _new_data_sn(self) -> SimpleNamespace:
        """Create empty transition-data and episode-data mappings for a batch view.

        Returns:
            SimpleNamespace: Create empty transition-data and episode-data mappings for a batch
                view.
        """
        new_data = SN()
        new_data.transition_data = {}
        new_data.episode_data = {}
        return new_data

    def _parse_slices(
        self,
        items: Union[int, slice, Tuple[Any, ...], Sequence[int], ndarray, Tensor],
    ) -> Tuple[Union[slice, Sequence[int], ndarray, Tensor], slice]:
        """Preserve both leading dimensions and keep replay transitions consecutive.

        Args:
            items: Episode selection or pair of episode and time selectors. A batch
                mask or index vector selects rows in the tensor's own indexing order.

        Returns:
            Tuple: Batch selector and contiguous time slice for PyTorch tuple indexing.

        Raises:
            IndexError: Scalar outside the batch, malformed selection or noncontiguous time.
        """
        selectors = items if isinstance(items, tuple) else (items, slice(None))
        if len(selectors) != 2:
            raise IndexError("Expected batch and time selectors")
        parsed = []
        for axis, (item, size) in enumerate(zip(selectors, (self.batch_size, self.max_seq_length))):
            if isinstance(item, (np.ndarray, th.Tensor)) and item.ndim == 0:
                item = item.item()
            if isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
                if not -size <= item < size:
                    raise IndexError(f"Index {item} outside axis of size {size}")
                index = int(item) % size
                item = slice(index, index + 1)
            elif axis == 1:
                if not isinstance(item, slice) or item.step not in (None, 1):
                    raise IndexError("Indexing across Time must be contiguous")
            elif not isinstance(item, slice):
                if isinstance(item, (list, tuple, range)):
                    item = np.asarray(item) if len(item) else np.empty(0, dtype=np.int64)
                if not isinstance(item, (np.ndarray, th.Tensor)) or item.ndim != 1:
                    raise IndexError("Expected a one-dimensional batch selector")
            parsed.append(item)
        return parsed[0], parsed[1]

    def max_t_filled(self) -> Tensor:
        """Return the largest filled-position count across episodes as a tensor.

        Returns:
            Tensor: the largest filled-position count across episodes as a tensor.
        """
        return th.sum(self.data.transition_data["filled"], 1).max(0)[0]

    def __repr__(self) -> str:
        """Describe batch dimensions and available scheme/group keys for debugging.

        Returns:
            str: Describe batch dimensions and available scheme/group keys for debugging.
        """
        return "EpisodeBatch. Batch Size:{} Max_seq_len:{} Keys:{} Groups:{}".format(
            self.batch_size, self.max_seq_length, self.scheme.keys(), self.groups.keys()
        )


class ReplayBuffer(EpisodeBatch):
    """Maintain a circular store of complete EpisodeBatch entries for uniform sampling.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
            number of cooperating agents.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        buffer_size (int): Maximum number of entries retained before circular or
            least-recently-used replacement.
        max_seq_length (int): Number of stored time positions. Complete episode batches
            include one additional bootstrap observation.
        preprocess (Optional[Dict[str, Tuple[str, Sequence[Transform]]]]): Mapping from
            source fields to a derived field name and the transforms applied when the source
            is written. Defaults to ``None``.
        device (Union[str, device]): Device on which tensors or model parameters are stored,
            for example cpu or cuda:0. Defaults to ``'cpu'``.
    """

    def __init__(
        self,
        scheme: Dict[str, Dict[str, Any]],
        groups: Dict[str, int],
        args: SimpleNamespace,
        buffer_size: int,
        max_seq_length: int,
        preprocess: Optional[Dict[str, Tuple[str, Sequence[Transform]]]] = None,
        device: Union[str, device] = "cpu",
    ) -> None:
        """Allocate episode-capacity storage and initialize the write cursor and optional burn-in
        threshold.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
                number of cooperating agents.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.
            buffer_size (int): Maximum number of entries retained before circular or
                least-recently-used replacement.
            max_seq_length (int): Number of stored time positions. Complete episode batches
                include one additional bootstrap observation.
            preprocess (Optional[Dict[str, Tuple[str, Sequence[Transform]]]]): Mapping from
                source fields to a derived field name and the transforms applied when the source
                is written. Defaults to ``None``.
            device (Union[str, device]): Device on which tensors or model parameters are stored,
                for example cpu or cuda:0. Defaults to ``'cpu'``.

        Returns:
            None: Initializes the instance in place.
        """
        super(ReplayBuffer, self).__init__(
            scheme, groups, buffer_size, max_seq_length, preprocess=preprocess, device=device
        )
        self.burn_in_period = args.replay_burn_in_episodes
        self.buffer_size = buffer_size  # same as self.batch_size but more explicit
        self.buffer_index = 0
        self.episodes_in_buffer = 0

    def clear(self) -> None:
        """Invalidate all episodes without reallocating the backing tensors.

        Returns:
            None: Sampling resumes only after fresh insertions meet the batch
            and burn-in thresholds. Each insertion overwrites a complete slot.
        """
        self.buffer_index = 0
        self.episodes_in_buffer = 0
        if self.store is not None:
            self.store.clear()

    def insert_episode_batch(self, ep_batch: EpisodeBatch) -> None:
        """Copy complete episodes into the circular store, splitting writes at wraparound.

        Incoming filled masks are copied unchanged. The write cursor advances by
        the number of inserted episodes, and the occupied count saturates at capacity.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.

        Returns:
            None: No value is returned.
        """
        insert_episodes(self, ep_batch)

    def can_sample(self, batch_size: int) -> bool:
        """Return whether occupied episodes meet both the requested batch size and the burn-in
        threshold.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            bool: whether occupied episodes meet both the requested batch size and the burn-in
                threshold.
        """
        if self.burn_in_period is None:
            return self.episodes_in_buffer >= batch_size
        else:
            return self.episodes_in_buffer >= max(self.burn_in_period, batch_size)

    def sample(self, batch_size: int) -> EpisodeBatch:
        """Return batch_size uniformly chosen episodes without replacement, requiring sufficient
        occupancy.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            EpisodeBatch: Uniformly selected complete episodes with batch_size entries and the
                original time/field dimensions.
        """
        assert self.can_sample(batch_size)
        if self.episodes_in_buffer == batch_size:
            return self[:batch_size]
        else:
            # Uniform sampling only atm
            ep_ids = np.random.choice(self.episodes_in_buffer, batch_size, replace=False)
            return self[ep_ids]

    def __repr__(self) -> str:
        """Describe replay occupancy, capacity, and available data fields.

        Returns:
            str: Describe replay occupancy, capacity, and available data fields.
        """
        return "ReplayBuffer. {}/{} episodes. Keys:{} Groups:{}".format(
            self.episodes_in_buffer, self.buffer_size, self.scheme.keys(), self.groups.keys()
        )


def transition_mask(batch: Union[EpisodeBatch, Dict[str, Any]]) -> Tensor:
    """Return [batch, time, 1] validity for transitions, excluding bootstrap-only states.

    Runners mark the final observation as filled too. A transition requires both its current
    and next observation; termination at t still permits learning from transition t, while
    preventing the next slot from being treated as another transition.

    Args:
        batch (Union[EpisodeBatch, Dict[str, Any]]): Episode data or a prepared minibatch
            mapping. Tensor fields preserve the batch, time, agent, and feature axes
            expected by this method.

    Returns:
        Tensor: [batch, time, 1] validity for transitions, excluding bootstrap-only states.
    """
    mask = batch["filled"][:, :-1].float() * batch["filled"][:, 1:].float()
    mask[:, 1:] *= 1 - batch["terminated"][:, :-2].float()
    return mask
