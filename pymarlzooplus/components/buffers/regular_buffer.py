from __future__ import annotations

from types import SimpleNamespace
from types import SimpleNamespace as SN
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch as th

from pymarlzooplus.components.buffers.episode_storage import insert_episodes
from pymarlzooplus.components.buffers.replay_budget import observation_fields
from pymarlzooplus.components.buffers.replay_storage import EpisodeStore
from pymarlzooplus.utils.torch_utils import to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor, device

    from pymarlzooplus.components.data_processing.transforms import Transform


class EpisodeBatch:
    """Store typed episode data according to a PyMARL scheme.

    Each field specifies a value shape and optionally a group size or an
    episode-constant flag. ``filled`` marks written transition positions. The
    training setup allocates episode_limit + 1 positions so the last observation
    is available for bootstrapped targets. Image batches store the ordered agent
    observations once and expose a stacked or flattened state view. Pixel batches
    retain uint8 through sampling.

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
            self.stored_fields = observation_fields(scheme)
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
        return self.image_layout is not None and "obs" in fields and "state" in fields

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
            if self.image_layout and field_key == "state":
                continue
            if field_key == "obs":
                vshape = field_info.get("storage_shape", vshape)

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

        if self.image_layout and "obs" in scheme:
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
        transition field marks the selected time positions as present. Replay
        insertion copies the original padding mask instead. Raw pixels retain
        their compact uint8 layout [episode, time, agent, channel, height, width].
        A slice can receive these pixels directly from another device.

        Args:
            data (Dict[str, Any]): Existing transition/episode storage, or field values to copy
                into the selected batch positions.
            bs: Episode index, slice or one-dimensional selection of worker rows.
                Defaults to all episodes.
            ts: Time index or contiguous slice. Defaults to all time positions.
            mark_filled (bool): Whether writing these fields marks the selected time positions
                as populated. Defaults to ``True``.

        Returns:
            None. Updates the selected storage and any derived fields in place.

        Raises:
            IndexError: A selector is invalid or skips time positions.
            KeyError: A field is absent from the batch.
            ValueError: A field cannot be reshaped safely or the pixel dimensions
                match neither the compact nor the padded observation shape.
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
                # Time is always a slice. With a row slice too, assignment below
                # copies straight into the destination, even from CUDA to CPU.
                # Moving v first would allocate another full rollout (or ring
                # segment on wraparound). Parallel workers can instead select
                # individual rows. That indexed assignment needs local values
                # and must target the original tensor, since reading those rows
                # produces a copy.
                if not isinstance(slices[0], slice):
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

        Raises:
            ValueError: External fields and their shared state view require an episode
                selection first. Their backing tensors only describe the storage layout.
        """
        if self.store is not None and isinstance(item, (str, tuple)):
            keys = (item,) if isinstance(item, str) else item
            if any(isinstance(k, str) and k in (*self.stored_fields, "state") for k in keys):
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
            # Resolve physical slots once for observations, independent state
            # and any stored object boxes. Keep dense indexing on its device.
            indices = self._replay_slots(item[0]) if self.stored_fields else ()
            new_data = self._new_data_sn()
            transitions = self.data.transition_data
            shared = self._shared()
            for k, v in transitions.items():
                if k == "state" and shared:
                    continue
                if k in self.stored_fields:
                    new_data.transition_data[k] = self.store.gather(k, indices, item[1], v)
                else:
                    new_data.transition_data[k] = v[item]
            if shared:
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

    def _replay_slots(self, rows: Union[slice, ndarray, Tensor]) -> Sequence[int]:
        """Resolve the selected external records in the same order as tensor indexing.

        Args:
            rows: Parsed batch slice, integer vector or boolean mask. Tensor
                selectors may live on an accelerator even for a host-side store.

        Returns:
            Physical slot numbers, preserving duplicate draws and negative
            indexing. Slices stay lazy, including full-ring samples.

        Raises:
            IndexError: A mask has the wrong length, an index is out of bounds
                or the selector has a nonintegral dtype.
        """
        # A dense arange costs O(capacity) per field even for a one-row read.
        # Index a lazy range instead. It also checks both bounds before a
        # negative index is converted to the corresponding physical slot.
        slots = range(self.batch_size)
        if isinstance(rows, slice):
            return slots[rows]
        if isinstance(rows, th.Tensor):
            rows = rows.detach().cpu().numpy()
        if rows.dtype == np.bool_:
            if len(rows) != self.batch_size:
                raise IndexError("Replay mask length must match the number of batch rows")
            return np.flatnonzero(rows).tolist()
        if not np.issubdtype(rows.dtype, np.integer):
            raise IndexError("Expected integer replay indices or a boolean mask")
        return [slots[index] for index in rows.tolist()]

    def _parse_slices(
        self,
        items: Union[int, slice, Tuple[Any, ...], Sequence[int], ndarray, Tensor],
    ) -> Tuple[Union[slice, ndarray, Tensor], slice]:
        """Preserve both leading dimensions and keep replay transitions consecutive.

        Args:
            items: Episode selection or pair of episode and time selectors. Boolean
                and legacy uint8 vectors mask rows. Integer indices preserve order
                and repetitions. A scalar index keeps both leading dimensions.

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
                # PyTorch treats uint8 vectors as masks, but NumPy would use
                # the same bytes as slot numbers for disk or compressed fields.
                # Normalize before either backend sees the selector. Otherwise
                # even an all-ones mask silently repeats observation 1 while
                # rewards, actions and episode constants retain every row.
                if isinstance(item, th.Tensor) and item.dtype == th.uint8:
                    item = item.bool()
                elif isinstance(item, np.ndarray) and item.dtype == np.uint8:
                    item = item.astype(np.bool_)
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
    """Store complete episodes in a ring and sample uniformly without replacement.

    Args:
        scheme: Field shapes, dtypes, groups and storage options for an episode.
        groups: Sizes of named groups such as agents.
        buffer_size: Maximum number of episodes held in the ring.
        max_seq_length: Time positions per episode, including the final observation.
        preprocess: Derived fields and the transforms used to populate them.
        device: Device for replay tensors.
        burn_in_period: Minimum stored episodes before sampling. None or zero
            requires only enough episodes for the requested batch.
    """

    def __init__(
        self,
        scheme: Dict[str, Dict[str, Any]],
        groups: Dict[str, int],
        buffer_size: int,
        max_seq_length: int,
        preprocess: Optional[Dict[str, Tuple[str, Sequence[Transform]]]] = None,
        device: Union[str, device] = "cpu",
        burn_in_period: Optional[int] = None,
    ) -> None:
        """Allocate episode storage and start with an empty ring.

        Args:
            scheme: Episode fields and their storage layout.
            groups: Number of entries along each named group axis.
            buffer_size: Episode capacity before new writes replace older entries.
            max_seq_length: Episode horizon plus the bootstrap observation.
            preprocess: Optional field transforms applied during insertion.
            device: Device for replay tensors, defaulting to CPU.
            burn_in_period: Optional minimum number of episodes required to sample.

        Returns:
            None: Initializes the write cursor, occupancy and sampling threshold.
        """
        super().__init__(
            scheme, groups, buffer_size, max_seq_length, preprocess=preprocess, device=device
        )
        self.burn_in_period = burn_in_period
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
        return self.episodes_in_buffer >= max(batch_size, self.burn_in_period or 0)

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


def transition_actions(batch: EpisodeBatch, mask: Tensor) -> Tensor:
    """Prepare executed action indices for dense gathers and embedding lookups.

    An episode's last observation can sit in the middle of a parallel batch.
    Its action and all later padding are outside the transition objective.
    Masking the loss alone is too late because gather checks every index first.
    Use zero as a valid lookup index only in those unused slots. Callers must
    still mask their losses and compute any bootstrap actions separately.

    Args:
        batch: Replay data with long action indices [batch, time + 1, agents, 1].
        mask: Binary [batch, time, 1] result of transition_mask on the same device.
            It includes the last executed action at termination and time limits.

    Returns:
        Tensor: New [batch, time, agents, 1] indices on the original device.
        Real actions are unchanged, so invalid executed indices still fail at
        lookup. Neither replay data nor its mask is modified.
    """
    return batch["actions"][:, :-1].masked_fill(mask.unsqueeze(-1) == 0, 0)
