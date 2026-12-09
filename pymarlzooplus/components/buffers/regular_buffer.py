from __future__ import annotations

from types import SimpleNamespace
from types import SimpleNamespace as SN
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch as th

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor, device

    from pymarlzooplus.components.data_processing.transforms import Transform


class EpisodeBatch:
    """Store typed episode data according to a PyMARL scheme.

    Each field specifies a value shape and optionally a group size or an
    episode-constant flag. ``filled`` marks written transition positions. The
    training setup allocates episode_limit + 1 positions so the last observation
    is available for bootstrapped targets.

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
            self._setup_data(
                self.scheme, self.groups, batch_size, max_seq_length, self.preprocess
            )

    def _setup_data(
        self,
        scheme: Dict[str, Dict[str, Any]],
        groups: Dict[str, int],
        batch_size: int,
        max_seq_length: int,
        preprocess: Dict[str, Tuple[str, Sequence[Transform]]],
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
        scheme.update(
            {
                "filled": {"vshape": (1,), "dtype": th.long},
            }
        )

        for field_key, field_info in scheme.items():
            assert "vshape" in field_info, "Scheme must define vshape for {}".format(field_key)
            vshape = field_info["vshape"]
            episode_const = field_info.get("episode_const", False)
            group = field_info.get("group", None)
            dtype = field_info.get("dtype", th.float32)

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
                self.data.transition_data[field_key] = th.zeros(
                    (batch_size, max_seq_length, *shape), dtype=dtype, device=self.device
                )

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
            None: No value is returned.
        """
        self._setup_data(
            scheme,
            self.groups if groups is None else groups,
            self.batch_size,
            self.max_seq_length,
        )

    def to(self, device: Union[str, device]) -> None:
        """Move all stored tensors to device in place and update the batch device marker.

        Args:
            device (Union[str, device]): Device on which tensors or model parameters are stored,
                for example cpu or cuda:0.

        Returns:
            None: No value is returned.
        """
        for k, v in self.data.transition_data.items():
            self.data.transition_data[k] = v.to(device)
        for k, v in self.data.episode_data.items():
            self.data.episode_data[k] = v.to(device)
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
                    target["filled"][slices] = 1
                    mark_filled = False
                _slices = slices
            elif k in self.data.episode_data:
                target = self.data.episode_data
                _slices = slices[0]
            else:
                raise KeyError("{} not found in transition or episode data".format(k))

            dtype = self.scheme[k].get("dtype", th.float32)
            if isinstance(v, list):
                v = th.tensor(np.array(v), dtype=dtype, device=self.device)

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
                device=self.device,
            )
            return ret
        else:
            item = self._parse_slices(item)
            new_data = self._new_data_sn()
            for k, v in self.data.transition_data.items():
                new_data.transition_data[k] = v[item]
            for k, v in self.data.episode_data.items():
                new_data.episode_data[k] = v[item[0]]

            ret_bs = self._get_num_items(item[0], self.batch_size)
            ret_max_t = self._get_num_items(item[1], self.max_seq_length)

            ret = EpisodeBatch(
                self.scheme, self.groups, ret_bs, ret_max_t, data=new_data, device=self.device
            )
            return ret

    def _get_num_items(
        self, indexing_item: Union[int, slice, Sequence[int], ndarray, Tensor], max_size: int
    ) -> Optional[int]:
        """Compute the number of selected entries for list, array, or slice indexing.

        Args:
            indexing_item (Union[int, slice, Sequence[int], ndarray, Tensor]): Index, contiguous
                slice, or explicit index collection selecting batch/time entries.
            max_size (int): Maximum number of entries retained before circular or
                least-recently-used replacement.

        Returns:
            Optional[int]: Compute the number of selected entries for list, array, or slice
                indexing.
        """
        if isinstance(indexing_item, list) or isinstance(indexing_item, np.ndarray):
            return len(indexing_item)
        elif isinstance(indexing_item, slice):
            _range = indexing_item.indices(max_size)
            return 1 + (_range[1] - _range[0] - 1) // _range[2]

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
        self, items: Union[str, int, slice, Tuple[Any, ...], Sequence[int], ndarray, Tensor]
    ) -> List[Union[slice, Sequence[int], ndarray, Tensor]]:
        """Normalize indexing to batch/time selectors while preserving singleton axes for integer
        indices.

        Args:
            items (Union[str, int, slice, Tuple[Any, ...], Sequence[int], ndarray, Tensor]): Field
                name, field-name tuple, or batch/time selection. Time selections must remain
                contiguous.

        Returns:
            List[Union[slice, Sequence[int], ndarray, Tensor]]: Normalized batch and time
                selectors in that order; scalar indices become length-one slices.
        """
        parsed = []
        # Only batch slice given, add full time slice
        if (
            isinstance(items, slice)  # slice a:b
            or isinstance(items, int)  # int i
            or (
                isinstance(items, (list, np.ndarray, th.LongTensor, th.cuda.LongTensor))
            )  # [a,b,c]
        ):
            items = (items, slice(None))

        # Need the time indexing to be contiguous
        if isinstance(items[1], list):
            raise IndexError("Indexing across Time must be contiguous")

        for item in items:
            # TODO: stronger checks to ensure only supported options get through
            if isinstance(item, int):
                # Convert single indices to slices
                parsed.append(slice(item, item + 1))
            else:
                # Leave slices and lists as is
                parsed.append(item)
        return parsed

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
        if self.buffer_index + ep_batch.batch_size <= self.buffer_size:
            self.update(
                ep_batch.data.transition_data,
                slice(self.buffer_index, self.buffer_index + ep_batch.batch_size),
                slice(0, ep_batch.max_seq_length),
                mark_filled=False,
            )
            self.update(
                ep_batch.data.episode_data,
                slice(self.buffer_index, self.buffer_index + ep_batch.batch_size),
            )
            self.buffer_index = self.buffer_index + ep_batch.batch_size
            self.episodes_in_buffer = max(self.episodes_in_buffer, self.buffer_index)
            self.buffer_index = self.buffer_index % self.buffer_size
            assert self.buffer_index < self.buffer_size
        else:
            # Split at the physical end of storage while preserving episode order.
            # The recursive calls each perform one contiguous copy.
            buffer_left = self.buffer_size - self.buffer_index
            self.insert_episode_batch(ep_batch[0:buffer_left, :])
            self.insert_episode_batch(ep_batch[buffer_left:, :])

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
