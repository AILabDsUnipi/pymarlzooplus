from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Union

if TYPE_CHECKING:
    from pymarlzooplus.components.buffers.per_buffer import PrioritizedReplayBuffer
    from pymarlzooplus.components.buffers.regular_buffer import (
        EpisodeBatch,
        ReplayBuffer,
    )


def insert_episodes(
    buffer: Union[ReplayBuffer, PrioritizedReplayBuffer],
    episodes: EpisodeBatch,
    on_insert: Optional[Callable[[int], None]] = None,
) -> None:
    """Copy episodes into a ring buffer while preserving order and priority alignment.

    Args:
        buffer (Union[ReplayBuffer, PrioritizedReplayBuffer]): Destination storage
            with positive capacity, compatible schema/device, and its own cursor.
        episodes (EpisodeBatch): Complete episodes to copy, including their filled
            masks and final observations. The source batch is not mutated.
        on_insert (Optional[Callable[[int], None]]): Callback receiving the number
            of episodes in each contiguous write, before the storage cursor moves.
            PER uses it to advance priorities in exactly the same order as data.

    Returns:
        None: Mutates destination data, occupied count, and insertion cursor.
        Writes that cross the capacity boundary are split into ordered segments.
    """
    if episodes.max_seq_length > buffer.max_seq_length:
        raise ValueError("Episode exceeds replay storage length")
    if buffer.buffer_index + episodes.batch_size <= buffer.buffer_size:
        start = buffer.buffer_index
        stop = start + episodes.batch_size
        if buffer.store is not None:
            # One CPU synchronization per collection. A terminal successor is
            # marked filled too. Retain all slots through the last valid frame.
            mask = episodes["filled"].squeeze(-1).detach().cpu()
            for row, valid in enumerate(mask):
                positions = valid.nonzero()
                length = int(positions[-1, 0]) + 1 if len(positions) else 0
                for field in buffer.stored_fields:
                    buffer.store.write(field, start + row, episodes[field][row, :length])
        buffer.update(
            episodes.data.transition_data,
            slice(start, stop),
            slice(0, episodes.max_seq_length),
            mark_filled=False,  # Copy the source mask rather than marking padding valid.
        )
        # Trimmed batches leave old slots beyond their bootstrap observation.
        if episodes.max_seq_length < buffer.max_seq_length:
            for field in buffer.data.transition_data.values():
                field[start:stop, episodes.max_seq_length :].zero_()
        buffer.update(episodes.data.episode_data, slice(start, stop))
        if on_insert is not None:
            on_insert(episodes.batch_size)
        buffer.buffer_index = stop
        buffer.episodes_in_buffer = max(buffer.episodes_in_buffer, stop)
        buffer.buffer_index %= buffer.buffer_size
        assert buffer.buffer_index < buffer.buffer_size
    else:
        # Split at the ring boundary so the callback and storage observe the same
        # contiguous slots, including batches larger than the remaining capacity.
        remaining = buffer.buffer_size - buffer.buffer_index
        insert_episodes(buffer, episodes[:remaining, :], on_insert)
        insert_episodes(buffer, episodes[remaining:, :], on_insert)
