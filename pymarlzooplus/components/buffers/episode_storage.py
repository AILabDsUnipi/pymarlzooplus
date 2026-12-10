"""Shared ring-buffer writes; sampling policy remains with each replay buffer."""


def insert_episodes(buffer, episodes, on_insert=None):
    """Write episodes in original order, notifying PER for each contiguous insertion."""
    if buffer.buffer_index + episodes.batch_size <= buffer.buffer_size:
        start = buffer.buffer_index
        stop = start + episodes.batch_size
        buffer.update(
            episodes.data.transition_data,
            slice(start, stop),
            slice(0, episodes.max_seq_length),
            mark_filled=False,
        )
        buffer.update(episodes.data.episode_data, slice(start, stop))
        if on_insert is not None:
            on_insert(episodes.batch_size)
        buffer.buffer_index = stop
        buffer.episodes_in_buffer = max(buffer.episodes_in_buffer, stop)
        buffer.buffer_index %= buffer.buffer_size
        assert buffer.buffer_index < buffer.buffer_size
    else:
        remaining = buffer.buffer_size - buffer.buffer_index
        insert_episodes(buffer, episodes[:remaining, :], on_insert)
        insert_episodes(buffer, episodes[remaining:, :], on_insert)
