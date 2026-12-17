from pymarlzooplus.components.buffers.per_buffer import PrioritizedReplayBuffer
from pymarlzooplus.components.buffers.regular_buffer import ReplayBuffer

# The existing prioritized_buffer setting selects the episode sampler.
REGISTRY = {
    False: ReplayBuffer,
    True: PrioritizedReplayBuffer,
}
