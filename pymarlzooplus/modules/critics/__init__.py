"""Registry of critics used to construct algorithm components from configuration keys."""

from .coma_critic import comaCritic
from .centralV_critic import centralVCritic
from .coma_ns_critic import comaNonSharedCritic
from .centralV_ns_critic import centralVNonSharedCritic
from .maddpg_critic import maddpgCritic
from .maddpg_ns_critic import maddpgNonSharedCritic
from .ac_critic import acCritic
from .ac_ns_critic import acNonSharedCritic
from .mat_critic import matCritic
from .happo_critic import happoCritic
from .commformer_critic import commformerCritic
from .magic_critic import magicCritic
from .ices_critic import icesCritic

REGISTRY = {
    "coma_critic": comaCritic,
    "cv_critic": centralVCritic,
    "coma_critic_ns": comaNonSharedCritic,
    "cv_critic_ns": centralVNonSharedCritic,
    "maddpg_critic": maddpgCritic,
    "maddpg_critic_ns": maddpgNonSharedCritic,
    "ac_critic": acCritic,
    "ac_critic_ns": acNonSharedCritic,
    "mat_critic": matCritic,
    "happo_critic": happoCritic,
    "commformer_critic": commformerCritic,
    "magic_critic": magicCritic,
    "ices_critic": icesCritic,
}
