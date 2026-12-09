"""Registry of critics used to construct algorithm components from configuration keys."""

from pymarlzooplus.modules.critics.ac_critic import acCritic
from pymarlzooplus.modules.critics.ac_ns_critic import acNonSharedCritic
from pymarlzooplus.modules.critics.centralV_critic import centralVCritic
from pymarlzooplus.modules.critics.centralV_ns_critic import centralVNonSharedCritic
from pymarlzooplus.modules.critics.coma_critic import comaCritic
from pymarlzooplus.modules.critics.coma_ns_critic import comaNonSharedCritic
from pymarlzooplus.modules.critics.commformer_critic import commformerCritic
from pymarlzooplus.modules.critics.happo_critic import happoCritic
from pymarlzooplus.modules.critics.ices_critic import icesCritic
from pymarlzooplus.modules.critics.maddpg_critic import maddpgCritic
from pymarlzooplus.modules.critics.maddpg_ns_critic import maddpgNonSharedCritic
from pymarlzooplus.modules.critics.magic_critic import magicCritic
from pymarlzooplus.modules.critics.mat_critic import matCritic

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
