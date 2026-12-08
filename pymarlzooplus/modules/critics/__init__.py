from .coma_critic import COMACritic
from .centralV_critic import CentralVCritic
from .coma_ns_critic import COMACriticNS
from .centralV_ns_critic import CentralVCriticNS
from .maddpg_critic import MADDPGCritic
from .maddpg_ns_critic import MADDPGCriticNS
from .ac_critic import ACCritic
from .ac_ns_critic import ACCriticNS
from .mat_critic import MATCritic
from .happo_critic import HAPPOCritic
from .commformer_critic import CommFormerCritic
from .magic_critic import MagicCritic
from .ices_critic import ICESCritic

REGISTRY = {
    "coma_critic": COMACritic,
    "cv_critic": CentralVCritic,
    "coma_critic_ns": COMACriticNS,
    "cv_critic_ns": CentralVCriticNS,
    "maddpg_critic": MADDPGCritic,
    "maddpg_critic_ns": MADDPGCriticNS,
    "ac_critic": ACCritic,
    "ac_critic_ns": ACCriticNS,
    "mat_critic": MATCritic,
    "happo_critic": HAPPOCritic,
    "commformer_critic": CommFormerCritic,
    "magic_critic": MagicCritic,
    "ices_critic": ICESCritic
}
