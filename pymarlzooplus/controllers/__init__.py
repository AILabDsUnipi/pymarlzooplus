"""Controller registry used by run.py to resolve configuration mac keys.

Registry keys remain compatible with existing PyMARL algorithm configurations.
"""

from .basic_controller import basicController
from .non_shared_controller import nonSharedController
from .maddpg_controller import maddpgController
from .mat_controller import matController
from .happo_controller import happoController
from .emc_controller import emcController
from .cds_controller import cdsController
from .maven_controller import mavenController
from .commformer_controller import commformerController
from .magic_controller import magicController
from .updet_controller import updetController
from .ices_controller import icesController

REGISTRY = {
    "basic_mac": basicController,
    "non_shared_mac": nonSharedController,
    "maddpg_mac": maddpgController,
    "mat_mac": matController,
    "happo_mac": happoController,
    "emc_mac": emcController,
    "cds_mac": cdsController,
    "maven_mac": mavenController,
    "commformer_mac": commformerController,
    "magic_mac": magicController,
    "updet_mac": updetController,
    "ices_mac": icesController,
}
