"""Controller registry used by run.py to resolve configuration mac keys.

Registry keys remain compatible with existing PyMARL algorithm configurations.
"""

from pymarlzooplus.controllers.basic_controller import basicController
from pymarlzooplus.controllers.cds_controller import cdsController
from pymarlzooplus.controllers.commformer_controller import commformerController
from pymarlzooplus.controllers.emc_controller import emcController
from pymarlzooplus.controllers.happo_controller import happoController
from pymarlzooplus.controllers.ices_controller import icesController
from pymarlzooplus.controllers.maddpg_controller import maddpgController
from pymarlzooplus.controllers.magic_controller import magicController
from pymarlzooplus.controllers.mat_controller import matController
from pymarlzooplus.controllers.maven_controller import mavenController
from pymarlzooplus.controllers.non_shared_controller import nonSharedController
from pymarlzooplus.controllers.updet_controller import updetController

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
