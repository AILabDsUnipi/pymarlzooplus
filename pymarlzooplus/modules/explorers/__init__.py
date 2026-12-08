"""Explorer registry for optional intrinsic-reward and latent-exploration components."""

from pymarlzooplus.modules.explorers.eoi_explorer import eoiExplorer
from pymarlzooplus.modules.explorers.maven_explorer import mavenExplorer
from pymarlzooplus.modules.explorers.ices_explorer import icesExplorer

REGISTRY = {"eoi": eoiExplorer, "maven": mavenExplorer, "ices": icesExplorer}
