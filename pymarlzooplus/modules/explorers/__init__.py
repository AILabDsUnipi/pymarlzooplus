from pymarlzooplus.modules.explorers.eoi_explorer import Explorer as EOIExplorer
from pymarlzooplus.modules.explorers.maven_explorer import EZExplorer as MAVENExplorer
from pymarlzooplus.modules.explorers.ices_explorer import ICESExplorer

REGISTRY = {
    "eoi": EOIExplorer,
    "maven": MAVENExplorer,
    "ices": ICESExplorer
}
