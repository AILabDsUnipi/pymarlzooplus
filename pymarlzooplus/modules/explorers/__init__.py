from pymarlzooplus.modules.explorers.EOI import Explorer as EOIExplorer
from pymarlzooplus.modules.explorers.MAVEN import EZExplorer as MAVENExplorer
from pymarlzooplus.modules.explorers.ICES import ICESExplorer

REGISTRY = {
    "eoi": EOIExplorer,
    "maven": MAVENExplorer,
    "ices": ICESExplorer
}
