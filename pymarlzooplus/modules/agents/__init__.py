"""Registry of agents used to construct algorithm components from configuration keys."""

from pymarlzooplus.modules.agents.commformer_agent import commformerAgent
from pymarlzooplus.modules.agents.magic_agent import magicAgent
from pymarlzooplus.modules.agents.mlp_mat_agent import matMlpAgent
from pymarlzooplus.modules.agents.rnn_agent import rnnAgent
from pymarlzooplus.modules.agents.rnn_agent_cds import cdsRnnAgent
from pymarlzooplus.modules.agents.rnn_agent_emc import emcRnnAgent
from pymarlzooplus.modules.agents.rnn_agent_happo import happoRnnAgent
from pymarlzooplus.modules.agents.rnn_maven_agent import mavenRnnAgent
from pymarlzooplus.modules.agents.rnn_ns_agent import rnnNonSharedAgent
from pymarlzooplus.modules.agents.updet_agent import updetAgent

REGISTRY = {
    "rnn": rnnAgent,
    "rnn_ns": rnnNonSharedAgent,
    "mlp_mat": matMlpAgent,
    "rnn_happo": happoRnnAgent,
    "rnn_emc": emcRnnAgent,
    "rnn_cds": cdsRnnAgent,
    "rnn_maven": mavenRnnAgent,
    "commformer_agent": commformerAgent,
    "magic_agent": magicAgent,
    "updet": updetAgent,
}
