"""Registry of agents used to construct algorithm components from configuration keys."""

from .rnn_agent import rnnAgent
from .rnn_ns_agent import rnnNonSharedAgent
from .mlp_mat_agent import matMlpAgent
from .rnn_agent_happo import happoRnnAgent
from .rnn_agent_emc import emcRnnAgent
from .rnn_agent_cds import cdsRnnAgent
from .rnn_maven_agent import mavenRnnAgent
from .commformer_agent import commformerAgent
from .magic_agent import magicAgent
from .updet_agent import updetAgent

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
