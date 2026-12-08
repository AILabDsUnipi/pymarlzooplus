"""Learner registry resolving algorithm configurations to training implementations.

run.py constructs the learner with its controller, batch scheme, logger, and merged arguments.
Learner capability flags determine whether prioritized replay is valid.
"""

from .q_learner import qLearner
from .coma_learner import comaLearner
from .emc_learner import emcLearner
from .qtran_learner import qtranLearner
from .actor_critic_learner import actorcriticLearner
from .maddpg_learner import maddpgLearner
from .ppo_learner import ppoLearner
from .happo_learner import happoLearner
from .qplex_learner import qplexLearner
from .mat_learner import matLearner
from .maser_learner import maserLearner
from .maven_learner import mavenLearner
from .commformer_learner import commformerLearner
from .magic_learner import magicLearner
from .ices_learner import icesLearner

REGISTRY = {
    "q_learner": qLearner,
    "coma_learner": comaLearner,
    "qtran_learner": qtranLearner,
    "actor_critic_learner": actorcriticLearner,
    "maddpg_learner": maddpgLearner,
    "ppo_learner": ppoLearner,
    "happo_learner": happoLearner,
    "qplex_learner": qplexLearner,
    "mat_learner": matLearner,
    "emc_learner": emcLearner,
    "maser_learner": maserLearner,
    "maven_learner": mavenLearner,
    "commformer_learner": commformerLearner,
    "magic_learner": magicLearner,
    "ices_learner": icesLearner,
}
