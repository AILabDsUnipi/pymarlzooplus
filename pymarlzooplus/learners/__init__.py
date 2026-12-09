"""Learner registry resolving algorithm configurations to training implementations.

run.py constructs the learner with its controller, batch scheme, logger, and merged arguments.
Learner capability flags determine whether prioritized replay is valid.
"""

from pymarlzooplus.learners.actor_critic_learner import actorcriticLearner
from pymarlzooplus.learners.coma_learner import comaLearner
from pymarlzooplus.learners.commformer_learner import commformerLearner
from pymarlzooplus.learners.emc_learner import emcLearner
from pymarlzooplus.learners.happo_learner import happoLearner
from pymarlzooplus.learners.ices_learner import icesLearner
from pymarlzooplus.learners.maddpg_learner import maddpgLearner
from pymarlzooplus.learners.magic_learner import magicLearner
from pymarlzooplus.learners.maser_learner import maserLearner
from pymarlzooplus.learners.mat_learner import matLearner
from pymarlzooplus.learners.maven_learner import mavenLearner
from pymarlzooplus.learners.ppo_learner import ppoLearner
from pymarlzooplus.learners.q_learner import qLearner
from pymarlzooplus.learners.qplex_learner import qplexLearner
from pymarlzooplus.learners.qtran_learner import qtranLearner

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
