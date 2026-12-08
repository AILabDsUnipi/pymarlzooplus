from .q_learner import qLearner
from .coma_learner import comaLearner
from .emc_learner import emcLearner
from .qtran_learner import qtranLearner
from .actor_critic_learner import actorcriticLearner
from .maddpg_learner import maddpgLearner
from .ppo_learner import ppoLearner
from .happo_learner import happoLearner
from .dmaq_qatten_learner import qplexLearner
from .mat_learner import matLearner
from .maser_q_learner import  maserLearner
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
    "dmaq_qatten_learner": qplexLearner,
    "mat_learner": matLearner,
    "emc_learner": emcLearner,
    "maser_q_learner": maserLearner,
    "maven_learner": mavenLearner,
    "commformer_learner": commformerLearner,
    "magic_learner": magicLearner,
    "ices_learner": icesLearner,
}

