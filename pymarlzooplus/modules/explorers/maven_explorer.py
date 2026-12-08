# Code based on:
# https://github.com/AnujMahajanOxf/MAVEN/blob/master/maven_code/src/modules/bandits/reinforce_hierarchial.py

"""State-conditioned latent bandit selecting an exploration skill for each episode.

Categorical latent policy mapping initial state features to skill probabilities.
"""

from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np


# Max entropy Z agent
class mavenExplorer:
    """State-conditioned latent bandit selecting an exploration skill for each episode."""

    def __init__(self, scheme, groups, args, episode_limit, logger):
        """Initialize the configured dimensions, networks, and component state.

        State-conditioned latent bandit selecting an exploration skill for each episode.
        """
        self.args = args
        self.lr = args.lr

        self.policy = mavenLatentPolicy(args)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr)

        # Scaling factor for entropy, it would roughly be similar to MI scaling
        self.entropy_scaling = args.bandit_entropy_coef

        self.buffer = deque(maxlen=self.args.bandit_buffer_size)
        self.logger = logger

    def sample(self, state):
        """Sample one-hot episode latents from the state-conditioned categorical policy and return
        them on CPU.
        """
        probs = self.policy(state)
        m = torch.distributions.one_hot_categorical.OneHotCategorical(probs)
        action = m.sample().cpu()
        return action

    def train(self, states, actions, returns, t):
        """Store completed episode returns and optimize the latent bandit on sampled history.

        Policy log probabilities are weighted by episode returns; the configured entropy term
        encourages exploration across latent skills.
        """

        for s, a, r in zip(states, actions, returns):
            self.buffer.append((s, a, torch.tensor(r, dtype=torch.float)))

        for _ in range(self.args.bandit_update_epochs):
            idxs = np.random.randint(0, len(self.buffer), size=self.args.bandit_batch_size)
            batch_elems = [self.buffer[i] for i in idxs]
            states_ = torch.stack([x[0] for x in batch_elems]).to(states.device)
            actions_ = torch.stack([x[1] for x in batch_elems]).to(states.device)
            returns_ = torch.stack([x[2] for x in batch_elems]).to(states.device)

            probs = self.policy(states_)
            m = torch.distributions.one_hot_categorical.OneHotCategorical(probs)
            log_probs = m.log_prob(actions_.to(probs.device))
            self.optimizer.zero_grad()
            policy_loss = (
                -torch.dot(log_probs, torch.tensor(returns_, device=log_probs.device).float())
                + self.entropy_scaling * log_probs.sum()
            )
            policy_loss.backward()
            self.optimizer.step()

        mean_entropy = m.entropy().mean()
        self.logger.log_stat("explorer_entropy", mean_entropy.item(), t)

    def cuda(self):
        """Move the explorer's networks to CUDA."""
        self.policy.cuda()

    def save_models(self, path):
        """Persist the explorer's model state and any associated checkpoint data."""
        torch.save(self.policy.state_dict(), "{}/explorer_policy.th".format(path))
        torch.save(self.optimizer.state_dict(), "{}/explorer_optim.th".format(path))

    def load_models(self, path):
        """Restore the explorer's saved model state and associated checkpoint data."""
        self.policy.load_state_dict(
            torch.load(
                "{}/explorer_policy.th".format(path), map_location=lambda storage, loc: storage
            )
        )
        self.optimizer.load_state_dict(
            torch.load(
                "{}/explorer_optim.th".format(path), map_location=lambda storage, loc: storage
            )
        )


# Categorical policy for discrete z
class mavenLatentPolicy(nn.Module):
    """Categorical latent policy mapping initial state features to skill probabilities."""

    def __init__(self, args):
        """Initialize the configured dimensions, networks, and component state.

        Categorical latent policy mapping initial state features to skill probabilities.
        """
        super(mavenLatentPolicy, self).__init__()
        self.args = args
        self.affine1 = nn.Linear(args.state_shape, 128)
        self.affine2 = nn.Linear(128, args.num_latent_skills)

    def forward(self, x):
        """Return categorical probabilities over latent skills for each initial state."""
        x = x.view(-1, self.args.state_shape)
        x = self.affine1(x)
        x = F.relu(x)
        action_scores = self.affine2(x)
        return F.softmax(action_scores, dim=1)
