"""Actor-critic network for discrete-action Overcooked agents."""

import torch
import torch.nn as nn
from torch.distributions import Categorical

OBS_DIM = 96
ACTION_DIM = 6
HIDDEN_DIM = 128


def _orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    """Shared MLP trunk with separate policy-logit and value heads."""

    def __init__(self, obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        tanh_gain = nn.init.calculate_gain("tanh")
        self.trunk = nn.Sequential(
            _orthogonal_init(nn.Linear(obs_dim, hidden_dim), gain=tanh_gain),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim), gain=tanh_gain),
            nn.Tanh(),
        )
        # small gain on the policy head is standard PPO practice: start close
        # to a uniform policy rather than a confident/greedy one
        self.policy_head = _orthogonal_init(nn.Linear(hidden_dim, action_dim), gain=0.01)
        self.value_head = _orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0)

    def forward(self, obs):
        features = self.trunk(obs)
        logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)
        return logits, value

    def act(self, obs, deterministic=False):
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        logprob = dist.log_prob(action)
        return action, logprob, value

    def evaluate_actions(self, obs, actions):
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        logprob = dist.log_prob(actions)
        entropy = dist.entropy()
        return logprob, entropy, value
