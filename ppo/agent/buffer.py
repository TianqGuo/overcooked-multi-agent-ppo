"""On-policy rollout buffer with GAE, for 2 parallel trajectory streams (one
per Overcooked seat).

Overcooked episodes always end via the fixed 400-step horizon (Requirements.md
2.2: "no termination conditions"), never a true absorbing state. Zeroing the
GAE bootstrap at every episode boundary would therefore introduce bias (the
well-known issue with time limits in RL). Instead, `compute_gae` always
bootstraps through episode boundaries using the value function; `dones` is
recorded only so callers can segment the stream into episodes for logging
(e.g. mean soups per episode), not to mask the advantage recursion.
"""

import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, num_streams=2):
        self.num_streams = num_streams
        self.reset()

    def reset(self):
        self.obs = [[] for _ in range(self.num_streams)]
        self.actions = [[] for _ in range(self.num_streams)]
        self.logprobs = [[] for _ in range(self.num_streams)]
        self.values = [[] for _ in range(self.num_streams)]
        self.rewards = [[] for _ in range(self.num_streams)]
        self.dones = [[] for _ in range(self.num_streams)]

    def add(self, stream, obs, action, logprob, value, reward, done):
        self.obs[stream].append(obs)
        self.actions[stream].append(action)
        self.logprobs[stream].append(logprob)
        self.values[stream].append(value)
        self.rewards[stream].append(reward)
        self.dones[stream].append(done)

    def __len__(self):
        return len(self.rewards[0])

    def compute_gae(self, next_values, gamma=0.99, lam=0.95):
        """
        next_values: bootstrap value for the state after the last stored
        transition of each stream, length == num_streams.
        Returns (advantages, returns), each a list of np.float32 arrays.
        """
        advantages = []
        returns = []
        for s in range(self.num_streams):
            rewards = self.rewards[s]
            values = self.values[s] + [next_values[s]]
            T = len(rewards)
            adv = np.zeros(T, dtype=np.float32)
            gae = 0.0
            for t in reversed(range(T)):
                delta = rewards[t] + gamma * values[t + 1] - values[t]
                gae = delta + gamma * lam * gae
                adv[t] = gae
            ret = adv + np.array(values[:-1], dtype=np.float32)
            advantages.append(adv)
            returns.append(ret)
        return advantages, returns

    def get_batch(self, next_values, streams, gamma=0.99, lam=0.95, normalize_adv=True):
        """Flatten the given stream indices into a single batch of tensors."""
        advantages, returns = self.compute_gae(next_values, gamma, lam)

        obs = np.concatenate([np.stack(self.obs[s]) for s in streams], axis=0)
        actions = np.concatenate([np.array(self.actions[s]) for s in streams], axis=0)
        old_logprobs = np.concatenate([np.array(self.logprobs[s]) for s in streams], axis=0)
        adv = np.concatenate([advantages[s] for s in streams], axis=0)
        ret = np.concatenate([returns[s] for s in streams], axis=0)

        if normalize_adv:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        return {
            "obs": torch.as_tensor(obs, dtype=torch.float32),
            "actions": torch.as_tensor(actions, dtype=torch.int64),
            "old_logprobs": torch.as_tensor(old_logprobs, dtype=torch.float32),
            "advantages": torch.as_tensor(adv, dtype=torch.float32),
            "returns": torch.as_tensor(ret, dtype=torch.float32),
        }
