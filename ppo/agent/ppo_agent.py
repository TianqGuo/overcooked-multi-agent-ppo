"""Self-play-capable PPO agent for 2-player Overcooked.

shared_policy=True  -> a single ActorCritic is used (and updated) for both
    seats (obs index 0 and 1). This is the primary approach: Requirements.md
    2.1 requires a single algorithm/hyperparameter set across all 3 layouts,
    and parameter sharing across symmetric agents is what makes self-play
    with a single network well-defined here.
shared_policy=False -> two independent ActorCritic networks, one per seat,
    each trained only on its own seat's experience. Used for the
    independent-policy ablation to isolate the effect of parameter sharing.
"""

import numpy as np
import torch
import torch.nn as nn

from ppo.agent.networks import ACTION_DIM, HIDDEN_DIM, OBS_DIM, ActorCritic


class PPOAgent:
    def __init__(
        self,
        shared_policy=True,
        obs_dim=OBS_DIM,
        action_dim=ACTION_DIM,
        hidden_dim=HIDDEN_DIM,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        update_epochs=4,
        minibatch_size=256,
        device="cpu",
    ):
        self.shared_policy = shared_policy
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.device = torch.device(device)

        if shared_policy:
            net = ActorCritic(obs_dim, action_dim, hidden_dim).to(self.device)
            self.networks = [net, net]
            self.optimizers = [torch.optim.Adam(net.parameters(), lr=lr)]
        else:
            self.networks = [
                ActorCritic(obs_dim, action_dim, hidden_dim).to(self.device) for _ in range(2)
            ]
            self.optimizers = [torch.optim.Adam(net.parameters(), lr=lr) for net in self.networks]

    @torch.no_grad()
    def act(self, obs, seat, deterministic=False):
        net = self.networks[seat]
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, logprob, value = net.act(obs_t, deterministic=deterministic)
        return action.item(), logprob.item(), value.item()

    @torch.no_grad()
    def action_probs(self, obs, seat):
        """Full softmax action-probability vector (not a sampled action) for
        `obs` at the given seat. Used by the trained-policy demo/rendering
        pipeline (visualize/render_demo), which needs a probability
        distribution rather than one sampled action -- never called during
        training.
        """
        net = self.networks[seat]
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, _ = net.forward(obs_t)
        probs = torch.softmax(logits, dim=-1)
        return probs.squeeze(0).cpu().numpy()

    def update(self, buffer, next_values):
        """
        buffer: RolloutBuffer with 2 streams (seat 0, seat 1).
        next_values: [bootstrap_value_seat0, bootstrap_value_seat1].
        Returns a dict of average losses for logging.
        """
        if self.shared_policy:
            jobs = [(self.networks[0], self.optimizers[0], [0, 1])]
        else:
            jobs = [(self.networks[s], self.optimizers[s], [s]) for s in range(2)]

        logs = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        for net, optimizer, streams in jobs:
            data = buffer.get_batch(next_values, streams, self.gamma, self.gae_lambda)
            stats = self._ppo_update(net, optimizer, data)
            for k in logs:
                logs[k] += stats[k] / len(jobs)
        return logs

    def _ppo_update(self, net, optimizer, data):
        obs = data["obs"].to(self.device)
        actions = data["actions"].to(self.device)
        old_logprobs = data["old_logprobs"].to(self.device)
        advantages = data["advantages"].to(self.device)
        returns = data["returns"].to(self.device)

        num_samples = obs.shape[0]
        idx = np.arange(num_samples)

        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        num_updates = 0

        for _ in range(self.update_epochs):
            np.random.shuffle(idx)
            for start in range(0, num_samples, self.minibatch_size):
                mb_idx = idx[start : start + self.minibatch_size]
                mb_obs = obs[mb_idx]
                mb_actions = actions[mb_idx]
                mb_old_logprobs = old_logprobs[mb_idx]
                mb_adv = advantages[mb_idx]
                mb_returns = returns[mb_idx]

                new_logprobs, entropy, values = net.evaluate_actions(mb_obs, mb_actions)
                ratio = torch.exp(new_logprobs - mb_old_logprobs)

                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(values, mb_returns)
                entropy_bonus = entropy.mean()

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_bonus

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), self.max_grad_norm)
                optimizer.step()

                totals["policy_loss"] += policy_loss.item()
                totals["value_loss"] += value_loss.item()
                totals["entropy"] += entropy_bonus.item()
                num_updates += 1

        return {k: v / num_updates for k, v in totals.items()}

    def save(self, path):
        payload = {
            "shared_policy": self.shared_policy,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
        }
        if self.shared_policy:
            payload["state_dict"] = self.networks[0].state_dict()
        else:
            payload["state_dict_0"] = self.networks[0].state_dict()
            payload["state_dict_1"] = self.networks[1].state_dict()
        torch.save(payload, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        if ckpt["shared_policy"] != self.shared_policy:
            raise ValueError(
                f"Checkpoint shared_policy={ckpt['shared_policy']} does not match "
                f"this agent's shared_policy={self.shared_policy}. Construct the "
                "PPOAgent (or use PPOAgent.from_checkpoint) with a matching mode "
                "before loading -- networks[0] and networks[1] alias the same "
                "module in shared mode, so loading a mismatched checkpoint would "
                "silently corrupt one of the two policies."
            )
        if ckpt["shared_policy"]:
            self.networks[0].load_state_dict(ckpt["state_dict"])
            self.networks[1] = self.networks[0]
        else:
            self.networks[0].load_state_dict(ckpt["state_dict_0"])
            self.networks[1].load_state_dict(ckpt["state_dict_1"])

    @classmethod
    def from_checkpoint(cls, path, device="cpu", **kwargs):
        """Construct a PPOAgent whose shared_policy/obs_dim/action_dim/hidden_dim
        match the checkpoint exactly, then load its weights. Preferred over
        manually constructing + calling .load() when the checkpoint's mode
        or architecture isn't already known by the caller (e.g. at eval time).
        """
        ckpt = torch.load(path, map_location=device, weights_only=True)
        agent = cls(
            shared_policy=ckpt["shared_policy"],
            obs_dim=ckpt["obs_dim"],
            action_dim=ckpt["action_dim"],
            hidden_dim=ckpt["hidden_dim"],
            device=device,
            **kwargs,
        )
        agent.load(path)
        return agent
