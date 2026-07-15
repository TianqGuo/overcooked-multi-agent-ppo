"""
Train a self-play PPO agent (or, for ablations, an independent-policy PPO
pair) on one Overcooked layout.

Hyperparameters (network size, lr, gamma, gae_lambda, clip_eps, entropy/value
coefficients, rollout length, minibatch size, update epochs) all default to
the same fixed values regardless of layout, per Requirements.md 2.1's "single
algorithm, single hyperparameter set" constraint -- only --episodes is
expected to vary between layouts.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from envs.wrapper.overcooked_env import (
    REQUIRED_LAYOUTS,
    episode_event_counts,
    make_env,
    step_both_agents,
)
from ppo.agent.buffer import RolloutBuffer
from ppo.agent.ppo_agent import PPOAgent

TRACKED_EVENTS = [
    "soup_delivery",
    "soup_drop",
    "dish_pickup",
    "dish_drop",
    "onion_pickup",
    "onion_drop",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", required=True, choices=REQUIRED_LAYOUTS)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--policy-mode", choices=["shared", "independent"], default="shared")
    p.add_argument("--no-reward-shaping", action="store_true")
    p.add_argument("--shaping-weight", type=float, default=1.0)
    p.add_argument("--curriculum-init", type=str, default=None)
    p.add_argument("--results-dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)

    # Fixed hyperparameters -- keep identical across layouts/runs unless
    # explicitly running an ablation that varies one of them on purpose.
    p.add_argument("--n-steps", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--device", type=str, default="cpu")

    p.add_argument("--checkpoint-every-episodes", type=int, default=200)
    return p.parse_args()


def bootstrap_value(agent, obs0, obs1):
    return [agent.act(obs0, 0)[2], agent.act(obs1, 1)[2]]


def collect_rollout(env, agent, buffer, obs0, obs1, n_steps, use_shaping, shaping_weight, episode_log):
    """Collect n_steps transitions per seat, resetting the env on episode end.

    episode_log accumulates one dict per completed episode with the tracked
    event counts, for the training-curve / metric graphs.
    """
    for _ in range(n_steps):
        a0, lp0, v0 = agent.act(obs0, 0)
        a1, lp1, v1 = agent.act(obs1, 1)
        n_obs0, n_obs1, r0, r1, team_r, done, info = step_both_agents(
            env, a0, a1, use_shaping, shaping_weight
        )
        buffer.add(0, obs0, a0, lp0, v0, r0, done)
        buffer.add(1, obs1, a1, lp1, v1, r1, done)
        obs0, obs1 = n_obs0, n_obs1

        if done:
            counts = episode_event_counts(info)
            row = {"episode": len(episode_log)}
            for event in TRACKED_EVENTS:
                per_seat = counts.get(event, [0, 0])
                row[event] = sum(per_seat)
            episode_log.append(row)

            reset_obs = env.reset()
            obs0, obs1 = reset_obs["both_agent_obs"]

    return obs0, obs1


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    results_dir = Path(
        args.results_dir
        or f"results/ppo/{args.layout}/{args.policy_mode}"
        f"{'_sparse' if args.no_reward_shaping else ''}"
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(args.layout, use_reward_shaping=not args.no_reward_shaping)
    agent = PPOAgent(
        shared_policy=(args.policy_mode == "shared"),
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        max_grad_norm=args.max_grad_norm,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        device=args.device,
    )
    if args.curriculum_init:
        agent.load(args.curriculum_init)
        print(f"Warm-started from {args.curriculum_init}")

    buffer = RolloutBuffer(num_streams=2)
    reset_obs = env.reset()
    obs0, obs1 = reset_obs["both_agent_obs"]

    episode_log = []
    update_log = []
    start_time = time.time()
    last_checkpoint_episode = 0

    while len(episode_log) < args.episodes:
        obs0, obs1 = collect_rollout(
            env, agent, buffer, obs0, obs1, args.n_steps,
            not args.no_reward_shaping, args.shaping_weight, episode_log,
        )
        next_values = bootstrap_value(agent, obs0, obs1)
        losses = agent.update(buffer, next_values)
        buffer.reset()

        update_log.append(losses)
        recent = [row["soup_delivery"] for row in episode_log[-20:]]
        mean_recent_soups = float(np.mean(recent)) if recent else 0.0
        elapsed = time.time() - start_time
        print(
            f"[{args.layout}/{args.policy_mode}] episodes={len(episode_log)}/{args.episodes} "
            f"mean_soups(last20)={mean_recent_soups:.2f} "
            f"policy_loss={losses['policy_loss']:.4f} value_loss={losses['value_loss']:.4f} "
            f"entropy={losses['entropy']:.3f} elapsed={elapsed:.0f}s"
        )

        if len(episode_log) - last_checkpoint_episode >= args.checkpoint_every_episodes:
            ckpt_path = results_dir / f"checkpoint_ep{len(episode_log)}.pt"
            agent.save(ckpt_path)
            print(f"Checkpoint saved to {ckpt_path}")
            last_checkpoint_episode = len(episode_log)

    final_ckpt = results_dir / "checkpoint_final.pt"
    agent.save(final_ckpt)
    print(f"Final checkpoint saved to {final_ckpt}")

    log_path = results_dir / "training_log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["episode"] + TRACKED_EVENTS)
        writer.writeheader()
        writer.writerows(episode_log)
    print(f"Training log saved to {log_path}")

    config_path = results_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Config saved to {config_path}")


if __name__ == "__main__":
    main()
