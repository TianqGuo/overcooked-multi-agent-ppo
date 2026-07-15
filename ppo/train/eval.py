"""
Evaluate a trained PPO checkpoint on one Overcooked layout over >=100
consecutive episodes (Requirements.md Section 3's required post-training
performance graph), logging per-episode soup counts and the same built-in
event metrics used during training for the "at least two extra metric
graphs" deliverable.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from envs.wrapper.overcooked_env import (
    REQUIRED_LAYOUTS,
    episode_event_counts,
    make_env,
    step_both_agents,
)
from ppo.agent.ppo_agent import PPOAgent
from ppo.train.train import TRACKED_EVENTS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", required=True, choices=REQUIRED_LAYOUTS)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--deterministic", action="store_true",
                   help="use argmax actions instead of sampling from the policy")
    p.add_argument("--results-dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def run_episode(env, agent, deterministic):
    reset_obs = env.reset()
    obs0, obs1 = reset_obs["both_agent_obs"]
    done = False
    team_return = 0.0
    info = None
    while not done:
        a0, _, _ = agent.act(obs0, 0, deterministic=deterministic)
        a1, _, _ = agent.act(obs1, 1, deterministic=deterministic)
        obs0, obs1, _, _, team_r, done, info = step_both_agents(env, a0, a1)
        team_return += team_r
    return team_return, info


def main():
    args = parse_args()
    np.random.seed(args.seed)

    results_dir = Path(args.results_dir or f"results/ppo/{args.layout}/eval")
    results_dir.mkdir(parents=True, exist_ok=True)

    # Reward shaping only changes the shaped reward scalar, not env dynamics
    # or the sparse team reward we report on, so its value here is irrelevant.
    env = make_env(args.layout, use_reward_shaping=False)
    agent = PPOAgent.from_checkpoint(args.checkpoint, device=args.device)

    rows = []
    for ep in range(args.episodes):
        team_return, info = run_episode(env, agent, args.deterministic)
        counts = episode_event_counts(info)
        num_soups = team_return / 20.0  # sparse reward is +20 per delivered soup
        row = {"episode": ep, "soups_delivered": num_soups}
        for event in TRACKED_EVENTS:
            row[event] = sum(counts.get(event, [0, 0]))
        rows.append(row)
        print(f"[eval {args.layout}] episode {ep + 1}/{args.episodes} "
              f"soups={num_soups:.0f}")

    mean_soups = float(np.mean([r["soups_delivered"] for r in rows]))
    print(f"Mean soups/episode over {args.episodes} episodes: {mean_soups:.2f}")

    log_path = results_dir / "eval_log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["episode", "soups_delivered"] + TRACKED_EVENTS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Eval log saved to {log_path}")


if __name__ == "__main__":
    main()
