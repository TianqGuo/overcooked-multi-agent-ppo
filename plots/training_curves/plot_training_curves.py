"""
Plots rolling-mean soups/episode across training for all 3 required layouts,
from their primary (cold-start, shared-policy) training logs. This is the
required training-curve-across-all-3-layouts deliverable (Requirements.md
Section 3).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from envs.wrapper.overcooked_env import REQUIRED_LAYOUTS
from plots.common import load_training_log, rolling_mean


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--output", type=str, default="results/plots/training_curves.png")
    return p.parse_args()


def main():
    args = parse_args()
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for layout in REQUIRED_LAYOUTS:
        log_path = Path(f"results/ppo/{layout}/shared/training_log.csv")
        if not log_path.exists():
            print(f"Skipping {layout}: {log_path} not found")
            continue
        rows = load_training_log(log_path)
        episodes = [int(r["episode"]) for r in rows]
        soups = [int(r["soup_delivery"]) for r in rows]
        ax.plot(episodes, rolling_mean(soups, args.window), label=layout)

    ax.axhline(7, color="gray", linestyle="--", linewidth=1, label="target (>=7 soups/ep)")
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Soups delivered/episode (rolling mean, window={args.window})")
    ax.set_title("Self-play PPO training curves (primary shared-policy approach)")
    ax.legend()
    fig.tight_layout()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
