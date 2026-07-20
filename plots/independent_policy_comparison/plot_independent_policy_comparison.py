"""
Compares the primary shared-policy approach against the independent-policy
ablation (two separate networks, one per seat, each trained only on its own
seat's experience) across all 3 required layouts.

Note the two aren't run on matched episode budgets: the primary approach
uses its own fixed per-layout budget (5000/8000/10000), while every ablation
uses a fixed 2000-episode budget across all layouts. Each subplot's x-axis
reflects that directly (curves end wherever their own data ends) -- this
plot shows learning-curve *shape* and where each ends up, not a
budget-matched race.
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
    p.add_argument("--output", type=str, default="results/plots/independent_policy_comparison.png")
    return p.parse_args()


def main():
    args = parse_args()
    fig, axes = plt.subplots(1, len(REQUIRED_LAYOUTS), figsize=(16, 5.5))

    for ax, layout in zip(axes, REQUIRED_LAYOUTS):
        for label, path in [
            ("shared (primary)", f"results/ppo/{layout}/shared/training_log.csv"),
            ("independent (ablation)", f"results/ablations/independent_policy/{layout}/training_log.csv"),
        ]:
            log_path = Path(path)
            if not log_path.exists():
                print(f"Skipping {label}/{layout}: {log_path} not found")
                continue
            rows = load_training_log(log_path)
            episodes = [int(r["episode"]) for r in rows]
            soups = [int(r["soup_delivery"]) for r in rows]
            ax.plot(episodes, rolling_mean(soups, args.window), label=label)
        ax.set_title(layout)
        ax.set_xlabel("Episode")

    axes[0].set_ylabel(f"Soups delivered/episode (rolling mean, window={args.window})")
    axes[0].legend()
    fig.suptitle("Shared policy (primary) vs. independent policy (ablation)")
    fig.tight_layout()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
