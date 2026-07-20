"""
Compares the primary approach (reward shaping enabled) against the
reward-shaping ablation (sparse team reward only -- no partial credit for
onion pickup, pot placement, dish pickup, etc.) across all 3 required
layouts.

Same budget caveat as plots/independent_policy_comparison: the primary
approach uses its own fixed per-layout budget, every ablation uses a fixed
2000-episode budget. Each subplot's x-axis reflects that directly.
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
    p.add_argument("--output", type=str, default="results/plots/reward_shaping_comparison.png")
    return p.parse_args()


def main():
    args = parse_args()
    fig, axes = plt.subplots(1, len(REQUIRED_LAYOUTS), figsize=(16, 5.5))

    for ax, layout in zip(axes, REQUIRED_LAYOUTS):
        for label, path in [
            ("shaped (primary)", f"results/ppo/{layout}/shared/training_log.csv"),
            ("sparse only (ablation)", f"results/ablations/reward_shaping/{layout}/training_log.csv"),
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
    fig.suptitle("Shaped reward (primary) vs. sparse-only reward (ablation)")
    fig.tight_layout()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
