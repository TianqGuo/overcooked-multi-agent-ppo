"""
Plots rolling-mean per-episode event counts (soup deliveries/drops, dish
pickups/drops, onion pickups/drops) for all 3 required layouts -- the
"at least two additional metric graphs" deliverable (Requirements.md
Section 3).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from envs.wrapper.overcooked_env import REQUIRED_LAYOUTS
from plots.common import load_training_log, rolling_mean

EVENTS = ["soup_delivery", "soup_drop", "dish_pickup", "dish_drop", "onion_pickup", "onion_drop"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--output", type=str, default="results/plots/event_metrics.png")
    return p.parse_args()


def main():
    args = parse_args()
    fig, axes = plt.subplots(1, len(REQUIRED_LAYOUTS), figsize=(16, 5))

    for ax, layout in zip(axes, REQUIRED_LAYOUTS):
        log_path = Path(f"results/ppo/{layout}/shared/training_log.csv")
        if not log_path.exists():
            ax.set_title(f"{layout} (no data)")
            continue
        rows = load_training_log(log_path)
        episodes = [int(r["episode"]) for r in rows]
        for event in EVENTS:
            values = [int(r[event]) for r in rows]
            ax.plot(episodes, rolling_mean(values, args.window), label=event)
        ax.set_title(layout)
        ax.set_xlabel("Episode")

    axes[0].set_ylabel(f"Count/episode (rolling mean, window={args.window})")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
