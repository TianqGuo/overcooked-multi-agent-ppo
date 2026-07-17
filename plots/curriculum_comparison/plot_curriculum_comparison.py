"""
Compares cold-start vs curriculum-warm-start training on
counter_circuit_o_1order -- the layout where cold-start self-play PPO never
delivered a single soup in 10000 episodes, while curriculum warm-starting
from the cramped_room checkpoint broke through to ~5.8 soups/episode partway
through training. Marks the episode of the first successful delivery under
curriculum warm-start.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plots.common import load_training_log, rolling_mean

COLD_START_LOG = "results/ppo/counter_circuit_o_1order/shared/training_log.csv"
CURRICULUM_LOG = "results/ablations/curriculum/counter_circuit_o_1order/training_log.csv"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--output", type=str, default="results/plots/curriculum_comparison.png")
    return p.parse_args()


def main():
    args = parse_args()
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for label, path in [("cold start", COLD_START_LOG), ("curriculum warm start", CURRICULUM_LOG)]:
        log_path = Path(path)
        if not log_path.exists():
            print(f"Skipping {label}: {log_path} not found")
            continue
        rows = load_training_log(log_path)
        episodes = [int(r["episode"]) for r in rows]
        soups = [int(r["soup_delivery"]) for r in rows]
        line, = ax.plot(episodes, rolling_mean(soups, args.window), label=label)

        if label == "curriculum warm start":
            first_nonzero = next((int(r["episode"]) for r in rows if int(r["soup_delivery"]) > 0), None)
            if first_nonzero is not None:
                ax.axvline(first_nonzero, color=line.get_color(), linestyle=":", linewidth=1,
                           label=f"first soup delivered (ep {first_nonzero})")

    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Soups delivered/episode (rolling mean, window={args.window})")
    ax.set_title("counter_circuit_o_1order: cold start vs curriculum warm start")
    ax.legend()
    fig.tight_layout()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
