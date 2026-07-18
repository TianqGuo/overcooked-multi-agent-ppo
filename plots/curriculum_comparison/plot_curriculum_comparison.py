"""
Compares cold-start vs curriculum-warm-start training on
counter_circuit_o_1order -- the layout where cold-start self-play PPO never
delivered a single soup in 10000 episodes, while curriculum warm-starting
from the cramped_room checkpoint broke through partway through training and
was then repeatedly extended (each extension warm-started from the previous
one's final checkpoint) to confirm where it plateaus. Marks the episode of
the first successful delivery under curriculum warm-start.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plots.common import load_chained_training_logs, load_training_log, rolling_mean

COLD_START_LOG = "results/ppo/counter_circuit_o_1order/shared/training_log.csv"

# Each entry warm-started from the previous entry's checkpoint_final.pt, in
# order -- see README.md for the full chain and per-segment results.
CURRICULUM_CHAIN = [
    "results/ablations/curriculum/counter_circuit_o_1order/training_log.csv",
    "results/ablations/curriculum/counter_circuit_o_1order_extended/training_log.csv",
    "results/ablations/curriculum/counter_circuit_o_1order_extended2/training_log.csv",
    "results/ablations/curriculum/counter_circuit_o_1order_extended3/training_log.csv",
    "results/ablations/curriculum/counter_circuit_o_1order_extended4/training_log.csv",
    "results/ablations/curriculum/counter_circuit_o_1order_extended5/training_log.csv",
    "results/ablations/curriculum/counter_circuit_o_1order_extended6/training_log.csv",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--output", type=str, default="results/plots/curriculum_comparison.png")
    return p.parse_args()


def main():
    args = parse_args()
    fig, ax = plt.subplots(figsize=(10, 6))

    cold_path = Path(COLD_START_LOG)
    if cold_path.exists():
        rows = load_training_log(cold_path)
        episodes = [int(r["episode"]) for r in rows]
        soups = [int(r["soup_delivery"]) for r in rows]
        ax.plot(episodes, rolling_mean(soups, args.window), label="cold start")
    else:
        print(f"Skipping cold start: {cold_path} not found")

    chain_paths = [p for p in CURRICULUM_CHAIN if Path(p).exists()]
    for missing in set(CURRICULUM_CHAIN) - set(chain_paths):
        print(f"Skipping curriculum segment: {missing} not found")
    if chain_paths:
        rows = load_chained_training_logs(chain_paths)
        episodes = [r["episode"] for r in rows]
        soups = [int(r["soup_delivery"]) for r in rows]
        line, = ax.plot(episodes, rolling_mean(soups, args.window), label="curriculum warm start (chained)")

        first_nonzero = next((r["episode"] for r in rows if int(r["soup_delivery"]) > 0), None)
        if first_nonzero is not None:
            ax.axvline(first_nonzero, color=line.get_color(), linestyle=":", linewidth=1,
                       label=f"first soup delivered (ep {first_nonzero})")

    ax.axhline(7, color="gray", linestyle="--", linewidth=1, label="target (>=7 soups/ep)")
    ax.set_xlabel("Episode (cumulative across the curriculum chain)")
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
