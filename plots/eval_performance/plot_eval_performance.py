"""
Plots post-training performance (soups delivered per episode) over >=100
consecutive evaluation episodes, per layout -- Requirements.md Section 3's
required "performance of your trained agent on each layout over at least
100 consecutive episodes" graph, combined into one figure per its own
suggestion.

Includes both the primary (cold-start) counter_circuit_o_1order result and
the curriculum-trained one, since the primary approach alone delivers zero
soups there -- showing both makes the ablation's effect legible in the same
required graph rather than only in a separate ablation-specific plot.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plots.common import load_training_log

SERIES = [
    ("cramped_room", "results/ppo/cramped_room/eval/eval_log.csv"),
    ("coordination_ring", "results/ppo/coordination_ring/eval/eval_log.csv"),
    ("counter_circuit_o_1order (cold start)", "results/ppo/counter_circuit_o_1order/eval/eval_log.csv"),
    ("counter_circuit_o_1order (curriculum)", "results/ablations/curriculum/counter_circuit_o_1order_eval/eval_log.csv"),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=str, default="results/plots/eval_performance.png")
    return p.parse_args()


def main():
    args = parse_args()
    fig, ax = plt.subplots(figsize=(10, 6))

    for label, path in SERIES:
        log_path = Path(path)
        if not log_path.exists():
            print(f"Skipping {label}: {log_path} not found")
            continue
        rows = load_training_log(log_path)
        episodes = [int(r["episode"]) for r in rows]
        soups = [float(r["soups_delivered"]) for r in rows]
        mean_soups = sum(soups) / len(soups)
        ax.plot(episodes, soups, marker="o", markersize=3, linewidth=1,
                label=f"{label} (mean={mean_soups:.2f})")

    ax.set_xlabel("Evaluation episode")
    ax.set_ylabel("Soups delivered")
    ax.set_title("Post-training performance: 100 consecutive evaluation episodes per layout")
    ax.legend()
    fig.tight_layout()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
