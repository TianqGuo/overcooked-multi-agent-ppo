"""
Plots per-update soups/policy_loss/value_loss/entropy for the later portion
of the counter_circuit_o_1order curriculum chain (cumulative episodes
11000-19000), parsed from the console logs of the plateau-confirmation
extensions.

Earlier segments -- the original 10000-episode curriculum run (where the
breakthrough at episode 6740 happened) and the first 1000-episode extension
-- were run without stdout redirected to a file, so their per-update
policy_loss/value_loss/entropy history was never captured; only their
per-episode soup_delivery counts survive in training_log.csv (plotted in
plots/curriculum_comparison/). This plot only covers the segments with a
saved console log.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plots.common import parse_console_log

# (log file, cumulative-episode offset at the start of that segment) -- see
# README.md for how these offsets were derived from the chain's episode
# budgets (10000 + 1000 + 1000 + 1000 + 1000 + 3000 + 2000).
SEGMENTS = [
    ("logs/curriculum_extended2_log.txt", 11000),
    ("logs/curriculum_extended3_log.txt", 12000),
    ("logs/curriculum_extended4_log.txt", 13000),
    ("logs/curriculum_extended5_log.txt", 14000),
    ("logs/curriculum_extended6_log.txt", 17000),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=str, default="results/plots/curriculum_diagnostics.png")
    return p.parse_args()


def main():
    args = parse_args()

    episodes, soups, policy_loss, value_loss, entropy = [], [], [], [], []
    for filename, offset in SEGMENTS:
        path = Path(filename)
        if not path.exists():
            print(f"Skipping {filename}: not found")
            continue
        for r in parse_console_log(path):
            episodes.append(offset + r["episode"])
            soups.append(r["mean_soups_last20"])
            policy_loss.append(r["policy_loss"])
            value_loss.append(r["value_loss"])
            entropy.append(r["entropy"])

    def set_margined_ylim(ax, values, pad_frac=0.08):
        lo, hi = min(values), max(values)
        pad = (hi - lo) * pad_frac or 1.0
        ax.set_ylim(lo - pad, hi + pad)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    axes[0, 0].plot(episodes, soups, color="tab:blue")
    axes[0, 0].axhline(7, color="gray", linestyle="--", linewidth=1)
    axes[0, 0].set_title("Mean soups/episode (last 20)")
    set_margined_ylim(axes[0, 0], soups + [7])

    axes[0, 1].plot(episodes, entropy, color="tab:orange")
    axes[0, 1].set_title("Policy entropy")
    set_margined_ylim(axes[0, 1], entropy)

    axes[1, 0].plot(episodes, policy_loss, color="tab:green")
    axes[1, 0].set_title("Policy loss")
    axes[1, 0].set_xlabel("Episode (cumulative, curriculum chain)")
    set_margined_ylim(axes[1, 0], policy_loss)

    axes[1, 1].plot(episodes, value_loss, color="tab:red")
    axes[1, 1].set_title("Value loss")
    axes[1, 1].set_xlabel("Episode (cumulative, curriculum chain)")
    set_margined_ylim(axes[1, 1], value_loss)

    fig.suptitle("counter_circuit_o_1order curriculum chain diagnostics (episodes 11000-19000)")
    fig.tight_layout()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
