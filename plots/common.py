"""Shared helpers for reading train.py's training_log.csv files and console
logs, and smoothing per-episode event counts, used by every script under
plots/.
"""
import csv
import re
from collections import deque

LOG_LINE_RE = re.compile(
    r"episodes=(\d+)/\d+ mean_soups\(last20\)=([\d.]+) "
    r"policy_loss=(-?[\d.]+) value_loss=([\d.]+) entropy=([\d.]+)"
)


def load_training_log(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def load_chained_training_logs(paths):
    """Concatenate training_log.csv files from a chain of curriculum-warm-
    started runs, renumbering 'episode' to be cumulative across the chain --
    each file's own episode column restarts at 0, since train.py has no
    knowledge of prior segments in the chain.
    """
    all_rows = []
    offset = 0
    for path in paths:
        rows = load_training_log(path)
        for r in rows:
            r = dict(r)
            r["episode"] = offset + int(r["episode"])
            all_rows.append(r)
        if rows:
            offset = all_rows[-1]["episode"] + 1
    return all_rows


def parse_console_log(path):
    """Parse train.py's per-update console lines (e.g. "episodes=5/1000
    mean_soups(last20)=6.80 policy_loss=-0.0005 value_loss=2.0799
    entropy=0.446 elapsed=6s") into per-update records. Only available for
    runs whose stdout was redirected to a file.
    """
    records = []
    with open(path) as f:
        for line in f:
            m = LOG_LINE_RE.search(line)
            if m:
                records.append({
                    "episode": int(m.group(1)),
                    "mean_soups_last20": float(m.group(2)),
                    "policy_loss": float(m.group(3)),
                    "value_loss": float(m.group(4)),
                    "entropy": float(m.group(5)),
                })
    return records


def rolling_mean(values, window):
    """Same-length rolling mean; widens from 1 up to `window` at the start
    instead of dropping the first window-1 points, so it lines up 1:1 with
    the episode axis.
    """
    out = []
    buf = deque()
    running_sum = 0.0
    for v in values:
        buf.append(v)
        running_sum += v
        if len(buf) > window:
            running_sum -= buf.popleft()
        out.append(running_sum / len(buf))
    return out
