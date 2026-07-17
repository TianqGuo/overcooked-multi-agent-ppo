"""Shared helpers for reading train.py's training_log.csv files and smoothing
per-episode event counts, used by every script under plots/.
"""
import csv
from collections import deque


def load_training_log(path):
    with open(path) as f:
        return list(csv.DictReader(f))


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
