"""Per-row credible intervals, carried alongside the labels.

ST-RAE counts only the error falling outside each label's own credible interval, so
training that objective needs `<target>_conf_low` and `<target>_conf_high` per row and per
endpoint, not just the label.

`with_interval` wraps a dataset and adds a `bounds` field to each item. Torch's default
collator and atom-jepa's GraphCollator both stack unknown tensor fields on their own; the
hand-written collator in models/atom_jepa_cached.py needs one extra line. A frame without
the interval columns, which is the classification task, passes through unwrapped.
"""
import numpy as np
import torch
from torch.utils.data import Dataset


def has_intervals(frame, targets):
    return all(f'{t}_conf_{side}' in frame.columns for t in targets for side in ('low', 'high'))


def intervals(frame, targets):
    """[n_rows, n_targets, 2] of (conf_low, conf_high).

    Non-finite wherever the label is missing, which is where the loss masks the entry
    out, so the gaps never reach the arithmetic."""
    return np.stack([frame.reindex(columns=[f'{t}_conf_low', f'{t}_conf_high'])
                     .to_numpy(dtype=np.float32) for t in targets], axis=1)


class WithInterval(Dataset):
    """Whatever the wrapped dataset returns, plus `bounds` [n_targets, 2] for that row."""

    def __init__(self, inner, bounds):
        self.inner, self.bounds = inner, torch.from_numpy(bounds)

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, i):
        return {**self.inner[i], 'bounds': self.bounds[i]}


def with_interval(inner, frame, targets):
    """`inner` with the intervals attached, or unchanged if the frame does not carry them."""
    if not has_intervals(frame, targets):
        return inner
    return WithInterval(inner, intervals(frame, targets))
