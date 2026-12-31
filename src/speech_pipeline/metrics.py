"""Evaluation metrics that need a reference, implemented without shortcuts.

* :func:`boundary_f1` scores predicted language-switch times against reference
  (e.g. hand-annotated) switch times with a tolerance window and one-to-one
  matching. The submitted pipeline instead compared its switch events with a
  jittered copy of themselves, which yields F1 = 1 by construction
  (docs/REPORT.md §4, issue S-1); this function is the correct replacement.
* :func:`equal_error_rate` computes EER from scores without scikit-learn.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoundaryScore:
    precision: float
    recall: float
    f1: float
    hits: int
    misses: int
    false_alarms: int
    mean_abs_error_s: float


def boundary_f1(
    reference: Sequence[float], hypothesis: Sequence[float], tolerance: float = 0.2
) -> BoundaryScore:
    """Greedy one-to-one matching of boundary times within ``±tolerance`` seconds.

    Candidate pairs are matched in order of increasing distance, so each reference
    and each hypothesis boundary is used at most once.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    ref = np.sort(np.asarray(reference, dtype=float))
    hyp = np.sort(np.asarray(hypothesis, dtype=float))
    pairs = sorted(
        (abs(h - r), i, j) for i, r in enumerate(ref) for j, h in enumerate(hyp) if abs(h - r) <= tolerance
    )
    used_r, used_h, errors = set(), set(), []
    for dist, i, j in pairs:
        if i not in used_r and j not in used_h:
            used_r.add(i)
            used_h.add(j)
            errors.append(dist)
    hits = len(errors)
    precision = hits / len(hyp) if len(hyp) else (1.0 if not len(ref) else 0.0)
    recall = hits / len(ref) if len(ref) else (1.0 if not len(hyp) else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return BoundaryScore(
        precision=precision,
        recall=recall,
        f1=f1,
        hits=hits,
        misses=len(ref) - hits,
        false_alarms=len(hyp) - hits,
        mean_abs_error_s=float(np.mean(errors)) if errors else float("nan"),
    )


def equal_error_rate(labels: Sequence[int], scores: Sequence[float]) -> tuple[float, float]:
    """Return ``(eer, threshold)`` for binary ``labels`` (1 = positive / spoof) and scores.

    The threshold sweep covers every distinct score; the EER is the mean of FPR and
    FNR at the point where they are closest (the same convention as the pipeline).
    """
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("labels and scores must be 1-D and the same length")
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("need at least one positive and one negative example")
    thresholds = np.concatenate([[np.inf], np.unique(s)[::-1]])
    fpr = np.array([((s >= t) & (y == 0)).sum() / n_neg for t in thresholds])
    fnr = np.array([((s < t) & (y == 1)).sum() / n_pos for t in thresholds])
    k = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[k] + fnr[k]) / 2), float(thresholds[k])
