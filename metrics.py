"""
metrics.py - IMMUTABLE scoring utilities (part of the neutral judge).

DO NOT MODIFY. Neither you nor the AutoResearch agent may edit this file or
evaluate.py. Keeping the yardstick fixed is what makes every experiment in the
ratchet directly comparable.

Convention: label 1 = hallucinated / unsupported (the "positive" class we want
the detector to flag); label 0 = faithful / supported.
"""
from __future__ import annotations
from typing import List, Dict, Sequence


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the ROC curve = P(score(hallucinated) > score(faithful)).

    Implemented with average-rank Mann-Whitney U so there are zero heavy
    dependencies (pure stdlib). Returns NaN if a class is missing.
    """
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    paired = sorted(zip(scores, labels), key=lambda t: t[0])  # ascending by score
    ranks = [0.0] * len(paired)
    i, n = 0, len(paired)
    while i < n:                                    # assign average ranks to ties
        j = i
        while j + 1 < n and paired[j + 1][0] == paired[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0              # 1-based ranks
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1

    sum_ranks_pos = sum(r for r, (_, y) in zip(ranks, paired) if y == 1)
    u = sum_ranks_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def risk_coverage(scores: Sequence[float], labels: Sequence[int],
                  coverages: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)) -> Dict:
    """Selective-prediction view: abstain on the most-suspicious items first.

    Sort answers from safest (low hallucination score) to riskiest; for each
    coverage c, "answer" the safest fraction c and report the hallucination rate
    among answered items. Also returns AURC (area under the risk-coverage curve;
    lower is better).
    """
    order = sorted(range(len(scores)), key=lambda i: scores[i])  # safest first
    out: Dict[float, float] = {}
    for c in coverages:
        k = max(1, int(round(c * len(order))))
        answered = order[:k]
        out[c] = sum(labels[i] for i in answered) / k

    cs = sorted(out)
    aurc = 0.0
    for a, b in zip(cs, cs[1:]):
        aurc += (out[a] + out[b]) / 2.0 * (b - a)
    return {"risk_at_coverage": out, "aurc": aurc}
