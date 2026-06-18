"""
detector.py - THE AGENT SANDBOX (the only implementation file you may modify).

Job: turn per-example signals into a calibrated P(hallucinated) in [0, 1] that
MAXIMIZES AUROC on the RATCHET split (see program.md).

The AutoResearch agent improves this file: reweight the signals, recalibrate them,
add new ones (NLI entailment, embedding-based self-consistency, judge few-shot, ...),
or rewrite the combination entirely.

HARD RULES (enforced by convention, see program.md):
  * Never read example["label"] here. The detector must not see gold labels.
  * Never read or train on the "report" split (held out for final scoring only).
  * Simpler is better: a small AUROC gain that adds ugly complexity is not worth it.
"""
from __future__ import annotations
import json
import math
import os
from typing import List, Dict

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "best_config.json")

# Tunable knobs. The scripted ratchet (ratchet.py) perturbs these and persists
# winners to best_config.json. The agentic ratchet may instead rewrite the
# functions below directly. Defaults are deliberately suboptimal so there is a
# staircase to climb.
DEFAULT_CONFIG = {
    "w_selfconsistency": 1.0,   # weak / noisy signal
    "w_uncertainty": 1.0,       # moderate signal
    "w_judge": 1.0,             # strong signal (likely deserves more weight)
    "logprob_scale": 2.0,       # calibration for the uncertainty signal
    "bias": 0.0,
}


def load_config() -> Dict[str, float]:
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            cfg.update(json.load(open(CONFIG_PATH)))
        except Exception:
            pass
    return cfg


# ----------------------------- signals -----------------------------------

def signal_selfconsistency(ex: dict) -> float:
    """Disagreement among k stochastic samples => higher hallucination signal.

    A model that is confabulating tends to answer differently each time. We
    measure mean token-Jaccard similarity of each sample to the primary answer
    and return (1 - agreement). (SelfCheckGPT-style, embeddings-free.)
    """
    answer = _tok(ex.get("answer", ""))
    samples = [_tok(s) for s in ex.get("samples", [])]
    if not samples:
        return 0.5
    agreement = sum(_jaccard(answer, s) for s in samples) / len(samples)
    return 1.0 - agreement


def signal_uncertainty(ex: dict, scale: float) -> float:
    """Low token confidence => higher hallucination signal."""
    lp = ex.get("token_logprobs", [])
    if not lp:
        return 0.5
    mean_lp = sum(lp) / len(lp)               # <= 0
    return _sigmoid(-scale * mean_lp - scale)  # more negative -> closer to 1


def signal_judge(ex: dict) -> float:
    """Precomputed LLM-as-judge P(unsupported). In real runs generate.py fills it
    by asking a stronger model whether `answer` is supported by `context`."""
    return float(ex.get("judge_score", 0.5))


# ----------------------------- combiner ----------------------------------

def score_examples(examples: List[dict]) -> List[float]:
    """Return P(hallucinated) in [0, 1] for each example. evaluate.py calls this."""
    cfg = load_config()
    wsum = cfg["w_selfconsistency"] + cfg["w_uncertainty"] + cfg["w_judge"] + 1e-9
    out: List[float] = []
    for ex in examples:
        sc = signal_selfconsistency(ex)
        un = signal_uncertainty(ex, cfg["logprob_scale"])
        ju = signal_judge(ex)
        raw = (cfg["w_selfconsistency"] * sc
               + cfg["w_uncertainty"] * un
               + cfg["w_judge"] * ju) / wsum
        out.append(min(1.0, max(0.0, raw + cfg["bias"])))
    return out


# ----------------------------- helpers -----------------------------------

def _sigmoid(x: float) -> float:
    if x < -60:
        return 0.0
    if x > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def _tok(s: str) -> List[str]:
    cleaned = "".join(c.lower() if (c.isalnum() or c.isspace()) else " " for c in s)
    return cleaned.split()


def _jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
