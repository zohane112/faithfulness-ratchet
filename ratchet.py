"""
ratchet.py - an offline, dependency-free demo of the AutoResearch "ratchet".

THE REAL WORKFLOW IS AGENTIC (see program.md): point a coding agent
(Claude Code / Codex / Cursor) at this repo, tell it to read program.md, and let
it edit detector.py, re-run `python evaluate.py`, and git-commit or git-revert
based on whether AUROC improved. There is no master orchestrator - the agent IS
the loop, exactly like Karpathy's AutoResearch.

This script is a stand-in so you can watch the staircase WITHOUT an agent or a
GPU. It perturbs detector's tunable config, re-scores on the RATCHET split, and
keeps a change only if AUROC strictly improves ("keep-if-better"). Winners are
persisted to best_config.json, which detector.load_config() picks up.

  python ratchet.py --iters 80
"""
from __future__ import annotations
import argparse
import copy
import json
import os
import random

import detector
import evaluate as ev
from metrics import auroc

ROOT = os.path.dirname(os.path.abspath(__file__))
BEST = os.path.join(ROOT, "best_config.json")
DATA = os.path.join(ROOT, "data", "outputs.sample.jsonl")


def _score(cfg: dict, exs: list, labels: list) -> float:
    json.dump(cfg, open(BEST, "w"))          # detector.load_config() reads this
    return auroc(detector.score_examples(exs), labels)


def run(iters: int = 80, seed: int = 0) -> None:
    rng = random.Random(seed)
    exs = ev.load_outputs(DATA, "ratchet")
    labels = [int(e["label"]) for e in exs]

    best_cfg = dict(detector.DEFAULT_CONFIG)
    best = _score(best_cfg, exs, labels)
    print(f"baseline      AUROC={best:.4f}  (config={best_cfg})")

    kept = 0
    for it in range(iters):
        cand = copy.deepcopy(best_cfg)
        knob = rng.choice(list(cand.keys()))
        cand[knob] = round(max(0.0, cand[knob] + rng.uniform(-0.5, 0.5)), 3)
        a = _score(cand, exs, labels)
        if a > best + 1e-9:                  # ratchet: only move forward
            best, best_cfg, kept = a, cand, kept + 1
            print(f"  iter {it:02d} KEEP   {knob:>18}={cand[knob]:<6}  AUROC={a:.4f}")
        # else: implicit revert - best_cfg unchanged

    json.dump(best_cfg, open(BEST, "w"))
    print(f"\ndone. kept {kept} improvements over {iters} trials. "
          f"best AUROC={best:.4f}\npersisted -> {BEST}")
    print("Now run:  python evaluate.py            # ratchet split, with winning config")
    print("Then ONCE: python evaluate.py --split report   # honest held-out number")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.iters, args.seed)


if __name__ == "__main__":
    main()
