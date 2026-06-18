"""
evaluate.py - THE NEUTRAL JUDGE. DO NOT MODIFY.

Loads model outputs, asks detector.score_examples() for P(hallucinated) on a
chosen split, scores it against gold labels with a FIXED metric (AUROC, plus a
risk-coverage view), and appends one row to results.tsv. Because the agent never
edits this file, every experiment in the ratchet is measured the same way.

  python evaluate.py                      # score the RATCHET split (what the loop optimizes)
  python evaluate.py --split report       # FINAL score on the held-out split (run rarely)
"""
from __future__ import annotations
import argparse
import datetime
import json
import os
import subprocess

from metrics import auroc, risk_coverage
import detector

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results.tsv")
DEFAULT_OUTPUTS = os.path.join(ROOT, "data", "outputs.sample.jsonl")


def load_outputs(path: str, split: str) -> list:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("split") == split:
                rows.append(r)
    return rows


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def append_result(row: list) -> None:
    is_new = not os.path.exists(RESULTS)
    with open(RESULTS, "a") as f:
        if is_new:
            f.write("timestamp\tcommit\tsplit\tn\tauroc\thall_rate@0.8cov\taurc\tnote\n")
        f.write("\t".join(str(x) for x in row) + "\n")


def evaluate(outputs_path: str, split: str, note: str = "") -> dict:
    exs = load_outputs(outputs_path, split)
    if not exs:
        raise SystemExit(f"No examples for split={split} in {outputs_path}. "
                         f"Run: python generate.py --synthetic")
    labels = [int(e["label"]) for e in exs]
    scores = detector.score_examples(exs)
    a = auroc(scores, labels)
    rc = risk_coverage(scores, labels)
    h80 = rc["risk_at_coverage"][0.8]
    return {"n": len(exs), "auroc": a, "hall@0.8": h80, "aurc": rc["aurc"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=DEFAULT_OUTPUTS)
    ap.add_argument("--split", default="ratchet", choices=["ratchet", "report"])
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    m = evaluate(args.outputs, args.split, args.note)
    row = [datetime.datetime.utcnow().isoformat(timespec="seconds"), git_hash(),
           args.split, m["n"], round(m["auroc"], 4), round(m["hall@0.8"], 4),
           round(m["aurc"], 4), args.note]
    append_result(row)
    print(f"split={args.split}  n={m['n']}  "
          f"AUROC={m['auroc']:.4f}  hall@0.8cov={m['hall@0.8']:.4f}  AURC={m['aurc']:.4f}")
    print("METRIC", round(m["auroc"], 6))  # machine-readable line the ratchet parses


if __name__ == "__main__":
    main()
