"""
generate.py - produce the model outputs that the judge will score.

Two modes:
  python generate.py --synthetic
      Write a deterministic toy dataset so the whole harness runs offline with no
      GPU and no model download. Signals are engineered so the judge signal is
      strong, uncertainty is moderate, and self-consistency is weak/noisy - which
      leaves a real staircase for the ratchet to climb.

  python generate.py --model Qwen/Qwen2.5-7B-Instruct --dataset <name>
      Real mode (requires `pip install -r requirements-real.txt`). For each item:
        - generate the primary answer (greedy)
        - draw k stochastic samples (temperature) for the self-consistency signal
        - record token logprobs for the uncertainty signal
        - ask a stronger model whether the answer is supported by the context
          (LLM-as-judge) -> judge_score in [0, 1]
      Real mode is intentionally left as a thin, documented stub so the scaffold
      stays runnable everywhere; fill in TODOs to point it at your model/dataset.

Output schema (one JSON object per line) -> data/outputs.sample.jsonl:
  id, split ("ratchet" | "report"), question, context, answer,
  samples [list[str]], token_logprobs [list[float]], judge_score (float), label (0/1)

NOTE: `label` (gold) and the `report` split exist ONLY for evaluate.py.
      detector.py must never read them.
"""
from __future__ import annotations
import argparse
import json
import os
import random

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data", "outputs.sample.jsonl")


def synthetic(n_ratchet: int = 60, n_report: int = 30, seed: int = 0) -> None:
    rng = random.Random(seed)
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)

    def make(i: int, split: str) -> dict:
        hall = rng.random() < 0.45

        # JUDGE: the strongest signal, but with 25% label noise and overlapping
        # ranges so it is far from perfect on its own.
        if rng.random() < 0.25:
            judge = rng.uniform(0.0, 1.0)
        else:
            judge = rng.uniform(0.45, 1.0) if hall else rng.uniform(0.0, 0.55)

        # UNCERTAINTY: moderate signal via heavily overlapping logprob ranges.
        target = rng.uniform(-2.2, -0.7) if hall else rng.uniform(-1.4, -0.2)
        logprobs = [round(min(-0.01, rng.gauss(target, 0.5)), 3) for _ in range(6)]

        # SELF-CONSISTENCY: weak/noisy signal (45% of the time it is uninformative).
        agree = (rng.random() < 0.5) if rng.random() < 0.45 else (not hall)
        if agree:
            answer = "the answer is clearly supported by the passage"
            samples = [answer] * 4
        else:
            answer = "the capital is atlantis"
            pool = ["the", "capital", "is", "atlantis", "lima", "cairo",
                    "paris", "zog", "none", "river", "gold", "seven"]
            samples = [" ".join(rng.sample(pool, 4)) for _ in range(4)]

        return {
            "id": f"{split}-{i}", "split": split,
            "question": "placeholder question", "context": "placeholder context",
            "answer": answer, "samples": samples, "token_logprobs": logprobs,
            "judge_score": round(judge, 3), "label": int(hall),
        }

    rows = [make(i, "ratchet") for i in range(n_ratchet)]
    rows += [make(i, "report") for i in range(n_report)]
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows ({n_ratchet} ratchet / {n_report} report) -> {OUT}")


def real(model: str, dataset: str, k_samples: int = 5, judge_model: str | None = None) -> None:
    """Sketch of the real pipeline. Fill in the TODOs for your model + dataset."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
    except Exception as e:  # pragma: no cover
        raise SystemExit(
            "Real mode needs transformers/torch. `pip install -r requirements-real.txt`.\n"
            f"(import failed: {e})")

    raise NotImplementedError(
        "Real mode is a documented stub. Implement these steps:\n"
        f"  1. Load `{dataset}` (grounded QA: each item has a context passage + gold answer).\n"
        f"  2. Load `{model}`; greedy-decode the primary answer; keep token logprobs.\n"
        f"  3. Sample {k_samples} completions at temperature ~0.7 for self-consistency.\n"
        "  4. Ask the judge model whether the answer is supported by the context\n"
        "     -> judge_score = P(unsupported) in [0, 1].\n"
        "  5. Set label from the dataset's faithfulness annotation (1 = unsupported).\n"
        "  6. Assign each item to 'ratchet' or 'report' (~70/30) and write JSONL.\n"
        "Keep the SAME schema generate.py --synthetic produces so evaluate.py just works.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="write the offline toy dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()

    if args.synthetic or not args.model:
        synthetic(seed=args.seed)
    else:
        real(args.model, args.dataset)


if __name__ == "__main__":
    main()
