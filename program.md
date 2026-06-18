# program.md — research agenda for the AutoResearch agent

> This is the **only** file the human author edits. It tells the agent what to
> pursue, what never to touch, and how to run the loop. It mirrors the contract in
> Andrej Karpathy's AutoResearch: an immutable judge, an agent-owned sandbox, and a
> human-owned agenda. The twist in this repo: the agent is improving a **safety
> evaluator** (a hallucination detector), not a model's capability.

## Objective

Maximize **AUROC on the `ratchet` split** for detecting hallucinated / unsupported
answers. Secondary: lower `hall_rate@0.8cov` (hallucination rate when we answer the
safest 80% of questions and abstain on the rest).

## Baseline to beat

- Metric: `AUROC` (higher is better), measured by `evaluate.py` (immutable).
- Baseline config lives in `detector.DEFAULT_CONFIG` (equal weights — deliberately
  suboptimal). Run `python evaluate.py` once to record the starting number in
  `results.tsv`, then beat it.

## File contract (do not break)

- `evaluate.py`, `metrics.py` — **IMMUTABLE judge.** Never edit. This is the fixed
  yardstick that makes every experiment comparable.
- `detector.py` — **your sandbox.** Reweight signals, recalibrate them, add new
  ones, or rewrite the combiner. Must keep exposing `score_examples(examples) -> list[float]`.
- `program.md` — human-owned. The agent does not edit it.

## The ratchet loop (run continuously)

1. Read this file and the current `detector.py` + recent rows of `results.tsv`.
2. Propose ONE hypothesis (a concrete change to the detector).
3. Implement it in `detector.py`.
4. `git add -A && git commit -m "<hypothesis>"`.
5. Run `python evaluate.py` (ratchet split) and read the `METRIC` line.
6. If AUROC **improved** over the current best: keep the commit.
   If not: `git reset --hard HEAD~1` to revert.
7. Append a one-line note to `results.tsv` describing what you tried and the result.
8. Go to 1. **NEVER STOP** to ask whether to continue. Keep ratcheting.

`results.tsv` + the git history are the research memory. The codebase only moves
forward; every kept commit is a validated improvement.

## Research directions worth trying (in rough priority)

- **Reweight the three signals.** The judge signal is the strongest; self-consistency
  is noisy. Find weights that help. (Easiest first win.)
- **Recalibrate uncertainty.** Tune `logprob_scale`; try min/percentile token logprob
  instead of the mean; try length-normalization.
- **Better self-consistency.** Replace token-Jaccard with embedding cosine similarity,
  or cluster the k samples and use cluster entropy.
- **Add an NLI signal.** Use an entailment model: does the context entail the answer?
  Low entailment -> higher hallucination score.
- **Improve the judge.** Few-shot vs zero-shot prompts; ask for a rationale before the
  verdict; ensemble two judge prompts.
- **Calibration / stacking.** Fit a tiny logistic combiner of the signals — but only on
  the `ratchet` split (see guardrail below).

## Constraints

- **Simpler is better.** A small AUROC gain that adds ugly complexity is not worth it.
- **Time budget.** Kill any single experiment that runs past ~10 minutes; skip ideas
  that are broken at the root rather than babysitting them.
- **No peeking.** `detector.py` must never read `example["label"]`, and must never read
  or tune on the `report` split. Both exist only for `evaluate.py`.

## Anti-overfitting guardrail (read this twice)

Running many experiments against one split is exactly how AutoResearch can overfit the
evaluator — an improvement that is real on `ratchet` may be noise on fresh data. So:

- Optimize **only** on the `ratchet` split.
- Touch `--split report` **rarely** — ideally once, at the very end — as the honest,
  held-out number you report. If `report` AUROC is much lower than `ratchet`, you
  overfit the loop; widen the data and add harder cases before trusting the result.

Strengthening the eval side is the whole point: Karpathy's own writeup notes that once
experiments run faster than a human can manage, **the eval pipeline becomes the
constraint.** This project treats that constraint as the research target.
