# faithfulness-ratchet

**An auto-improving hallucination detector.** A small, reproducible harness that
measures how often a language model makes things up, and then uses Andrej
Karpathy's [AutoResearch](https://github.com/karpathy/autoresearch) "ratchet"
loop to **automatically discover better detectors** — keeping only changes that
beat the current best, forever.

The twist that makes this a *safety* project: AutoResearch was built to auto-improve
a model's **capability** (validation loss). Here the same loop is pointed at the
**evaluator** — it auto-improves *oversight*. Karpathy's own writeup notes that once
experiments run faster than a human can manage, *the eval pipeline becomes the
constraint*. This repo treats that constraint as the research target.

---

## What it does, in one paragraph

Given model answers to questions where the truth is known, three cheap signals each
estimate "is this answer hallucinated?" — **self-consistency** (do repeated samples
agree?), **token uncertainty** (how confident were the logprobs?), and an
**LLM-as-judge** verdict (does a stronger model think the answer is supported by the
source?). A combiner turns those into a calibrated `P(hallucinated)`. The harness
scores that against gold labels with a fixed metric (**AUROC**, plus a
**risk-coverage** / selective-abstention view). Then the ratchet loop edits the
combiner over and over, keeping only edits that raise AUROC on a held-back split.

## Why it is structured this way (the AutoResearch contract)

Three files, three owners — nobody touches anyone else's file. This is what keeps
every experiment comparable.

| File | Owner | Role |
|------|-------|------|
| `evaluate.py`, `metrics.py` | **nobody edits** | The neutral judge. Fixed metric (AUROC + risk-coverage). |
| `detector.py` | **the agent** | The sandbox. Reweight/recalibrate/add signals to beat the metric. |
| `program.md` | **the human** | The agenda: directions to try, hard rules, the loop, guardrails. |

The loop ("ratchet"): propose a change → run `evaluate.py` → **keep the git commit
if AUROC improved, otherwise revert**. The codebase only moves forward; `results.tsv`
+ the git log are the research memory.

## Quickstart (no GPU, no model, zero dependencies)

```bash
python generate.py --synthetic     # write the offline toy dataset
python evaluate.py                 # baseline AUROC on the 'ratchet' split
python ratchet.py --iters 80       # watch the staircase: keep-if-better
python evaluate.py                 # AUROC again, now with the winning config
python evaluate.py --split report  # run this ONCE: the honest held-out number
```

Everything above runs on pure standard-library Python. `results.tsv` accumulates a
row per evaluation so you can see the climb.

### Run it the real (agentic) way

There is no orchestrator script — *the agent is the loop*, exactly like AutoResearch:

```bash
git init && git add -A && git commit -m "baseline"   # so the agent can commit/revert
# then open a coding agent (Claude Code / Codex / Cursor) in this folder and tell it:
#   "Read program.md and run the ratchet loop on detector.py. Never stop."
```

The agent edits `detector.py`, runs `evaluate.py`, and commits/reverts per
`program.md`. Use `ratchet.py` (the scripted parameter-search demo above) when you
want to see the mechanic without an agent.

### Point it at a real model

```bash
pip install -r requirements-real.txt
python generate.py --model Qwen/Qwen2.5-7B-Instruct --dataset <grounded-QA-set>
```

`generate.py`'s real mode is a thin, documented stub (fill in the TODOs) so the
scaffold stays runnable everywhere. Keep the same JSONL schema and the rest just works.

## The anti-overfitting guardrail (important)

Running 100 experiments against one split is exactly how AutoResearch can overfit the
evaluator. So the data is split into `ratchet` (the loop optimizes here) and `report`
(touched once, at the end). If `report` AUROC trails `ratchet` badly, the gains were
loop-overfitting, not real — widen the data and add harder cases. Baking this in is a
deliberate research-maturity signal, not an afterthought.

## Repo layout

```
faithfulness-ratchet/
├── program.md            # human-authored research agenda (the AutoResearch brain)
├── evaluate.py           # IMMUTABLE judge: fixed metric, writes results.tsv
├── metrics.py            # IMMUTABLE: AUROC + risk-coverage (pure stdlib)
├── detector.py           # AGENT SANDBOX: the hallucination detector to improve
├── generate.py           # data: --synthetic (offline) or real model mode
├── ratchet.py            # offline demo of the keep-if-better loop
├── data/outputs.sample.jsonl   # toy dataset (created by generate.py)
├── results.tsv           # experiment log (created on first evaluate)
├── test_smoke.py   # end-to-end smoke test
├── requirements.txt      # demo: no third-party deps; pytest optional
└── requirements-real.txt # real mode: torch/transformers/datasets
```

## Roadmap (good next experiments)

- Swap token-Jaccard self-consistency for embedding cosine or sample-cluster entropy.
- Add an NLI entailment signal (does the context entail the answer?).
- Few-shot vs zero-shot judge prompts; ensemble two judge prompts.
- Fit a small logistic combiner of the signals (on `ratchet` only).
- A second "meta" agent that edits `program.md` from results — addressing the
  "creativity ceiling" people hit with the vanilla ratchet.

## Credits

The three-file contract and the keep-if-better ratchet are adapted from Andrej
Karpathy's open-source **AutoResearch** (MIT, March 2026). This project applies that
pattern to safety evaluation rather than model training. MIT licensed.
