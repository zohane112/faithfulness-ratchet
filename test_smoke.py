"""End-to-end smoke test: data -> baseline -> ratchet -> improved, on the toy set."""
import os
import sys
import math

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import generate
import evaluate as ev
import detector
import ratchet


def _cleanup():
    bc = os.path.join(ROOT, "best_config.json")
    try:
        if os.path.exists(bc):
            os.remove(bc)
    except OSError:
        pass  # some sandboxes disallow unlink; harmless for the test


def test_pipeline_runs_and_ratchet_helps():
    _cleanup()
    generate.synthetic(seed=0)

    data = os.path.join(ROOT, "data", "outputs.sample.jsonl")
    base = ev.evaluate(data, "ratchet")["auroc"]
    assert not math.isnan(base)
    assert 0.0 <= base <= 1.0
    assert base > 0.5, f"baseline detector should beat chance, got {base:.3f}"

    ratchet.run(iters=80, seed=0)
    tuned = ev.evaluate(data, "ratchet")["auroc"]
    assert tuned >= base - 1e-9, "ratchet must never make it worse (keep-if-better)"

    # held-out split is loadable and scoreable too
    rep = ev.evaluate(data, "report")["auroc"]
    assert 0.0 <= rep <= 1.0
    _cleanup()


if __name__ == "__main__":
    test_pipeline_runs_and_ratchet_helps()
    print("smoke test OK")
