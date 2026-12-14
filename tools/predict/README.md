# Predictor lab (offline)

Scores expert predictors on real `ZINC_TRACE_DUMP` traces before any of them
touches decode. Format and method: see `docs/35-predictor-lab.md`.

    python3 tools/predict/score.py TRACE.zpt [TRACE.zpt ...] [--json out.json]
    python3 tools/predict/make_synth.py out.zpt   # tiny synthetic trace
    python3 tools/predict/test_predict.py         # CI-sized smoke test

Budgets 8/12/16/24. Recall is of the actual top-k experts (hits / actual top-k
count). "Bytes" are MODELLED: per-expert bytes from `--expert-bytes` (default
the real model's ~1.0 MB BF16 expert) times predicted / useful fetches — no
wall time is claimed here.
