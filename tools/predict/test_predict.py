#!/usr/bin/env python3
"""Smoke test: synthetic trace loads, lab scores, router-next beats chance
(recall@8 > 0.5 with E=16) and a learned predictor is trained on the split."""
import subprocess, sys, tempfile, os
sys.path.insert(0, os.path.dirname(__file__))
from trace import load, NONE

d = tempfile.mkdtemp()
p = os.path.join(d, "synth.zpt")
subprocess.check_call([sys.executable, os.path.join(os.path.dirname(__file__), "make_synth.py"), p])
tr = load(p)
assert tr["X"].shape[0] == 240 and tr["routers"].shape == (3, 16, 12) and tr["mtp"]
assert tr["flags"] & 2, tr["flags"]  # host-path flag, as the writer sets it
assert (tr["sel"] != NONE).all()
out = subprocess.check_output([sys.executable, os.path.join(os.path.dirname(__file__), "score.py"), p,
                               "--epochs", "10", "--json", os.path.join(d, "r.json")], text=True)
assert "router-next look1" in out and "learned-mlp" in out, out
import json
r = json.load(open(os.path.join(d, "r.json")))[p]
assert float(r["router-next look1"][1]["8"]) > 0.5, r["router-next look1"]  # layer 1 has a predecessor
print("ok:", {k: v[0]["8"] for k, v in list(r.items())[:4]})
