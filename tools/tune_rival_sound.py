"""How much better must a species off the list fit a call before the listed name is withheld? The photo rule (tools/tune_rival.py) for sound, an idea team Protectech's audio model also uses.
The limit is the strictest one that costs fewer than 3 in 100 right names on calibration recordings of known species. Test recordings and strangers are printed, never used.
The result goes into C0 in tools/evaluate.py.      python tools/tune_rival_sound.py"""
import os; os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys, warnings; from pathlib import Path; R = Path(__file__).parents[1]; sys.path[:0] = [str(R), str(R / "tools")]; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, evaluate as ev
from rollcall import predict as P; from rollcall.predict import K, KNOWN, fuse, decide
P.cuts()["rival_sound"] = 1e9; ev.CELLS = np.load(ev.RAW / "sound_cells.npz")["cells"]; rows = []
for x in ev.sounds():
    r = x["r"]
    if x["what"] == "noise" or not r["found"]: continue
    st, k = decide(fuse([r["outcome"]], np.zeros(K))[0], 0.)
    if st == "known": rows.append((x["split"], x["what"], x["code"], KNOWN[k] == x["code"], -np.inf if r["rival_gap"] is None else r["rival_gap"]))
T = pd.DataFrame(rows, columns=["split", "what", "code", "right", "gap"]); print(T.groupby(["split", "what"]).right.agg(["size", "mean"]).round(3).to_string())
c = T[(T.split == "cal") & T.right]; print("\nshare that would lose its name\nlimit   cal right (clean, noisy)   test right   test wrong   strangers")
for t in (-2, -1, 0, .5, 1, 1.5, 2, 3, 4):
    f = lambda q: round(float((q.gap > t).mean()), 3) if len(q) else None; print(f"{t:5}", f(c[c.what == "clean"]), f(c[c.what == "noisy"]), "  ", f(T[(T.split == "test") & T.right]), "  ", f(T[(T.split == "test") & ~T.right]), "  ", f(T[T.split == "stranger"]))
print("limit that costs 3 in 100:", round(max(0., float(np.quantile(c.gap, .97))), 2), "on", len(c), "right names")
