"""Our sound heads learned some species from a handful of recordings, or none, and had learned to say "never" to them. Here each head is trusted in
proportion to the recordings it learned from: weight n / (n + tau), and Perch 2's own opinion fills the rest. tau is chosen on calibration recordings.

    python tools/tune_rare_sounds.py          show the choice        python tools/tune_rare_sounds.py save          write it into models/sound_brain.npz"""
import json, sys; from pathlib import Path
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); RAW = R / "data/raw"
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from rollcall.heads import unit
from rollcall.species import SPECIES, KNOWN, INFO
K = len(KNOWN); f = np.load(RAW / "sound_emb.npz"); keep = np.where(f["kind"] == "clean")[0]; M = pd.read_csv(RAW / "sound_manifest.csv"); rec = f["win_rec"][f["i"][keep]]; code, split = M.code.to_numpy().astype(str)[rec], M.split.to_numpy().astype(str)[rec]; y = np.array([KNOWN.index(c) if c in KNOWN else -1 for c in code]); s1 = np.load(RAW / "sound_stage1.npz"); B = dict(np.load(R / "models/sound_brain.npz"))
ki = [i for i, s in enumerate(SPECIES) if s["role"] == "known"]; ok = f["own_idx"][ki] >= 0; own = np.where(ok, f["own"][keep][:, ki], 0); U = unit(f["emb"][keep].astype(np.float32)); Z = ((unit(U + float(B["alpha"]) * (unit(U @ B["D"]) - U)) * 20) @ B["W"] + B["b"])[:, :K]; a0, l0, s0 = s1["ba"], s1["bl"], s1["bs"]
n = np.array([((M.code == c) & (M.split == "train")).sum() for c in KNOWN]); ca = (split == "cal") & (y >= 0); Y = np.eye(K)[np.maximum(y, 0)]; m = LogisticRegression(C=10, max_iter=500).fit(own[ca][:, ok].reshape(-1, 1), Y[ca][:, ok].ravel()); lp, sp_ = float(m.coef_[0][0]), float(m.intercept_[0]); print("Perch alone: weight", round(lp, 3), "offset", round(sp_, 2), "| with our head:", a0[ok][0].round(3), l0[ok][0].round(3), s0[ok][0].round(2))
def mix(tau): w = np.where(ok, n / (n + tau), 1.) if tau else np.ones(K); return a0 * w, l0 * w + lp * (1 - w) * ok, s0 * w + sp_ * (1 - w)
def recs(P, k): r = pd.DataFrame(P[k]).groupby(rec[k]); q = r.mean() + r.max(); return q.to_numpy(), y[k][np.searchsorted(rec[k], q.index)] if (np.diff(rec[k]) >= 0).all() else np.array([y[k][np.where(rec[k] == i)[0][0]] for i in q.index])
def score(P, k): p, t = recs(P, k); h = p.argmax(1) == t; return round(float(h.mean()), 3), round(float(np.mean([h[t == c].mean() for c in np.unique(t)])), 3), round(float(np.mean([h[t == c].mean() for c in np.unique(t) if n[c] <= 10] or [np.nan])), 3)
T = {}
for tau in (0, 1, 2, 4, 8, 15, 30): a, l, s = mix(tau); P = expit(Z * a + own * l + s); T[tau] = [score(P, (split == q) & (y >= 0)) for q in ("cal", "test")]; print(f"tau {tau:3d}   calibration: all {T[tau][0][0]}, species equally {T[tau][0][1]}, rare ones {T[tau][0][2]}   |   test: {T[tau][1]}")
best = max(T, key=lambda t: (round(T[t][0][0] + T[t][0][1], 3), -t)); print("chosen on calibration recordings: tau", best, "| training recordings:", {c: int(v) for c, v in zip(KNOWN, n) if v <= 10})
if "save" in sys.argv: B["ba"], B["bl"], B["bs"] = mix(best); np.savez_compressed(R / "models/sound_brain.npz", **B); (R / "outputs/eval_rare_sounds.json").write_text(json.dumps(dict(tau=best, before=dict(zip(("calibration", "test"), T[0])), after=dict(zip(("calibration", "test"), T[best])), order="recordings right, species counted equally, species with ten or fewer training recordings"), indent=1)); print("saved")
