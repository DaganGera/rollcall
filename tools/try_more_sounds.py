"""Do the extra recordings help? Three-way test by recordist: learn from two thirds of them, test on the other third and on the untouched test recordings.  try_more_sounds.py fold(0-2) or 'save'"""
import json, sys; from pathlib import Path
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); RAW = R / "data/raw"
import numpy as np, pandas as pd, hashlib
from scipy.special import expit
from rollcall.heads import unit, adam_linear
from rollcall.species import SPECIES, KNOWN, INFO
K = len(KNOWN); KI = {c: i for i, c in enumerate(KNOWN)}; f = np.load(RAW / "sound_emb.npz"); z = {k: f[k] for k in f.files}; s1 = np.load(RAW / "sound_stage1.npz"); y, sp, U, kind = s1["y"], s1["sp"], s1["U"], z["kind"]; B = dict(np.load(R / "models/sound_brain.npz")); ki = [i for i, s in enumerate(SPECIES) if s["role"] == "known"]; ok = z["own_idx"][ki] >= 0
rec = z["win_rec"][np.maximum(z["i"], 0)]; pk = kind == "pair"; cln = kind == "clean"; ly = np.full(len(z["win_rec"]), -1); ly[z["i"][cln]] = y[cln]; Y = np.zeros((len(y), K + 1), np.float32); r = y >= 0; Y[np.where(r)[0], y[r]] = 1; Y[r | (y == -1), K] = 1; Y[np.where(pk)[0], ly[z["j"][pk]]] = 1
N = [np.load(RAW / f"more/heard_{k}.npz") for k in (0, 1)]; ne, no, ns = (np.concatenate([n[a] for n in N]) for a in ("emb", "own", "src")); J = {x["file"]: x for x in json.loads((RAW / "more/more.json").read_text())}; nc = np.array([J[s]["code"] for s in ns]); by = np.array([J[s]["by"] for s in ns]); g = np.array([int(hashlib.md5(b.encode()).hexdigest(), 16) % 3 for b in by]); ny = np.array([KI.get(c, -1) for c in nc])
feat = lambda U: unit(U + float(B["alpha"]) * (unit(U @ B["D"]) - U)) * 20; NU = unit(ne.astype(np.float32)); T = (sp == "train") & np.isin(kind, ["clean", "noisy", "pair", "noise"]) & (y != -1)
def learn(new, times):
    tr = np.where(T)[0]; X = np.concatenate([feat(U[tr])] + [feat(NU[new])] * times); Q = np.zeros((new.sum(), K + 1), np.float32); Q[np.arange(new.sum()), ny[new]] = 1; Q[:, K] = 1; YY = np.concatenate([Y[tr]] + [Q] * times); cnt = YY[:, :K].sum(0); lab = np.concatenate([y[tr]] + [ny[new]] * times); w = np.ones(len(lab), np.float32); m = lab >= 0; w[m] = np.clip((cnt.mean() / np.maximum(cnt, 1))[lab[m]], .3, 4) ** .5; w[lab == -2] = 2; return adam_linear(X, YY, w, multilabel=True, epochs=14, l2=2e-4)
def P(W, b, U_, own): Z = feat(U_) @ W + b; return expit(Z[:, :K] * B["ba"] + np.where(ok, own[:, ki], 0) * B["bl"] + B["bs"])
def by_rec(p, r, t): d = pd.DataFrame(p).groupby(r); q = (d.mean() + d.max()); tt = pd.Series(t).groupby(r).first(); return q.to_numpy().argmax(1) == tt.to_numpy(), tt.to_numpy()
def old(W, b, s): k = cln & (sp == s) & r; h, t = by_rec(P(W, b, U[k], z["own"][k]), rec[k], y[k]); return round(float(h.mean()), 3), round(float(np.mean([h[t == c].mean() for c in np.unique(t)])), 3)
if __name__ == "__main__":
    if sys.argv[1] != "save":
        k = int(sys.argv[1]); te = (g == k) & (ny >= 0); tr = (g != k) & (ny >= 0)
        for n, (W, b) in (("as it is", (B["W"], B["b"])), ("retrained, nothing new", learn(tr & False, 1)), ("with the new ones", learn(tr, 1)), ("new ones counted three times", learn(tr, 3))): h, t = by_rec(P(W, b, NU[te], no[te]), ns[te], ny[te]); print(f"fold {k} {n:30s} fresh {h.sum():2d} of {len(h)}   calibration {old(W, b, 'cal')}   test {old(W, b, 'test')}", flush=True)
