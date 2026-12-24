"""Sets how alike two unfamiliar observations must be to share a pattern. The level is chosen on calibration files of taught species; the test uses only species it was never taught."""
import json, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import adjusted_rand_score
from rollcall import patterns as P
R = Path(__file__).parents[1]; RAW = R / "data/raw"; rng = np.random.default_rng(0)
def load(kind):
    z = np.load(RAW / f"{kind}_emb.npz"); M = pd.read_csv(RAW / f"{kind}_manifest.csv"); k = z["kind"] == "clean"
    if "again" in z.files: k &= z["again"] == 0
    if kind == "image": i = z["idx"][k]; return z["emb"][k].astype(np.float32), M.code.to_numpy().astype(str)[i], M.split.to_numpy().astype(str)[i], M.role.to_numpy().astype(str)[i]
    i = z["win_rec"][z["i"][k]]; E = z["emb"][k].astype(np.float32); u = np.unique(i); return np.stack([P.unit(E[i == r]).mean(0) for r in u]), M.code.to_numpy().astype(str)[u], M.split.to_numpy().astype(str)[u], M.role.to_numpy().astype(str)[u]
def batches(code, n=60):          # small uneven batches, like a real upload
    out = []; C = np.unique(code)
    for _ in range(n):
        idx = []
        for c in rng.choice(C, min(len(C), rng.integers(3, 9)), replace=False): w = np.where(code == c)[0]; idx += list(rng.choice(w, min(len(w), rng.integers(1, 9)), replace=False))
        if len(idx) > 3: out.append(np.array(idx))
    return out
def pure(l, y): g = [y[l == c] for c in set(l) if (l == c).sum() > 1]; return sum(np.unique(v, return_counts=True)[1].max() for v in g) / max(1, sum(map(len, g))), sum(map(len, g)) / len(y)
def score(E, code, B, kind, cut): r = np.array([(adjusted_rand_score(code[b], l), *pure(l, code[b])) for b in B for l in [P.gather(E[b], kind, cut)]]); return r.mean(0)
lev, rep = {}, {}
for kind, f in (("photo", "image"), ("sound", "sound")):
    E, c, s, role = load(f); k = (s == "cal") & (role == "known"); B = batches(c[k]); T = [(cut, *score(E[k], c[k], B, kind, cut)) for cut in np.arange(.3, 1.01, .05)]; best = max(T, key=lambda t: t[1])
    k2 = role == "stranger"; lev[kind] = round(float(best[0]), 2); a = score(E[k2], c[k2], batches(c[k2]), kind, best[0]); rep[kind] = dict(level=lev[kind], calibration_agreement=round(float(best[1]), 3), never_taught_agreement=round(float(a[0]), 3), never_taught_files_with_their_own_kind=round(float(a[1]), 3), never_taught_files_grouped=round(float(a[2]), 3)); print(kind, rep[kind], [tuple(np.round(t, 2)) for t in T[::2]])
    U = P.unit(E); S = U @ U.T - 2 * np.eye(len(U)); print("  nearest different file, highest likeness:", np.round(np.quantile(S.max(1), [.5, .95, .99, .999]), 4)); rep[kind]["closest_different_files"] = round(float(np.quantile(S.max(1), .99)), 4)
lev["copy"] = .985; (R / "models/patterns.json").write_text(json.dumps(lev)); (R / "outputs/eval_patterns.json").write_text(json.dumps(rep, indent=1))
