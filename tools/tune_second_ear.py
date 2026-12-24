"""Fit the weights of the second listener (rollcall/second_ear.py) and the limit at which a name is said out loud.

    python tools/tune_second_ear.py FEATURES.npz ... --list PRACTICE/list.json

FEATURES: per recording, Perch's and BirdNET's scores (tools/hear_practice.py). The recordings are older iNaturalist sightings from
the southern Western Ghats (arena/fetch_exam.py --practice), none of which is in either exam. Every number reported is for species
left out of the fit: five folds, no species in two of them."""
import argparse, json, sys; from pathlib import Path
import numpy as np; from scipy.optimize import minimize
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); from rollcall import second_ear as ear; from rollcall.predict import RENAMED
from rollcall.species import INFO, KNOWN
a = argparse.ArgumentParser(); a.add_argument("features", nargs="+"); a.add_argument("--list", type=Path, required=True); a.add_argument("--right", type=float, default=.85); a.add_argument("--dry", action="store_true"); a = a.parse_args()
N = ear.local()["names"].astype(str); at = {n: i for i, n in enumerate(N)}; F = {}
for f in a.features: z = np.load(f); F.update({k: z[k] for k in z.files})
L = [r for r in json.loads(a.list.read_text()) if Path(r["file"]).stem + "|p" in F]; sci = np.array([RENAMED.get(r["sci"], r["sci"]) for r in L]); y = np.array([at.get(s, len(N)) for s in sci]); grp = np.array([r["group"] for r in L]); ours = {INFO[c]["sci"] for c in KNOWN}
def rows(r, both):
    k = Path(r["file"]).stem; p = np.full((1, 1 + int(max(F["keep"].max(), ear.local()["perch"].max()))), np.nan, np.float32); p[0, F["keep"]] = F[k + "|p"].max(0); return ear.table(p, F[k + "|b"].astype(float).max(0) if both else None)
fold = {s: i % 5 for i, s in enumerate(np.random.default_rng(1).permutation(sorted(set(sci))))}; f = np.array([fold[s] for s in sci]); out = {}
def loss(w, X, y, use):
    s = np.concatenate([X[:, :, use] @ w[:-1], np.full((len(X), 1), w[-1])], 1); m = s.max(1, keepdims=True); e = np.exp(s - m); q = e / e.sum(1, keepdims=True); i = np.arange(len(y)); v = np.concatenate([X[:, :, use], np.zeros((len(X), 1, len(use)))], 1)
    g = np.einsum("ij,ijk->k", q, v) - v[i, y].sum(0); n = q[:, -1].sum() - (y == X.shape[1]).sum(); return (-np.log(q[i, y] + 1e-12).sum() + .02 * (w[:-1] ** 2).sum()) / len(y), np.r_[g + .04 * w[:-1], n] / len(y)
def train(X, y, use): w = minimize(loss, np.r_[np.full(len(use), 3.), 5.], (X, y, use), jac=True, method="L-BFGS-B").x; k = np.zeros(5); k[use] = w[:-1]; return dict(weights=k.tolist(), none=float(w[-1]))
for n, both, use in (("perch alone", False, [0, 1, 4]), ("birdnet alone", True, [2, 3, 4]), ("both", True, [0, 1, 2, 3, 4])):
    X = np.stack([rows(r, both) for r in L]).astype(np.float64); P = np.zeros((len(L), len(N) + 1))
    for i in range(5): w = train(X[f != i], y[f != i], use); P[f == i] = [ear.weigh(x, w) for x in X[f == i]]
    b = P[:, :-1].argmax(1); p = P[:, :-1].max(1); ok = b == y; o = np.argsort(-p); run = np.cumsum(ok[o]) / np.arange(1, len(o) + 1); good = np.flatnonzero(run >= a.right); cut = float(p[o][good[-1]]) if len(good) else 1.; say = p >= cut
    print(f"{n}: best name right {ok.mean():.3f}, names {say.mean():.3f}, right when it names {ok[say].mean():.3f}, cut {cut:.3f}", {g: f"{ok[grp == g].mean():.2f} best, {say[grp == g].mean():.2f} named, {(ok & say)[grp == g].mean():.2f} right" for g in sorted(set(grp))}, {q: (round(float((p > q).mean()), 2), round(float(ok[p > q].mean()), 2)) for q in (.3, .4, .5, .6, .7, .8, .9)})
    out[n] = dict(train(X, y, use), cut=round(cut, 3), best_name_right=round(float(ok.mean()), 3), names_it=round(float(say.mean()), 3), right_when_it_names=round(float(ok[say].mean()), 3)); print("   ", {k: np.round(v, 2).tolist() for k, v in out[n].items() if k in ("weights", "none")})
out["recordings"], out["species"] = len(L), len(set(sci));
if not a.dry: (R / "models/second_ear.json").write_text(json.dumps(out, indent=1))
