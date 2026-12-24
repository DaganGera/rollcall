"""Site-held-out test of the Ghost engine, on clean data and under sensor faults nobody logged."""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")          # one thread per worker
import sys, time, warnings; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path(__file__).parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from rollcall.ghost_data import load; from rollcall.ghost_model import RollCall
ROOT = Path(__file__).parents[1]; D0 = load(ROOT / "data/ghost")
def broken(D, kind, seed=0):
    m = D["looks"].copy(); r = np.random.default_rng(seed); key = m.site_id + m.wave + m.modality; code, u = pd.factorize(key); late = m.groupby(code).wave.first().isin(["W2", "W3"]).to_numpy(); sick = (r.random(len(u)) < .5) & late; b = sick[code]; n = len(m)
    y = m.y.to_numpy().copy(); sc = m.score.to_numpy().copy()
    if kind == "muted": k = b & (r.random(n) < .7)
    elif kind == "partly muted": k = b & (r.random(n) < .4)
    elif kind == "high notes lost": k = b & m.guild.str.contains("bird|amph").to_numpy() & (r.random(n) < .85)
    elif kind == "slow decay": k = b & (r.random(n) < m.replicate.astype(int).sub(1).mod(6).to_numpy() / 6)
    else: k = np.zeros(n, bool)
    drop = k & (y == 1); y[drop] = 0; sc[drop] = r.uniform(.05, .5, drop.sum())
    if kind == "false alarms": k = b & (y == 0) & (r.random(n) < .18); y[k] = 1; sc[k] = r.uniform(.56, .95, k.sum())
    if kind == "firmware unlogged": m["firmware"] = "F1"
    if kind == "firmware unknown": m.loc[m.firmware == "F2", "firmware"] = "F9"
    m["y"], m["score"] = y, sc; return {**D, "looks": m}, sick, u
def one(a):
    kind, kw, seed = a; D, sick, u = broken(D0, kind); g = D["grid"]; cal = np.array(sorted(g.site_id[g.z.notna()].unique())); f = np.random.default_rng(seed).permutation(len(cal)) % 5
    q = np.full(len(g), np.nan); H = {}
    for k in range(5):
        te = g.site_id.isin(cal[f == k]).to_numpy(); M = RollCall(**kw); 
        if kind in ("clean", "firmware unlogged", "firmware unknown"): M.fit(D, train=~te)
        else:   # learn on healthy history, then meet the fault only in the held-out sites
            Dm = {**D, "looks": pd.concat([D0["looks"][~D0["looks"].site_id.isin(cal[f == k])], D["looks"][D["looks"].site_id.isin(cal[f == k])]], ignore_index=True)}; M.fit(Dm, train=~te)
        q[te] = M.q[te]
        if M.roll_call: sites = list(D["sites"].site_id); [H.__setitem__(s + w + mo, 1 - M.health[0][(sites.index(s) * 4 + i) * 2 + j]) for s in cal[f == k] for i, w in enumerate(["W0", "W1", "W2", "W3"]) for j, mo in enumerate(["audio", "camera"])]
    ok = np.isfinite(q); z, p = g.z[ok].to_numpy(), np.clip(q[ok], .003, .997); G = g[ok].assign(p=p); t = G.groupby(["species_id", "wave"])[["z", "p"]].mean().unstack(); e = ((t["p"].W3 - t["p"].W0) - (t["z"].W3 - t["z"].W0)).abs().mean()
    sa = np.nan
    if H and sick.any() and kind not in ("clean",) and "firmware" not in kind: i = [k for k, x in enumerate(u) if x in H and x[8:10] in ("W2", "W3")]; sa = roc_auc_score(sick[i], [H[u[k]] for k in i])
    return roc_auc_score(z, p), log_loss(z, p), brier_score_loss(z, p), e, sa
if __name__ == "__main__":
    t = time.time(); base = dict(); V = {"full": {}, "no second listener": dict(second=0.), "no roll call": dict(roll_call=False), "no unlabelled": dict(unlabelled=False), "no scores": dict(use_scores=False)}
    if len(sys.argv) > 1 and sys.argv[1] == "tune": V = {f"ls{s} hp{h}": dict(lam_site=s, health_prior=h) for s in (1., 2.) for h in (.75, .85)}
    K = ["clean"] if "tune" in sys.argv else ["clean", "muted", "partly muted", "high notes lost", "slow decay", "false alarms", "firmware unlogged", "firmware unknown"]; seeds = (0,) if "quick" in sys.argv else (0, 1)
    J = [(k, v, kw, s) for k in K for v, kw in V.items() if k in ("clean", "muted") or v in ("full", "no roll call", "no second listener") for s in seeds]
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(one, [(k, kw, s) for k, v, kw, s in J]))
    T = pd.DataFrame([(k, v, *r) for (k, v, _, _), r in zip(J, R)], columns=["condition", "model", "auc", "logloss", "brier", "trend_error", "finds_fault_auc"]).groupby(["condition", "model"], sort=False).mean().round(4); print(T.to_string()); print(round(time.time() - t), "s")
    if "tune" not in sys.argv: T.to_csv(ROOT / "outputs/bench_ghost.csv")
