"""Held-out check of everything the Ghost report claims: verdicts, trends, intervals, calibration, field plan."""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")          # one thread per worker
import sys, json, warnings; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path(__file__).parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, f1_score, accuracy_score
from rollcall.ghost_data import load; from rollcall.ghost_model import RollCall, PATHS; from rollcall.ghost_report import pair_probs, verdict, choose_sites, visit_value
ROOT = Path(__file__).parents[1]; D = load(ROOT / "data/ghost"); g = D["grid"]; cal = np.array(sorted(g.site_id[g.z.notna()].unique())); lab = g.z.notna().to_numpy()
def fold(a):
    seed, k, b = a; f = np.random.default_rng(100 + seed).permutation(len(cal)) % 5; te = g.site_id.isin(cal[f == k]).to_numpy()
    w = np.ones(len(D["sites"])) if b == 0 else np.random.default_rng(b).exponential(size=len(D["sites"])); M = RollCall().fit(D, train=~te, weight=np.repeat(w / w.mean(), 40)); return seed, b, te, M.q, M.path
if __name__ == "__main__":
    J = [(s, k, b) for s in (0, 1) for k in range(5) for b in range(5)]
    with ProcessPoolExecutor(7) as ex: R = list(ex.map(fold, J))
    out = {}; res = []
    for s in (0, 1):
        q = np.zeros((5, len(g))); P = np.zeros((5, len(g) // 4, 16))
        for sd, b, te, a, p in R:
            if sd == s: q[b, te] = a[te]; P[b, te[::4]] = p[te[::4]]
        qm, pm = q.mean(0), P.mean(0); z = g.z.to_numpy(); L = lab[::4]; Z = z.reshape(-1, 4); pr = pair_probs(pm)[L]; raw = g.raw.to_numpy().reshape(-1, 4)[L]
        t = np.select([(Z[L][:, 0] == 1) & (Z[L][:, 3] == 0), (Z[L][:, 0] == 0) & (Z[L][:, 3] == 1), (Z[L][:, 0] == 1)], [0, 1, 2], 3); best = pr.argmax(1); sure = pr.max(1) >= .65
        bins = np.clip((qm[lab] * 10).astype(int), 0, 9); ece = sum((bins == i).mean() * abs(z[lab][bins == i].mean() - qm[lab][bins == i].mean()) for i in range(10))
        r = dict(auc=roc_auc_score(z[lab], qm[lab]), logloss=log_loss(z[lab], qm[lab].clip(.003, .997)), f1=f1_score(z[lab], qm[lab] > .5), accuracy=accuracy_score(z[lab], qm[lab] > .5), calibration_error=ece, loss_auc=roc_auc_score(t == 0, pr[:, 0]), verdict_acc_all=(best == t).mean(), verdict_acc_when_sure=(best == t)[sure].mean(), undecidable=1 - sure.mean(),
            loss_precision=(t[(best == 0) & sure] == 0).mean(), loss_recall=((best == 0) & sure)[t == 0].mean(), raw_loss_precision=(t[(raw[:, 0] == 1) & (raw[:, 3] == 0)] == 0).mean(), raw_loss_recall=((raw[:, 0] == 1) & (raw[:, 3] == 0))[t == 0].mean())
        tw = pd.DataFrame(dict(w=g.wave[lab], z=z[lab], q=qm[lab])).groupby("w").mean(); r["bias_by_wave"] = (tw.q - tw.z).round(3).to_dict()
        reg = g.region.to_numpy()[::4]; sp = g.species_id.to_numpy()[::4]; rng = np.random.default_rng(0); QS = q.reshape(5, -1, 4); rows = []
        for rr in ["ALL", *sorted(set(reg))]:
            for x in sorted(set(sp)):
                k = L & (sp == x) & ((reg == rr) | (rr == "ALL")); dr = np.concatenate([(rng.random((200, k.sum())) < u[k, 3]).mean(1) - (rng.random((200, k.sum())) < u[k, 0]).mean(1) for u in QS]); rows.append((rr, x, (Z[k, 3] - Z[k, 0]).mean(), np.median(dr), *np.quantile(dr, [.05, .95]), g.raw.to_numpy().reshape(-1, 4)[k][:, [0, 3]].mean(0) @ [-1, 1]))
        T = pd.DataFrame(rows, columns=["region", "sp", "true", "est", "lo", "hi", "raw"]); a = T.region == "ALL"; r["trend_error_all"] = (T.true - T.est)[a].abs().mean(); r["raw_trend_error_all"] = (T.true - T.raw)[a].abs().mean(); r["interval_cover_all"] = T.true.between(T.lo - 1e-9, T.hi + 1e-9)[a].mean(); r["interval_cover_region"] = T.true.between(T.lo - 1e-9, T.hi + 1e-9)[~a].mean(); r["trend_bias"] = (T.est - T.true)[a].mean()
        si = D["sites"].set_index("site_id").loc[cal]; wt = g.conservation_weight.to_numpy()[::4]; Q = qm.reshape(-1, 4); v, _ = visit_value(D, Q[:, 3], pair_probs(pm)[:, 0]); v = v[np.isin(D["sites"].site_id, cal)]
        err = (wt * (((Q[:, 3] > .5) != Z[:, 3]) * 1. + ((pair_probs(pm)[:, 0] > .5) != ((Z[:, 0] == 1) & (Z[:, 3] == 0))) * 1.))[L].reshape(-1, 10).sum(1); rw = g.raw.to_numpy().reshape(-1, 4); dec = (rw[:, 0] - rw[:, 3])[L].reshape(-1, 10).sum(1); G = []
        for i in range(60):
            sub = np.sort(rng.choice(60, 45, replace=False)); c, rg = si.audit_cost.to_numpy()[sub], si.region.to_numpy()[sub]
            try: G.append([err[sub][choose_sites(x, c, rg)].sum() for x in (v[sub], dec[sub] - dec.min(), np.ones(45), rng.random(45), err[sub])])
            except ValueError: pass
        r["fixed_by_plan"], r["fixed_by_raw_decline"], r["fixed_by_most_sites"], r["fixed_by_random"], r["fixed_by_perfect_foresight"] = np.mean(G, 0); res.append(r)
        if s == 0: print(T[a].round(3).to_string())
    flat = pd.DataFrame([{k: v for k, v in r.items() if k != "bias_by_wave"} for r in res]); print(flat.T.round(4).to_string()); print([r["bias_by_wave"] for r in res]); (ROOT / "outputs/validate_ghost.json").write_text(json.dumps({**flat.mean().round(4).to_dict(), "bias_by_wave": res[0]["bias_by_wave"]}, indent=1))
