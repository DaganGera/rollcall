"""Does planning for imperfect visits beat the simpler plans? Held-out confirmed sites only: the model never saw their labels. Each round draws 45 of the 60, plans 30 units,
plays out the visits with misses and false reports, updates the odds, and counts the mistakes left (weighted by conservation importance). Also: whole regions held out."""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")          # one thread per worker
import json, sys, warnings; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from rollcall import field as F; from rollcall.ghost_data import load; from rollcall.ghost_model import RollCall; from rollcall.ghost_report import pair_probs
D = load(R / "data/ghost"); g = D["grid"]; lab = g.z.notna().to_numpy(); cal = np.array(sorted(g.site_id[lab].unique())); STORE = R / "data/raw/ghost_folds"
def fold(a):
    """One fit, kept on disk so that an interrupted run carries on where it stopped."""
    kind, k, b = a; f = STORE / f"{kind}_{k}_{b}.npz"
    if not f.exists():
        te = g.site_id.isin(cal[np.random.default_rng(100).permutation(len(cal)) % 5 == k]).to_numpy() if kind == "sites" else (g.region == k).to_numpy(); w = np.ones(len(D["sites"])) if b == 0 else np.random.default_rng(b).exponential(size=len(D["sites"])); M = RollCall().fit(D, train=~te, weight=np.repeat(w / w.mean(), 40)); t = f.with_suffix(".tmp.npz"); np.savez(t, te=te[::4], path=M.path); t.replace(f)
    z = np.load(f); return kind, z["te"], z["path"]
def play(a):
    """150 rounds of visits that really find `find` of the animals present and wrongly report `wrong` of the absent ones."""
    find, wrong, new, old, decline, now, lost, p, W, cost, reg, need = a; mistakes = lambda path: (W * (((path[:, F.NOW].sum(1) > .5) != now) * 1. + ((path[:, F.LOST].sum(1) > .5) != lost) * 1.)).reshape(60, -1).sum(1); base = mistakes(p); G = []; r = np.random.default_rng(1)
    for _ in range(150):
        sub = np.sort(r.choice(60, 45, replace=False)); saw = np.where(now, r.random(len(now)) < find, r.random(len(now)) < wrong); fixed = base - mistakes(np.where(saw[:, None], F.after(p, True), F.after(p, False)))
        try: G.append([fixed[sub][F.choose(v[sub], cost[sub], reg[sub], 30, need)].sum() for v in (new, old, decline - decline.min(), r.random(60))])
        except ValueError: pass
    G = np.array(G); d = G[:, 0] - G[:, 1]; return f"visits really find {find:.0%} and misreport {wrong:.0%}", dict(rounds=len(G), **{a: round(float(b), 1) for a, b in zip(("expected learning (now)", "doubt alone (before)", "largest raw declines", "random"), G.mean(0))}, share_of_rounds_at_least_as_good_as_before=round(float((d >= -1e-9).mean()), 3))
def main():
    regions = sorted(set(g.region)); J = [("sites", k, b) for k in range(5) for b in range(3)] + [("region", r, b) for r in regions for b in range(3)]
    STORE.mkdir(parents=True, exist_ok=True); P = {k: np.zeros((len(g) // 4, 16)) for k in ("sites", "region")}
    with ProcessPoolExecutor(4) as ex: [P[k].__setitem__(te, P[k][te] + p[te] / 3) for k, te, p in ex.map(fold, J)]
    if "fits" in sys.argv: return
    L = lab[::4]; Z = g.z.to_numpy().reshape(-1, 4); wt = g.conservation_weight.to_numpy()[::4]; sid = g.site_id.to_numpy()[::4]; now, lost = Z[L][:, 3] == 1, (Z[L][:, 0] == 1) & (Z[L][:, 3] == 0); out = dict(assumed=dict(finds_an_animal_that_is_there=F.FIND, correct_when_absent=F.TRUE_NO)); rng = np.random.default_rng(0)
    raw = g.raw.to_numpy().reshape(-1, 4)[L]
    from rollcall.ghost_model import PATHS
    for n in ("sites", "region"):
        p = P[n][L]; q = (p @ PATHS).ravel(); z = Z[L].ravel(); pr = pair_probs(p); call = (pr.argmax(1) == 0) & (pr.max(1) >= .65); s = sid[L]; u = np.unique(s); ix = {x: np.where(s == x)[0] for x in u}; boot = []
        for _ in range(400): i = np.concatenate([ix[x] for x in rng.choice(u, len(u))]); boot.append((lost[i][call[i]].mean(), ((q.reshape(-1, 4)[i] > .5) == (Z[L][i] == 1)).mean()))
        lo, hi = np.quantile(boot, [.025, .975], axis=0); out["tested on whole sites it had no labels for" if n == "sites" else "tested on whole regions it had no labels for"] = dict(sites=len(u), presence_labels=len(z), accuracy=round(float(((q > .5) == z).mean()), 3), accuracy_95=[round(float(lo[1]), 3), round(float(hi[1]), 3)], brier=round(brier_score_loss(z, q.clip(0, 1)), 4), log_loss=round(log_loss(z, q.clip(.003, .997)), 4), auc=round(roc_auc_score(z, q), 4), losses_called=int(call.sum()), loss_precision=round(float(lost[call].mean()), 3), loss_precision_95=[round(float(lo[0]), 3), round(float(hi[0]), 3)], loss_recall=round(float(call[lost].mean()), 3))
    k = (raw[:, 0] == 1) & (raw[:, 3] == 0); out["raw records"] = dict(losses_called=int(k.sum()), loss_precision=round(float(lost[k].mean()), 3), loss_recall=round(float(k[lost].mean()), 3))
    si = D["sites"].set_index("site_id"); us = pd.unique(sid[L]); cost, reg = si.loc[us, "audit_cost"].to_numpy(float), si.loc[us, "region"].to_numpy(); p = P["sites"][L]; W = wt[L]; q, l = p[:, F.NOW].sum(1), p[:, F.LOST].sum(1); old = (W * F.risk(p)).reshape(60, -1).sum(1); decline = (raw[:, 0] - raw[:, 3]).reshape(60, -1).sum(1); need = {r: 2 for r in sorted(set(reg))}
    new = (W * F.worth(p)).reshape(60, -1).sum(1)          # planned as the live system plans, whatever visits are really like
    todo = [(f, w, new, old, decline, now, lost, p, W, cost, reg, need) for f, w in ((.6, .02), (.85, .02), (.95, .02), (.85, .1))]
    with ProcessPoolExecutor(4) as ex: T = dict(ex.map(play, todo))
    out["weighted mistakes corrected by 30 units"] = T; (R / "outputs/validate_visits.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
if __name__ == "__main__": main()
