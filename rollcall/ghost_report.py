"""Turn occupancy posteriors into verdicts, trend explanations, a sensor sick-list and a field plan."""
import itertools, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint
from scipy.special import expit
from .ghost_data import load, WAVES, WEATHER
from .ghost_model import RollCall, PATHS, look_features
from .field import worth

SURE = .65


def pair_probs(path):
    a, b = PATHS[:, 0], PATHS[:, 3]
    return np.stack([path[:, (a == i) & (b == j)].sum(1) for i, j in ((1, 0), (0, 1), (1, 1), (0, 0))], 1)     # lost, gained, kept, absent


def verdict(raw0, raw3, p):
    """Compare what the raw detections appear to say with what most probably happened."""
    k = int(np.argmax(p))
    if p[k] < SURE: return "undecidable"
    truth = ("lost", "gained", "kept", "absent")[k]
    if raw0 and not raw3: return {"lost": "genuine loss", "kept": "false loss (still there)", "absent": "false loss (never there)", "gained": "hidden gain"}[truth]
    if raw3 and not raw0: return {"gained": "genuine gain", "kept": "false gain (always there)", "absent": "false gain (never there)", "lost": "hidden loss"}[truth]
    return {"lost": "hidden loss", "gained": "hidden gain", "kept": "stable, present", "absent": "stable, absent"}[truth]


def verdict_table(D, M, q=None, path=None):
    g = D["grid"]; path = M.path if path is None else path; q = M.q if q is None else q; P = pair_probs(path); T = g.iloc[::4][["site_id", "region", "species_id", "guild", "conservation_weight"]].reset_index(drop=True)
    R = g.raw.to_numpy().reshape(-1, 4); Q = q.reshape(-1, 4); T["raw_first"], T["raw_last"] = R[:, 0].astype(int), R[:, 3].astype(int)
    for i, n in enumerate(["p_lost", "p_gained", "p_kept", "p_absent"]): T[n] = P[:, i].round(4)
    T["verdict"] = [verdict(a, b, p) for a, b, p in zip(R[:, 0], R[:, 3], P)]; T["confidence"] = P.max(1).round(4)
    drop = np.stack([path[:, (PATHS[:, t - 1] == 1) & (PATHS[:, t:].max(1) == 0)].sum(1) for t in (1, 2, 3)], 1); T["likely_lost_by"] = np.where(P[:, 0] > .5, np.array(WAVES[1:])[drop.argmax(1)], "")
    return T, Q


def replay(D, M):
    """Re-run the detectors with the first wave's effort, weather and firmware, holding ecology fixed (and vice versa).

    Splits the apparent change in 'seen at least once' into real ecology, survey conditions and firmware (Shapley shares).
    """
    s, sp, g = D["surveys"], D["species"], D["grid"]; ids = list(sp.species_id); nS, nP = len(D["sites"]), len(ids); sites = {x: i for i, x in enumerate(D["sites"].site_id)}; Q = M.q.reshape(nS, nP, 4)
    s = s.assign(rep=pd.to_numeric(s.replicate, errors="coerce").fillna(0).astype(int)); cond = ["effort"] + WEATHER + ["time_of_day"]
    W = {w: s[s.wave == w].drop_duplicates(["site_id", "modality", "rep"]).set_index(["site_id", "modality", "rep"]) for w in WAVES}
    def seen(ws, wc, wf):      # state from wave ws, conditions from wc, firmware from wf
        idx = W["W0"].index.intersection(W[wc].index).intersection(W[wf].index); b = W[wc].loc[idx, cond].copy(); b["firmware"] = W[wf].loc[idx, "firmware"].to_numpy(); b = b.reset_index()
        m = b.loc[np.repeat(np.arange(len(b)), nP)].reset_index(drop=True); m["species_id"] = np.tile(ids, len(b)); m = m.merge(sp, on="species_id", how="left"); X = look_features(m, ids); live = (m.effort > 0).to_numpy(float)
        cell = m.site_id.map(sites).to_numpy(int) * nP + np.tile(np.arange(nP), len(b)); f = lambda bb: 1 - np.exp(np.bincount(cell, np.log1p(-np.minimum(expit(X @ bb), .97) * live), nS * nP)).reshape(nS, nP); return f(M.b1), f(M.b0)
    memo = {}
    def val(st, c, f):
        if (c, f) not in memo: memo[c, f] = seen(None, c, f)
        a, b = memo[c, f]; q = Q[:, :, WAVES.index(st)]; return q * a + (1 - q) * b
    v = {k: val(*[("W0", "W3")[i] for i in k]) for k in itertools.product((0, 1), repeat=3)}; sh = []
    for i in range(3):
        tot = 0
        for o in itertools.permutations(range(3)):
            k = [0, 0, 0]
            for j in o:
                a = v[tuple(k)]; k[j] = 1
                if j == i: tot = tot + v[tuple(k)] - a
        sh.append(tot / 6)
    reg = D["sites"].region.to_numpy(); raw = g.raw.to_numpy().reshape(nS, nP, 4); rows = []
    for r in ["ALL"] + sorted(set(reg)):
        k = np.ones(nS, bool) if r == "ALL" else reg == r
        for j, x in enumerate(ids): rows.append(dict(region=r, species_id=x, apparent_change=raw[k, j, 3].mean() - raw[k, j, 0].mean(), modelled_change=(v[1, 1, 1] - v[0, 0, 0])[k, j].mean(), from_ecology=sh[0][k, j].mean(), from_effort_and_weather=sh[1][k, j].mean(), from_firmware=sh[2][k, j].mean(), true_change_estimate=(Q[k, j, 3] - Q[k, j, 0]).mean()))
    curves = {w: dict(as_seen=val(w, w, w).mean(0).round(4).tolist(), sensors_never_changed=val(w, "W0", "W0").mean(0).round(4).tolist(), raw=raw[:, :, i].mean(0).round(4).tolist(), corrected=Q[:, :, i].mean(0).round(4).tolist()) for i, w in enumerate(WAVES)}
    return pd.DataFrame(rows).round(4), curves


def choose_sites(value, cost, region, budget=30, per_region=2):
    """Exact optimum: most expected weighted mistakes corrected, inside the budget, at least two sites in every region."""
    value, cost = np.asarray(value, float), np.asarray(cost, float); con = [LinearConstraint(cost, ub=budget)] + [LinearConstraint((np.asarray(region) == r).astype(float), lb=per_region) for r in sorted(set(region))]
    r = milp(-(value + 1e-9), constraints=con, integrality=np.ones(len(value)), bounds=(0, 1))
    if r.x is None: raise ValueError(f"No selection satisfies {per_region} sites per region within {budget} units")
    return r.x.round().astype(bool)


def visit_value(D, Q3, lost):
    """The earlier planner, kept for comparison: how much doubt a site holds, as if one visit would settle all of it."""
    g = D["grid"].iloc[::4]; wt = g.conservation_weight.fillna(1).to_numpy(); n = len(D["species"]); v = wt * (np.minimum(Q3, 1 - Q3) + np.minimum(lost, 1 - lost)); return v.reshape(-1, n).sum(1), v.reshape(-1, n)


def equipment(H, field, sure=.5):
    """What to repair: every sensor more likely ill than well in the latest wave, in plain words. The field plan says which of them its visits can deal with."""
    last = H[(H.wave == H.wave.max()) & (H.p_faulty > sure)].sort_values("p_faulty", ascending=False); visit = set(field.site_id)
    def why(h, f): return " and ".join(([f"catches about {h:.0%} of what it should"] if h < .8 else []) + ([f"gives {f:.1f} times the usual false alarms"] if f > 1.5 else [])) or "behaves unlike a working sensor"
    E = pd.DataFrame([dict(site_id=r.site_id, sensor={"audio": "microphone"}.get(r.sensor, r.sensor), chance_faulty=round(r.p_faulty, 2), what_is_wrong=why(r.hearing, r.false_alarm_factor), on_the_field_plan=r.site_id in visit) for r in last.itertuples()], columns=["site_id", "sensor", "chance_faulty", "what_is_wrong", "on_the_field_plan"])
    bring = E.groupby("site_id").sensor.agg(lambda x: "check the " + " and the ".join(x)); return E, field.assign(equipment=field.site_id.map(bring).fillna(""))


def _boot(a):
    folder, seed = a; D = load(folder); g = D["grid"]; w = np.random.default_rng(seed).exponential(size=len(D["sites"])); M = RollCall().fit(D, weight=np.repeat(w / w.mean(), 4 * len(D["species"]))); return M.q, M.path


def run(folder, out=None, boots=12, workers=6, budget=30, per_region=2):
    D = load(folder); g = D["grid"]; M = RollCall().fit(D); lab = g.z.notna().to_numpy(); n = len(D["species"])
    with ProcessPoolExecutor(workers) as ex: B = list(ex.map(_boot, [(str(folder), i) for i in range(boots)])) if boots else []
    qs = np.array([M.q] + [b[0] for b in B]); q = qs.mean(0); lo, hi = np.quantile(qs, [.05, .95], axis=0); path = np.mean([M.path] + [b[1] for b in B], axis=0); V, Q = verdict_table(D, M, q, path)
    occ = g[["site_id", "region", "species_id", "wave"]].assign(split=np.where(lab, "CAL", "BLIND"), probability=q.round(4), low=lo.round(4), high=hi.round(4), occupied=(q > .5).astype(int), detected_raw=g.raw.astype(int)); V["split"] = np.where(lab[::4], "CAL", "BLIND")
    rng = np.random.default_rng(0); reg = g.region.to_numpy()[::4]; spc = g.species_id.to_numpy()[::4]; QS = np.where(lab, g.z.fillna(0).to_numpy(), qs).reshape(len(qs), -1, 4); raw = g.raw.to_numpy().reshape(-1, 4); tr = []
    R, curves = replay(D, M)
    for r in ["ALL"] + sorted(set(reg)):
        for s in D["species"].species_id:
            k = (spc == s) & ((reg == r) | (r == "ALL")); dr = np.concatenate([(rng.random((60, k.sum())) < x[k, 3]).mean(1) - (rng.random((60, k.sum())) < x[k, 0]).mean(1) for x in QS]); a = raw[k, 3].mean() - raw[k, 0].mean(); t = np.median(dr); down, up = (dr < -.03).mean(), (dr > .03).mean()
            big = .05; real = "decline" if down > .9 and np.quantile(dr, .95) < 0 else "increase" if up > .9 and np.quantile(dr, .05) > 0 else "no clear change"; seen = "decline" if a <= -big else "increase" if a >= big else "no clear change"
            v = f"genuine {real}" if real == seen and real != "no clear change" else f"masked {real}" if real != "no clear change" else f"misleading {seen}" if seen != "no clear change" else "no clear change"
            tr.append(dict(region=r, species_id=s, apparent_change=round(a, 4), corrected_change=round(t, 4), low=round(np.quantile(dr, .05), 4), high=round(np.quantile(dr, .95), 4), p_decline=round(down, 3), p_increase=round(up, 3), verdict=v))
    T = pd.DataFrame(tr).merge(R[["region", "species_id", "from_ecology", "from_effort_and_weather", "from_firmware"]], on=["region", "species_id"])
    hs = M.health.reshape(len(M.health_grid), -1, 8); E = np.einsum("h,hij->ij", M.health_grid[:, 0], hs); F = np.einsum("h,hij->ij", M.health_grid[:, 1], hs)
    H = pd.DataFrame([dict(site_id=s, wave=WAVES[k // 2], sensor=("audio", "camera")[k % 2], p_faulty=round(1 - hs[0, i, k], 4), hearing=round(E[i, k], 3), false_alarm_factor=round(F[i, k], 3)) for i, s in enumerate(D["sites"].site_id) for k in range(8)]).sort_values("p_faulty", ascending=False)
    each = (V.conservation_weight.fillna(1).to_numpy(float) * worth(path)).reshape(-1, n); value = each.sum(1); si = D["sites"]; blind = ~lab.reshape(len(si), -1).any(1); pool = np.where(blind)[0] if blind.any() else np.arange(len(si)); pick = pool[choose_sites(value[pool], si.audit_cost.fillna(si.audit_cost.max()).to_numpy()[pool], si.region.to_numpy()[pool], budget, per_region)]
    w8 = V.conservation_weight.to_numpy(float).reshape(len(si), n); PL = V.p_lost.to_numpy().reshape(len(si), n); un = 4 * Q[:, 3].reshape(len(si), n) * (1 - Q[:, 3].reshape(len(si), n)); P_ = []
    for r in sorted(set(si.region)):
        k = (si.region == r).to_numpy(); kb = k & blind if (k & blind).any() else k; loss = (w8 * PL)[k].sum(0) / k.sum(); worst = np.argsort(-loss)[:3]; P_.append(dict(region=r, sites=int(k.sum()), blind_sites=int((k & blind).sum()), expected_losses_per_site=round(float(PL[k].sum(1).mean()), 3), weighted_loss_per_site=round(float(loss.sum()), 3), doubt_per_site=round(float((w8 * un)[kb].sum(1).mean() / w8[kb].sum(1).mean()), 3), value_of_a_visit=round(float(value[kb].mean()), 3), sites_in_plan=int(k[pick].sum()), losing_most="; ".join(D["species"].species_id[j] for j in worst)))
    P_ = pd.DataFrame(P_); z = lambda c: P_[c] / P_[c].max(); P_["priority"] = (100 * (z("weighted_loss_per_site") + z("doubt_per_site") + z("value_of_a_visit")) / 3).round().astype(int); P_ = P_.sort_values("priority", ascending=False)
    F_ = []
    for i in sorted(pick, key=lambda i: -value[i]):
        top = np.argsort(-each[i])[:3]; F_.append(dict(site_id=si.site_id[i], region=si.region[i], cost=int(si.audit_cost[i]), value=round(value[i], 3), look_for="; ".join(f"{D['species'].species_id[j]} (present now {Q[i * n + j, 3]:.0%}, lost {V.p_lost[i * n + j]:.0%})" for j in top)))
    F_ = pd.DataFrame(F_); EQ, F_ = equipment(H, F_); rep = dict(sites=len(si), blind=int(blind.sum()), units_spent=int(F_.cost.sum()), sites_chosen=len(F_), verdicts_blind=V[V.split == "BLIND"].verdict.value_counts().to_dict(), repairs=D["log"], species=list(D["species"].species_id), guild=list(D["species"].guild), curves=curves)
    if out:
        o = Path(out); o.mkdir(parents=True, exist_ok=True)
        for t, f in ((occ, "occupancy_probabilities"), (V, "site_species_verdicts"), (T, "trend_verdicts"), (H, "sensor_roll_call"), (EQ, "equipment_to_check"), (F_, "field_plan"), (P_, "region_priority"), (R, "counterfactual_replay")): t.to_csv(o / f"{f}.csv", index=False)
        (o / "summary.json").write_text(json.dumps(rep, indent=1)); np.savez_compressed(o / "histories.npz", sites=si.site_id.to_numpy().astype(str), species=D["species"].species_id.to_numpy().astype(str), path=path.astype(np.float32), weight=V.conservation_weight.fillna(1).to_numpy(np.float32), blind=blind)
    return dict(occupancy=occ, verdicts=V, trends=T, sensors=H, field=F_, regions=P_, replay=R, summary=rep, model=M, data=D)


if __name__ == "__main__":
    import sys, time; t = time.time(); r = run(sys.argv[1], sys.argv[2]); pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(r["trends"][r["trends"].region == "ALL"].to_string()); print(r["field"].to_string()); print(r["summary"]["units_spent"], r["summary"]["verdicts_blind"]); print(r["sensors"].head(8).to_string()); print(round(time.time() - t), "s")
