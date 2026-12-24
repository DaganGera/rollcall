"""The final exam: photos kept out of every fit, judged by the function the live system runs (rollcall.predict.weigh), from the detector's boxes to the verdict.

    python tools/evaluate_whole.py 0 3   (and 1 3, 2 3 at the same time), then: python tools/evaluate_whole.py report"""
import json, sys, warnings; from pathlib import Path
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "tools")); warnings.filterwarnings("ignore"); import numpy as np, pandas as pd
OUT = R / "data/raw/whole"
def judge(part, parts):
    from train_things import load, side
    from rollcall.predict import weigh, fuse, decide, spoken, K, KNOWN, RENAMED
    from rollcall.species import INFO
    E, M = load(); P = {}; [P.setdefault(m["photo"], []).append(i) for i, m in enumerate(M)]; rows = []; keep = []; known = {i["sci"] for i in INFO.values() if i["role"] == "known"}
    for ph in sorted(P)[part::parts]:
        i = P[ph]; m = M[i[-1]]
        if side(m) == "fit": continue
        reg = [(*M[j]["box"], M[j]["md"], M[j]["weight"]) for j in i[:-1]]; o = weigh(reg, E[i[:-1]] if reg else None, m["md"], [tuple(t) for t in m["things"]], lambda: E[i[-1:]], wit=[M[j]["wit"] for j in i]); r = dict(photo=ph, kind=m["kind"], role=m["role"], main=m["main"], damage=m["damage"], found=o["found"], thing=o.get("thing"), grows=o.get("grows"), count=o.get("count", 0), several=len(o.get("several", [])))
        if o["found"]: p, _ = fuse([o["outcome"]], np.zeros(K)); st, k = decide(p, 0.); r.update(status=st, top=KNOWN[k] if st == "known" else KNOWN[int(p[:K].argmax())], lead=o.get("lead"), lead_p=o.get("lead_p", 0), kin=o.get("kin"))
        else: r.update(status="noise", top=None)
        rows.append(r); keep.append((m["id"], m["damage"], o["found"], o["outcome"] if o["found"] else np.zeros(K + 1), o["animal"]))
    np.savez(OUT / f"answers_{part}.npz", **{n: np.array(v) for n, v in zip(("id", "damage", "found", "outcome", "animal"), zip(*keep))}); pd.DataFrame(rows).to_csv(OUT / f"judged_{part}.csv", index=False); print(part, len(rows))
def report():
    from rollcall.species import INFO
    from rollcall.predict import RENAMED
    d = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("judged_*.csv"))]); out = {}; pc = lambda v: round(float(np.mean(v)), 3) if len(v) else None; sci = {c: i["sci"] for c, i in INFO.items()}
    for (role, kind, dm), g in d.groupby(["role", "kind", "damage"]):
        q = dict(photos=len(g), **{s: pc(g.status == s) for s in ("known", "unfamiliar", "ambiguous", "noise")})
        if role == "known": q.update(top_species_right=pc(g.top == g.main), top_right_if_species_count_equally=round(float((g.top == g.main).groupby(g.main).mean().mean()), 3), right_when_it_names_one=pc((g.top == g.main)[g.status == "known"]))
        if role in ("stranger", "extra") and kind not in ("plant", "fungus"):
            want = g.main.map(lambda c: sci.get(c, c)); a = g[(g.status == "unfamiliar") & (g.lead_p > .5)]; q.update(given_a_wrong_name=pc(g.status == "known"), offers_a_name=pc((g.status == "unfamiliar") & (g.lead_p > .5)), right_when_it_offers=pc(a.lead.map(lambda x: RENAMED.get(x, x)) == want[a.index] if a.index.is_unique else [RENAMED.get(l, l) == sci.get(m, m) for l, m in zip(a.lead, a.main)]))
        if role == "extra" and kind in ("insect", "spider", "reptile"): u = g[g.status == "unfamiliar"]; q["kind_right_when_unfamiliar"] = pc(u.kin == kind)
        if kind in ("plant", "fungus"): n = g[g.status == "noise"]; w = n[n.grows.notna()]; q.update(called_a_plant_or_fungus=pc(g.thing.isin(["plant", "fungus"])), offers_a_name=pc(g.grows.notna()), right_when_it_offers=pc(w.grows == w.main))
        out[f"{role}: {kind}, {dm}"] = q; print(f"{role + ': ' + kind + ', ' + dm:32s}", q)
    return out
if __name__ == "__main__":
    if sys.argv[1] == "report": (R / "outputs/eval_whole.json").write_text(json.dumps(report(), indent=1))
    else: judge(int(sys.argv[1]), int(sys.argv[2]))
