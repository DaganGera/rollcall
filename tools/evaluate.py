"""End-to-end test with the live predictor's own pooling, fusion and decision code, on recordists and photographers kept out of training.

Cut-offs are set on the calibration split only. Pairs of sound and photo are assembled from separate observations of one species.
"""
import sys, json, warnings; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import rollcall.predict as PR
from rollcall.predict import K, FM, GM, FAMS, GROUPS, fuse, decide, pool_sound, sound_evidence, image_evidence, pool_image, brain
from rollcall.species import SPECIES, KNOWN, INFO
ROOT = Path(__file__).parents[1]; RAW = ROOT / "data/raw"; KI = {c: i for i, c in enumerate(KNOWN)}; rng = np.random.default_rng(0)
C0 = dict(animal=.5, also=.5, leftover=.6, detector=.3, detector_floor=.08, known=.6, unfamiliar=.5, clash=.75, family=.5, group=.6)
def cuts_from_files():
    c = dict(C0); r = json.loads((ROOT / "outputs/eval_sound_strangers.json").read_text()); c["animal"], c["leftover"] = r["animal cut"], r["leftover cut"]; return c
def sounds():
    z = np.load(RAW / "sound_emb.npz"); c = np.load(RAW / "sound_cells.npz"); M = pd.read_csv(RAW / "sound_manifest.csv"); B = brain("sound"); ki = [i for i, s in enumerate(SPECIES) if s["role"] == "known"]; own = z["own"][:, ki] * (z["own_idx"][ki] >= 0); kind, wi, wj, rec = z["kind"], z["i"], z["j"], z["win_rec"]; out = []
    keep = np.where(np.isin(kind, ["clean", "noisy", "noise"]))[0]; E = [sound_evidence(z["emb"][i].astype(np.float32), c_, own[i], B) for i in np.array_split(keep, 12) for c_ in [CELLS[i].astype(np.float32)]]; E = {k: np.concatenate([e[k] for e in E]) for k in E[0]}
    for kd in ("clean", "noisy"):
        rows = np.where(kind[keep] == kd)[0]; g = pd.Series(rows).groupby(rec[wi[keep[rows]]])
        for r, ix in g: ix = ix.to_numpy(); out.append(dict(what=kd, split=M.split[r], code=M.code[r], r=pool_sound({k: v[ix] for k, v in E.items()})))
    for n in np.where(kind[keep] == "noise")[0]: out.append(dict(what="noise", split=z["noise_split"][wj[keep[n]]], code="noise", r=pool_sound({k: v[[n]] for k, v in E.items()})))
    return out
def images():
    z = np.load(RAW / "image_emb.npz"); M = pd.read_csv(RAW / "image_manifest.csv"); e = image_evidence(z["emb"].astype(np.float32), brain("image")); out = []
    for n, (i, k, d) in enumerate(zip(z["idx"], z["kind"], z["det"][:, 0])):
        c = PR.cuts(); ok = d >= c["detector"] or (d >= c["detector_floor"] and e["strange"][n] < .35); out.append(dict(what=str(k), split=M.split[i], code=M.code[i], role=M.role[i], r=dict(found=bool(ok), animal=float(d), outcome=pool_image(e["species"][[n]], e["strange"][[n]], [1.]))))
    return out
def judge(*rs):
    o = [r["outcome"] for r in rs if r["found"]]
    if not o: return "noise", None, None
    p, cl = fuse(o, np.zeros(K)); st, k = decide(p, cl); return st, k, p
def table(rows, label):
    d = [(judge(*x["r"]) if isinstance(x["r"], tuple) else judge(x["r"])) + (x["code"],) for x in rows]; n = len(d); s = pd.Series([a for a, *_ in d]).value_counts(normalize=True); y = [KI.get(c, -1) for *_, c in d]; o = dict(n=n, **{k: round(float(s.get(k, 0)), 3) for k in ("known", "unfamiliar", "ambiguous", "noise")}); kn = [(k == t) for (a, k, _, _), t in zip(d, y) if a == "known"]
    if y[0] >= 0: o["top species right"] = round(float(np.mean([p is not None and p[:K].argmax() == t for (_, _, p, _), t in zip(d, y)])), 3); o["right when it names one"] = round(float(np.mean(kn)), 3) if kn else None
    elif rows[0]["code"] in INFO: q = [(p[:K], c) for a, _, p, c in d if a == "unfamiliar"]; o["group right when unfamiliar"] = round(float(np.mean([GROUPS[(s_ @ GM).argmax()] == INFO[c]["group"] for s_, c in q])), 3) if q else None
    print(f"{label:46s}", o, flush=True); return o
def pairs(S, I, sw, iw, split, codes, n=1200):
    by = lambda L, w: {c: [x for x in L if x["what"] == w and x["split"] == split and x["code"] == c] for c in codes}; a, b = by(S, sw), by(I, iw); cs = [c for c in codes if a[c] and b[c]]; return [dict(code=c, r=(a[c][rng.integers(len(a[c]))]["r"], b[c][rng.integers(len(b[c]))]["r"])) for c in rng.choice(cs, n)], cs, a, b
if __name__ == "__main__":
    global CELLS; CELLS = np.load(RAW / "sound_cells.npz")["cells"]; (ROOT / "models/cuts.json").write_text(json.dumps(cuts_from_files(), indent=1)); PR.cuts.cache_clear(); S = sounds(); I = images() if (RAW / "image_emb.npz").exists() and (ROOT / "models/image_brain.npz").exists() else []; R = {}
    # choose the two decision cut-offs on calibration data: name a species only at 90%+ precision, and call at most 8% of known animals unfamiliar
    cal = [x for x in S + I if x["split"] == "cal" and x["code"] in KI and x["r"]["found"]]; P = np.array([fuse([x["r"]["outcome"]], np.zeros(K))[0] for x in cal]); y = np.array([KI[x["code"]] for x in cal]); u = np.round(float(np.quantile(P[:, K], .92)), 3); s = P[:, :K].max(1); ok = P[:, :K].argmax(1) == y; kn = next((t for t in np.arange(.3, .9, .02) if ok[s >= t].mean() >= .9), .8); c = cuts_from_files(); c["unfamiliar"], c["known"] = float(np.clip(u, .4, .8)), round(float(kn), 2); (ROOT / "models/cuts.json").write_text(json.dumps(c, indent=1)); PR.cuts.cache_clear(); print("cuts", c); pick = lambda L, w, sp, f=lambda x: True: [x for x in L if x["what"] == w and x["split"] == sp and f(x)]
    for n, L, w, sp in [("sound: known species", S, "clean", "test"), ("sound: known species in rain, wind, engines", S, "noisy", "test"), ("sound: strangers", S, "clean", "stranger"), ("sound: no animal", S, "noise", "test")]: R[n] = table(pick(L, w, sp), n)
    if I:
        for w in ("clean", "night", "blur", "blocked"): R[f"photo: known species, {w}"] = table(pick(I, w, "test", lambda x: x["role"] == "known"), f"photo: known species, {w}")
        R["photo: strangers"] = table(pick(I, "clean", "stranger", lambda x: x["role"] == "stranger"), "photo: strangers"); R["photo: foreign animals on trail cameras"] = table(pick(I, "clean", "stranger", lambda x: x["role"] == "foreign"), "photo: foreign animals on trail cameras"); R["photo: empty trail-camera frames"] = table(pick(I, "clean", "test", lambda x: x["role"] == "empty"), "photo: empty trail-camera frames")
        for sw, iw, n in (("clean", "clean", "both, clean"), ("noisy", "night", "both, rain and night photo")):
            pr, cs, a, b = pairs(S, I, sw, iw, "test", KNOWN); R[f"{n}: fused"] = table(pr, f"{n}: fused"); R[f"{n}: sound alone"] = table([dict(code=x["code"], r=x["r"][0]) for x in pr], f"{n}: sound alone"); R[f"{n}: photo alone"] = table([dict(code=x["code"], r=x["r"][1]) for x in pr], f"{n}: photo alone")
        st = [c for c in INFO if c not in KI]; pr, *_ = pairs(S, I, "clean", "clean", "stranger", st, 600); R["both: strangers"] = table(pr, "both: strangers"); _, cs, a, b = pairs(S, I, "clean", "clean", "test", KNOWN, 1); cf = []
        for _ in range(600): c1, c2 = rng.choice(cs, 2, replace=False); cf.append(dict(code="conflict", r=(a[c1][rng.integers(len(a[c1]))]["r"], b[c2][rng.integers(len(b[c2]))]["r"])))
        R["sound and photo of different species"] = table(cf, "sound and photo of different species")
    (ROOT / "outputs/eval_end_to_end.json").write_text(json.dumps(R, indent=1))
