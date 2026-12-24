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
C0 = dict(animal=.5, also=.5, leftover=.6, known=.6, unfamiliar=.5, clash=.75, family=.5, group=.6, sharp_sound=1., sharp_photo=1., rival=.5, rival_sound=1.9)          # rival: tools/tune_rival.py, rival_sound: tools/tune_rival_sound.py
def cuts_from_files():
    c = dict(C0); r = json.loads((ROOT / "outputs/eval_sound_strangers.json").read_text()); c["animal"], c["leftover"] = r["animal cut"], r["leftover cut"]; f = ROOT / "outputs/eval_image_strangers.json"; c["present"] = json.loads(f.read_text())["present cut"] if f.exists() else .5; return c
def sounds():
    z = np.load(RAW / "sound_emb.npz"); c = np.load(RAW / "sound_cells.npz"); M = pd.read_csv(RAW / "sound_manifest.csv"); B = brain("sound"); ki = [i for i, s in enumerate(SPECIES) if s["role"] == "known"]; own = z["own"][:, ki] * (z["own_idx"][ki] >= 0); kind, wi, wj, rec = z["kind"], z["i"], z["j"], z["win_rec"]; out = []
    keep = np.where(np.isin(kind, ["clean", "noisy", "noise"]))[0]; E = [sound_evidence(z["emb"][i].astype(np.float32), c_, own[i], B) for i in np.array_split(keep, 12) for c_ in [CELLS[i].astype(np.float32)]]; E = {k: np.concatenate([e[k] for e in E]) for k in E[0]}; off = PR.neighbours()[z["top"][keep]]; E["rival"] = np.where(off, z["topv"][keep], -np.inf).max(1); E["fit"] = np.where(z["own_idx"][ki] >= 0, z["own"][keep][:, ki], np.nan)
    for kd in ("clean", "noisy"):
        rows = np.where(kind[keep] == kd)[0]; g = pd.Series(rows).groupby(rec[wi[keep[rows]]])
        for r, ix in g: ix = ix.to_numpy(); out.append(dict(what=kd, split=M.split[r], code=M.code[r], r=pool_sound({k: v[ix] for k, v in E.items()})))
    for n in np.where(kind[keep] == "noise")[0]: out.append(dict(what="noise", split=z["noise_split"][wj[keep[n]]], code="noise", r=pool_sound({k: v[[n]] for k, v in E.items()})))
    return out
def images():
    z = np.load(RAW / "image_emb.npz"); M = pd.read_csv(RAW / "image_manifest.csv"); e = image_evidence(z["emb"].astype(np.float32), brain("image")); here = PR.presence(e["emb"], z["det"][:, 0], brain("image")); out = []
    for n, (i, k, d) in enumerate(zip(z["idx"], z["kind"], z["det"][:, 0])):
        out.append(dict(id=str(M.gbif[i]), what=str(k), split=M.split[i], code=M.code[i], role=M.role[i], r=dict(found=bool(here[n] > PR.cuts()["present"]), animal=float(here[n]), outcome=pool_image(e["species"][[n]], e["strange"][[n]], [1.]))))
    return out
def finished(I):
    """Swap in what the finished photo pipeline said about each test photo, from outline to answer (tools/evaluate_whole.py). Blurred and blocked photos keep the shorter route: animal already outlined."""
    fs = sorted((RAW / "whole").glob("answers_*.npz"))
    if not fs: return I
    A = {}; [A.update({(i, d): dict(found=bool(f), animal=float(a), outcome=o) for i, d, f, o, a in zip(z["id"], z["damage"], z["found"], z["outcome"], z["animal"])}) for z in map(np.load, fs)]; out = []; lost = 0
    for x in I:
        if x["split"] in ("test", "stranger") and x["what"] in ("clean", "night"):
            r = A.get((x["id"], x["what"]))
            if r is None:
                if x["split"] == "stranger" and x["what"] == "night": out.append(x)          # never sent through; only the confidence check uses them
                else: lost += 1
                continue
            x = dict(x, r=r)
        out.append(x)
    print("finished pipeline used for", len(A), "photos; not available for", lost); return out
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
    def sharpen(L):   # confidence should match accuracy: fit one exponent per sense on calibration clips
        q = [(x["r"]["outcome"][:K] / x["r"]["outcome"][:K].sum(), KI[x["code"]]) for x in L if x["split"] == "cal" and x["code"] in KI and x["r"]["found"]]; q, y = np.log(np.clip(np.array([a for a, _ in q]), 1e-9, 1)), np.array([b for _, b in q]); f = lambda g: -(q * g - np.log(np.exp(q * g).sum(1, keepdims=True)))[np.arange(len(y)), y].mean(); return round(float(min(np.arange(.4, 4, .05), key=f)), 2)
    c = cuts_from_files(); c["sharp_sound"] = sharpen(S); c["sharp_photo"] = sharpen(I) if I else 1.
    for L, g in ((S, c["sharp_sound"]), (I, c["sharp_photo"])):
        for x in L:
            if "outcome" in x["r"]: o = x["r"]["outcome"]; x["r"]["outcome"] = PR.outcome(o[:K], o[K], g)
    # a name must beat every other possibility combined (0.5 at least)
    # choose the two decision cut-offs on calibration data: name a species only at 90%+ precision, and call at most 8% of known animals unfamiliar
    naming = .5     # lowest cut-off at which at most 1 in 10 pseudo-strangers would be given a name
    for f, g in (("sound", c["sharp_sound"]), ("image", c["sharp_photo"])):
        q = np.load(RAW / f"{f}_final.npz"); v = (1 - q["ps_strange"]) * np.clip(q["ps_top"], 1e-6, 1) ** (1 / g); h = q["ps_hidden"]; cut = float(np.quantile(v[h], .9)); print(f, "naming cut-off", round(cut, 3), "known kept", round(float((v[~h] > cut).mean()), 3)); naming = max(naming, min(cut, .75))
    cal = [x for x in S + I if x["split"] == "cal" and x["code"] in KI and x["r"]["found"]]; P = np.array([fuse([x["r"]["outcome"]], np.zeros(K))[0] for x in cal]); y = np.array([KI[x["code"]] for x in cal]); u = np.round(float(np.quantile(P[:, K], .92)), 3); s = P[:, :K].max(1); ok = P[:, :K].argmax(1) == y; kn = next((t for t in np.arange(.3, .9, .02) if ok[s >= t].mean() >= .9), .8); c["unfamiliar"], c["known"] = float(np.clip(u, .5, .8)), round(float(max(kn, .5, naming)), 2); c["shortlist"] = round(float(np.quantile(P[np.arange(len(y)), y], .1)), 4); (ROOT / "models/cuts.json").write_text(json.dumps(c, indent=1)); PR.cuts.cache_clear(); print("cuts", c); pick = lambda L, w, sp, f=lambda x: True: [x for x in L if x["what"] == w and x["split"] == sp and f(x)]
    if I:   # disagreement: the level that fewer than 1 in 20 same-species calibration pairs reach
        pr, *_ = pairs(S, I, "clean", "clean", "cal", KNOWN, 800); cl = [fuse([r["outcome"] for r in x["r"]], np.zeros(K))[1] for x in pr if all(r["found"] for r in x["r"])]; c["clash"] = round(float(np.quantile(cl, .95)), 3); print("clash cut", c["clash"]); (ROOT / "models/cuts.json").write_text(json.dumps(c, indent=1)); PR.cuts.cache_clear()
    I = finished(I)
    def shortlist(L):   # does the shortlist (every answer at least as likely as the limit that keeps 9 in 10 right ones in calibration) hold the truth, and how long is it?
        q = [(fuse([x["r"]["outcome"]], np.zeros(K))[0] >= c["shortlist"], KI.get(x["code"], K)) for x in L if x["r"]["found"]]; return dict(n=len(q), holds_the_truth=round(float(np.mean([a[k] for a, k in q])), 3), names_on_it=round(float(np.mean([a.sum() for a, _ in q])), 2))
    SL = {f"{n}, {w}": shortlist(pick(L, w, "test", lambda x: x["code"] in KI)) for n, L, ws in (("sound", S, ("clean", "noisy")), ("photo", I, ("clean", "night"))) for w in ws if L}; SL |= {f"{n}, never taught": shortlist(pick(L, "clean", "stranger", lambda x: x.get("role", "stranger") == "stranger")) for n, L in (("sound", S), ("photo", I)) if L}; print("shortlist", SL); (ROOT / "outputs/eval_shortlist.json").write_text(json.dumps(dict(limit=c["shortlist"], **SL), indent=1))
    for n, L, w, sp in [("sound: known species", S, "clean", "test"), ("sound: known species in rain, wind, engines", S, "noisy", "test"), ("sound: strangers", S, "clean", "stranger"), ("sound: no animal", S, "noise", "test")]: R[n] = table(pick(L, w, sp), n)
    if I:
        for w in ("clean", "night", "blur", "blocked"): R[f"photo: known species, {w}"] = table(pick(I, w, "test", lambda x: x["role"] == "known"), f"photo: known species, {w}")
        R["photo: strangers"] = table(pick(I, "clean", "stranger", lambda x: x["role"] == "stranger"), "photo: strangers"); R["photo: foreign animals on trail cameras"] = table(pick(I, "clean", "stranger", lambda x: x["role"] == "foreign"), "photo: foreign animals on trail cameras"); R["photo: empty trail-camera frames"] = table(pick(I, "clean", "test", lambda x: x["role"] == "empty"), "photo: empty trail-camera frames")
        for sw, iw, n in (("clean", "clean", "both, clean"), ("noisy", "night", "both, rain and night photo")):
            pr, cs, a, b = pairs(S, I, sw, iw, "test", KNOWN); R[f"{n}: fused"] = table(pr, f"{n}: fused"); R[f"{n}: sound alone"] = table([dict(code=x["code"], r=x["r"][0]) for x in pr], f"{n}: sound alone"); R[f"{n}: photo alone"] = table([dict(code=x["code"], r=x["r"][1]) for x in pr], f"{n}: photo alone")
        st = [c for c in INFO if c not in KI]; pr, *_ = pairs(S, I, "clean", "clean", "stranger", st, 600); R["both: strangers"] = table(pr, "both: strangers"); _, cs, a, b = pairs(S, I, "clean", "clean", "test", KNOWN, 1); cf = []
        for _ in range(600): c1, c2 = rng.choice(cs, 2, replace=False); cf.append(dict(code="conflict", r=(a[c1][rng.integers(len(a[c1]))]["r"], b[c2][rng.integers(len(b[c2]))]["r"])))
        R["sound and photo of different species"] = table(cf, "sound and photo of different species")
    q = [(judge(x["r"]), KI.get(x["code"], -1)) for x in S + I if x["split"] in ("test", "stranger") and x["code"] in INFO and x["r"]["found"]]; ns = sum(y < 0 for _, y in q) / max(sum(y >= 0 for _, y in q), 1); q = [(p[k], k == y, 1. if y >= 0 else 1 / ns) for (a, k, p), y in q if a == "known"]; a, b, w = (np.array(v, float) for v in zip(*q)); g = np.clip((a * 10).astype(int), 0, 9); R["confidence error when half of all animals are strangers"] = round(float(sum(w[g == i].sum() / w.sum() * abs(np.average(a[g == i], weights=w[g == i]) - np.average(b[g == i], weights=w[g == i])) for i in set(g))), 3); print("confidence error", R["confidence error when half of all animals are strangers"], "mean confidence", np.average(a, weights=w).round(3), "accuracy", np.average(b, weights=w).round(3))
    N = [("sound" if n < len(S) else "photo", x["what"], x["code"], *judge(x["r"])[:2]) for n, x in enumerate(S + I) if x["split"] in ("test", "stranger")]; pd.DataFrame([(a, b, c, st, KNOWN[k] if st == "known" else "") for a, b, c, st, k in N], columns=["sense", "what", "code", "status", "named"]).to_csv(ROOT / "outputs/named_test.csv", index=False)
    (ROOT / "outputs/eval_end_to_end.json").write_text(json.dumps(R, indent=1))
