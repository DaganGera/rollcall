"""One observation in, one honest answer out.

    python -m rollcall.predict file.wav photo.jpg --elevation 1800 --hour 7        one observation as JSON
    python -m rollcall.predict --folder incoming/ --out answers.csv                 a whole folder, one row per observation

Every input gets one of: known, unfamiliar, ambiguous, noise, unreadable. Bad input never raises.
"""
import argparse, base64, csv, io, json, sys, traceback
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit, softmax
from . import second_ear, sound as snd, image as img, teach, things
from .heads import unit, knn_novelty, conformal_p
from .leftover import listen
from .notes import note as field_note, improved, write as rules
from .species import KNOWN, INFO, FAMILY, ecology

ROOT = Path(__file__).parents[1]; K = len(KNOWN); SOUND_EXT = {".wav", ".mp3", ".mpga", ".mp2", ".mpeg", ".oga", ".caf", ".wv", ".mka", ".ogg", ".flac", ".m4a", ".aac", ".opus", ".wma", ".aiff", ".aif", ".mp4", ".3gp", ".amr", ".webm"}; IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".jfif"}
FAMS = sorted({INFO[c]["family"] for c in KNOWN}); GROUPS = ["bird", "mammal", "amphibian"]; FM = np.array([[INFO[c]["family"] == f for f in FAMS] for c in KNOWN], float); GM = np.array([[INFO[c]["group"] == g for g in GROUPS] for c in KNOWN], float)


@lru_cache
def brain(kind):
    z = np.load(ROOT / f"models/{kind}_brain.npz", allow_pickle=False); return {k: z[k] for k in z.files}


@lru_cache
def cuts(): return json.loads((ROOT / "models/cuts.json").read_text())


@lru_cache
def perch_labels(): return (ROOT / "models/perch_labels.txt").read_text().strip().splitlines()[1:]


RENAMED = {"Hemitragus hylocrius": "Nilgiritragus hylocrius", "Myiomela major": "Sholicola major", "Brachypteryx major": "Sholicola major", "Bos frontalis": "Bos gaurus"}     # old scientific names the encoders still use, and the gaur's domestic form, which is the same animal in a photo
CAPITAL = {"nilgiri", "malabar", "wayanad", "himalayan", "eurasian", "travancore", "bengal", "ceylon", "sri", "lanka", "india", "deccan", "ghats", "coorg", "kerala"}


LEAD = 9.          # the score at which a name from Perch is a strong match (tools/eval_leads.py)


@lru_cache
def common_names():
    z = np.load(ROOT / "models/all_names.npz"); q = things.other_life(); h = second_ear.local(); C = dict(zip(q["names"], q["common"])) | dict(zip(z["names"].astype(str), z["common"].astype(str))) | {i["sci"]: i["common"] for i in INFO.values()}
    return C | {n: c for n, c in zip(h["names"].astype(str), h["common"].astype(str)) if c and not C.get(n)}


def spoken(sci):
    """A species name as people say it: 'Nilgiri tahr', 'great hornbill'. The scientific name when there is no other."""
    c = common_names().get(sci) or ""; return " ".join(w if w.lower() in CAPITAL or w.endswith(("ian", "'s", "ese")) else w.lower() for w in c.split()) or sci


def lead(S, I):
    """The best name for an animal that is not on the list, from the 1,278 species that could occur here, for photo and sound alike. Only strong matches: tools/eval_leads.py sets the cut for photos, tools/tune_second_ear.py for sound."""
    known = {i["sci"] for i in INFO.values() if i["role"] == "known"}; out = []
    if I and I.get("found") and I.get("lead") and I["lead"] not in known: out.append((I["lead_p"] > .5, I["lead"], I["lead_p"], "photo"))
    if S and S.get("found") and S.get("guess") and " " in S["guess"] and S["guess"] not in known: out.append((S["guess_fit"] > S["guess_cut"], S["guess"], S["guess_fit"], "sound"))
    return next(((n, w) for ok, n, p, w in out if ok), None)


def signals(P, E, bank, extra=None):
    """The signals that give a stranger away. Used identically in calibration and in live prediction."""
    s = np.sort(P, 1); f = [1 - s[:, -1], s[:, -2] - s[:, -1], -(P * np.log(P + 1e-9)).sum(1), knn_novelty(E, bank, 1), knn_novelty(E, bank, 8)]
    return np.stack(f + (extra or []), 1).astype(np.float64)


def rival(U, names, known):
    """Does the name of some species outside the list fit the photo better than every name on it?"""
    s = U @ names.T; return s[:, ~known].max(1) - s[:, known].max(1)


def strangeness(F, B): return expit(((F - B["nov_mu"]) / B["nov_sd"]) @ B["nov_w"] + B["nov_b"])


def sound_evidence(E, C, L, B):
    """Embeddings, cells and Perch's own species scores -> probabilities per window. Shared by training, tests and live use."""
    U = unit(E); X = unit(U + float(B["alpha"]) * (unit(U @ B["D"]) - U)) * 20; Z = X @ B["W"] + B["b"]; S = expit(Z[:, :K] * B["ba"] + L * B["bl"] + B["bs"]); A = expit(Z[:, K]); O = listen(C, S, B["cW"], B["cb"])
    N = strangeness(signals(S / np.maximum(S.sum(1, keepdims=True), 1e-6), U, B["bank"], [O["amount"]]), B); return dict(animal=A, species=S, strange=N, left=O["left"], amount=O["amount"])


def image_evidence(E, B):
    U = unit(E); Z = U @ B["names"].T; X = np.hstack([U * 20, Z * 20]) if B["zs"] else (unit(U @ B["D"]) if B["den"] else U) * 20; P = softmax((X @ B["W"] + B["b"]) / float(B["T"]), 1); return dict(species=P, strange=strangeness(signals(P, U, B["bank"], [rival(U, B["all_names"].astype(np.float32), B["listed"])]), B), emb=U)


def presence(U, det, B):
    """Is there an animal at all? The box detector was built for large ground animals and misses frogs and small birds, so it is one clue here, not the gatekeeper."""
    return expit(old_presence(U, det, B))


def likeness(U, e, B):
    """How much a region is like any animal at all: its best known species, how strange it is, and how close it comes to the nearest animal name and the nearest plant name."""
    lg = lambda p: np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995))); return np.stack([lg(e["species"].max(1)) * .5, lg(e["strange"]) * .5, *things.kinds(U, B)], 1)


def old_presence(U, det, B): d = np.clip(np.asarray(det, float), .005, .995); return U @ B["pW"] * 10 + np.log(d / (1 - d)) * B["pd"] + B["pb"]


def outcome(species, strange, sharp=1.):
    """One opinion over every known species plus 'none of them'. sharp corrects over- or under-confidence (fitted on calibration data)."""
    p = np.clip(np.asarray(species, float), 1e-7, None) ** sharp; p = p / p.sum(); return np.r_[p * (1 - strange), strange]


def fuse(outs, eco):
    """Product of evidence over a common prior. A sense that found nothing is left out: silence is not evidence of absence."""
    prior = np.r_[np.full(K, .5 / K), .5]; lp = np.log(prior)
    for o in outs: lp = lp + .85 * (np.log(np.clip(o, 1e-5, 1)) - np.log(prior))
    p = softmax(lp + np.r_[eco, 0.]); clash = 0.
    if len(outs) == 2: clash = float(1 - np.sqrt(outs[0] * outs[1]).sum())
    return p, clash


@lru_cache
def neighbours():
    """Which of Perch's 14,795 labels are species that could occur in these hills but are not on our list: the only names worth suggesting.
    Without this a call from the Nilgiris could be answered with a North American bird. The place list is the one the photo names use."""
    ours = {INFO[c]["sci"] for c in KNOWN}; here = set(brain("image")["all_labels"].astype(str)); return np.array([RENAMED.get(n, n) in here and RENAMED.get(n, n) not in ours for n in perch_labels()])


@lru_cache
def ours_in_perch(): ours = {INFO[c]["sci"] for c in KNOWN}; return np.array([RENAMED.get(n, n) in ours for n in perch_labels()])


def pool_sound(E, floor=0.):
    """Windows of one recording -> one opinion. Windows without an animal have no vote. floor: how unfamiliar it is at least, when a second listener (second_ear) names a species never taught."""
    A = E["animal"]; live = A > cuts()["animal"]
    if not live.any(): return dict(found=False, animal=float(A.max()))
    i = np.where(live)[0]; S = E["species"][i]; best = int(i[np.argmax(A[i] * np.maximum(S.max(1), E["strange"][i]))]); top = S.max(0); nov = float(np.average(E["strange"][i], weights=A[i] ** 4)); amt = float(E["amount"][i].max()); worst = int(i[np.argmax(E["amount"][i])]); nov = max(nov, floor); hid = amt > cuts()["leftover"] and E["left"][worst].sum() >= 4; gap = -np.inf
    if "rival" in E:          # a call that fits a species never taught clearly better than the one we would name is at best an even bet, as with photos (doubt)
        f = float(E["fit"][i, int(top.argmax())].max()); fit = float(E["rival"][i].max()); gap = fit - f if np.isfinite(f) and fit > LEAD else gap; nov = max(nov, .5) if gap > cuts().get("rival_sound", np.inf) else nov
    return dict(found=True, animal=float(A.max()), outcome=outcome(S.mean(0) + top, nov, cuts()["sharp_sound"]), strange=nov, heard=[KNOWN[k] for k in np.argsort(-top) if top[k] > cuts()["also"]][:4], best=worst if hid else best, left_amount=amt, hidden=bool(hid), rival_gap=round(gap, 2) if np.isfinite(gap) else None)


def pool_image(species, strange, weight):
    w = np.asarray(weight, float) ** 2; return np.average([outcome(p, s, cuts()["sharp_photo"]) for p, s in zip(species, strange)], axis=0, weights=w)


def jury(x, st, A, k=2):
    """The windows that decide the verdict: the k liveliest that do not overlap, as in calibration. A quieter window may sit only if it is clearly an animal.
    Pooling every overlapping window instead waters the answer down."""
    if len(st) == 1: return np.array([0])
    z = np.pad(x, (0, max(0, snd.WIN - len(x)))); order = np.argsort(-snd.liveliness(z, (st * snd.SR).round().astype(int))); pick = []
    for i in order:
        if len(pick) < k and all(abs(st[i] - st[j]) >= 5 for j in pick): pick.append(i)
    if (A[pick] > cuts()["animal"]).any(): return np.array(pick)
    sure = np.where(A > .9)[0]; return sure[np.argsort(-A[sure])[:1]] if len(sure) else np.array(pick)


def _wav(x): b = io.BytesIO(); import soundfile as sf; sf.write(b, x / (np.abs(x).max() + 1e-6) * .8, snd.SR, format="WAV", subtype="PCM_16"); return "data:audio/wav;base64," + base64.b64encode(b.getvalue()).decode()


def _jpg(im): im = im.copy(); im.thumbnail((900, 900)); b = io.BytesIO(); im.save(b, "JPEG", quality=85); return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def calls(E, st):
    """Who calls when: every five-second window judged on its own, neighbours joined. A species off the list is given only where it clearly fits better."""
    c, out = cuts(), []; far = [n for n, k in zip(perch_labels(), neighbours()) if k]
    for t, a, s, r, f, w in zip(st, E["animal"], E["species"], E["rival"], E["fit"], E["who"]):
        if a <= c["animal"]: continue
        k = int(s.argmax()); gap = r - f[k] if np.isfinite(f[k]) else -np.inf; off = r > LEAD and (gap > c.get("rival_sound", np.inf) or s[k] <= c["also"])
        for n, p in [(RENAMED.get(far[w], far[w]), None)] if off else [(INFO[KNOWN[j]]["sci"], float(s[j])) for j in np.flatnonzero(s > c["also"])]:
            e = next((e for e in out if e["scientific"] == n and t <= e["end"]), None)
            if e: e["end"] = float(t) + 5; e["probability"] = p and round(max(p, e["probability"]), 3)
            else: out.append(dict(start=float(t), end=float(t) + 5, scientific=n, probability=p and round(p, 3), on_list=not off))
    return out


def hear(src, media=False):
    x, notes = snd.read(src)
    if x is None: return None, notes
    st, w = snd.windows(x); r = snd.perch(w); B = brain("sound"); C = (r["cells"].reshape(len(w), 64, -1) - B["pmean"]) @ B["pcomp"].T; own = r["logits"][:, B["perch_idx"]]; E = sound_evidence(r["emb"], C, own * B["perch_ok"], B); G = np.where(neighbours(), r["logits"], -np.inf); N = r["logits"][:, neighbours()]; E.update(who=N.argmax(1), rival=G.max(1), fit=np.where(B["perch_ok"] > 0, own, np.nan))
    pick = jury(x, st, E["animal"]); raw = dict(emb=unit(r["emb"][pick]), logits=r["logits"][pick]); names = second_ear.name(r["logits"], x) if (E["animal"][pick] > cuts()["animal"]).any() else []; ours = {INFO[c]["sci"] for c in KNOWN}; said, veto = second_ear.cuts(); off = next(((n, q) for n, q in names if n not in ours), (None, 0.))
    out = pool_sound({k: v[pick] for k, v in E.items()}, .5 if off[1] > veto else 0.)
    if out["found"]: out["emb"] = unit(r["emb"][pick]); w8 = E["animal"][pick]; out["taught"] = {n: float(np.average(v, weights=w8 ** 4)) for n, v in teach.recall("sound", out["emb"], unit(B["bank"].astype(np.float32))).items()}; out["best"] = int(pick[out["best"]]); loud = E["species"][E["animal"] > cuts()["animal"]].max(0); out["heard"] = [KNOWN[k] for k in np.argsort(-loud) if loud[k] > cuts()["also"]][:4]; out["guess"], out["guess_fit"] = names[0]; out["guess_cut"] = said; out["names"] = names; out["windows"] = len(w); out["best_guess_off"], out["off_fit"] = off
    out.update(raw); A = E["animal"]; out["calls"] = calls(E, st)
    j = int(out.get("best", np.argmax(A))); out["start"] = float(st[j])
    if media:
        sp = r["spec"][j]; lo, hi = np.percentile(sp, [5, 99.7]); out["spectrogram"] = (np.clip((sp - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(int)[::2].tolist(); out["audio"] = {"the recording": _wav(w[j])}
        if out["found"] and out["hidden"]: m = E["left"][j].reshape(16, 4); out["leftover"] = dict(cells=m.astype(int).tolist()); out["audio"]["only the unexplained part"] = _wav(snd.keep_cells(w[j], m))
    return out, notes


def doubt(U, strange, B):
    """A photo that clearly fits the name of a species never taught cannot be sure of a taught one. It becomes at least an even bet that the animal is a stranger, and a clear sound can still settle it.
    The limit is set on calibration photos of known species, where it costs fewer than 3 in 100 of the right names (tools/tune_rival.py)."""
    s = np.array(strange, float); ours = {INFO[c]["sci"] for c in KNOWN}
    for i, u in enumerate(U):
        n, p, _ = things.nearest(u, B)
        if p > cuts().get("rival", 1.) and RENAMED.get(n, n) not in ours: s[i] = max(s[i], .5)
    return s


KIND = {"bird": "Bird", "mammal": "Mammal", "amphibian": "Frog or toad"}


def label(A, near, each, runners=None):
    """What to write on each animal in a photo. A taught species keeps its name; any other gets its closest name when that name wins clearly (right 86 times in 100, tools/eval_leads.py), and otherwise its kind.
    An animal that is less clear takes the name of a clear one beside it when that name is among its own first five (runners): troops and herds stay together.
    status and p are untouched: the name is a best match, not an identification."""
    taught = {i["sci"] for i in INFO.values() if i["role"] == "known"}; near = [(RENAMED.get(n, n), q, kin) for n, q, kin in near]; clear = {n for (n, q, _), a in zip(near, A) if a["status"] != "known" and q > .5 and n not in taught}
    for a, (n, q, kin), o, more in zip(A, near, each, runners or [[]] * len(A)):
        if a["status"] == "known": continue
        if q <= .5 and n not in clear: n = next((m for m in (RENAMED.get(m, m) for m in more) if m in clear), n)
        g = o[:K] @ GM; g = GROUPS[int(g.argmax())] if g.max() > .6 * max(o[:K].sum(), 1e-9) else None
        if n in clear: a["label"] = spoken(n)[0].upper() + spoken(n)[1:]; a["match"] = round(float(q), 3) if q > .5 else None; a["closest"] = n
        else: a["label"] = kin.capitalize() if kin in ("insect", "spider", "reptile") else KIND.get(g, "Animal")


def heading(o):
    """The answer in as few words as it can be said, with the best name first. `answer` keeps the full, careful sentence."""
    an = lambda n: f"{'an' if n[0].lower() in 'aeiou' else 'a'} {n}"; I = o["image"] if o["image"] and o["image"].get("animals") else None; L = (o.get("lead") or {}).get("name")
    if o.get("several") and I:
        names = list(dict.fromkeys(INFO[c]["common"] for c in o["several"] if c in INFO)); more = list(dict.fromkeys(a["label"] for a in I["animals"] if a["status"] != "known" and a.get("closest")))
        rest = sum(a["status"] == "unfamiliar" and not a.get("closest") for a in I["animals"]) if "unfamiliar" in o["several"] else 0; names += [n for n in more if n not in names] if "unfamiliar" in o["several"] else []
        names += ["one more animal" if rest == 1 else f"{rest} more animals"] if rest else []; return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
    if o["status"] == "unfamiliar" and L: return L[0].upper() + L[1:]
    if o["status"] == "unfamiliar": g = o.get("group"); return f"Most like the {FAMILY.get(o['family'], o['family'])}" if o.get("family") else f"{an(g).capitalize()}, species unclear" if g else "An animal, species unclear"
    if o["status"] == "ambiguous" and I and not (o["sound"] and o["sound"].get("found")) and not any(a["status"] == "known" for a in I["animals"]):
        c = max(((a, b[4]) for a, b in zip(I["animals"], I["boxes"]) if a.get("match")), key=lambda x: x[1], default=(None,))[0]       # the animal seen best, as for every other answer
        if c: return f"Perhaps {an(spoken(c['closest']))}"
    return o["answer"].replace(", which I was never taught", "")


def weigh(reg, E, best, th, frame, W=1., H=1., wit=None):
    """Everything seen in one photo -> what is in it. The live system and tools/evaluate_whole.py both call this, so the test measures what is deployed.
    reg: regions from things.regions; E: their embeddings; best: the wildlife detector's best score; th: everyday things; frame(): the embedding of the whole photo."""
    B, F = brain("image"), things.fit(); whole = False
    def look(X, md, w):
        e = image_evidence(X, B); u = e["emb"]; p = things.animal(u, old_presence(u, md, B), md, w, likeness(u, e, B)); top = np.array([outcome(a, s, cuts()["sharp_photo"])[:K].max() for a, s in zip(e["species"], e["strange"])])
        return e, np.where(top > things.SURE, np.maximum(p, top), p)          # a clear known species is never argued away
    if reg: e, here = look(E, [r[4] for r in reg], (wit or [things.witness(r[:4], th) for r in reg])[:len(reg)]); ok = here > F["cut"]
    if not reg or not ok.any():        # nothing outlined is an animal: judge the whole frame, but ask for more
        e2, h2 = look(frame(), [best], [wit[-1] if wit else things.witness(None, th)]); need = F["cut"] if not reg else F["cut_all"]
        if not reg or h2[0] > need: e, here, ok, whole = e2, h2, h2 > need, True
    nz = lambda b: (b[0] / W, b[1] / H, b[2] / W, b[3] / H); out = dict(found=bool(ok.any()), whole=whole and bool(ok.any()), animal=float(here.max()), boxes=[], animals=[], emb=e["emb"], things=[dict(name=t[5].split("/")[0].strip().lower(), p=round(t[4], 3), box=[round(v, 4) for v in nz(t)]) for t in th if not t[6] and t[4] > .4][:6])
    if not out["found"]:
        out["thing"] = things.scenery(th) if out["animal"] < F["cut"] * .35 else None          # only call it a thing when an animal is very unlikely
        g, sci, q = things.growing(e2["emb"][0], B)
        if g and (not out["thing"] or "plant" in out["thing"] or out["thing"] in things.LEAFY): out.update(thing=g, grows=sci if q > .5 else None)
        return out
    if whole: reg = [(0, 0, W, H, max(best, .05), max(best, .05))]
    else: reg = [r for r, k in zip(reg, ok) if k]; e = {k: v[ok] for k, v in e.items()}
    e = dict(e, strange=doubt(e["emb"], e["strange"], B)); w = np.array([max(r[5], .05) for r in reg]); each = [outcome(p, s, cuts()["sharp_photo"]) for p, s in zip(e["species"], e["strange"])]; name = []; keep = []
    for j in np.argsort(-w):           # the same animal outlined twice counts once
        if not any(things.inside(reg[j], reg[m]) > .7 and (each[j].argmax() == each[m].argmax() or each[j].max() < .7) for m in keep): keep.append(int(j))
    clear = [j for j in keep if each[j].max() >= .5]; keep = clear or keep      # a box that fits nothing well is usually ground, as long as something else is clear
    keep.sort(); reg, w, each, e = [reg[j] for j in keep], w[keep], [each[j] for j in keep], {k: v[keep] for k, v in e.items()}
    for r, o in zip(reg, each):
        st, k = decide(o, 0.); dog = next((t for t in th if t[6] and t[4] > .5 and things.iou(r, [t]).max() > .5), None); name.append(KNOWN[k] if st == "known" else None); out["animals"].append(dict(name=INFO[KNOWN[k]]["common"] if st == "known" else "Not sure" if st == "ambiguous" else "Unfamiliar", label=INFO[KNOWN[k]]["common"], match=None, status=st, code=KNOWN[k] if st == "known" else None, p=round(float(o[k] if st != "unfamiliar" else o[K]), 4), looks=dog[5].lower() if dog else None, box=[round(v, 4) for v in nz(r)]))
    label(out["animals"], [things.nearest(u, B) for u in e["emb"]], each, [things.ranked(u, B) for u in e["emb"]])
    # several species in one photo: each keeps its own name, and the main answer is the one seen best
    sure = {c: float(sum(v * o[KNOWN.index(c)] for v, n, o in zip(w, name, each) if n == c)) for c in {n for n in name if n}}; top = max(sure, key=sure.get) if sure else None; sure = {c: v for c, v in sure.items() if c == top or any(n == c and r[4] > .5 for n, r in zip(name, reg))}          # a second species needs a clear outline of its own, or leaves become birds
    odd = [o[K] > .7 for o in each]; main = max(sure, key=sure.get) if len(sure) + any(odd) > 1 and sure else None; out["strangers"] = int(sum(odd)) if main else 0; keep = np.array([n == main for n in name]) if main else np.ones(len(reg), bool); out["several"] = sorted(sure, key=lambda c: -sure[c]) if len(sure) > 1 else []
    i = int(np.argmax(w * keep)); o = pool_image(e["species"][keep], e["strange"][keep], w[keep]); out.update(outcome=o, strange=float(e["strange"][i]), boxes=[(*nz(r), round(float(r[5]), 3)) for r in reg], count=len(reg), seen=sorted(sure)); out["looks"] = out["animals"][i]["looks"]
    out["emb"] = e["emb"]; out["taught"] = {n: float(v.max()) for n, v in teach.recall("photo", e["emb"], B["bank"].astype(np.float32)).items()}
    if o[K] > .4: out["lead"], out["lead_p"], out["kin"] = things.nearest(e["emb"][i], B); out["lead"] = RENAMED.get(out["lead"], out["lead"])
    return out


def see(src, media=False):
    im, notes, h = img.read(src)
    if im is None: return None, notes
    md, best, other = img.detect(im); th = things.spot(im); reg = things.regions(md, th); W, H = im.size
    out = weigh(reg, img.embed([img.crop(im, r[:4]) for r in reg]) if reg else None, best, th, lambda: img.embed([im]), W, H)
    out.update(health=h, print=np.asarray(im.convert("L").resize((64, 64)), np.float32), **other)
    if out.pop("whole"): notes = notes + ["no clear outline, so the whole frame was used"]
    if media: out["preview"] = _jpg(im)
    return out, notes


def decide(p, clash):
    c = cuts(); s = p[:K]; k = int(s.argmax()); fam = s @ FM; grp = s @ GM
    if p[K] >= c["unfamiliar"]: return "unfamiliar", k
    if s[k] >= c["known"] and not (clash > c["clash"] and s[k] < .9): return "known", k
    return "ambiguous", k


def predict(sound=None, image=None, elevation=None, hour=None, habitat=None, media=False, name=""):
    """The full answer for one observation, with a field note that has passed the evidence check."""
    o = _predict(sound, image, elevation, hour, habitat, media, name); o["note"] = field_note(o); o["note_by_adaption"] = improved(o)
    if o.get("thing") or o.get("several"): o["note"], o["note_by_adaption"] = rules(o), False       # cases the approved wording was never written for
    if "unfamiliar" in (o.get("several") or []): o["note"] = rules(dict(o, answer=INFO[o["species"]]["common"]))       # the percentage is for the main animal; the others are listed after it
    o["heading"] = heading(o)
    if o["status"] == "known" and o["image"] and len(A := o["image"].get("animals") or []) == 1 and A[0]["status"] != "known" and not A[0].get("closest"): A[0]["label"] = o["heading"]       # one animal, named by sound and photo together
    return o


def _predict(sound=None, image=None, elevation=None, hour=None, habitat=None, media=False, name=""):
    notes, S, I = [], None, None; elevation, hour = num(elevation), num(hour); habitat = str(habitat).strip().lower() or None if habitat else None
    if elevation is not None and not -50 <= elevation <= 9000: notes.append(f"Elevation {elevation:g} m is impossible and was ignored"); elevation = None
    if hour is not None and not 0 <= hour <= 24: notes.append(f"Hour {hour:g} is impossible and was ignored"); hour = None
    if habitat and habitat not in {h for i in INFO.values() for h in i["habitat"]}: notes.append(f"Habitat '{habitat[:40]}' is not one I know and was ignored"); habitat = None
    for src, fn, w in ((sound, hear, "Recording"), (image, see, "Photo")):
        if src is None: continue
        try: r, n = fn(src, media)
        except Exception as e: r, n = None, [f"could not be analysed ({type(e).__name__})"]; traceback.print_exc(file=sys.stderr)
        notes += [f"{w}: {x}" for x in n]
        if w == "Photo": I = r
        else: S = r
    base = dict(name=name, status="unreadable", answer="There is nothing usable in this observation", species=None, scientific=None, best_guess=None, probability=0., unfamiliar_probability=0., group=None, family=None, candidates=[], shortlist=[], conflict=0., because=[], would_overturn=["A new recording or photo from the same place"], notes=notes, sound=S, image=I, priority=0)
    if S is None and I is None: return base
    outs = [(n, r["outcome"]) for n, r in (("sound", S), ("photo", I)) if r and r["found"]]
    if not outs:
        a = max(r["animal"] for r in (S, I) if r); why = [x for x in ("No part of the recording sounds like an animal" if S else "", "No animal stands out in the photo" if I else "") if x]
        what = I.get("thing") if I else None; ans = "A person, not wildlife" if what == "person" else f"Not an animal: a {what}" + (f", probably {spoken(I['grows'])}" if I.get("grows") else "") if what in ("plant", "fungus") else f"Not an animal: this looks like {'an' if what[0] in 'aeiou' else 'a'} {what}" if what else "No animal here, only background"
        if I and I.get("people") and what != "person": why.append("A person is in the photo")
        if I and len({t["name"] for t in I.get("things", [])}) > 1: why.append("In view: " + ", ".join(dict.fromkeys(t["name"] for t in I["things"])))
        base.update(status="noise", answer=ans, thing=what, probability=round(1 - a, 4), because=why, would_overturn=["A louder or closer signal; faint animals can still be missed"]); return base
    eco, why = zip(*[ecology(c, elevation, hour, habitat) for c in KNOWN]); p, clash = fuse([o for _, o in outs], np.array(eco)); status, k = decide(p, clash); code = KNOWN[k]; info = INFO[code]; s = p[:K]; alone, _ = fuse([o for _, o in outs], np.zeros(K)); top = np.argsort(-s)[:4]; fam = s @ FM / max(s.sum(), 1e-9); grp = s @ GM / max(s.sum(), 1e-9); f, g = FAMS[int(fam.argmax())], GROUPS[int(grp.argmax())]
    votes = {n: (KNOWN[int(o[:K].argmax())], float(o[:K].max()), float(o[K])) for n, o in outs}; because, flip = [], []
    for n, (c, q, u) in votes.items(): because.append(f"The {n} alone says {INFO[c]['common']} ({q:.0%})" if q > u else f"The {n} alone matches no known species ({u:.0%} unfamiliar)")
    if len(votes) == 2:
        a, b = votes.values()
        if clash > cuts()["clash"]: because.append("Sound and photo disagree, so confidence was cut; they may show two different animals")
        elif a[0] == b[0]: because.append("Sound and photo agree independently")
    elif S and I: because.append(f"The {'photo' if S['found'] else 'recording'} shows no animal; that is not counted against the other evidence")
    if S and S["found"] and S["hidden"]: because.append("After removing the recognised species and the background, animal sound is still left over" + (": a second, unrecognised animal may be calling" if status == "known" else ""))
    if S and len(S.get("heard", [])) > 1: because.append("Overlapping voices: " + ", ".join(INFO[c]["common"] for c in S["heard"]))
    if I and I.get("count", 0) > 1:
        c = {}; [c.update({a["label"]: c.get(a["label"], 0) + 1}) for a in I["animals"]]; because.append(f"{I['count']} animals in the photo: " + ", ".join(f"{n} {k}" for k, n in c.items()))
    if why[k]: because.append("Unusual for this place or time: " + "; ".join(why[k]))
    elif status == "known" and (elevation is not None or habitat): because.append("Elevation, time and habitat all fit")
    # the evidence that would change the answer, found by actually removing it
    if len(outs) == 2:
        for n, _ in outs:
            q, c2 = fuse([o for m, o in outs if m != n], np.array(eco)); st, kk = decide(q, 0.)
            if (st, kk if st == "known" else 0) != (status, k if status == "known" else 0): flip.append(f"Without the {n} the answer becomes: " + (INFO[KNOWN[kk]]["common"] if st == "known" else st))
        if not flip: flip.append("Nothing in hand: removing either the sound or the photo leaves the answer unchanged")
    if status == "known":
        r = KNOWN[int(np.argsort(-s)[1])]; flip.append(f"A clear view or call of {INFO[r]['common']}, the closest alternative ({s[KNOWN.index(r)]:.0%})")
        ans = info["common"]; more = [c for c in (I or {}).get("several", []) if c != code]          # a faint second voice is listed as evidence, not in the answer
        if more and code in I["several"]: names = [ans] + [INFO[c]["common"] for c in more[:3]]; ans = ", ".join(names[:-1]) + " and " + names[-1]; base["several"] = [code] + more[:3]
        if n := (I or {}).get("strangers", 0): ans += f", and {n} unfamiliar animals" if n > 1 else ", and an unfamiliar animal"; base["several"] = base.get("several", [code]) + ["unfamiliar"]
    elif status == "unfamiliar":
        lvl = f"most like the {FAMILY.get(f, f)}" if fam.max() > cuts()["family"] else f"probably {'an' if g == 'amphibian' else 'a'} {g}" if grp.max() > cuts()["group"] else "of uncertain kind"; kin = (I or {}).get("kin") if not S or not S.get("found") else None; lvl = f"probably {'an' if kin[0] in 'aeiou' else 'a'} {kin}" if kin in ("insect", "spider", "reptile") else lvl; L = lead(S, I); pet = (I or {}).get("looks") if not S or not S.get("found") else None; nm = spoken(L[0]) if L else pet if pet in things.TAME else None; ans = f"Probably {'an' if nm[0].lower() in 'aeiou' else 'a'} {nm}, which I was never taught" if nm else f"An animal I do not know, {lvl}"; base["lead"] = dict(name=nm, scientific=L[0] if L else None, by=L[1] if L else "photo") if nm else None; flip.append(f"A confirmed match to {info['common']}, the nearest known species"); flip.append("A specialist's identification, which would add it to the register")
        if S and S["found"] and S.get("guess") and S["guess"] not in {i["sci"] for i in INFO.values() if i["role"] == "known"} and "_" not in S["guess"] and " " in S["guess"]: because.append(f"Outside the known list, the closest name is {S['guess']} (a lead, not an identification)")
        if I and I.get("looks"): because.append(f"To a general photo detector it looks like a {I['looks']}")
        if I and I.get("lead"):
            nm = I["lead"]
            if nm not in {i["sci"] for i in INFO.values() if i["role"] == "known"} and not any(nm in b for b in because): because.append(f"Outside the known list, the photo looks closest to {nm} (a lead, not an identification)")
    elif len(votes) == 2 and clash > cuts()["clash"] and all(q > .5 for _, q, _ in votes.values()): ans = f"Perhaps two animals: {INFO[votes['sound'][0]]['common']} by sound, {INFO[votes['photo'][0]]['common']} by photo"; flip.append("A second recording or photo; one more look usually settles it")
    elif S and S.get("best_guess_off") and not (I and I["found"]) and (S["off_fit"] > S["guess_cut"] or (S.get("rival_gap") or 0) > cuts().get("rival_sound", np.inf)):          # a species off the list fits the call better: say which, claim neither
        o = spoken(S["best_guess_off"]); ans = f"Probably {'an' if o[0].lower() in 'aeiou' else 'a'} {o}, which I was never taught; {info['common']} fits less well"; because.append(f"Outside the known list, the closest name is {S['best_guess_off']} (a lead, not an identification)"); flip.append(f"A clear view or call of {info['common']}, the closest species on the list")
    else: a, b = [INFO[KNOWN[i]]["common"] for i in top[:2]]; ans = f"Possibly {a} or {b}, but not clearly either"; flip.append("A second recording or photo; one more look usually settles it")
    new = taught_name([r for r in (S, I) if r and r["found"]], s[k])
    odd = min(1., -min(eco[k], 0) / 1.6); hid = float(bool(S and S["found"] and S["hidden"])); pr = 100 * min(1, .6 * p[K] + .2 * clash + .2 * odd + .2 * hid)
    keep = [i for i in np.argsort(-p) if p[i] >= cuts().get("shortlist", 1.)] or [int(p.argmax())]; base["shortlist"] = [INFO[KNOWN[i]]["common"] if i < K else "none of the known species" for i in keep]
    base.update(status=status, answer=ans, species=code if status == "known" else None, scientific=info["sci"] if status == "known" else None, best_guess=info["sci"], probability=round(float(s[k] if status == "known" else p[K] if status == "unfamiliar" else s[k]), 4), unfamiliar_probability=round(float(p[K]), 4), group=I["kin"] if status == "unfamiliar" and not (S and S["found"]) and I and I.get("kin") in ("insect", "spider", "reptile") else g if grp.max() > cuts()["group"] else None, family=f if fam.max() > cuts()["family"] else None,
        candidates=[dict(code=KNOWN[i], name=INFO[KNOWN[i]]["common"], scientific=INFO[KNOWN[i]]["sci"], p=round(float(s[i]), 4)) for i in top] + [dict(code="unfamiliar", name="None of the known species", scientific="", p=round(float(p[K]), 4))], conflict=round(clash, 4), because=because, would_overturn=flip, priority=int(round(pr)))
    if new:
        n, q, m = new; base["candidates"] = [dict(c, p=round(c["p"] * (1 - q), 4)) for c in base["candidates"]] + [dict(code="taught", name=n, scientific="", p=round(q, 4))]; base["conflict"] = round(clash, 4)
        if q > .5: base.update(status="known", answer=n, species=n, scientific=None, best_guess=n, probability=round(q, 4), unfamiliar_probability=round(float(p[K]) * (1 - q), 4), family=None, taught=True, because=[f"It matches the {m} example{'s' if m > 1 else ''} of {n} you taught, more closely than any known species ({q:.0%})"] + because, would_overturn=[f"Forgetting {n}: the answer would become \"{ans}\"", "A specialist's identification of the examples it was taught from"], priority=int(round(pr / 2)))
    base["candidates"].sort(key=lambda c: -c["p"]); return base


def taught_name(R, top):
    """Best taught species over the senses that have examples of it: (name, probability, number of examples)."""
    T = teach.load(); q = {}
    for r in R:
        for n, v in r.get("taught", {}).items(): q.setdefault(n, []).append(v)
    if not q: return None
    for n in q:       # a sense without examples can only say how unfamiliar the animal looks to it
        for r in R:
            if n not in r.get("taught", {}): q[n].append(float(np.clip(r["outcome"][K], .1, .6)))
    lo = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))); f = {n: float(expit(np.sum(lo(np.array(v))))) for n, v in q.items()}; n = max(f, key=f.get); return n, f[n], sum(map(len, T[n].values()))


def plain(o):
    if isinstance(o, dict): return {k: plain(v) for k, v in o.items() if k not in ("emb", "logits", "print")}
    if isinstance(o, (list, tuple, set)): return [plain(v) for v in o]
    if isinstance(o, np.ndarray): return np.round(o, 5).tolist()
    if isinstance(o, np.generic): return o.item()
    return o


FIELDS = ["name", "status", "answer", "species", "scientific", "best_guess", "probability", "unfamiliar_probability", "group", "family", "conflict", "priority", "pattern", "duplicate_of", "shortlist"]


def arranged(obs):
    """A batch of raw observations with the recurring patterns and copies marked, ready to be written out."""
    from .patterns import arrange
    obs = list(obs); marks, pats = arrange(obs); return [plain(o) | m for o, m in zip(obs, marks)], pats


def folder(path, meta=None, raw=False):
    """Files that share a name stem (dawn_12.wav, dawn_12.jpg) are one observation. A metadata CSV may add elevation, hour, habitat by name."""
    obs, info = {}, {}
    for f in sorted(Path(path).rglob("*")):
        k = "sound" if f.suffix.lower() in SOUND_EXT else "image" if f.suffix.lower() in IMAGE_EXT else None
        if f.is_file() and k: key = str(f.relative_to(path).with_suffix("")); key = key if k not in obs.get(key, {}) else str(f.relative_to(path)); obs.setdefault(key, {})[k] = f
    other = [f.name for f in Path(path).rglob("*") if f.is_file() and not f.name.startswith(".") and f.suffix.lower() not in SOUND_EXT | IMAGE_EXT | {".csv", ".json", ".txt", ".md"}]
    if other: print(f"{len(other)} files are neither a sound nor a photo I can open and were skipped: " + ", ".join(sorted(other)[:5]), file=sys.stderr)
    if meta:
        for r in csv.DictReader(open(meta, encoding="utf-8-sig")):
            r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items() if not isinstance(v, list)}; n = next((r[k] for k in ("name", "id", "file", "filename") if r.get(k)), ""); info[str(Path(n).with_suffix("")) if Path(n).suffix.lower() in SOUND_EXT | IMAGE_EXT else n] = {k: num(r.get(k)) for k in ("elevation", "hour")} | {"habitat": r.get("habitat") or None}
    for n, o in obs.items(): r = predict(**o, **info.get(n, {}), name=n); yield r if raw else plain(r)


def num(v):
    try: v = float(v); return v if np.isfinite(v) else None
    except (TypeError, ValueError): return None


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("files", nargs="*"); a.add_argument("--folder"); a.add_argument("--meta"); a.add_argument("--out"); a.add_argument("--elevation", type=float); a.add_argument("--hour", type=float); a.add_argument("--habitat"); a = a.parse_args()
    if a.folder: rows, pats = arranged(folder(a.folder, a.meta, raw=True))
    else: s = next((f for f in a.files if Path(f).suffix.lower() in SOUND_EXT), None); i = next((f for f in a.files if Path(f).suffix.lower() in IMAGE_EXT), None); rows = [plain(predict(s, i, a.elevation, a.hour, a.habitat, name=Path(s or i or "").stem))]
    if a.out and a.out.endswith(".csv"):
        with open(a.out, "w", newline="") as fh: w = csv.DictWriter(fh, FIELDS + ["because", "note"], extrasaction="ignore"); w.writeheader(); [w.writerow({**r, "because": "; ".join(r["because"]), "shortlist": "; ".join(r["shortlist"])}) for r in rows]
        print(f"{len(rows)} observations written to {a.out}")
        heard = [dict(name=r["name"], **c) for r in rows for c in ((r.get("sound") or {}).get("calls") or [])]
        if heard:
            f = Path(a.out).with_name(Path(a.out).stem + "_calls.csv")
            with open(f, "w", newline="") as fh: w = csv.DictWriter(fh, ["name", "start", "end", "scientific", "common", "probability", "on_list"]); w.writeheader(); w.writerows([dict(name=h["name"], start=h["start"], end=h["end"], scientific=h["scientific"], common=spoken(h["scientific"]), probability=h["probability"], on_list=h["on_list"]) for h in heard])
            print(f"{len(heard)} timed calls written to {f}")
        if a.folder and pats: f = Path(a.out).with_name(Path(a.out).stem + "_patterns.json"); f.write_text(json.dumps(pats, indent=1, ensure_ascii=False)); print(f"{len(pats)} recurring patterns among the unfamiliar ones written to {f}")
    else:
        t = json.dumps(rows if a.folder else rows[0], indent=1, ensure_ascii=False)
        if a.out: Path(a.out).write_text(t)
        else: print(t)


if __name__ == "__main__": main()
