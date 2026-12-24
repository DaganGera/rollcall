"""Answer in somebody else's words: score a recording or photo against any list of labels, offline.

    python -m rollcall.anylist --labels "tiger,Great Hornbill,Bos gaurus,noise" --folder test/ --out answers.csv
    python -m rollcall.anylist --train train/ --folder test/ --out answers.csv        train/ holds one folder of examples per label

Labels may be common names, scientific names, folder-style names (Asian_Koel) or loose words (hornbill, deer). The photo encoder reads the
label itself; the sound encoder scores nearly 15,000 species it was trained on. A label neither can interpret is reported, never guessed at.
"""
import argparse, csv, json, re, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import softmax
from . import sound as snd, image as img, words
from .heads import unit
from .predict import predict, plain, folder, perch_labels, brain, ROOT, KNOWN, SOUND_EXT, IMAGE_EXT, RENAMED
from .species import INFO
NOTHING = {"noise", "background", "empty", "none", "no animal", "nothing", "blank", "environment", "environmental noise", "silence", "ambient"}; STRANGE = {"unknown", "unfamiliar", "other", "novel", "unidentified", "new species", "unknown species", "ood"}

ALSO = {"indian elephant": "Elephas maximus", "elephant": "Elephas maximus", "spotted deer": "Axis axis", "axis deer": "Axis axis", "barking deer": "Muntiacus muntjak", "muntjac": "Muntiacus muntjak", "indian muntjac": "Muntiacus muntjak", "southern red muntjac": "Muntiacus muntjak", "indian bison": "Bos gaurus", "bison": "Bos gaurus", "wild dog": "Cuon alpinus", "indian wild dog": "Cuon alpinus", "asiatic wild dog": "Cuon alpinus", "peacock": "Pavo cristatus", "peafowl": "Pavo cristatus", "bengal tiger": "Panthera tigris", "indian leopard": "Panthera pardus", "panther": "Panthera pardus", "wild pig": "Sus scrofa", "boar": "Sus scrofa", "indian boar": "Sus scrofa", "sambar": "Rusa unicolor", "sambar deer": "Rusa unicolor", "tahr": "Nilgiritragus hylocrius", "malabar giant squirrel": "Ratufa indica", "giant squirrel": "Ratufa indica", "langur": "Semnopithecus johnii", "nilgiri langur": "Semnopithecus johnii", "koel": "Eudynamys scolopaceus", "sloth bear": "Melursus ursinus"}
LOOSE = {"deer": ["Axis axis", "Rusa unicolor", "Muntiacus muntjak", "Axis porcinus"], "monkey": ["Macaca radiata", "Macaca silenus", "Macaca mulatta", "Semnopithecus johnii", "Semnopithecus entellus", "Semnopithecus priam"], "primate": ["Macaca radiata", "Macaca silenus", "Macaca mulatta", "Semnopithecus johnii", "Semnopithecus entellus", "Semnopithecus priam"], "big cat": ["Panthera tigris", "Panthera pardus"], "wild cat": ["Panthera tigris", "Panthera pardus", "Felis chaus", "Prionailurus bengalensis"]}
CLASS = {"bird": "bird", "mammal": "mammal", "frog": "amphibian", "toad": "amphibian", "amphibian": "amphibian"}


def tidy(s): return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", re.sub(r"['’]s?\b", "", str(s).lower().replace("_", " ").replace("grey", "gray")))).strip().removeprefix("class ").removeprefix("label ").removeprefix("species ")


@lru_cache
def names():
    """Scientific name -> common name and embedding, for every species the encoders know; plus look-ups by tidy name and last word."""
    z = np.load(ROOT / "models/all_names.npz", allow_pickle=False); sci, com = z["names"].astype(str), z["common"].astype(str); by, last = {}, {}
    for i, (s, c) in enumerate(zip(sci, com)):
        by.setdefault(tidy(s), i)
        if c: by.setdefault(tidy(c), i); last.setdefault(tidy(c).split(" ")[-1], []).append(i)
    for k in INFO.values():
        i = by.get(tidy(k["sci"]))
        if i is not None: by.setdefault(tidy(k["common"]), i)
    for k, v in ALSO.items():
        if tidy(v) in by: by[k] = by[tidy(v)]
    b = brain("image"); here = {tidy(n): str(g) for n, g in zip(b["all_labels"], b["all_groups"])}; near = {i: here[tidy(s)] for i, s in enumerate(sci) if tidy(s) in here}          # species recorded in India
    last = {k: [i for i in v if i in near] or v for k, v in last.items()}                                                                                                  # a loose word means the local ones, if there are any
    for w, v in LOOSE.items(): last[w] = [by[tidy(s)] for s in v if tidy(s) in by]
    for w, g in CLASS.items(): last[w] = [i for i, x in near.items() if x == g]
    E = unit(z["emb"].astype(np.float32))
    for old, new in RENAMED.items():          # one animal, two scientific names: keep the new one, with what the encoder learned under the old one
        if tidy(old) in by and tidy(new) in by: i, j = by[tidy(old)], by[tidy(new)]; E[j] = E[i]; E[i] = 0; by[tidy(old)] = j
    return sci, com, E, by, last


@lru_cache
def perch_index(): return {l: i for i, l in enumerate(perch_labels())}


def resolve(label):
    """Label -> (kind, species rows). kind: species, group (a loose word covering several species), nothing, strange or words."""
    t = tidy(label); sci, com, _, by, last = names()
    if t in NOTHING: return "nothing", []
    if t in STRANGE: return "strange", []
    for q in (t, t[:-1] if t.endswith("s") else t, "indian " + t, "asian " + t, "common " + t):
        if q in by: return "species", [by[q]]
    q = last.get(t) or last.get(t[:-1] if t.endswith("s") else t)
    return ("group", q) if q else ("words", [])


class Labels:
    def __init__(self, labels):
        self.labels = [str(l).strip() for l in dict.fromkeys(labels) if str(l).strip()]; sci, com, E, _, _ = names(); self.kind, self.rows = zip(*[resolve(l) for l in self.labels]); self.real = np.array([k not in ("nothing", "strange") for k in self.kind]); own = words.encode([f"a photo of {re.sub('[_-]+', ' ', l).strip()}." for l in self.labels])
        self.text = [np.vstack([own[i][None], E[r]]) if k == "species" else own[i][None] if k == "words" else E[r] for i, (k, r) in enumerate(zip(self.kind, self.rows))]
        P = perch_index(); self.sound = [[P[sci[j]] for j in r if sci[j] in P] for r in self.rows]; self.head = None

    def photo(self, U):
        """Cosine-based log-odds per label for each photo embedding: the ways of writing a species are averaged, and a loose word scores as its best member."""
        s = np.stack([((U @ t.T).max(1) if k == "group" else (U @ t.T).mean(1)) if r else np.full(len(U), -9.) for t, r, k in zip(self.text, self.real, self.kind)], 1); return s * 100

    def hear(self, L):
        """The sound model's own score for each label; NaN where it has no such class."""
        return np.stack([L[:, i].max(1) if i else np.full(len(L), np.nan) for i in self.sound], 1)

    def score(self, o):
        """One observation (from predict) -> a probability for every label."""
        S, I = o.get("sound"), o.get("image"); n = len(self.labels); R = self.real; lp = np.zeros(n); used = []; C = cal(); out_of_list = []
        if not R.any(): R = np.ones(n, bool)
        for kind, r in (("photo", I), ("sound", S)):
            if not r or r.get("emb") is None or not len(r["emb"]): continue
            if not r["found"] and any(x and x["found"] for x in (S, I)): continue
            if kind == "photo": z = self.photo(r["emb"]).max(0) * C["photo_scale"]
            else:
                z = self.hear(r["logits"]).max(0) * C["sound_scale"]
                if np.isnan(z[R]).all():
                    if not (self.head and "sound" in self.head): continue          # neither a class of its own nor anything learned to go by
                    z = np.zeros(n)
            miss = np.isnan(z); z[miss & R] = np.nanmean(z[R]) if miss[R].any() else 0; z[~R] = -np.inf; p = softmax(z)
            own = np.array([KNOWN.index(CODE[sci]) if k == "species" and (sci := names()[0][rows[0]]) in CODE else -1 for k, rows in zip(self.kind, self.rows)]); h = own >= 0          # species our own heads were trained on
            if h.any() and r["found"]:
                q = np.where(h, r["outcome"][own], 0.); rest = p * ~h; q = q + (rest / rest.sum() * r["outcome"][-1] if rest.sum() > 0 else 0); p = .5 * p + .5 * q / max(q.sum(), 1e-9)
            if self.head and kind in self.head:
                W, b, seen = self.head[kind]; g = np.full(n, 0.); g[seen] = softmax((unit(r["emb"]) * 10 @ W + b).mean(0)); p = .35 * p + .65 * g
            lp += np.log(np.clip(p, 1e-6, 1)); used.append(kind)
            if kind == "photo": E = names()[2]; inside = np.unique(np.concatenate([np.asarray(r_, int) for r_ in self.rows] + [np.zeros(0, int)])); s = r["emb"] @ E.T; s[:, inside] = -9; own_ = np.stack([(r["emb"] @ t.T).max(1) for t, real in zip(self.text, self.real) if real], 1).max(1) if self.real.any() else -9; out_of_list.append(float((s.max(1) - own_).min()))
        p = softmax(np.where(R, lp, -np.inf)) if used else np.where(R, 1 / R.sum(), 0.)
        # labels such as "noise" and "unknown" take their share from the open-set verdict
        no = 1. if o["status"] == "unreadable" else o["probability"] if o["status"] == "noise" else .02; new = float(1 / (1 + np.exp(-C["out_scale"] * (max(out_of_list) - C["out_cut"])))) if out_of_list else o["unfamiliar_probability"]
        for names_, m in (("nothing", no), ("strange", new * (1 - no))):
            i = [k for k, x in enumerate(self.kind) if x == names_]
            if i: p = p * (1 - m); p[i] = m / len(i)
        # a listed everyday thing ("bottle", "person") that the general detector saw, in a photo with no animal
        if I and o["status"] == "noise":
            for t in I.get("things", []):
                i = [k for k, l in enumerate(self.labels) if tidy(l) in (t["name"], {"person": "human"}.get(t["name"])) and self.kind[k] != "strange"]
                if i and (o.get("thing") == t["name"] or p[i[0]] < t["p"] * .5): m = t["p"] if o.get("thing") == t["name"] else t["p"] * .5; p = p * (1 - m); p[i[0]] += m
        return p / p.sum(), used

    def learn(self, folder, most=40):
        """Fit a small classifier per sense on labelled examples (one folder per label), on top of the frozen encoders."""
        from sklearn.linear_model import LogisticRegression
        X = {"photo": ([], []), "sound": ([], [])}
        for k, l in enumerate(self.labels):
            d = next((d for d in Path(folder).iterdir() if d.is_dir() and d.name == l), None)
            for f in sorted(d.rglob("*"))[:most] if d else []:
                e = f.suffix.lower(); o = predict(sound=f) if e in SOUND_EXT else predict(image=f) if e in IMAGE_EXT else None; r = o and (o["sound"] or o["image"])
                if r and r.get("emb") is not None and len(r["emb"]): a, b = X["sound" if e in SOUND_EXT else "photo"]; a.append(unit(r["emb"].mean(0))); b.append(k)
        self.head = {}
        for s, (a, b) in X.items():
            if len(set(b)) > 1:
                m = LogisticRegression(C=3., max_iter=3000, class_weight="balanced").fit(np.stack(a) * 10, b); W, c = m.coef_.T, m.intercept_
                if len(m.classes_) == 2: W, c = np.hstack([-W, W]) / 2, np.r_[-c, c] / 2
                self.head[s] = (W, c, m.classes_)
        return {s: len(b) for s, (a, b) in X.items()}


CODE = {i["sci"]: c for c, i in INFO.items() if c in KNOWN}


@lru_cache
def cal():
    f = ROOT / "models/anylist.json"; return dict(photo_scale=.6, sound_scale=.8, out_scale=40., out_cut=.03) | (json.loads(f.read_text()) if f.exists() else {})


def split(text): return [x.strip().strip('"')[:120] for x in re.split(r"[\n,;|]+", str(text)) if x.strip().strip('"')][:2000]


def parse(text):
    """For the command line only: a list, or the path of a file holding one. The web server uses split, so a request can never name a local file."""
    p = Path(text) if len(str(text)) < 250 else None
    return split(p.read_text(encoding="utf-8-sig") if p and p.is_file() else text)


@lru_cache(8)
def ready(labels): return Labels(labels)


def answer(o, text):
    """The extra fields for an API reply, or an explanation of why there are none."""
    l = split(text)
    if not l: return {}
    try: L = ready(tuple(l)); p, used = L.score(o)
    except FileNotFoundError: return dict(label=None, label_note="Run python tools/get_models.py to fetch the text encoder")
    i = np.argsort(-p); return dict(label=L.labels[i[0]], label_probabilities={L.labels[j]: round(float(p[j]), 5) for j in i}, label_note="; ".join(f"{x} is not a species name we recognise, so it is read as plain words" for x, k in zip(L.labels, L.kind) if k == "words"))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("files", nargs="*"); a.add_argument("--labels"); a.add_argument("--train"); a.add_argument("--folder"); a.add_argument("--meta"); a.add_argument("--out"); a = a.parse_args()
    if not a.labels and not a.train: sys.exit("Give --labels or --train")
    L = Labels(parse(a.labels) if a.labels else sorted(d.name for d in Path(a.train).iterdir() if d.is_dir()))
    for l, k, s in zip(L.labels, L.kind, L.sound): print(f"{l}: {k}" + ("" if s or k in ("nothing", "strange") else " (photo only: the sound model has no such class)"), file=sys.stderr)
    if a.train: print("learned from", L.learn(a.train), file=sys.stderr)
    obs = folder(a.folder, a.meta, raw=True) if a.folder else [predict(**{("sound" if Path(f).suffix.lower() in SOUND_EXT else "image"): f}, name=Path(f).stem) for f in a.files]; rows = []
    for o in obs: p, used = L.score(o); i = np.argsort(-p); rows.append(dict(name=o["name"], label=L.labels[i[0]], probability=round(float(p[i[0]]), 4), second=L.labels[i[1]] if len(i) > 1 else "", second_probability=round(float(p[i[1]]), 4) if len(i) > 1 else 0, senses="+".join(used), status=o["status"], open_answer=o["answer"], **{f"p:{l}": round(float(v), 4) for l, v in zip(L.labels, p)}))
    if not rows: sys.exit("No recordings or photos were found")
    fh = open(a.out, "w", newline="", encoding="utf-8") if a.out else sys.stdout; w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__": main()
