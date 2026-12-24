"""Which species can be heard in the hills of the southern Western Ghats: one fixed list for naming calls by ear.

    python tools/build_local_sounds.py GEO_MODEL.onnx GEO_LABELS.txt BIRDNET_LABELS.txt

The photo name list misses species whose name has changed or that are seldom photographed (the white-bellied sholakili, the
grey-headed bulbul). BirdNET's own range model (Apache 2.0) knows them. It is asked about 18 places from 8.5 to 11.9 N in every
month, once. It knows few frogs, so Perch's species of the four frog genera that live only in or near these hills are added. The app then needs neither the range model nor a network. Written to models/local_sounds.npz."""
import sys; from pathlib import Path
import numpy as np, onnxruntime as ort
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); from rollcall.predict import RENAMED, brain, perch_labels
geo, gl, bl = sys.argv[1:4]; first = lambda f: [r.split("_")[0] for r in open(f, encoding="utf8").read().split("\n") if r]
X = np.array([(a, b, w) for a in (8.5, 9.5, 10.2, 11, 11.4, 11.9) for b in (76.2, 76.7, 77.2) for w in range(1, 49, 4)], np.float32)
here = ort.InferenceSession(geo).run(None, {"input": X})[0].max(0); fix = lambda n: RENAMED.get(n, n); range_ = {}
for n, p in zip(first(gl), here): range_[fix(n)] = max(range_.get(fix(n), 0), float(p))
def index(L): d = {}; [d.setdefault(fix(n), i) for i, n in enumerate(L)]; return d
P, B, photo = index(perch_labels()), index(first(bl)), {fix(n) for n in brain("image")["all_labels"].astype(str)}
FROGS = {"Raorchestes", "Nyctibatrachus", "Micrixalus", "Indirana"}
said = {fix(r.split("_")[0]): r.split("_")[1] for r in open(bl, encoding="utf8").read().split("\n") if "_" in r}
N = sorted(n for n in set(P) | set(B) if " " in n and n != "Homo sapiens" and (n in photo or range_.get(n, 0) > .02 or n.split()[0] in FROGS)); g = np.array([range_.get(n, np.nan) for n in N], np.float32)
np.savez_compressed(R / "models/local_sounds.npz", names=np.array(N), common=np.array([said.get(n, "") for n in N]), range=g, perch=np.array([P.get(n, -1) for n in N]), birdnet=np.array([B.get(n, -1) for n in N]))
print(len(N), "species;", sum(n not in photo for n in N), "missing from the photo list;", int(np.isnan(g).sum()), "unknown to the range model;", sum(n in P for n in N), "known to Perch,", sum(n in B for n in N), "to BirdNET")
