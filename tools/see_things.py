"""Step 1 of the "is it an animal?" check: what each model sees in every photo. Saved every 25 photos, in random order, so it can be stopped, continued or used early.

    python tools/see_things.py          (or two halves at once: 0 2 and 1 2)"""
import json, random, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); from rollcall import image as img, things; from rollcall.heads import unit
k, n_ = map(int, sys.argv[1:3]) if len(sys.argv) > 2 else (0, 1); OUT = R / f"data/raw/coco/seen_{k}.npz"; J = [(str(R / f"data/raw/coco/img/{x['id']}.jpg"), x) for x in json.loads((R / "data/raw/coco/things.json").read_text())] + [(str(f), dict(id=f.stem, kind="empty" if f.parent.name == "empty" else "wild", main=f.parent.name, group="wild", animals=[], crowd=False)) for f in sorted((R / "data/samples/image").glob("*/*"))]; M, E = [], []; random.Random(4).shuffle(J); J.sort(key=lambda j: j[1]["kind"] not in ("wild", "empty")); J = J[k::n_]; done = set()          # the wildlife first: it matters most
if OUT.exists(): z = np.load(OUT); E, M = list(z["e"]), json.loads(str(z["m"]))
for f in (R / "data/raw/coco").glob("seen*.npz"): done |= {str(m["id"]) for m in json.loads(str(np.load(f)["m"]))}
J = [j for j in J if str(j[1]["id"]) not in done]
def save(): np.savez(OUT, e=np.stack(E), m=json.dumps(M))
t0 = time.time()
for n, (f, x) in enumerate(J, 1):
    if n % 25 == 0: save(); print(f"{n} of {len(J)}, {(time.time() - t0) / n:.2f} s each", flush=True)
    im, _, h = img.read(f)
    if im is None: continue
    W, H = im.size; md, best, other = img.detect(im); th = things.spot(im); reg = [("md", *b) for b in md]
    for t in [t for t in th if t[6] and t[4] > .2][:14]:
        if not reg or things.iou(t, [r[1:5] for r in reg]).max() < .5: reg.append(("th", *t[:4], 0.))
    ob = next((t for t in th if not t[6] and t[5] != "Person"), None); reg += [("obj", *ob[:4], 0.)] if ob else []; reg.append(("all", 0, 0, W, H, best)); e = img.embed([im if r[0] == "all" else img.crop(im, r[1:5]) for r in reg]); nz = lambda b: [b[0] / W, b[1] / H, b[2] / W, b[3] / H]
    for r, v in zip(reg, e): E.append(unit(v[None])[0].astype(np.float32)); M.append(dict(**{q: x[q] for q in ("id", "kind", "main", "group", "crowd", "animals")}, how=r[0], box=nz(r[1:5]), md=float(r[5]), best=best, people=other["people"], things=[[*nz(t), t[4], t[5], t[6]] for t in th[:25]]))
save(); print("done", len(M))
