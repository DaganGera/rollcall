# The whole photo pipeline, exactly as the live system runs it, over every held-out photo plus things that are not Nilgiri animals at all.
# Saves what each model saw in every region; tools/train_things.py fits the check on one part and tools/evaluate_whole.py tests on the other.
import base64, csv, hashlib, io, json, os, random, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime", "soxr", "soundfile"], check=False)
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
R = Path("/tmp/rc"); R.mkdir(exist_ok=True); zipfile.ZipFile(io.BytesIO(base64.b64decode(PACK))).extractall(R); sys.path.insert(0, str(R)); OUT = Path("/kaggle/working"); IMG = Path("/tmp/img"); IMG.mkdir(exist_ok=True)
import numpy as np, requests
from PIL import Image
S = requests.Session(); S.headers["User-Agent"] = "biodiversity-research-fetch/1.0"; S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=40))
for n, u in {"megadetector_v6.onnx": "https://zenodo.org/records/15398270/files/MDV6-yolov9-c.onnx?download=1", "things_dfine_s.onnx": "https://huggingface.co/onnx-community/dfine_s_obj365-ONNX/resolve/main/onnx/model.onnx", "bioclip2_night_int8.onnx": "https://github.com/DaganGera/rollcall/releases/download/models-v1/bioclip2_night_int8.onnx"}.items():
    for k in range(5):
        try:
            with S.get(u, stream=True, timeout=90) as r: r.raise_for_status(); (R / "models" / n).write_bytes(r.content)
            break
        except Exception as e: log("retry", n, repr(e)[:120]); time.sleep(5 + 10 * k)
    log(n, (R / "models" / n).stat().st_size)
from rollcall import image as img, things, stress
from rollcall.heads import unit
J = []
for r in csv.DictReader(open(R / "photos.csv")):
    base = dict(id=r["gbif"], main=r["code"], role=r["role"], split=r["split"], url=r["url"].replace("/original.", "/medium."), kind={"known": "wild", "stranger": "wild", "foreign": "wild", "empty": "empty"}[r["role"]])
    J.append(dict(base, how_="clean"))
    if r["split"] == "test": J.append(dict(base, how_="night"))
    if r["split"] in ("cal", "train") and int(hashlib.md5(r["gbif"].encode()).hexdigest(), 16) % 2: J.append(dict(base, how_="dusk"))
for x in json.loads((R / "coco.json").read_text()): J.append(dict(x, id=f"coco{x['id']}", role="coco", split="", url=f"http://images.cocodataset.org/val2017/{x['id']:012d}.jpg", how_="clean"))
X = [dict(x, how_="clean") for x in json.loads((R / "extra.json").read_text())]          # insects, spiders, reptiles, plants, fungi: tools/fetch_extra.py
J += X; J.sort(key=lambda j: hashlib.md5((str(j["id"]) + j["how_"]).encode()).hexdigest()); log("all jobs", len(J)); J = [j for j in J if int(hashlib.md5(str(j["id"]).encode()).hexdigest(), 16) % SHARDS == SHARD]; log("mine", len(J))
def fetch(j):
    f = IMG / hashlib.md5(j["url"].encode()).hexdigest()
    for k in range(4):
        if f.exists(): return
        try:
            q = S.get(j["url"], timeout=60)
            if q.status_code == 200 and len(q.content) > 1500: t = f.with_suffix(f".{os.getpid()}{id(j)}"); t.write_bytes(q.content); t.rename(f)
        except Exception: pass
        time.sleep(.5 + k)
with ThreadPoolExecutor(24) as ex: list(ex.map(fetch, J))
log("fetched", len(list(IMG.glob("*"))))
def dusk(raw):          # a different damage from the one in the test: grey, dim, shot noise, a little motion
    im = Image.open(io.BytesIO(raw)).convert("L"); im.thumbnail((1024, 1024)); g = np.asarray(im, np.float32) / 255; r = np.random.default_rng(len(raw)); d = int(r.integers(1, 5)); g = np.mean([np.roll(g, k, 1) for k in range(d)], 0); g = r.poisson(np.clip(g ** r.uniform(1, 1.8), 0, 1) * r.uniform(25, 90)) / 90 * r.uniform(.7, 1.6); b = io.BytesIO(); Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8)).convert("RGB").save(b, "JPEG", quality=85); return b.getvalue()
M, E = [], []; bad = 0
def save(): np.savez(OUT / f"whole_{SHARD}.npz", e=np.stack(E).astype(np.float16), m=json.dumps(M))
t1 = time.time()
for n, j in enumerate(J, 1):
    if n % 100 == 0: log(n, "of", len(J), f"{(time.time() - t1) / n:.2f} s each", "unreadable", bad)
    if n % 200 == 0: save()
    f = IMG / hashlib.md5(j["url"].encode()).hexdigest()
    if not f.exists(): bad += 1; continue
    try:
        raw = f.read_bytes(); raw = stress.image(raw, ["night"]) if j["how_"] == "night" else dusk(raw) if j["how_"] == "dusk" else raw; im, notes, h = img.read(raw)
        if im is None: bad += 1; continue
        W, H = im.size; md, best, other = img.detect(im); th = things.spot(im); reg = [("reg", *r) for r in things.regions(md, th)] + [("all", 0, 0, W, H, best, best)]; e = np.concatenate([img.embed([im if r[0] == "all" else img.crop(im, r[1:5]) for r in reg[a:a + 4]]) for a in range(0, len(reg), 4)])
    except Exception as x: bad += 1; log("failed", j["id"], repr(x)[:160]); continue
    nz = lambda b: [round(b[0] / W, 4), round(b[1] / H, 4), round(b[2] / W, 4), round(b[3] / H, 4)]; T = [[*nz(t), round(t[4], 4), t[5], t[6]] for t in th[:25]]; W_ = [things.witness(None if r[0] == "all" else r[1:5], th) for r in reg]
    for k, (r, v) in enumerate(zip(reg, e)): E.append(unit(v[None])[0].astype(np.float32)); M.append(dict(p=n, id=str(j["id"]), kind=j["kind"], main=j["main"], role=j["role"], split=j["split"], by=j.get("by", ""), group=j.get("group", j["kind"]), crowd=j.get("crowd", False), animals=j.get("animals", []), damage=j["how_"], how=r[0], box=nz(r[1:5]), md=float(r[5]), weight=float(r[6]), wit=[round(float(q), 4) for q in W_[k]], things=T if r[0] == "all" else []))
save(); log("done", len(M), "regions", "unreadable", bad)
