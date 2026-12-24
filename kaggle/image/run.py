"""Known species and the strangers that are never shown to any training step."""
# code, scientific name, common name, group, role
ROWS = """
nilgiri_laughingthrush|Montecincla cachinnans|Nilgiri laughingthrush|bird|known
nilgiri_flycatcher|Eumyias albicaudatus|Nilgiri flycatcher|bird|known
black_orange_flycatcher|Ficedula nigrorufa|Black-and-orange flycatcher|bird|known
red_whiskered_bulbul|Pycnonotus jocosus|Red-whiskered bulbul|bird|known
white_cheeked_barbet|Psilopogon viridis|White-cheeked barbet|bird|known
malabar_whistling_thrush|Myophonus horsfieldii|Malabar whistling thrush|bird|known
grey_junglefowl|Gallus sonneratii|Grey junglefowl|bird|known
indian_peafowl|Pavo cristatus|Indian peafowl|bird|known
racket_tailed_drongo|Dicrurus paradiseus|Greater racket-tailed drongo|bird|known
malabar_grey_hornbill|Ocyceros griseus|Malabar grey hornbill|bird|known
puff_throated_babbler|Pellorneum ruficeps|Puff-throated babbler|bird|known
indian_scimitar_babbler|Pomatorhinus horsfieldii|Indian scimitar babbler|bird|known
asian_koel|Eudynamys scolopaceus|Asian koel|bird|known
orange_minivet|Pericrocotus flammeus|Orange minivet|bird|known
crested_serpent_eagle|Spilornis cheela|Crested serpent eagle|bird|known
greenish_warbler|Phylloscopus trochiloides|Greenish warbler|bird|known
oriental_magpie_robin|Copsychus saularis|Oriental magpie-robin|bird|known
jungle_owlet|Glaucidium radiatum|Jungle owlet|bird|known
leopard|Panthera pardus|Leopard|mammal|known
tiger|Panthera tigris|Tiger|mammal|known
asian_elephant|Elephas maximus|Asian elephant|mammal|known
gaur|Bos gaurus|Gaur|mammal|known
sambar|Rusa unicolor|Sambar|mammal|known
chital|Axis axis|Chital|mammal|known
muntjac|Muntiacus muntjak|Indian muntjac|mammal|known
sloth_bear|Melursus ursinus|Sloth bear|mammal|known
bonnet_macaque|Macaca radiata|Bonnet macaque|mammal|known
malabar_giant_squirrel|Ratufa indica|Malabar giant squirrel|mammal|known
wild_boar|Sus scrofa|Wild boar|mammal|known
crested_porcupine|Hystrix indica|Indian crested porcupine|mammal|known
nilgiri_langur|Semnopithecus johnii|Nilgiri langur|mammal|known
wayanad_bush_frog|Pseudophilautus wynaadensis|Wayanad bush frog|amphibian|known
malabar_gliding_frog|Rhacophorus malabaricus|Malabar gliding frog|amphibian|known
common_toad|Duttaphrynus melanostictus|Common Asian toad|amphibian|known
common_tree_frog|Polypedates maculatus|Indian tree frog|amphibian|known
bicoloured_frog|Clinotarsus curtipes|Bicoloured frog|amphibian|known
fungoid_frog|Hydrophylax malabaricus|Fungoid frog|amphibian|known
bullfrog|Hoplobatrachus tigerinus|Indian bullfrog|amphibian|known
nilgiri_sholakili|Sholicola major|Nilgiri sholakili|bird|stranger
malabar_trogon|Harpactes fasciatus|Malabar trogon|bird|stranger
great_hornbill|Buceros bicornis|Great hornbill|bird|stranger
indian_pitta|Pitta brachyura|Indian pitta|bird|stranger
dhole|Cuon alpinus|Dhole|mammal|stranger
lion_tailed_macaque|Macaca silenus|Lion-tailed macaque|mammal|stranger
nilgiri_tahr|Nilgiritragus hylocrius|Nilgiri tahr|mammal|stranger
star_eyed_bush_frog|Raorchestes signatus|Star-eyed bush frog|amphibian|stranger
glandular_bush_frog|Raorchestes glandulosus|Glandular bush frog|amphibian|stranger
ornate_narrow_mouthed_frog|Microhyla ornata|Ornate narrow-mouthed frog|amphibian|stranger
"""
SPECIES = [dict(zip(("code", "sci", "common", "group", "role"), r.split("|"))) for r in ROWS.strip().splitlines()]
import csv, hashlib, io, json, os, random, re, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, requests
T0 = time.time(); OUT = Path("/kaggle/working"); TMP = Path("/tmp/media"); TMP.mkdir(exist_ok=True, parents=True)
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
def split_of(who):  # recorder-disjoint split, fixed before any training
    v = int(hashlib.md5(("rollcall" + str(who)).encode()).hexdigest(), 16) % 100
    return "train" if v < 60 else "cal" if v < 80 else "test"
S = requests.Session(); S.headers["User-Agent"] = "biodiversity-research-fetch/1.0"
S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=48))
def api(url, **p):
    for k in range(7):
        try:
            r = S.get(url, params=p, timeout=40)
            if r.status_code == 200: return r.json()
        except requests.RequestException: pass
        time.sleep(1.5 * 2 ** k * random.uniform(.7, 1.3))
    return {"results": [], "facets": []}
def listing(kind, cap):
    MT = {"image": "StillImage", "sound": "Sound"}[kind]
    def rows(sp):
        key = api("https://api.gbif.org/v1/species/match", name=sp["sci"]).get("usageKey"); out, seen = [], set()
        for country in ("IN", None):
            for off in ((0, 300) if country else (0,)):
                p = dict(taxonKey=key, mediaType=MT, limit=300, offset=off)
                if country: p["country"] = country
                for o in api("https://api.gbif.org/v1/occurrence/search", **p)["results"]:
                    for m in o.get("media", []):
                        u = m.get("identifier") or ""; lic = m.get("license") or o.get("license") or ""
                        if m.get("type") != MT or u in seen or not u.startswith("http") or ("creativecommons" not in lic and "CC" not in lic): continue
                        if kind == "image" and "inaturalist-open-data" not in u: continue
                        seen.add(u); out.append(dict(code=sp["code"], role=sp["role"], group=sp["group"], url=u, licence=lic, by=o.get("recordedBy", "") or m.get("rightsHolder", "") or str(o["key"]),
                            lat=o.get("decimalLatitude"), lon=o.get("decimalLongitude"), elev=o.get("elevation"), when=o.get("eventDate", ""), country=o.get("countryCode", ""), gbif=o["key"])); break
            if len(out) >= cap: break
        random.Random(0).shuffle(out); per, keep, ids = {}, [], set()
        for lim in (4, 12, 999):
            for i, r in enumerate(out):
                if i not in ids and per.get(r["by"], 0) < lim and len(keep) < cap: ids.add(i); keep.append(r); per[r["by"]] = per.get(r["by"], 0) + 1
        for r in keep: r["split"] = split_of(r["by"]) if r["role"] == "known" else "stranger"
        return keep
    allr = []
    with ThreadPoolExecutor(4) as ex:
        for sp, r in zip(SPECIES, ex.map(rows, SPECIES)): log(sp["code"], len(r)); allr += r
    return allr
def fetch(r, kind):
    u = r["url"].replace("/original.", "/medium.") if kind == "image" else r["url"]
    f = TMP / f"{kind}_{r['gbif']}"; r["path"] = str(f)
    for k in range(3):
        try:
            q = S.get(u, timeout=60)
            if q.status_code == 200 and len(q.content) > 2000: f.write_bytes(q.content); return r
            if q.status_code in (403, 404): return None
        except requests.RequestException: pass
        time.sleep(3 * (k + 1))
def save_manifest(rows, name):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, [k for k in rows[0] if k != "path"], extrasaction="ignore"); w.writeheader(); w.writerows(rows)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "ultralytics", "onnx", "onnxruntime", "onnxscript"], check=False)
import torch, open_clip
from PIL import Image, ImageFilter, ImageEnhance
log("gpu", torch.cuda.get_device_name(0))
rows = listing("image", 150); log("listed", len(rows))
with ThreadPoolExecutor(32) as ex: rows = [r for r in ex.map(lambda r: fetch(r, "image"), rows) if r]
log("downloaded", len(rows))
# real camera-trap frames: empties, plus animals that are foreign to the Nilgiris
try:
    z = zipfile.ZipFile(io.BytesIO(S.get("https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip", timeout=120).content))
    J = json.load(z.open([n for n in z.namelist() if n.endswith(".json")][0])); cat = {c["id"]: c["name"] for c in J["categories"]}; lab = {a["image_id"]: cat[a["category_id"]] for a in J["annotations"]}
    by = {}
    for im in J["images"]: by.setdefault(lab.get(im["id"]), {}).setdefault(im["location"], []).append(im["file_name"])
    log("cct classes", {k: sum(map(len, v.values())) for k, v in by.items()}); rng = random.Random(3); cct = []
    want = {"empty": 700, "coyote": 60, "raccoon": 60, "opossum": 60, "bobcat": 60, "skunk": 60, "deer": 60, "rabbit": 60}
    for k, n in want.items():
        pool = []; locs = {l: rng.sample(f, len(f)) for l, f in by.get(k, {}).items()}
        while len(pool) < n and any(locs.values()):
            for l in list(locs):
                if locs[l] and len(pool) < n: pool.append((l, locs[l].pop()))
        cct += [dict(code="empty" if k == "empty" else "cct_" + k, role="empty" if k == "empty" else "foreign", group="none" if k == "empty" else "mammal", url=f, licence="CDLA-permissive (LILA CCT)", by=f"cct_loc{l}", gbif="cct_" + Path(f).stem, split=split_of(f"cct_loc{l}") if k == "empty" else "stranger") for l, f in pool]
    def cg(r):
        for base in ("https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/", "https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images/"):
            try:
                q = S.get(base + r["url"], timeout=60)
                if q.status_code == 200:
                    im = Image.open(io.BytesIO(q.content)).convert("RGB"); im.thumbnail((1024, 1024)); f = TMP / r["gbif"]; im.save(f, "JPEG", quality=88); r["path"] = str(f); r["url"] = base + r["url"]; return r
            except Exception: pass
    with ThreadPoolExecutor(24) as ex: got = [r for r in ex.map(cg, cct) if r]
    log("cct ok", len(got), "of", len(cct)); rows += got
except Exception as e: log("CCT FAILED", repr(e))
def degrade(im, kind, rng):
    if kind == "clean": return im
    if kind == "blur": return im.filter(ImageFilter.GaussianBlur(max(im.size) / 500 * rng.uniform(2.5, 6)))
    a = np.asarray(im).astype(np.float32)
    if kind == "night":
        g = a.mean(2); g = (g - g.min()) / (np.ptp(g) + 1e-6); g = g ** rng.uniform(1.2, 2) * rng.uniform(60, 130); h, w = g.shape; yy, xx = np.mgrid[:h, :w]
        g = g * np.clip(1.25 - ((yy / h - .5) ** 2 + (xx / w - .5) ** 2) * 2.2, .1, 1.2) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(6, 16), g.shape); a = np.repeat(g[..., None], 3, 2)
    if kind == "blocked":
        h, w, _ = a.shape; r = np.random.default_rng(rng.randrange(1 << 30))
        for _ in range(rng.randint(3, 6)):
            x = r.integers(0, w); wd = int(w * r.uniform(.05, .14)); sl = r.uniform(-.5, .5); c = np.array([40, 60, 25]) * r.uniform(.5, 1.6)
            for y in range(h):
                x0 = int(x + sl * y); a[y, max(0, x0):max(0, min(w, x0 + wd))] = c + r.normal(0, 8, 3)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
from ultralytics import YOLO
(TMP / "md.pt").write_bytes(S.get("https://zenodo.org/records/15398270/files/MDV6-yolov9-c.pt?download=1", timeout=300).content); det = YOLO(str(TMP / "md.pt")); log("detector classes", det.names)
model, _, pre = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2"); model = model.cuda().eval(); tok = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2"); log("bioclip ready", pre)
def crop(im, b):
    x0, y0, x1, y1 = b; s = max(x1 - x0, y1 - y0) * 1.15; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; W, H = im.size
    return im.crop((int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(W, cx + s / 2)), int(min(H, cy + s / 2))))
E_, D_, idx, kinds = [], [], [], []
def run(batch):
    ims = [b[2] for b in batch]; res = det.predict(ims, imgsz=640, conf=.01, verbose=False, device=0); cr = []
    for im, r in zip(ims, res):
        b = r.boxes; a = b.cls.cpu().numpy() == 0; cf = b.conf.cpu().numpy()[a]; xy = b.xyxy.cpu().numpy()[a]
        top = cf.argmax() if len(cf) else -1; c = float(cf[top]) if len(cf) else 0.; D_.append([c, float((cf > .3).sum())] + (list(xy[top] / np.array([*im.size, *im.size])) if len(cf) else [0, 0, 1, 1]))
        cr.append(crop(im, xy[top]) if c > .15 else im)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): e = model.encode_image(torch.stack([pre(c) for c in cr]).cuda(), normalize=True)
    E_.append(e.float().cpu().numpy())
def load(a):
    i, k = a
    try: return i, k, degrade(Image.open(rows[i]["path"]).convert("RGB"), k, random.Random(i * 7 + len(k)))
    except Exception: return None
jobs = [(i, k) for i in range(len(rows)) for k in ("clean", "night", "blur", "blocked")]
with ThreadPoolExecutor(4) as ex:
    for s in range(0, len(jobs), 64):
        b = [x for x in ex.map(load, jobs[s:s + 64]) if x]
        if b: run(b); idx += [x[0] for x in b]; kinds += [x[1] for x in b]
        if s % 3200 == 0: log("embedded", s, "/", len(jobs))
np.savez_compressed(OUT / "image_emb.npz", emb=np.concatenate(E_).astype(np.float16), det=np.array(D_, np.float32), idx=np.array(idx), kind=np.array(kinds)); save_manifest(rows, "image_manifest.csv"); log("embeddings saved")
# names for the "outside my list" suggestion: Indian mammals, birds, amphibians and reptiles
names = [s["sci"] for s in SPECIES]; cls = [s["group"] for s in SPECIES]
for g, k, n in (("bird", 212, 700), ("mammal", 359, 250), ("amphibian", 131, 250), ("reptile", 11592253, 200)):
    for f in api("https://api.gbif.org/v1/occurrence/search", country="IN", taxonKey=k, facet="scientificName", facetLimit=n, limit=0).get("facets", []):
        for c in f["counts"]:
            q = c["name"].split()
            if len(q) > 1 and q[1].isalpha() and q[1].islower() and " ".join(q[:2]) not in names: names.append(" ".join(q[:2])); cls.append(g)
with torch.no_grad(): te = np.concatenate([model.encode_text(tok([f"a photo of {n}." for n in names[i:i + 256]]).cuda(), normalize=True).float().cpu().numpy() for i in range(0, len(names), 256)])
np.savez_compressed(OUT / "image_names.npz", names=np.array(names), group=np.array(cls), emb=te.astype(np.float16)); log("names", len(names))
with zipfile.ZipFile(OUT / "image_samples.zip", "w") as z:
    c = {}
    for r in rows:
        if r["split"] in ("test", "stranger") and c.get(r["code"], 0) < (25 if r["code"] == "empty" else 6): z.write(r["path"], f"{r['code']}/{r['gbif']}.jpg"); c[r["code"]] = c.get(r["code"], 0) + 1
class V(torch.nn.Module):
    def __init__(s, v): super().__init__(); s.v = v
    def forward(s, x): return torch.nn.functional.normalize(s.v(x), dim=-1)
try:
    v = V(model.visual.float().cpu()).eval(); x = torch.randn(1, 3, 224, 224)
    torch.onnx.export(v, x, "/tmp/bc.onnx", input_names=["image"], output_names=["emb"], dynamic_axes={"image": {0: "n"}, "emb": {0: "n"}}, opset_version=17, dynamo=False)
    from onnxruntime.quantization import quantize_dynamic, QuantType; import onnxruntime as ort
    quantize_dynamic("/tmp/bc.onnx", str(OUT / "bioclip2_int8.onnx"), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"], per_channel=True)
    q = ort.InferenceSession(str(OUT / "bioclip2_int8.onnx")); t = torch.stack([pre(Image.open(r["path"]).convert("RGB")) for r in rows[::max(1, len(rows) // 32)][:32]])
    with torch.no_grad(): a = v(t).numpy()
    b = q.run(None, {"image": t.numpy()})[0]; log("int8 cosine mean/min", (a * b).sum(1).mean(), (a * b).sum(1).min(), "MB", os.path.getsize(OUT / "bioclip2_int8.onnx") / 1e6)
except Exception as e: log("EXPORT FAILED", repr(e))
log("done")
