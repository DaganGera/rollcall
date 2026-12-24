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
# Self-supervised night school: the encoder learns, without labels, to describe a damaged photo as it describes the clean one.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "onnx", "onnxruntime", "onnxscript"], check=False)
import torch, open_clip, copy, math
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageDraw
from torch.utils.data import Dataset, DataLoader
NG = torch.cuda.device_count(); log("gpus", NG, torch.cuda.get_device_name(0)); torch.backends.cudnn.benchmark = True
IN = next(Path("/kaggle/input").rglob("image_emb.npz")).parent; old = np.load(IN / "image_emb.npz"); rows = list(csv.DictReader(open(IN / "image_manifest.csv"))); log("rows", len(rows), {k: old[k].shape for k in old.files})
def get(r):
    f = TMP / ("p" + r["gbif"].replace("/", "_")); r["path"] = str(f)
    for k in range(4):
        try:
            q = S.get(r["url"].replace("/original.", "/medium."), timeout=60)
            if q.status_code == 200 and len(q.content) > 2000:
                im = Image.open(io.BytesIO(q.content)).convert("RGB")
                if r["gbif"].startswith("cct_"): im.thumbnail((1024, 1024)); im.save(f, "JPEG", quality=88)
                else: f.write_bytes(q.content)
                return True
        except Exception: pass
        time.sleep(1 + k)
    return False
with ThreadPoolExecutor(32) as ex: have = np.array(list(ex.map(get, rows)))
log("have", int(have.sum()), "of", len(rows))
# unlabelled wildlife photos from India: no hidden species, and only photographers from the training side of the split
hidden = {s["sci"] for s in SPECIES if s["role"] == "stranger"} | {"Bos gaurus x", "Sholicola albiventris", "Hemitragus hylocrius", "Nilgiritragus hylocrius"}; genus = {h.split()[0] for h in hidden} - {"Macaca", "Raorchestes"}
def page(a):
    k, off = a; out = []
    for o in api("https://api.gbif.org/v1/occurrence/search", country="IN", taxonKey=k, mediaType="StillImage", limit=300, offset=off)["results"]:
        sp = o.get("species") or ""; by = o.get("recordedBy") or ""
        if not sp or sp in hidden or sp.split()[0] in genus or not by or split_of(by) != "train": continue
        for m in o.get("media", [])[:1]:
            u, lic = m.get("identifier") or "", m.get("license") or ""
            if "inaturalist-open-data" in u and "creativecommons" in lic: out.append(dict(url=u, gbif="u" + str(o["key"]), sp=sp))
    return out
pg = [(k, 300 * i) for k, n in ((359, 14), (212, 14), (131, 9)) for i in range(n)]
with ThreadPoolExecutor(4) as ex: extra = [r for p in ex.map(page, pg) for r in p]
random.Random(1).shuffle(extra); per, keep = {}, []
for r in extra:
    if per.get(r["sp"], 0) < 25: per[r["sp"]] = per.get(r["sp"], 0) + 1; keep.append(r)
extra = keep[:4500]
with ThreadPoolExecutor(32) as ex: extra = [r for r, k in zip(extra, ex.map(get, extra)) if k]
log("unlabelled photos", len(extra), "species", len(per))
def crop(im, b):
    x0, y0, x1, y1 = b; s = max(x1 - x0, y1 - y0) * 1.15; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; W, H = im.size
    return im.crop((int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(W, cx + s / 2)), int(min(H, cy + s / 2))))
box = {(int(i), str(k)): d for i, k, d in zip(old["idx"], old["kind"], old["det"])}
def bx(im, d): return crop(im, [d[2] * im.size[0], d[3] * im.size[1], d[4] * im.size[0], d[5] * im.size[1]]) if d[0] > .15 else im
model, _, pre = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2"); vis = model.visual.cuda().float(); teacher = copy.deepcopy(vis).eval().requires_grad_(False); tok = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2")
model = model.cuda().eval(); known = [s["sci"] for s in SPECIES if s["role"] == "known"]; codes = [s["code"] for s in SPECIES if s["role"] == "known"]
with torch.no_grad(): TX = F.normalize(model.encode_text(tok([f"a photo of {n}." for n in known]).cuda()).float(), dim=-1).cpu().numpy()
# pool of clean crops for training: training-side known photos, training-side empty frames, unlabelled photos
def small(a):
    r, i = a
    try:
        im = Image.open(r["path"]).convert("RGB")
        if i is not None and (i, "clean") in box: im = bx(im, box[i, "clean"])
        k = 320 / min(im.size); im = im.resize((max(320, round(im.size[0] * k)), max(320, round(im.size[1] * k))), Image.BICUBIC); w, h = im.size
        if max(w, h) > 480: im = im.crop(((w - min(w, 480)) // 2, (h - min(h, 480)) // 2, (w + min(w, 480)) // 2, (h + min(h, 480)) // 2))
        return np.asarray(im)
    except Exception: return None
src = [(r, i) for i, r in enumerate(rows) if have[i] and r["split"] == "train"] + [(r, None) for r in extra]
with ThreadPoolExecutor(4) as ex: POOL = [x for x in ex.map(small, src) if x is not None]
log("training pool", len(POOL), "MB", sum(x.nbytes for x in POOL) / 1e6)
def damage(im, r):
    """A wide family of damage, deliberately not the three recipes used for testing."""
    for op in r.sample(["night", "blur", "block", "jpeg", "small", "light"], r.choice([1, 1, 2, 2, 3])):
        W, H = im.size; g = np.random.default_rng(r.randrange(1 << 30))
        if op == "blur":
            if r.random() < .6: im = im.filter(ImageFilter.GaussianBlur(r.uniform(1, 9)))
            else: n = r.randrange(5, 25, 2); s = im.rotate(a := r.uniform(0, 180), resample=Image.BILINEAR, expand=False); x = np.asarray(s, np.float32); c = np.cumsum(np.pad(x, ((0, 0), (n, 0), (0, 0)), mode="edge"), 1); im = Image.fromarray(((c[:, n:] - c[:, :-n]) / n).clip(0, 255).astype(np.uint8)).rotate(-a, resample=Image.BILINEAR)
        elif op == "night":
            a = np.asarray(im, np.float32); w = np.array([r.random() + .1 for _ in range(3)]); a = (a * w / w.sum()).sum(2); a = (a - a.min()) / (np.ptp(a) + 1e-6); a = a ** r.uniform(.8, 2.4) * r.uniform(40, 235); yy, xx = np.mgrid[:H, :W]; a = a * np.clip(1.3 - ((yy / H - r.uniform(.3, .7)) ** 2 + (xx / W - r.uniform(.3, .7)) ** 2) * r.uniform(0, 3), .08, 1.2) + g.normal(0, r.uniform(2, 20), a.shape); im = Image.fromarray(np.repeat(a[..., None], 3, 2).clip(0, 255).astype(np.uint8))
        elif op == "block":
            d = ImageDraw.Draw(im := im.copy())
            for _ in range(r.randint(2, 9)):
                c = tuple(int(v * r.uniform(.2, 1.8)) for v in (55, 70, 40)); x, y = r.uniform(0, W), r.uniform(0, H)
                if r.random() < .5: d.line([x, y, x + r.uniform(-W, W), y + r.uniform(-H, H)], fill=c, width=int(r.uniform(4, W * .13)))
                else: s = r.uniform(20, W * .33); d.polygon([(x + r.uniform(-s, s), y + r.uniform(-s, s)) for _ in range(r.randint(3, 7))], fill=c)
        elif op == "jpeg": b = io.BytesIO(); im.save(b, "JPEG", quality=r.randint(6, 40)); im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
        elif op == "small": k = r.uniform(.12, .5); im = im.resize((max(8, int(W * k)), max(8, int(H * k))), Image.BILINEAR).resize((W, H), Image.BILINEAR)
        else: im = Image.fromarray(((np.asarray(im, np.float32) / 255) ** r.uniform(.4, 2.6) * r.uniform(120, 255)).clip(0, 255).astype(np.uint8))
    return im
class Pairs(Dataset):
    def __len__(s): return STEPS * BS
    def __getitem__(s, n):
        r = random.Random(n * 31 + 5); a = POOL[r.randrange(len(POOL))]; H, W = a.shape[:2]; k = int(min(H, W) * r.uniform(.72, 1)); y, x = r.randint(0, H - k), r.randint(0, W - k); im = Image.fromarray(a[y:y + k, x:x + k]); im = im.transpose(Image.FLIP_LEFT_RIGHT) if r.random() < .5 else im
        return pre(im), pre(im if r.random() < .2 else damage(im, r))
BS = 48 * max(1, NG); STEPS = 20; NFREEZE = 10
vis.requires_grad_(False); blocks = vis.transformer.resblocks
for b in blocks[NFREEZE:]: b.requires_grad_(True)
vis.ln_post.requires_grad_(True); P = [p for p in vis.parameters() if p.requires_grad]; log("trainable M", sum(p.numel() for p in P) / 1e6)
par, tpar = (torch.nn.DataParallel(vis), torch.nn.DataParallel(teacher)) if NG > 1 else (vis, teacher); opt = torch.optim.AdamW(P, lr=1.5e-5, weight_decay=.02); sc = torch.amp.GradScaler("cuda"); BUDGET = 60 * 22; STEPS = 100000; t0 = time.time(); run_ = []
dl = DataLoader(Pairs(), batch_size=BS, num_workers=os.cpu_count(), pin_memory=True, prefetch_factor=3)
for n, (c, d) in enumerate(dl):
    prog = (time.time() - t0) / BUDGET
    if prog >= 1: break
    for g in opt.param_groups: g["lr"] = 1.5e-5 * min(1, (n + 1) / 60) * (.5 + .5 * math.cos(math.pi * prog))
    c, d = c.cuda(non_blocking=True), d.cuda(non_blocking=True)
    with torch.autocast("cuda", dtype=torch.float16):
        with torch.no_grad(): t = F.normalize(tpar(c).float(), dim=-1)
        s = F.normalize(par(d).float(), dim=-1)
    with torch.autocast("cuda", enabled=False): st, tt = s @ t.T / .05, t @ t.T / .05; loss = (1 - (s * t).sum(1)).mean() + .3 * F.kl_div(F.log_softmax(st, 1), F.softmax(tt, 1), reduction="batchmean")
    opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(P, 1.); sc.step(opt); sc.update(); run_.append(float(loss.detach()))
    if n % 50 == 0: log("step", n, "loss", round(float(np.mean(run_[-50:])), 4), "images/s", round((n + 1) * BS / (time.time() - t0), 1))
del dl; vis.eval()
if not all(torch.isfinite(p).all() for p in vis.parameters()): raise SystemExit("training diverged")
# the same damaged photos as before (same seeds), now seen by the trained encoder; plus second helpings of damage for training photos only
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
jobs = [(int(i), str(k), 0, d) for i, k, d in zip(old["idx"], old["kind"], old["det"]) if have[int(i)]]; n0 = len(jobs)
jobs += [(i, k, 1, box[i, "clean"]) for i, r in enumerate(rows) if have[i] and r["split"] == "train" and r["role"] == "known" and (i, "clean") in box for k in ("night", "blur", "blocked")]
class All(Dataset):
    def __len__(s): return len(jobs)
    def __getitem__(s, n):
        i, k, v, d = jobs[n]
        try: im = Image.open(rows[i]["path"]).convert("RGB"); a = np.asarray(im.resize((64, 64)), np.float32); grey = float(np.abs(a[..., 0] - a[..., 2]).mean()); return pre(bx(degrade(im, k, random.Random(i * 7 + len(k) + 7919 * v)), d)), grey, 1
        except Exception: return torch.zeros(3, 224, 224), 0., 0
E_, G_, O_ = [], [], []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for n, (x, g, ok) in enumerate(DataLoader(All(), batch_size=64 * max(1, NG), num_workers=os.cpu_count(), pin_memory=True)):
        E_.append(F.normalize(par(x.cuda(non_blocking=True)).float(), dim=-1).cpu().numpy()); G_.append(g.numpy()); O_.append(ok.numpy())
        if n % 60 == 0: log("embedded", n * 64 * max(1, NG), "/", len(jobs))
emb, grey, ok = np.concatenate(E_), np.concatenate(G_), np.concatenate(O_).astype(bool); idx = np.array([j[0] for j in jobs]); kind = np.array([j[1] for j in jobs]); again = np.array([j[2] for j in jobs]); det = np.array([j[3] for j in jobs], np.float32)
np.savez_compressed(OUT / "image_emb.npz", emb=emb[ok].astype(np.float16), det=det[ok], idx=idx[ok], kind=kind[ok], again=again[ok], grey=grey[ok]); save_manifest([{**r, "path": ""} for r in rows], "image_manifest.csv"); log("embeddings saved")
key = {(int(i), str(k)): n for n, (i, k) in enumerate(zip(old["idx"], old["kind"]))}; tr = np.array([rows[i]["split"] for i in idx]); cd = np.array([rows[i]["code"] for i in idx])
for k in ("clean", "night", "blur", "blocked"):
    q = np.where((tr == "test") & np.isin(cd, codes) & (kind == k) & (again == 0) & ok)[0]; y = np.array([codes.index(c) for c in cd[q]]); a = old["emb"][[key[int(idx[n]), k] for n in q]].astype(np.float32); log("names only, test", k, "before", round(float(((a @ TX.T).argmax(1) == y).mean()), 4), "after", round(float(((emb[q] @ TX.T).argmax(1) == y).mean()), 4), "n", len(q))
import shutil; shutil.copy(IN / "image_names.npz", OUT / "image_names.npz")
class V(torch.nn.Module):
    def __init__(s, v): super().__init__(); s.v = v
    def forward(s, x): return torch.nn.functional.normalize(s.v(x), dim=-1)
try:
    v = V(vis.float().cpu()).eval(); x = torch.randn(1, 3, 224, 224)
    torch.onnx.export(v, x, "/tmp/bc.onnx", input_names=["image"], output_names=["emb"], dynamic_axes={"image": {0: "n"}, "emb": {0: "n"}}, opset_version=17, dynamo=False)
    from onnxruntime.quantization import quantize_dynamic, QuantType; import onnxruntime as ort
    quantize_dynamic("/tmp/bc.onnx", str(OUT / "bioclip2_night_int8.onnx"), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"], per_channel=True)
    q = ort.InferenceSession(str(OUT / "bioclip2_night_int8.onnx")); t = torch.stack([All()[n][0] for n in range(0, n0, max(1, n0 // 32))][:32])
    with torch.no_grad(): a = v(t).numpy()
    b = q.run(None, {"image": t.numpy()})[0]; log("int8 cosine mean/min", (a * b).sum(1).mean(), (a * b).sum(1).min(), "MB", os.path.getsize(OUT / "bioclip2_night_int8.onnx") / 1e6)
except Exception as e: log("EXPORT FAILED", repr(e))
log("done")
