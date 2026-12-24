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
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu"], check=False)
import torch, soundfile as sf, pandas as pd
import onnxruntime as ort
try: ort.preload_dlls()
except Exception as e: log("preload", e)
hf = "https://huggingface.co/justinchuby/Perch-onnx/resolve/main/perch_v2_no_dft.onnx"
(TMP / "perch.onnx").write_bytes(S.get(hf, timeout=600).content)
labels = S.get("https://huggingface.co/tphakala/Perch-v2-Models/resolve/main/full/perch_v2_labels.txt", timeout=60).text.strip().splitlines()[1:]
ss = ort.InferenceSession(str(TMP / "perch.onnx"), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]); inp = ss.get_inputs()[0]; on = [o.name for o in ss.get_outputs()]
log("perch", ss.get_providers(), inp.name, inp.shape, [(o.name, o.shape) for o in ss.get_outputs()], "labels", len(labels))
GPU = "CUDAExecutionProvider" in ss.get_providers()
pos = {l: i for i, l in enumerate(labels)}; mine = [pos.get(s["sci"], -1) for s in SPECIES]; log("species missing from Perch labels", [s["sci"] for s, m in zip(SPECIES, mine) if m < 0])
SR = 32000; N = SR * 5
def infer(x):
    try: r = ss.run(None, {inp.name: x.astype(np.float32)})
    except Exception:
        r = [np.concatenate(z) for z in zip(*[ss.run(None, {inp.name: x[i:i + 1].astype(np.float32)}) for i in range(len(x))])]
    d = {}
    for n, o in zip(on, r):
        if o.ndim == 2 and o.shape[1] == 1536: d["emb"] = o
        elif o.ndim == 2 and o.shape[1] > 10000: d["log"] = o
        elif o.ndim == 4 or (o.ndim == 3 and o.shape[-1] == 1536): d["sp"] = o
    return d
t = time.time(); [infer(np.random.randn(16, N) * .01) for _ in range(4)]; rate = 64 / (time.time() - t); log("windows per second", rate)
rows = listing("sound", 200); random.Random(2).shuffle(rows); log("listed", len(rows)); STOP = time.time() + 60 * 19
with ThreadPoolExecutor(16) as ex: rows = [r for r in ex.map(lambda r: fetch(r, "sound") if time.time() < STOP else None, rows) if r]
log("downloaded", len(rows))
def decode(p, sec=60):
    q = subprocess.run(["ffmpeg", "-v", "quiet", "-i", p, "-t", str(sec), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True); return np.frombuffer(q.stdout, np.float32)
def norm(x): return x / (np.abs(x).max() + 1e-6) * .25
def windows(x, k):
    if len(x) < SR // 2: return []
    if len(x) < N: x = np.pad(x, (0, N - len(x)))
    st = np.arange(0, len(x) - N + 1, N // 2); hp = np.diff(x, prepend=0); e = np.array([np.percentile(np.abs(hp[s:s + N]).reshape(-1, 800).max(1), 90) for s in st])
    ch = []
    for i in e.argsort()[::-1]:
        if all(abs(st[i] - st[j]) >= N for j in ch): ch.append(i)
        if len(ch) == k: break
    return [(st[i] / SR, norm(x[st[i]:st[i] + N])) for i in ch]
K = 3
W, meta = [], []
with ThreadPoolExecutor(4) as ex:
    for i, x in enumerate(ex.map(lambda r: decode(r["path"]), rows)):
        for s, w in windows(x, K): W.append((w * 32767).astype(np.int16)); meta.append((i, s))
log("windows", len(W))
z = zipfile.ZipFile(io.BytesIO(S.get("https://github.com/karolpiczak/ESC-50/archive/master.zip", timeout=600).content)); E = pd.read_csv(z.open("ESC-50-master/meta/esc50.csv"))
NOISE = ["rain", "wind", "thunderstorm", "water_drops", "crackling_fire", "chainsaw", "engine", "helicopter", "airplane", "hand_saw", "footsteps", "sea_waves", "pouring_water", "train", "car_horn", "church_bells", "clock_tick", "vacuum_cleaner", "siren", "breathing", "door_wood_creaks", "fireworks"]
E = E[E.category.isin(NOISE)].reset_index(drop=True); nw = []
for f in E.filename:
    p = TMP / f; p.write_bytes(z.read("ESC-50-master/audio/" + f)); x = decode(str(p)); x = np.pad(x, (0, max(0, N - len(x))))[:N]; nw.append((norm(x) * 32767).astype(np.int16))
ns = np.array(["train" if f <= 3 else "cal" if f == 4 else "test" for f in E.fold]); log("noise clips", len(nw))
rng = np.random.default_rng(0); sp = np.array([rows[i]["split"] for i, _ in meta]); code = np.array([rows[i]["code"] for i, _ in meta]); f32 = lambda a: a.astype(np.float32) / 32767
rms = lambda x: np.sqrt((x ** 2).mean() + 1e-9)
def mix(a, b, snr): a, b = f32(a), f32(b); return norm(a + b * rms(a) / rms(b) * 10 ** (-snr / 20))
jobs = [("clean", i, -1, 0.) for i in range(len(W))] + [("noise", -1, j, 0.) for j in range(len(nw))]
pool = {s: np.where(ns == s)[0] for s in ("train", "cal", "test")}; budget = 29000
for i in range(len(W)): jobs.append(("noisy", i, int(rng.choice(pool["test" if sp[i] == "stranger" else sp[i]])), float(rng.choice([10, 5, 0, -5]))))
for s, n in (("train", 5000), ("cal", 1200), ("test", 1600)):
    a = np.where(sp == s)[0]
    for _ in range(n):
        i, j = rng.choice(a, 2)
        if code[i] != code[j]: jobs.append(("pair", int(i), int(j), float(rng.uniform(-6, 6))))
a, b = np.where(sp == "test")[0], np.where(sp == "stranger")[0]
for _ in range(1600): jobs.append(("known+stranger", int(rng.choice(a)), int(rng.choice(b)), float(rng.uniform(-6, 6))))
if len(jobs) > budget: nk = [j for j in jobs if j[0] in ("clean", "noise")]; rest = [j for j in jobs if j[0] not in ("clean", "noise")]; random.Random(0).shuffle(rest); jobs = nk + rest[:max(3000, int(budget - len(nk)))]
log("jobs", len(jobs), "budget", budget)
def build(j):
    k, i, o, snr = j
    return f32(W[i]) if k == "clean" else f32(nw[o]) if k == "noise" else mix(W[i], nw[o] if k == "noisy" else W[o], snr)
# compress the time-frequency cells with a projection fitted on training clips only
from sklearn.decomposition import PCA
tr = rng.permutation([n for n, j in enumerate(jobs) if (j[0] == "clean" and sp[j[1]] == "train") or (j[0] == "noise" and ns[j[2]] == "train")])[:1500]; cells = []
for s in range(0, len(tr), 16): d = infer(np.stack([build(jobs[n]) for n in tr[s:s + 16]])); cells.append(d["sp"].reshape(-1, 1536)[::3])
shape = d["sp"].shape[1:]; pca = PCA(128, random_state=0).fit(np.concatenate(cells)); log("cell grid", shape, "variance kept", pca.explained_variance_ratio_.sum())
emb, top, topv, own, sps = [], [], [], [], []
with ThreadPoolExecutor(4) as ex:
    for s in range(0, len(jobs), 32):
        d = infer(np.stack(list(ex.map(build, jobs[s:s + 32])))); L = d["log"]; emb.append(d["emb"].astype(np.float16)); t = np.argsort(-L, 1)[:, :5]; top.append(t); topv.append(np.take_along_axis(L, t, 1)); own.append(L[:, mine])
        sps.append(pca.transform(d["sp"].reshape(-1, 1536)).reshape(len(L), -1, 128).astype(np.float16))
        if s % 6400 == 0: log("embedded", s, "/", len(jobs))
np.savez_compressed(OUT / "sound_emb.npz", emb=np.concatenate(emb), top=np.concatenate(top), topv=np.concatenate(topv).astype(np.float32), own=np.concatenate(own).astype(np.float32), kind=np.array([j[0] for j in jobs]), i=np.array([j[1] for j in jobs]), j=np.array([j[2] for j in jobs]), snr=np.array([j[3] for j in jobs]),
    win_rec=np.array([m[0] for m in meta]), win_start=np.array([m[1] for m in meta]), noise_cat=E.category.values.astype(str), noise_split=ns, own_idx=np.array(mine))
np.savez(OUT / "sound_cells.npz", cells=np.concatenate(sps), shape=np.array(shape), mean=pca.mean_.astype(np.float32), comp=pca.components_.astype(np.float32)); save_manifest(rows, "sound_manifest.csv")
with zipfile.ZipFile(OUT / "sound_samples.zip", "w") as zz:
    c = {}
    for r in rows:
        if r["split"] in ("test", "stranger") and c.get(r["code"], 0) < 5:
            x = decode(r["path"], 20)
            if len(x) > SR: b = io.BytesIO(); sf.write(b, x, SR, format="OGG"); zz.writestr(f"{r['code']}/{r['gbif']}.ogg", b.getvalue()); c[r["code"]] = c.get(r["code"], 0) + 1
    for cat in NOISE[:8]: zz.write(TMP / E.filename[(E.category == cat) & (ns == "test")].iloc[0], f"noise/{cat}.wav")
log("done")
