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
# Names: a text encoder that runs offline, embeddings for every species the sound model knows, and common names for them.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "onnx", "onnxruntime", "onnxscript"], check=False)
import torch, open_clip
import torch.nn.functional as F
torch.set_num_threads(os.cpu_count()); model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2"); model = model.eval().float(); tok = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2"); log("model", type(tok), getattr(tok, "context_length", None))
class T(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return F.normalize(s.m.encode_text(x), dim=-1)
try:
    ex = tok(["a photo of Panthera tigris.", "a photo of a tiger."]); torch.onnx.export(T(model).eval(), ex, "/tmp/t.onnx", input_names=["tokens"], output_names=["emb"], dynamic_axes={"tokens": {0: "n"}, "emb": {0: "n"}}, opset_version=17, dynamo=False)
    from onnxruntime.quantization import quantize_dynamic, QuantType; import onnxruntime as ort
    quantize_dynamic("/tmp/t.onnx", str(OUT / "bioclip2_text_int8.onnx"), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"], per_channel=True); q = ort.InferenceSession(str(OUT / "bioclip2_text_int8.onnx"))
    names = ["a photo of Panthera tigris.", "a photo of a coyote.", "a photo of Great Hornbill.", "a photo of black-and-white frog's egg."]; t = tok(names)
    with torch.no_grad(): a = T(model)(t).numpy()
    b = q.run(None, {"tokens": t.numpy()})[0]; log("text int8 cosine", (a * b).sum(1), "MB", os.path.getsize(OUT / "bioclip2_text_int8.onnx") / 1e6); (OUT / "token_check.json").write_text(json.dumps([[n, x.tolist()] for n, x in zip(names, t)]))
    import shutil; shutil.copy(Path(open_clip.__file__).parent / "bpe_simple_vocab_16e6.txt.gz", OUT / "bpe_simple_vocab_16e6.txt.gz")
except Exception as e: log("TEXT EXPORT FAILED", repr(e))
labels = S.get("https://huggingface.co/tphakala/Perch-v2-Models/resolve/main/full/perch_v2_labels.txt", timeout=60).text.strip().splitlines()[1:]; sci = [l for l in labels if " " in l and l[0].isupper() and "_" not in l]; log("labels", len(labels), "species-like", len(sci))
common = {}
try:
    r = S.get("https://api.ebird.org/v2/ref/taxonomy/ebird?fmt=csv", timeout=120); L = list(csv.DictReader(io.StringIO(r.text))); common = {x["SCIENTIFIC_NAME"]: x["COMMON_NAME"] for x in L}; log("ebird", r.status_code, len(L), sum(s in common for s in sci))
except Exception as e: log("EBIRD FAILED", repr(e))
india = []
for g, k, n in (("bird", 212, 900), ("mammal", 359, 300), ("amphibian", 131, 250), ("reptile", 11592253, 250)):
    for f in api("https://api.gbif.org/v1/occurrence/search", country="IN", taxonKey=k, facet="scientificName", facetLimit=n, limit=0).get("facets", []):
        for c in f["counts"]:
            q = c["name"].split()
            if len(q) > 1 and q[1].isalpha() and q[1].islower(): india.append(" ".join(q[:2]))
todo = [s for s in dict.fromkeys(india + sci) if s not in common]; log("without a common name", len(todo)); t1 = time.time()
for i in range(0, len(todo)):          # iNaturalist asks for about one request a second
    if time.time() - t1 > 60 * 14: break
    try:
        for x in S.get("https://api.inaturalist.org/v1/taxa", params=dict(q=todo[i], rank="species", per_page=3), timeout=20).json().get("results", []):
            if x["name"] == todo[i] and x.get("preferred_common_name"): common[todo[i]] = x["preferred_common_name"]; break
    except Exception: pass
    time.sleep(.75)
log("common names", len(common), "asked", i); allsci = list(dict.fromkeys(sci + india + [s["sci"] for s in SPECIES])); E = []
with torch.no_grad():
    for s in range(0, len(allsci), 64):
        E.append(T(model)(tok([f"a photo of {n}." for n in allsci[s:s + 64]])).numpy().astype(np.float16))
        if s % 3200 == 0: log("encoded", s, "/", len(allsci)); np.savez_compressed(OUT / "all_names.npz", names=np.array(allsci[:s + 64]), common=np.array([common.get(n, "") for n in allsci[:s + 64]]), emb=np.concatenate(E))
np.savez_compressed(OUT / "all_names.npz", names=np.array(allsci), common=np.array([common.get(n, "") for n in allsci]), emb=np.concatenate(E)); log("done", len(allsci))
