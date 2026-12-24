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
