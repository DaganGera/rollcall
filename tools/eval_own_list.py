"""Own-list mode exactly as it runs (Labels.score, trained heads included), on held-out files. The list holds all 48 names: 38 it was taught and 10 it was not."""
import json, sys, time, warnings; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from rollcall.anylist import Labels, perch_index, names
from rollcall.heads import unit
from rollcall.predict import KNOWN, K, brain, sound_evidence, image_evidence, pool_sound, pool_image, presence, cuts, fuse, decide
from rollcall.species import INFO, SPECIES, STRANGERS
R = Path(__file__).parents[1]; RAW = R / "data/raw"; CODES = list(INFO)
def observe(kind, want=("test", "stranger")):
    """Cached embeddings -> the same fields predict() hands over."""
    out = []; f = np.load(RAW / ("sound_emb.npz" if kind == "sound" else "image_emb.npz")); z = {a: f[a] for a in f.files}; M = pd.read_csv(RAW / ("sound" if kind == "sound" else "image") .__add__("_manifest.csv")); code, split = M.code.to_numpy().astype(str), M.split.to_numpy().astype(str)
    if kind == "sound":
        B = brain("sound"); C = np.load(RAW / "sound_cells.npz")["cells"]; ki = [i for i, s in enumerate(SPECIES) if s["role"] == "known"]; k = np.where(z["kind"] == "clean")[0]; k = k[z["again"][k] == 0] if "again" in z else k; rec = z["win_rec"][z["i"][k]]; k, rec = k[np.isin(split[rec], want) & np.isin(code[rec], CODES)], rec[np.isin(split[rec], want) & np.isin(code[rec], CODES)]
        P = perch_index(); n = len(P); own = z["own"][k]; E = sound_evidence(z["emb"][k].astype(np.float32), C[k].astype(np.float32), own[:, ki] * (z["own_idx"][ki] >= 0), B)
        for r in np.unique(rec):
            j = np.where(rec == r)[0]; L = np.full((len(j), n), -20., np.float32); ok = z["own_idx"] >= 0; L[:, z["own_idx"][ok]] = own[j][:, ok]; o = pool_sound({a: b[j] for a, b in E.items()}); out.append((code[r], "clean", dict(sound=o | dict(emb=unit(z["emb"][k[j]].astype(np.float32)), logits=L))))
    else:
        k = np.where(np.isin(z["kind"], ["clean", "night"]))[0]; k = k[z["again"][k] == 0] if "again" in z else k; i = z["idx"][k]; q = np.isin(split[i], want) & np.isin(code[i], CODES); k, i = k[q], i[q]; e = image_evidence(z["emb"][k].astype(np.float32), brain("image")); p = presence(e["emb"], z["det"][k, 0], brain("image"))
        for m, r in enumerate(i): out.append((code[r], str(z["kind"][k[m]]), dict(image=dict(found=bool(p[m] > cuts()["present"]), emb=e["emb"][[m]], outcome=pool_image(e["species"][[m]], e["strange"][[m]], [1.])))))
    for c, w, o in out:
        r = [x for x in o.values() if x["found"]]; p_ = fuse([x["outcome"] for x in r], np.zeros(K))[0] if r else None; o.update(status=decide(p_, 0.)[0] if r else "noise", probability=.9, unfamiliar_probability=float(p_[K]) if r else .5)
    return out
def table(O, L):
    d = pd.DataFrame([(c, w, L.labels[int(np.argmax(L.score(o)[0]))]) for c, w, o in O], columns=["code", "what", "said"]); d["ok"] = [s == INFO[c]["common"] for s, c in zip(d.said, d.code)]; d["role"] = np.where(np.isin(d.code, STRANGERS), "never taught", "taught"); return d
if __name__ == "__main__":
    L = Labels([INFO[c]["common"] for c in CODES]); rep = {}
    for kind in sys.argv[1:] or ("sound", "photo"):
        t0 = time.time(); O = observe(kind); O = [O[i] for i in np.random.default_rng(0).permutation(len(O))[:1500]]; print(kind, len(O), f"loaded in {time.time() - t0:.0f} s", flush=True); d = table(O, L); print(f"scored by {time.time() - t0:.0f} s"); g = d.groupby(["what", "role"]); rep[kind] = {f"{w}, {r}": dict(files=len(x), right=round(float(x.ok.mean()), 3), right_if_species_count_equally=round(float(x.groupby("code").ok.mean().mean()), 3)) for (w, r), x in g}; print(kind, json.dumps(rep[kind], indent=1)); x = d[d.what == "clean"].groupby(["role", "code"]).ok.agg(["mean", "size"]).sort_values("mean"); print(x.head(16).round(2).to_string()); bad = d[(~d.ok) & (d.what == "clean")].groupby(["code", "said"]).size().sort_values(ascending=False).head(8); print(bad.to_string())
    f = R / "outputs/eval_own_list.json"; f.write_text(json.dumps((json.loads(f.read_text()) if f.exists() else {}) | rep, indent=1))
