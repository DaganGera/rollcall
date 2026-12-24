"""When it meets an animal it was never taught, how often is its closest name right? The cut is set on taught species, by name alone, and tested on the ten it never met.

    python tools/eval_leads.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); from rollcall.heads import unit; from rollcall.species import INFO, KNOWN; from rollcall.predict import RENAMED
z = np.load(R / "data/raw/image_emb.npz"); m = pd.read_csv(R / "data/raw/image_manifest.csv"); A = np.load(R / "models/all_names.npz"); T = unit(A["emb"].astype(np.float32)); N = A["names"].astype(str); B = np.load(R / "models/image_brain.npz"); near = unit(B["all_names"].astype(np.float32)); NN = B["all_labels"].astype(str)
print(m.columns.tolist(), m.iloc[0].to_dict(), sorted(set(z["kind"])))
c, sp = "code" if "code" in m else "species", "split"; clean = (z["kind"] == "clean") if "clean" in set(z["kind"]) else z["kind"] == z["kind"][0]
def top(E, T, N): S = unit(E.astype(np.float32)) @ T.T * 100; o = np.argpartition(-S, 4, 1)[:, :5]; v = np.take_along_axis(S, o, 1); q = np.argsort(-v, 1); o, v = np.take_along_axis(o, q, 1), np.take_along_axis(v, q, 1); mx = S.max(1, keepdims=True); p = np.exp(v[:, 0] - mx[:, 0]) / np.exp(S - mx).sum(1); return np.vectorize(lambda n: RENAMED.get(n, n))(N[o]), p
idx = z["idx"]; code = m[c].to_numpy()[idx]; split = m[sp].to_numpy()[idx]; out = {"note": "The closest name out of every name, for photos of species it was never taught. The cut (.5) was set on photos of taught species."}
for name, t, n in (("15,161 names", T, N), ("1,278 species that could occur", near, NN)):
    for who, sel in (("taught (cal)", clean & (split == "cal")), ("never taught", clean & (split == "stranger"))):
        i = np.where(sel)[0]; i = i[np.isin(code[i], list(INFO))]; L, p = top(z["emb"][i], t, n); y = np.array([INFO[k]["sci"] for k in code[i]]); r1, r5 = L[:, 0] == y, (L == y[:, None]).any(1); print(name, who, len(i), f"top1 {r1.mean():.3f} top5 {r5.mean():.3f}", {q: (round(float((p > q).mean()), 2), round(float(r1[p > q].mean()), 3)) for q in (.2, .3, .4, .5, .6, .7, .8)})
        if "never" in who: print({INFO[k]["common"]: (int((code[i] == k).sum()), round(float(r1[code[i] == k].mean()), 2)) for k in sorted(set(code[i]))})
        if "never" in who and name[0:5] == "1,278": out.update(photos=len(i), first_name_right=round(float(r1.mean()), 3), one_of_five=round(float(r5.mean()), 3), names_it=round(float((p > .5).mean()), 3), right_when_it_names=round(float(r1[p > .5].mean()), 3), by_species={INFO[k]["common"]: round(float(r1[code[i] == k].mean()), 2) for k in sorted(set(code[i]))})
from rollcall.predict import LEAD, neighbours, perch_labels
z = np.load(R / "data/raw/sound_emb.npz"); m = pd.read_csv(R / "data/raw/sound_manifest.csv"); L = np.array(perch_labels()); k = m.code.to_numpy()[z["win_rec"][z["i"]]]; i = np.where((z["kind"] == "clean") & np.isin(k, [c for c, x in INFO.items() if x["role"] == "stranger"]))[0]; v = np.where(neighbours()[z["top"][i]], z["topv"][i], -np.inf); first = z["top"][i, v.argmax(1)]          # only species that could occur here
ok = np.array([RENAMED.get(a, a) == INFO[c]["sci"] for a, c in zip(L[first], k[i])]); s = v.max(1) > LEAD
out["sound"] = dict(clips=len(i), first_name_right=round(float(ok.mean()), 3), names_it=round(float(s.mean()), 3), right_when_it_names=round(float(ok[s].mean()), 3)); print(json.dumps(out, indent=1)); (R / "outputs/eval_leads.json").write_text(json.dumps(out, indent=1))
