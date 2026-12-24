"""Turn the evaluation files into the dashboard's proof rows and the silence chart. Nothing here is typed by hand."""
import json, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
from rollcall.silence import rates, silent_visits_needed
from rollcall.species import INFO
O = Path(__file__).parents[1] / "outputs"; J = lambda f: json.loads((O / f).read_text()); e, so, im, cl, ims = J("eval_end_to_end.json"), J("eval_sound.json"), J("eval_image.json"), J("eval_clusters.json"), J("eval_image_strangers.json"); te, an = J("eval_teach.json"), J("eval_anylist.json"); f = lambda v: f"{v:.1%}" if .99 < v < 1 else f"{v:.0%}"; T = "top species right"; N = "right when it names one"
b, p = so["recognition"]["perch zero-shot (baseline)"], im["recognition"]["BioCLIP 2 as published, names only"]; best = im["recognition"][im["chosen on calibration split"]]
rows = [["Species right from sound and photo together", f(e["both, clean: fused"][T]), f"{f(e['both, clean: photo alone'][T])} (photo alone), {f(e['both, clean: sound alone'][T])} (sound alone)"],
        ["The same in heavy noise and night vision", f(e["both, rain and night photo: fused"][T]), f"{f(e['both, rain and night photo: photo alone'][T])} (photo alone), {f(e['both, rain and night photo: sound alone'][T])} (sound alone)"],
        ["Species right from a recording", f(e["sound: known species"][T]), f(b["recording"]) + " (Perch 2 as published)"], ["Species right from a night photo, animal already found", f(best["night"]), f(p["night"]) + " (BioCLIP 2 as published)"],
        ["When it names a species from a recording, it is right", f(e["sound: known species"][N]), "names every clip"], ["Photos of species it was never taught, given a wrong name", f(e["photo: strangers"]["known"]), "100% (a plain classifier)"],
        ["Later photos of a new species recognised after one example", f(te["image, 1 example"]["recognised_afterwards"]), "0% (a plain classifier)"], ["The same for recordings", f(te["sound, 1 example"]["recognised_afterwards"]), "0% (a plain classifier)"],
        ["Photos of species it was never taught, picked from a list of 48 names", f(an["photo, clean, 48 labels"]["never_taught"]), "2% (chance)"], ["Unfamiliar photos sorted into pure groups", f(cl["photo"]["purity"]), "none given"], ["Background noise given a species name", f(e["sound: no animal"]["known"]), "100% (a plain classifier)"]]
(O / "proof_main.json").write_text(json.dumps(rows)); a, r = rates("sound", "clean"), rates("sound", "rain")
(O / "silence.json").write_text(json.dumps(sorted([dict(species=INFO[c]["common"], clips=a[c]["n"], hit=round(float(a[c]["hit"]), 4), hit_rain=round(float(r[c]["hit"]), 4)) for c in a if a[c]["n"] >= 5], key=lambda d: -d["hit"]))); print(len(rows), "rows"); [print(*x, sep=" | ") for x in rows]
