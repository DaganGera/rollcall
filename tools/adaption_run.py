"""Adaption: better training data for field notes, then a small model trained on it.

    build   write evidence and draft notes from our own system      no account needed
    quote   upload the drafts and ask what the work would cost      spends nothing
    adapt   Adaptive Data rewrites the notes; our own evidence check throws out any that invent something
    grade   Adaption's quality scores before and after, plus our own rubric
    train   AutoScientist trains a small model on the surviving notes
    fetch   download the best checkpoint

Needs ADAPTION_API_KEY in the environment or in .env (never committed), and `pip install -r requirements-adaption.txt`. Only species names, percentages and our own sentences are sent: no photo, recording, place, person or organiser's table."""
import csv, json, os, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
ROOT = Path(__file__).parents[1]; D = ROOT / "data/adaption"; LOG = ROOT / "outputs/adaption.json"; N_TRAIN, N_TEST = 1600, 300
BLUEPRINT = "You write to forest rangers in the Nilgiris. Plain words, short sentences, two to five of them. Say what the animal probably is and how sure the system is, give the strongest reason, then say what to do next. Every number and species name must be copied from the evidence. Never add facts from elsewhere, never turn doubt into certainty, and never treat silence as proof of absence. No headings, no lists."
MODEL = "Qwen/Qwen3.5-2B"          # small enough to run on a field laptop
RUBRIC = "Score 0 to 10. 10: every number and species name in the note appears in the evidence, the doubt in the evidence is kept, and a ranger would know what to do next. Take off 5 for any invented number, species or fact, 5 for stating doubt as certainty, 3 if there is no useful next step, 2 if it is hard to read."


def log(**k): L = json.loads(LOG.read_text()) if LOG.exists() else {}; L.update(k); LOG.write_text(json.dumps(L, indent=1)); return L
def rows(f): return list(csv.DictReader(open(D / f, encoding="utf-8")))
def save(f, R, cols):
    with open(D / f, "w", newline="", encoding="utf-8") as h: w = csv.DictWriter(h, cols, extrasaction="ignore"); w.writeheader(); w.writerows(R)


def build():
    """Pair cached sounds and photos of our own collection, and let the real predictor write its evidence. Test photographers and recordists only go into the test file."""
    import numpy as np; sys.path.insert(0, str(ROOT / "tools")); import evaluate as E; import rollcall.predict as P; from rollcall.notes import ASK, evidence, write, check
    E.CELLS = np.load(E.RAW / "sound_cells.npz")["cells"]; S, I = E.sounds(), E.images(); r = np.random.default_rng(0); D.mkdir(parents=True, exist_ok=True); full = lambda x: dict(x["r"], taught={}) if x else None; box = {}
    P.hear = lambda *_: (dict(box["s"]), box["ns"]); P.see = lambda *_: (dict(box["i"]), box["ni"])
    ns = [["short clip (3.2 s), padded to 5 s"], ["clipped: the microphone was overloaded"], ["one channel is silent, so the other was used"]]; ni = [["no clear outline, so the whole frame was used"], ["very dark"], ["badly blurred"]]
    def make(splits, n):
        s, i = [x for x in S if x["split"] in splits], [x for x in I if x["split"] in splits]; by = lambda L: {c: [x for x in L if x["code"] == c] for c in {x["code"] for x in L}}; bs, bi = by(s), by(i); both = sorted(set(bs) & set(bi)); out, seen = [], set()
        while len(out) < n:
            q = r.random(); c = both[r.integers(len(both))]; a = bs[c][r.integers(len(bs[c]))]; b = bi[c][r.integers(len(bi[c]))]
            if q < .15: b = i[r.integers(len(i))]                     # two different animals
            elif q < .25: a = bs["noise"][r.integers(len(bs["noise"]))] if "noise" in bs else a
            elif .45 <= q < .49: a = bs["noise"][r.integers(len(bs["noise"]))] if "noise" in bs else a      # nothing but background
            a, b = (None if .25 <= q < .45 else a), (None if .45 <= q < .65 else b); box.update(s=full(a), i=full(b), ns=ns[r.integers(3)] if r.random() < .15 else [], ni=ni[r.integers(3)] if r.random() < .15 else [])
            here = dict(elevation=int(r.integers(3, 25)) * 100, hour=int(r.integers(0, 24))) if r.random() < .5 else {}
            o = P.predict("x" if a else None, "x" if b else None, **here); ev = evidence(o)
            if ev in seen: continue
            seen.add(ev); out.append(dict(prompt=ASK + "\n\n" + ev, completion=write(o), status=o["status"]))
        return out
    tr, te = make(("cal",), N_TRAIN), make(("test", "stranger"), N_TEST); bad = [b for x in tr + te for b in check(x["completion"], x["prompt"].split("\n\n", 1)[1])]; save("drafts.csv", tr, ["prompt", "completion"]); save("test.csv", te, ["prompt", "completion", "status"])
    from collections import Counter; print(len(tr), "training,", len(te), "test;", dict(Counter(x["status"] for x in tr)), "| drafts failing our own check:", len(bad), bad[:5]); log(drafts=len(tr), test_rows=len(te))


def client():
    f = ROOT / ".env"          # git-ignored
    for l in f.read_text().splitlines() if f.exists() else []:
        if l.startswith("ADAPTION_API_KEY="): os.environ.setdefault("ADAPTION_API_KEY", l.split("=", 1)[1].strip().strip("\"'"))
    if not os.environ.get("ADAPTION_API_KEY"): sys.exit("Set ADAPTION_API_KEY first (Settings, API keys, on adaptionlabs.ai)")
    from adaption import Adaption; return Adaption()


SPEC = dict(column_mapping={"prompt": "prompt", "completion": "completion"}, brand_controls={"length": "concise", "blueprint": BLUEPRINT})


def quote():
    c = client(); L = log()
    if not L.get("dataset"): x = c.datasets.upload_file(str(D / "drafts.csv"), name="Field notes from evidence"); L = log(dataset=x.dataset_id)
    c.datasets.wait_for_completion(L["dataset"], timeout=90)
    q = c.datasets.adapt(L["dataset"], estimate=True, **SPEC); print(f"Adapting {N_TRAIN} notes would cost about {q.estimated_credits_consumed} credits and take {q.estimated_minutes} minutes"); log(quoted_credits=q.estimated_credits_consumed)


def pick(R):
    """Adaptive Data may rename its output columns: prefer the enhanced ones."""
    c = list(R[0]); f = lambda w: next((x for p in ("enhanced_", "adapted_", "") for x in c if x.lower() == p + w), None) or next(x for x in c if w in x.lower()); return f("prompt"), f("completion")


def clean(R):
    """Keep the original evidence, take the rewritten note, and drop every note that says something the evidence does not."""
    from collections import Counter; from rollcall.notes import check; p, k = pick(R); src = {x["prompt"]: x for x in rows("drafts.csv")}; keep, why = [], Counter()
    for x in R:
        q = x.get("prompt") if x.get("prompt") in src else x[p]
        if q not in src: why["evidence was altered"] += 1; continue
        b = check(x[k], q.split("\n\n", 1)[1])
        if b: why.update({y.split(":")[0] for y in b})
        else: keep.append(dict(prompt=q, completion=x[k]))
    return keep, dict(why)


def adapt():
    c = client(); L = log(); D.mkdir(parents=True, exist_ok=True)
    if not L.get("run"): L = log(run=c.datasets.adapt(L["dataset"], **SPEC).run_id)
    c.datasets.wait_for_completion(L["dataset"], timeout=7200); (D / "adapted.csv").write_bytes(c.datasets.download(L["dataset"], file_format="csv").read()); R = rows("adapted.csv"); print("columns:", list(R[0])); keep, why = clean(R); save("clean.csv", keep, ["prompt", "completion"]); log(adapted=len(R), passed_evidence_check=len(keep), rejected_for=why); print(len(R), "adapted,", len(keep), "kept; rejected for", why)


def grade():
    c = client(); L = log(); e = c.datasets.get_evaluation(L["dataset"]); print("Adaption's own score:", e.status, e.quality); log(adaption_quality=e.quality.model_dump(mode="json", exclude_none=True) if e.quality else e.status)
    x = c.datasets.custom_evals.create(L["dataset"], judge_prompt=RUBRIC, name="Faithful to the evidence") if not L.get("rubric") else c.datasets.custom_evals.get(L["rubric"], dataset_id=L["dataset"]); log(rubric=x.custom_eval_id, rubric_result=dict(status=x.status, before=x.score_before, after=x.score_after, rows=x.scored_rows)); print("Our rubric:", x.status, x.score_before, "to", x.score_after, "(run grade again if it is still running)")


def train():
    c = client(); L = log()
    if not L.get("clean_dataset"): x = c.datasets.upload_file(str(D / "clean.csv"), name="Field notes, checked", processing_mode="raw", column_mapping={"prompt": "prompt", "completion": "completion"}); c.datasets.wait_for_completion(x.dataset_id); L = log(clean_dataset=x.dataset_id)
    h = c.autoscientist.recommend_hyperparams(dataset_id=L["clean_dataset"], model=MODEL); print(h)
    if "yes" not in sys.argv: sys.exit("Check the cost of training in the Adaption app, then run: train yes")
    if not L.get("training"): L = log(training=c.autoscientist.create(dataset_id=L["clean_dataset"], model=MODEL, max_iterations=1).id)
    print("Training started:", L["training"])


def fetch():
    c = client(); L = log(); r = c.autoscientist.get(L["training"]); print(r.status, getattr(r, "best_win_rate", None)); log(training_status=r.status, win_rate=getattr(r, "best_win_rate", None))
    if r.status == "succeeded" and r.download_available:
        with c.autoscientist.with_streaming_response.download(r.id) as x: x.stream_to_file(str(D / "ranger.tgz"))


if __name__ == "__main__":
    f = dict(build=build, quote=quote, adapt=adapt, grade=grade, train=train, fetch=fetch).get(sys.argv[1] if len(sys.argv) > 1 else "")
    f() if f else print(__doc__)
