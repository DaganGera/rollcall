"""Turn the notes Adaption improved into a phrase book that works offline: models/phrases.json.

Names and numbers are taken out of each note that passed the evidence check, so its wording can be reused for new evidence of the same shape. Every filled-in note is checked again before it is shown."""
import csv, json, re, sys; from collections import defaultdict; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
from rollcall.notes import check, pattern, slots, fill
ROOT = Path(__file__).parents[1]; D = ROOT / "data/adaption"
ACT = re.compile(r"\b(visit|record|keep|specialist|check|priority|repair|again|return)\b", re.I); ODD = re.compile(r"none of the known species \{|(is|be|probably|likely) none of the known species|\bNone of\b|padded", re.I)


def rows(f): return [(x["prompt"].split("\n\n", 1)[1], x["completion"]) for x in csv.DictReader(open(D / f, encoding="utf-8"))]


def build():
    book, n = defaultdict(list), 0
    for ev, note in rows("clean.csv"):
        if not ACT.search(note) or ODD.search(note): continue
        p = pattern(note, ev)
        if not p: continue
        n += 1
        for key in slots(ev)[1:]:
            if p[1] not in book[key]: book[key].append(p[1])
    return {k: sorted(v, key=lambda t: abs(len(t.split()) - 38))[:(12 if k[0] == "~" else 4)] for k, v in book.items() if v}, n


if __name__ == "__main__":
    book, n = build(); (ROOT / "models/phrases.json").write_text(json.dumps(book, indent=0, ensure_ascii=False)); T = rows("test.csv"); used = [fill(book, ev) for ev, _ in T]; ok = [u for u in used if u]
    print(f"{n} reusable notes in {len(book)} kinds of case. On {len(T)} held-out cases: {len(ok) / len(T):.0%} get Adaption's wording, the rest our plain note; {sum(bool(check(u, ev)) for u, (ev, _) in zip(used, T) if u)} shown notes fail the evidence check")
    L = json.loads((ROOT / "outputs/adaption.json").read_text()); L["phrase_book"] = dict(notes=n, kinds=len(book), held_out=len(T), held_out_with_adaption_wording=round(len(ok) / len(T), 3)); (ROOT / "outputs/adaption.json").write_text(json.dumps(L, indent=1))
    import random; random.seed(4); [print("-", u) for u in random.sample(ok, min(8, len(ok)))]
