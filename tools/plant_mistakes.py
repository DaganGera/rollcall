"""How good is the note checker? Plant one mistake in each approved note and count how many it catches. Also saves the examples the dashboard shows."""
import csv, json, random, re, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1])); from rollcall.notes import check; from rollcall.species import INFO
ROOT = Path(__file__).parents[1]; rng = random.Random(7); NAMES = sorted(i["common"] for i in INFO.values() if i["role"] == "known")
read = lambda f: list(csv.DictReader(open(ROOT / "data/adaption" / f, encoding="utf-8")))
def number(n, ev):
    m = rng.choice(list(re.finditer(r"\d+(?=%)", n)) or [None]); return m and n[:m.start()] + str(rng.choice([x for x in range(1, 100) if str(x) != m[0]])) + n[m.end():]
def animal(n, ev):
    has = [s for s in NAMES if re.search(rf"\b{re.escape(s)}\b", n)]; return has and re.sub(rf"\b{re.escape(s := rng.choice(has))}\b", rng.choice([x for x in NAMES if x != s]), n)
def certain(n, ev): return "Status: known" not in ev and re.sub(r"\b(probably|likely|possibly|perhaps)\b", "definitely", n, count=1) != n and re.sub(r"\b(probably|likely|possibly|perhaps)\b", "definitely", n, count=1)
def reason(n, ev): return "blur" not in ev and n + " The photo is badly blurred."
def urgent(n, ev): return int(re.search(r"visit: (\d+)", ev)[1]) < 50 and n + " Visit soon."
KINDS = {"A wrong number": number, "The wrong animal": animal, "Doubt turned into certainty": certain, "An invented reason": reason, "A visit nobody needs": urgent}
if __name__ == "__main__":
    C = [(x["prompt"].split("\n\n", 1)[1], x["completion"]) for x in read("clean.csv")]; out = {}
    for k, f in KINDS.items():
        T = [(ev, m) for ev, n in C if (m := f(n, ev))]; T = rng.sample(T, min(500, len(T))); out[k] = [sum(bool(check(m, ev)) for ev, m in T), len(T)]; miss = [m for ev, m in T if not check(m, ev)][:2]; print(k, out[k], miss)
    P = ROOT / "outputs/adaption.json"; L = json.loads(P.read_text()); L["planted_mistakes"] = out; P.write_text(json.dumps(L, indent=1)); print("total", sum(a for a, _ in out.values()), "of", sum(b for _, b in out.values()))
