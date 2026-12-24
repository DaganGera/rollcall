"""Field notes: the evidence behind an answer, written as a short note a ranger can act on.

Any note, whoever or whatever wrote it, has to pass `check` first: every number and every species in it must already be in the evidence, and doubt must stay doubt."""
import json, re
from functools import lru_cache
from pathlib import Path
from .species import INFO
ASK = "Write a field note for a forest ranger from this evidence. Two to five short sentences: what it probably is and how sure we are, why, and what to do next. Use only what the evidence says."
STATE = {"known": "known species", "unfamiliar": "unfamiliar animal, not on the known list", "ambiguous": "not sure enough to name", "noise": "no animal found", "unreadable": "nothing usable"}
DOUBT = re.compile(r"\b(not|no|un\w+|possibly|perhaps|may|might|could|either|probably|doubt|cannot|without)\b", re.I)
SURE = re.compile(r"(?<!not )(?<!be )(?<!un)\b(confirmed|definitely|certainly|undoubtedly|without doubt|proven|identified as)\b", re.I)


def evidence(o):
    top = "; ".join(f"{c['name']} {c['p']:.0%}" for c in o["candidates"][:3] if c["p"] >= .01); L = [f"Status: {STATE[o['status']]}", f"Answer: {o['answer']}"]
    if top: L.append("Likeliest: " + top)
    for k, t in (("because", "Why"), ("would_overturn", "What would change it"), ("notes", "Problems with the input")):
        if o[k]: L.append(f"{t}: " + "; ".join(o[k]))
    return "\n".join(L + [f"Priority for a visit: {o['priority']} out of 100"])


def write(o):
    """The note written by fixed rules: the fallback, and the first draft of the training data."""
    s, w = o["status"], o["because"]; a = o["answer"].rstrip("."); one = lambda x: x[0].upper() + x[1:].rstrip(".") + "."
    head = {"known": f"This is most likely {a} ({o['probability']:.0%}).", "unfamiliar": f"{a}. It is {o['unfamiliar_probability']:.0%} likely to be none of the known species.", "ambiguous": f"{a}.", "noise": "No animal was found here, only background.", "unreadable": "Nothing in this observation can be used."}[s]
    urgent = "Visit soon" if o["priority"] >= 50 else "No special visit is needed"
    act = {"known": f"{urgent}.", "unfamiliar": f"{urgent}, and keep the file for a specialist.", "ambiguous": f"{urgent}, but record again at the same place before counting it.", "noise": "Do not count this as an absence, because faint animals can be missed.", "unreadable": "Check the equipment and record again."}[s]
    return " ".join([head, *[one(x) for x in w[:2]], *([one(o["notes"][0])] if o["notes"] else []), act])


@lru_cache
def _names(): return sorted({n.lower() for i in INFO.values() for n in (i["common"], i["sci"])} | {i["sci"].split()[0].lower() + " " + i["sci"].split()[1].lower() for i in INFO.values()}, key=len, reverse=True)


def check(note, ev):
    """Everything in the note that the evidence does not support. An empty list means it may be shown."""
    bad, n, e = [], " ".join(str(note).split()), ev.lower(); low = n.lower(); status = e.split("\n")[0]
    if not 5 <= len(n.split()) <= 130: bad.append(f"length: {len(n.split())} words")
    have = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", e)}; bad += [f"number not in the evidence: {x}" for x in dict.fromkeys(re.findall(r"\d+(?:\.\d+)?", n)) if float(x) not in have]
    rest = low
    for s in _names():
        if re.search(rf"\b{re.escape(s)}s?\b", rest):
            rest = re.sub(rf"\b{re.escape(s)}s?\b", " ", rest)
            if s not in e: bad.append(f"species not in the evidence: {s}")
    if "known species" in status and "answer: " in e and (a := re.search(r"answer: (.+)", e)[1].strip()) not in low: bad.append(f"does not name the answer: {a}")
    if "status: known species" not in status and not DOUBT.search(n): bad.append("states doubt as fact")
    if (m := SURE.search(n)): bad.append(f"claims too much: {m[0]}")
    return bad


def _pct(x): return re.fullmatch(r"(.+?) (\d+)%", x.strip())


def slots(ev):
    """The names and numbers in the evidence by the part they play, and the shape of the case (what kinds of reason it has)."""
    F = dict(l.split(": ", 1) for l in ev.split("\n") if ": " in l); why = F.get("Why", ""); S = {"answer": F.get("Answer", "")}
    for n, x in enumerate(F.get("Likeliest", "").split("; "), 1):
        if m := _pct(x): S[f"name{n}"], S[f"p{n}"] = m[1], m[2]
    for k in ("sound", "photo"):
        if m := re.search(rf"The {k} alone says (.+?) \((\d+)%\)", why): S[k], S[f"p_{k}"] = m[1], m[2]
        elif m := re.search(rf"The {k} alone matches no known species \((\d+)% unfamiliar\)", why): S[f"p_{k}"] = m[1]
    if m := re.search(r"priority for a visit: (\d+)", ev, re.I): S["priority"] = m[1]
    kinds = tuple(re.sub(r"\(.*?\)|says .*|: .*|looks closest.*|closest name.*|\d+", "", w).strip() for w in why.split("; ") if w); p = float(S.get("p1", 0)); top = S.get("name1")
    shape = (F.get("Status", ""), kinds, re.sub(r"\d+(\.\d+)?", "#", F.get("Problems with the input", "")), sum(p >= x for x in (50, 70, 85, 95)), float(S.get("priority", 0)) >= 50, re.sub(r"most like .*|probably .*", "", S["answer"]) if "do not know" in S["answer"] else "", S.get("sound") == top, S.get("photo") == top)
    return S, "|".join(map(str, shape))


def pattern(note, ev):
    """Turn an approved note into a pattern with its names and numbers taken out. None when a part could be read two ways."""
    S, shape = slots(ev); t = " ".join(note.split()); num = {}
    for k, v in S.items():
        if k[0] == "p" and v.isdigit(): num.setdefault(v, []).append(k)
    for k in ("answer", "sound", "photo", "name1", "name2", "name3"):
        if S.get(k) and S[k] != "None of the known species": t = re.sub(rf"\b{re.escape(S[k])}\b", "{" + k + "}", t, flags=re.I)
    bad = []
    def put(m):
        ks = num.get(m[0], [])
        if len(ks) != 1: bad.append(m[0]); return m[0]
        return "{" + ks[0] + "}"
    t = re.sub(r"(?<![{\w])\d+(?:\.\d+)?", put, t); rest = re.sub(r"\{\w+\}", "", t).lower()
    return None if bad or any(re.search(rf"\b{re.escape(s)}", rest) for s in _names()) else (shape, t)


@lru_cache
def _book(): f = Path(__file__).parents[1] / "models/phrases.json"; return json.loads(f.read_text()) if f.exists() else {}


def note(o):
    """A note in the wording Adaption improved, filled in from this evidence and checked against it. If none fits, the plain one."""
    ev = evidence(o); S, shape = slots(ev)
    for t in _book().get(shape, []):
        try: n = t.format(**S)
        except (KeyError, IndexError, ValueError): continue
        n = re.sub(r"(^|[.!?] )([a-z])", lambda m: m[1] + m[2].upper(), n)
        if not check(n, ev): return n
    return write(o)
