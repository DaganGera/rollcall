"""Field notes: the evidence behind an answer, written as a short note a ranger can act on.

Any note, whoever or whatever wrote it, has to pass `check` first: every number and every species in it must already be in the evidence, and doubt must stay doubt."""
import re
from functools import lru_cache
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
