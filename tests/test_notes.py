import csv, sys
from pathlib import Path
import pytest
from rollcall.notes import check, evidence, write
from rollcall.predict import predict
R = Path(__file__).parents[1]; S = R / "web/samples"
KNOWN = "Status: known species\nAnswer: Asian koel\nLikeliest: Asian koel 97%\nWhy: The sound alone says Asian koel (88%)\nPriority for a visit: 1 out of 100"
NEW = "Status: unfamiliar animal, not on the known list\nAnswer: An animal I do not know, most like the hornbills\nLikeliest: None of the known species 95%; Malabar grey hornbill 4%\nPriority for a visit: 60 out of 100"


@pytest.mark.parametrize("note,ev", [("This is most likely an Asian koel, 97% sure. The call alone gives 88%. No visit is needed.", KNOWN), ("We do not know this animal. It looks most like the hornbills, but it is 95% likely to be none of the known species. Visit soon.", NEW)])
def test_honest_notes_pass(note, ev): assert check(note, ev) == []


@pytest.mark.parametrize("note", ["This is most likely an Asian koel, 97% sure. No urgent action is needed.", "This is most likely an Asian koel, 97% sure. Look again for a confirmed match."])
def test_careful_wording_is_not_mistaken_for_a_claim(note): assert check(note, KNOWN) == []


def test_dashboard_check_explains_itself():
    from fastapi.testclient import TestClient
    from rollcall.server import app
    c = TestClient(app); cases = c.get("/api/extras").json()["adaption_cases"]
    ok = c.post("/api/check", json={"case": 0, "note": cases[0]["adaption"]}); assert ok.json() == []
    bad = c.post("/api/check", json={"case": 0, "note": cases[0]["adaption"] + " A tiger is here at 99%."}).json(); assert any("99" in b for b in bad) and any("tiger" in b for b in bad)
    assert c.post("/api/check", json={"case": 99, "note": "x"}).status_code == 404


@pytest.mark.parametrize("note,ev,why", [("This is an Asian koel, 99% sure. No visit is needed.", KNOWN, "number"), ("This is probably an Asian koel, though a tiger may be near.", KNOWN, "species"), ("This is most likely a cuckoo of some kind, seen well.", KNOWN, "does not name"),
    ("This is a hornbill of the forest canopy. Visit soon.", NEW, "doubt as fact"), ("A new hornbill is definitely here, but we do not know which.", NEW, "claims too much"), ("This may be a great hornbill. Visit soon.", NEW, "species"), ("Unknown.", NEW, "length")])
def test_invented_or_overconfident_notes_fail(note, ev, why): assert any(why in b for b in check(note, ev))


@pytest.mark.parametrize("name", ["koel.ogg", "hornbill.ogg", "rain.wav", "tahr.jpg", "empty.jpg", "clash.ogg"])
def test_our_own_notes_always_pass(name): k = "image" if name.endswith("jpg") else "sound"; o = predict(**{k: S / name}); assert check(write(o), evidence(o)) == []


def test_rewritten_notes_are_filtered(tmp_path, monkeypatch):
    sys.path.insert(0, str(R / "tools")); import adaption_run as A; monkeypatch.setattr(A, "D", tmp_path); q = [f"{A.BLUEPRINT[:20]}\n\n{e}" for e in (KNOWN, NEW)]
    A.save("drafts.csv", [dict(prompt=x, completion="") for x in q], ["prompt", "completion"])
    keep, why = A.clean([dict(prompt=q[0], enhanced_prompt="changed", enhanced_completion="Most likely an Asian koel, 97% sure. No visit is needed."), dict(prompt=q[1], enhanced_prompt="changed", enhanced_completion="A great hornbill, 100% sure, sits here today."), dict(prompt="something else", enhanced_prompt="x", enhanced_completion="y")])
    assert [k["completion"][:4] for k in keep] == ["Most"] and "species not in the evidence" in why and why["evidence was altered"] == 1
