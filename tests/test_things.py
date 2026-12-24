"""Things that are not animals, several animals at once, and rare animals it was never taught."""
import io
from pathlib import Path
import numpy as np, pytest
from PIL import Image
from rollcall import things
from rollcall.predict import INFO, KNOWN, RENAMED, common_names, label, lead, predict, spoken
from test_sound import check
S = Path(__file__).parents[1] / "web/samples"
def photo(n): return (S / f"{n}.jpg").read_bytes()
def beside(*names, h=600):
    im = [Image.open(S / f"{n}.jpg").convert("RGB") for n in names]; im = [i.resize((int(i.width * h / i.height), h)) for i in im]; out = Image.new("RGB", (sum(i.width for i in im), h)); x = 0
    for i in im: out.paste(i, (x, 0)); x += i.width
    b = io.BytesIO(); out.save(b, "JPEG", quality=92); return b.getvalue()


def test_a_bottle_is_not_an_animal():
    o = check(predict(image=photo("bottle"))); assert o["status"] == "noise" and o["thing"] and o["answer"].startswith("Not an animal"); assert o["species"] is None and "do not know" not in o["answer"]


def test_a_known_animal_beside_strangers():
    o = check(predict(image=photo("friends"))); A = o["image"]["animals"]; assert len(A) >= 2 and any(a["name"] == "Chital" for a in A) and any(a["status"] != "known" for a in A)


def test_a_herd_is_counted():
    o = check(predict(image=photo("herd"))); assert o["species"] == "chital" and o["image"]["count"] >= 4 and any("animals in the photo" in x for x in o["because"])


def test_two_known_species_are_both_named():
    o = check(predict(image=beside("clash", "gaur"))); assert {"tiger", "gaur"} <= {a["code"] for a in o["image"]["animals"]}; assert "Tiger" in o["answer"] and "Gaur" in o["answer"] and o["status"] == "known"


def test_a_thing_beside_an_animal_does_not_hide_it(): o = check(predict(image=beside("bottle", "clash"))); assert o["status"] != "noise" and "tiger" in {a["code"] for a in o["image"]["animals"]}


def test_a_rare_animal_it_was_never_taught_gets_a_name():
    o = check(predict(image=photo("tahr"))); assert o["status"] == "unfamiliar" and o["species"] is None and "Nilgiri tahr" in o["answer"] and "never taught" in o["answer"]


def test_weak_guesses_stay_hidden():
    I = dict(found=True, lead="Nilgiritragus hylocrius", lead_p=.3); assert lead(None, I) is None; assert lead(None, I | dict(lead_p=.9)) == ("Nilgiritragus hylocrius", "photo"); assert lead(None, I | dict(lead_p=.9, lead="Panthera tigris")) is None


def test_old_names_lead_to_new_ones(): assert all(v in common_names() for v in RENAMED.values()) and spoken("Nilgiritragus hylocrius") == "Nilgiri tahr" and spoken("Buceros bicornis") == "great hornbill"


def test_overlap(): assert things.iou((0, 0, 2, 2), [(0, 0, 2, 2), (2, 2, 4, 4), (1, 0, 3, 2)]).round(2).tolist() == [1, 0, .33]


def test_every_animal_is_shown_with_a_name_or_a_kind():
    o = predict(image=photo("friends")); L = [a["label"] for a in o["image"]["animals"]]; assert "Chital" in L and any("langur" in x for x in L) and not {"Unfamiliar", "Not sure"} & set(L); assert o["heading"].startswith("Chital and") and "langur" in o["heading"]


def test_the_heading_leads_with_the_best_name_and_the_answer_keeps_the_doubt():
    o = predict(image=photo("tahr")); assert o["heading"] == "Nilgiri tahr" and o["answer"].startswith("Probably") and o["status"] == "unfamiliar" and o["image"]["animals"][0]["match"] > .5


def test_a_weak_match_gets_a_kind_not_a_name():
    A = [dict(status="unfamiliar")]; label(A, [("Buceros bicornis", .3, "bird")], [np.r_[np.where(np.array([INFO[c]["group"] == "bird" for c in KNOWN]), .02, 0.), .5]]); assert A[0]["label"] == "Bird" and "closest" not in A[0]


def test_a_less_clear_animal_takes_the_name_of_the_clear_one_beside_it():
    A = [dict(status="unfamiliar") for _ in range(3)]; o = np.full(len(KNOWN) + 1, .01); near = [("Semnopithecus entellus", .8, "mammal"), ("Macaca radiata", .3, "mammal"), ("Macaca radiata", .3, "mammal")]
    label(A, near, [o] * 3, [[], ["Macaca radiata", "Semnopithecus entellus"], ["Macaca radiata"]]); assert A[0]["label"] == A[1]["label"] and "langur" in A[1]["label"] and A[1]["match"] is None and "langur" not in A[2]["label"]
