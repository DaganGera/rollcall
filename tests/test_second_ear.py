"""The second listener: what it may say, when it must stay quiet, and that Varugai still works without it."""
import json
import numpy as np, pytest
from rollcall import second_ear as ear, sound as snd
from rollcall.predict import INFO, KNOWN, RENAMED, perch_labels, predict

there = (ear.ROOT / "models" / ear.FILE).exists()


def scores(name, value=14.):
    """Perch's scores for a recording in which only one species is heard."""
    x = np.full((3, len(perch_labels())), -5.); x[1, list(perch_labels()).index(name)] = value; return x


def test_every_name_points_at_the_right_column():
    z = ear.local(); P = np.array(perch_labels()); k = z["perch"] >= 0; assert all(RENAMED.get(b, b) == a for a, b in zip(z["names"][k], P[z["perch"][k]])) and len(set(z["names"])) == len(z["names"])
    i = int(np.flatnonzero(z["names"] == "Pavo cristatus")[0]); assert P[z["perch"][i]] == "Pavo cristatus" and "Homo sapiens" not in z["names"]


def test_chances_add_up_and_a_clear_call_wins():
    t = ear.table(scores("Pavo cristatus"), None); p = ear.weigh(t, ear.fit()["perch alone"]); assert p.sum() == pytest.approx(1) and (p >= 0).all() and ear.local()["names"][p[:-1].argmax()] == "Pavo cristatus"


def test_nothing_clear_means_none_of_these():
    p = ear.weigh(ear.table(np.full((2, len(perch_labels())), -5.), None), ear.fit()["perch alone"]); assert p[:-1].max() < .5


def test_two_listeners_that_agree_are_surer_than_one():
    z = ear.local(); w = ear.fit()["both"]; i = int(np.flatnonzero(z["names"] == "Pavo cristatus")[0]); b = np.full(int(z["birdnet"].max()) + 1, 1e-4); alone = ear.weigh(ear.table(scores("Pavo cristatus"), b), w)[i]; b[z["birdnet"][i]] = .8; assert ear.weigh(ear.table(scores("Pavo cristatus"), b), w)[i] > alone


def test_short_long_and_silent_sounds_are_cut_into_three_second_pieces():
    for n in (100, ear.SPAN, 40 * snd.SR): w = ear.windows(np.random.default_rng(0).normal(size=n).astype(np.float32)); assert w.shape[1] == ear.SPAN and 1 <= len(w) <= 12 and np.isfinite(w).all()
    assert np.isfinite(ear.windows(np.zeros(ear.SPAN * 2, np.float32))).all()


def test_without_its_file_perch_is_used_alone(monkeypatch):
    monkeypatch.setattr(ear, "FILE", "missing.onnx"); assert ear.birdnet(np.zeros(ear.SPAN)) is None and ear.cuts() == (.5, ear.fit()["perch alone"]["cut"]); assert ear.name(scores("Pavo cristatus"), np.zeros(ear.SPAN))[0][0] == "Pavo cristatus"


@pytest.mark.skipif(not there, reason="run tools/get_models.py")
def test_it_never_names_a_taught_species_as_a_stranger():
    ours = {INFO[c]["sci"] for c in KNOWN}
    for f in sorted((ear.ROOT / "web/samples").glob("*.ogg"))[:4]:
        r = predict(sound=f); S = r["sound"]
        if S and S.get("found"): assert S["best_guess_off"] not in ours and 0 <= S["off_fit"] <= 1 and json.dumps(S["names"])
