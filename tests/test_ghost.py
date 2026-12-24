"""Things that go wrong in real survey files. Each test damages a copy of the data and checks the engine copes."""
import shutil
from pathlib import Path
import numpy as np, pandas as pd, pytest
from sklearn.metrics import roc_auc_score
from rollcall.ghost_data import load
from rollcall.ghost_model import RollCall, PATHS
from rollcall.ghost_report import choose_sites, verdict, pair_probs
SRC = Path(__file__).parents[1] / "data/ghost"


@pytest.fixture
def box(tmp_path):
    for f in SRC.glob("*.csv"): shutil.copy(f, tmp_path)
    return tmp_path


def edit(box, name, fn):
    t = pd.read_csv(box / f"{name}.csv", dtype=str, keep_default_na=False); fn(t).to_csv(box / f"{name}.csv", index=False)


def quick(folder): D = load(folder); return D, RollCall(rounds=1).fit(D)


def healthy(D, M):
    assert np.isfinite(M.q).all() and (M.q > 0).all() and (M.q < 1).all(); assert np.allclose(M.path.sum(1), 1)


def test_percent_text_sentinels_and_padding(box):
    D = load(box); m = D["looks"]
    assert m.score.dropna().between(0, 1).all() and m.effort.between(0, 1).all() and m.noise_index.between(0, 1).all()
    assert D["log"]["model_score: percent text converted"] > 200 and not m.duplicated(["survey_id", "species_id"]).any()


def test_dead_sensor_is_not_an_absence(box):
    """A site whose sensors never ran must fall back to a prior, not to 'everything is extinct'."""
    edit(box, "surveys", lambda t: t.assign(active_minutes=np.where(t.site_id.str.strip().str.upper() == "SITE-001", "0", t.active_minutes)))
    D, M = quick(box); healthy(D, M); k = (D["grid"].site_id == "SITE-001").to_numpy(); assert .15 < M.q[k].mean() < .85


def test_missing_habitat_file(box): (box / "habitat_by_wave.csv").unlink(); D, M = quick(box); healthy(D, M)


def test_unseen_firmware(box): edit(box, "surveys", lambda t: t.assign(firmware=t.firmware.str.replace("F2", "F7"))); D, M = quick(box); healthy(D, M)


def test_whole_wave_missing(box):
    edit(box, "surveys", lambda t: t[t.wave.str.strip().str.upper() != "W2"]); D, M = quick(box); healthy(D, M)
    q = M.q.reshape(-1, 4); assert np.corrcoef(q[:, 2], (q[:, 1] + q[:, 3]) / 2)[0, 1] > .8      # filled in from its neighbours


def test_only_microphones(box):
    edit(box, "surveys", lambda t: t[t.modality.str.strip().str.lower() == "audio"]); D, M = quick(box); healthy(D, M); k = D["grid"].z.notna().to_numpy(); assert roc_auc_score(D["grid"].z[k], M.q[k]) > .85


def test_new_blind_site_with_no_surveys(box):
    edit(box, "sites", lambda t: pd.concat([t, t.iloc[[0]].assign(site_id="SITE-999")])); D, M = quick(box); healthy(D, M)


def test_orphans_are_ignored(box):
    edit(box, "detector_outputs", lambda t: pd.concat([t, t.head(50).assign(survey_id=[f"NOWHERE-{i}" for i in range(50)])])); D = load(box); assert D["log"]["detector_outputs: no matching survey or species"] == 50


def test_blind_answers_never_leak():
    D = load(SRC); blind = D["grid"][D["grid"].z.isna()].site_id.unique(); ref = pd.read_csv(SRC / "reference_occupancy.csv"); assert len(blind) == 60 and not set(blind) & set(ref.site_id)


def test_field_plan_obeys_the_rules():
    r = np.random.default_rng(0)
    for _ in range(25):
        v, c, g = r.random(60), r.integers(1, 6, 60), np.repeat(["N", "C", "S"], 20); s = choose_sites(v, c, g); assert c[s].sum() <= 30 and min((g[s] == x).sum() for x in "NCS") >= 2
    with pytest.raises(ValueError): choose_sites(np.ones(6), np.full(6, 9), ["N", "N", "C", "C", "S", "S"])


def test_verdict_words():
    assert verdict(1, 0, [.9, .02, .05, .03]) == "genuine loss"; assert verdict(1, 0, [.05, .02, .9, .03]) == "false loss (still there)"; assert verdict(1, 1, [.9, .02, .05, .03]) == "hidden loss"; assert verdict(1, 0, [.4, .1, .4, .1]) == "undecidable"
    assert np.allclose(pair_probs(np.full((3, 16), 1 / 16)), .25)


def test_headers_in_capitals(box):
    for f in box.glob("*.csv"): t = f.read_text().split("\n", 1); f.write_text(t[0].upper() + "\n" + t[1])
    D, M = quick(box); healthy(D, M)


def test_regions_are_ranked():
    t = pd.read_csv(Path(__file__).parents[1] / "outputs/ghost/region_priority.csv"); p = pd.read_csv(Path(__file__).parents[1] / "outputs/ghost/field_plan.csv")
    assert t.priority.is_monotonic_decreasing and t.priority.between(0, 100).all() and dict(zip(t.region, t.sites_in_plan)) == p.region.value_counts().to_dict()


def test_repair_list_names_sick_sensors_and_reaches_the_plan():
    from rollcall.ghost_report import equipment
    H = pd.DataFrame([("A", "W3", "audio", .9, .4, 1.), ("B", "W3", "camera", .7, 1., 3.), ("C", "W3", "audio", .2, 1., 1.), ("D", "W0", "audio", .99, .1, 1.)], columns=["site_id", "wave", "sensor", "p_faulty", "hearing", "false_alarm_factor"])
    E, F = equipment(H, pd.DataFrame(dict(site_id=["A", "C"]))); assert list(E.site_id) == ["A", "B"] and "40%" in E.what_is_wrong[0] and "3.0 times" in E.what_is_wrong[1] and list(E.on_the_field_plan) == [True, False]
    assert list(F.equipment) == ["check the microphone", ""] and len(equipment(H.assign(p_faulty=0.), F[["site_id"]])[0]) == 0
