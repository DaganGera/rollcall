"""The organisers' two briefs, turned into checks. Each test names the sentence it is about."""
import csv, json, os, shutil, subprocess, sys; from pathlib import Path
import numpy as np, pandas as pd, pytest
R = Path(__file__).parents[1]; G, D, S = R / "outputs/ghost", R / "data/ghost", R / "web/samples"
CUT = "import socket\ndef no(*a, **k): raise OSError('the network is cut for this test')\nsocket.socket.connect = no; socket.create_connection = no; socket.getaddrinfo = no\n"
def offline(tmp, *args):
    """Runs one of our commands with every outgoing connection refused, worker processes included."""
    (tmp / "cut").mkdir(); (tmp / "cut/sitecustomize.py").write_text(CUT); env = dict(os.environ, PYTHONPATH=str(tmp / "cut")); assert "network is cut" in subprocess.run([sys.executable, "-c", "import socket; socket.create_connection(('example.org', 80))"], env=env, capture_output=True, text=True).stderr; subprocess.run([sys.executable, "-m", *map(str, args)], check=True, cwd=R, env=env, timeout=600)
def table(n): return pd.read_csv(G / f"{n}.csv")


def test_presence_probability_in_every_survey_period():
    """"Determine the probability of species presence across all survey periods." """
    p = table("occupancy_probabilities"); assert len(p) == 120 * 10 * 4 and not p.duplicated(["site_id", "species_id", "wave"]).any() and p.probability.between(0, 1).all() and not p.probability.isna().any()


def test_uncertainty_is_stated():
    """"Quantify uncertainty" """
    p, t = table("occupancy_probabilities"), table("trend_verdicts"); assert ((p.low <= p.probability + 1e-6) & (p.probability <= p.high + 1e-6)).all() and (p.high - p.low).max() > .2 and (t.low <= t.high).all()


def test_real_losses_and_misleading_trends_are_told_apart():
    """"Identify genuine local species losses and misleading biodiversity trends." """
    v, t = table("site_species_verdicts"), table("trend_verdicts"); assert len(v) == 1200 and {"genuine loss", "false loss (still there)", "hidden loss", "undecidable"} <= set(v.verdict); assert {"genuine decline", "misleading decline"} <= set(t.verdict)


def test_field_plan_keeps_to_the_budget():
    """"Field-verification budget: 30 resource units. Select at least two sites in each region." """
    f, s = table("field_plan"), pd.read_csv(D / "sites.csv").set_index("site_id"); cost = s.loc[f.site_id, "audit_cost"]; assert cost.sum() <= 30 and (cost.to_numpy() == f.cost.to_numpy()).all() and f.site_id.is_unique; n = s.loc[f.site_id, "region"].value_counts(); assert set(n.index) == set(s.region) and n.min() >= 2


def test_blind_sites_stay_blind():
    """"BLIND sites must be analysed independently of hidden ground truth." No label exists for them, and the plan visits only them."""
    p, known = table("occupancy_probabilities"), set(pd.read_csv(D / "reference_occupancy.csv").site_id); blind = set(p[p.split == "BLIND"].site_id); assert len(blind) == 60 and not blind & known and set(table("field_plan").site_id) <= blind


def test_regions_are_ranked():
    """"high-priority regions for scientific investigation" """
    r = table("region_priority"); assert set(r.region) == {"NORTH", "CENTRAL", "SOUTH"} and r.priority.is_monotonic_decreasing


def test_data_repairs_are_counted():
    """"address data inconsistencies" """
    q = json.loads((G / "summary.json").read_text())["repairs"]; assert q["surveys: duplicate rows dropped"] == 104 and q["detector_outputs: duplicate rows dropped"] == 1037 and q["surveys: sensor recorded nothing (0 active minutes)"] > 0


def test_secret_mission_rebuilds_with_the_network_cut(tmp_path):
    """"Core processing must function offline." Rebuilt from the raw tables, the answer is the same one we submitted."""
    offline(tmp_path, "rollcall.ghost_report", D, tmp_path / "out"); a, b = table("occupancy_probabilities"), pd.read_csv(tmp_path / "out/occupancy_probabilities.csv"); k = ["site_id", "species_id", "wave"]; m = a.merge(b, on=k); assert len(m) == 4800 and np.abs(m.probability_x - m.probability_y).max() < .02; assert set(pd.read_csv(tmp_path / "out/field_plan.csv").site_id) == set(table("field_plan").site_id)


def test_recognition_works_with_the_network_cut(tmp_path):
    """Sound, photo, both together, noise, and an own list of names, with no network at all."""
    d = tmp_path / "in"; d.mkdir(); [shutil.copy(S / a, d / b) for a, b in (("koel.ogg", "one.ogg"), ("koel.jpg", "one.jpg"), ("gaur.jpg", "two.jpg"), ("rain.wav", "three.wav"))]
    offline(tmp_path, "rollcall.anylist", "--folder", d, "--labels", "Asian koel, gaur, tiger, noise", "--out", tmp_path / "o.csv"); q = {r["name"]: r["label"] for r in csv.DictReader(open(tmp_path / "o.csv"))}; assert q == dict(one="Asian koel", two="gaur", three="noise")


@pytest.mark.parametrize("name,want", [("koel", "known"), ("tahr", "unfamiliar"), ("rain", "noise"), ("clash", "ambiguous")])
def test_the_four_verdicts(name, want):
    """"The system must intelligently distinguish between": known species, unfamiliar observations, environmental noise, ambiguous observations."""
    from rollcall.predict import predict
    x = {r["id"]: r for r in json.loads((S / "samples.json").read_text())}[name]; o = predict(sound=S / x["sound"] if x.get("sound") else None, image=S / x["image"] if x.get("image") else None); assert o["status"] == want and o["because"] and o["would_overturn"] and 0 <= o["priority"] <= 100
