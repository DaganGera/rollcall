"""The visit loop: visits are evidence, results count once reviewed, and the plan always fits what is left."""
import numpy as np, pytest
from rollcall import field as F
rng = np.random.default_rng(0); P = rng.dirichlet(np.ones(16) * .4, 500)
now = lambda p: p[..., F.NOW].sum(-1); lost = lambda p: p[..., F.LOST].sum(-1)


@pytest.fixture
def m(tmp_path): return F.Mission(tmp_path / "log.sqlite")


def test_a_look_moves_the_odds_the_right_way_by_the_textbook_amount():
    q = now(P); yes, no = F.after(P, True), F.after(P, False); assert np.allclose(yes.sum(1), 1) and np.allclose(no.sum(1), 1); assert (now(yes) >= q - 1e-9).all() and (now(no) <= q + 1e-9).all()
    assert np.allclose(now(yes), q * F.FIND / (q * F.FIND + (1 - q) * (1 - F.TRUE_NO))); assert np.allclose(now(no), q * (1 - F.FIND) / (q * (1 - F.FIND) + (1 - q) * F.TRUE_NO))


def test_an_unusable_look_changes_nothing(): assert (F.after(P, None) == P).all()


def test_not_seeing_an_animal_is_not_proof_it_is_gone(): p = np.full((1, 16), 1 / 16); assert .05 < now(F.after(p, False))[0] < .5


def test_a_visit_is_never_expected_to_do_harm_and_certainty_is_worth_nothing():
    assert (F.worth(P) >= 0).all(); sure = np.eye(16); assert np.allclose(F.worth(sure), 0); assert F.worth(P, .95).mean() > F.worth(P, .6).mean() > 0


def test_worth_matches_playing_the_visit_out():
    p = P[int(F.worth(P).argmax())]; r = np.random.default_rng(1); there = r.random(20000) < now(p); saw = np.where(there, r.random(20000) < F.FIND, r.random(20000) > F.TRUE_NO); after = np.where(saw, F.risk(F.after(p, True)), F.risk(F.after(p, False))); assert abs(F.risk(p) - after.mean() - F.worth(p)) < .01


def test_the_first_plan_keeps_every_rule_and_is_the_one_on_file(m):
    import pandas as pd; p = m.plan(); assert sum(x["cost"] for x in p) <= 30 and len({x["site_id"] for x in p}) == len(p); assert all(sum(x["region"] == r for x in p) >= 2 for r in ("NORTH", "CENTRAL", "SOUTH")); assert all(m.blind[m._site(x["site_id"])] for x in p)
    assert {x["site_id"] for x in p} == set(pd.read_csv(F.ROOT / "outputs/ghost/field_plan.csv").site_id)


def test_a_result_counts_only_after_someone_else_reviews_it(m):
    a = m.plan()[0]; r = m.result(a["site_id"], "ravi", seen=["SP04"]); assert (m.state()["path"] == m.start).all() and m.state()["waiting"] == [r]
    with pytest.raises(ValueError, match="Somebody else"): m.review(r, "ravi")
    m.review(r, "meena"); s = m.state(); assert s["counted"] == [r]; moved = np.abs(s["path"] - m.start).sum(1) > 1e-9; assert moved.sum() == 1


def test_rejected_unusable_and_retracted_results_do_not_count_but_still_cost(m):
    a, b, c = m.plan()[:3]; r = m.result(a["site_id"], "ravi", seen=["SP01"]); m.review(r, "meena", reject="wrong site"); u = m.result(b["site_id"], "ravi", not_seen=["SP01"], usable=False); m.review(u, "meena"); x = m.result(c["site_id"], "ravi", not_seen=["SP01"]); m.review(x, "meena"); assert m.state()["counted"] == [x]
    m.retract(x, "meena", "photo was of another site"); s = m.state(); assert np.allclose(s["path"], m.start) and s["counted"] == []; assert s["spent"] == a["cost"] + b["cost"] + c["cost"]; assert len(m.events()) == 7          # nothing was erased


def test_sending_the_same_result_twice_changes_nothing(m):
    a = m.plan()[0]["site_id"]
    for _ in range(2): m.result(a, "ravi", seen=["SP04"], id="R-phone-1"); m.review("R-phone-1", "meena")
    s = m.state(); assert s["spent"] == m.cost[m._site(a)] and len(m.events()) == 2
    with pytest.raises(ValueError, match="different contents"): m.result(a, "ravi", not_seen=["SP04"], id="R-phone-1")


def test_the_next_plan_uses_only_what_is_left(m):
    first = m.plan()
    for x in first[:4]: r = m.result(x["site_id"], "ravi", not_seen=["SP07"]); m.review(r, "meena")
    held = m.assign(first[4]["site_id"], "ravi"); m.assign(first[4]["site_id"], "ravi", held); p = m.plan(); s = m.state(); gone = {x["site_id"] for x in first[:5]}; assert not gone & {x["site_id"] for x in p}; assert s["spent"] + s["held"] + sum(x["cost"] for x in p) <= 30
    for r in ("NORTH", "CENTRAL", "SOUTH"): assert sum(m.region[m._site(z)] == r for z in gone) + sum(x["region"] == r for x in p) >= 2


def test_the_log_survives_a_restart(m, tmp_path):
    r = m.result(m.plan()[0]["site_id"], "ravi", seen=["SP04"]); m.review(r, "meena"); again = F.Mission(tmp_path / "log.sqlite"); assert np.allclose(again.state()["path"], m.state()["path"]) and again.plan() == m.plan()


def test_a_second_look_at_one_site_counts_for_less(m):
    a = m.plan()[0]["site_id"]; q = []; j = m._site(a) * len(m.species) + 3
    for _ in range(3): q.append(now(m.state()["path"][j])); m.review(m.result(a, "ravi", not_seen=["SP04"], cost=0), "meena")
    odds = np.log(np.array(q) / (1 - np.array(q))); assert abs(odds[2] - odds[1]) < abs(odds[1] - odds[0])


def test_impossible_plans_and_bad_entries_are_refused(m):
    with pytest.raises(ValueError, match="No plan fits"): F.choose([1, 1], [9, 9], ["A", "B"], 10, {"A": 1, "B": 1})
    with pytest.raises(ValueError, match="Not enough"): F.choose([1], [1], ["A"], 10, {"A": 2})
    for bad in (lambda: m.result("SITE-999", "ravi"), lambda: m.result("SITE-114", "ravi", seen=["TIGER"]), lambda: m.result("SITE-114", "ravi", ["SP01"], ["SP01"]), lambda: m.result("SITE-114", ""), lambda: m.review("R-9", "meena")):
        with pytest.raises(ValueError): bad()
    assert m.events() == []


def test_the_site_can_practise_without_saving():
    from fastapi.testclient import TestClient; from rollcall.server import app
    c = TestClient(app); a = c.post("/api/visits", json=[]).json(); site = a["plan"][0]["site_id"]; b = c.post("/api/visits", json=[dict(site=site, not_seen=["SP04"])]).json(); assert b["visited"] == [site] and site not in {x["site_id"] for x in b["plan"]} and b["changes"][0]["present_now"] < b["changes"][0]["present_now_before"]
    assert c.post("/api/visits", json=[]).json() == a; assert c.post("/api/visits", json=[dict(site="nowhere")]).status_code == 422
