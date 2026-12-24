import numpy as np, pandas as pd
from rollcall.silence import presence, rates, register, silent_visits_needed
def test_well_calibrated_on_simulated_sites():
    P, Z = [], []
    for s in range(40): r = np.random.default_rng(s); z = r.random(60) < .5; n = np.full(60, 8); k = r.binomial(n, np.where(z, .286, .01)); p, _ = presence(k, n, .7, .01); P.append(p); Z.append(z)
    p, z = np.concatenate(P), np.concatenate(Z); assert ((p > .5) == z).mean() > .92 and abs(z[p > .9].mean() - p[p > .9].mean()) < .03


def test_better_ears_need_fewer_silent_visits(): assert silent_visits_needed(.9) < silent_visits_needed(.4) and silent_visits_needed(.8, calls=.9) < silent_visits_needed(.8, calls=.2)


def test_one_false_alarm_is_not_presence(): p, _ = presence([1, 12, 15, 14, 0], [30] * 5, .8, .05); assert p[0] < .5 < p[1] and p[4] < .1


def test_rates_are_probabilities(): assert all(0 < v["hit"] < 1 and 0 < v["false"] < .2 for s in ("sound", "photo") for v in rates(s).values())


def test_register_from_batch_output():
    o = pd.DataFrame([dict(name=f"{s}{i}", status="known" if s == "A" and i % 2 else "noise", species="asian_koel" if s == "A" and i % 2 else None) for s in "AB" for i in range(20)] + [dict(name="A99", status="unreadable", species=None)]); v = pd.DataFrame(dict(name=o.name, site=o.name.str[0])); t = register(o, v).set_index("site"); assert t.loc["A", "verdict"] == "present" and t.loc["B", "p_present"] < .1 and t.loc["A", "visits"] == 20
