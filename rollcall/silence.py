"""Where the two missions meet: how much is a silent recording worth?

The recogniser's own hit rate and false-alarm rate, measured per species on held-out recordists, become the evidence weights of a
presence model. Hearing nothing from a species the system rarely hears proves little; hearing nothing from one it never misses proves a lot.
How often an animal calls during a visit cannot be measured from clips, so it is estimated from the visits themselves or left to the user.

    python -m rollcall.silence observations.csv visits.csv --out presence.csv
        observations.csv  written by rollcall.predict --folder ... --out observations.csv
        visits.csv        two columns, name and site
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from .species import INFO, KNOWN
ROOT = Path(__file__).parents[1]; A = np.linspace(.02, .98, 49); PSI = np.linspace(.02, .98, 49)


def rates(sense="sound", weather="clean", path=ROOT / "outputs/named_test.csv"):
    """Hit and false-alarm rate per species, pulled toward the average species when there are few test clips (eight clips' worth of prior)."""
    t = pd.read_csv(path); t = t[(t.sense == sense) & (t.what == {"rain": "noisy", "night": "night"}.get(weather, "clean"))]; own = t[t.code.isin(KNOWN)]; mean = (own.named == own.code).mean(); out = {}
    for c in KNOWN:
        h, o = own[own.code == c], t[t.code != c]
        if len(h): out[c] = dict(n=len(h), hit=((h.named == c).sum() + 8 * mean) / (len(h) + 8), false=((o.named == c).sum() + .5) / (len(o) + 1))
    return out


def silent_visits_needed(hit, calls=.3, sure=.95, prior=.5):
    """Visits in a row without a detection before absence is 95% certain, if the animal calls on a share `calls` of visits."""
    miss = 1 - calls * hit; need = np.log((1 - sure) / sure * (1 - prior) / prior) / np.log(miss); return int(np.ceil(need))


def presence(k, n, hit, false):
    """k detections in n visits per site -> P(present) per site, with calling rate and occupancy inferred across the sites together."""
    k, n = np.asarray(k, float)[:, None], np.asarray(n, float)[:, None]; d = A * hit + (1 - A) * false; one = k * np.log(d) + (n - k) * np.log(1 - d); zero = k * np.log(false) + (n - k) * np.log(1 - false)
    L1, L0 = one[:, :, None] + np.log(PSI), zero[:, :, None] + np.log(1 - PSI); T = np.logaddexp(L1, L0); w = T.sum(0); w = np.exp(w - w.max()); w /= w.sum(); return (np.exp(L1 - T) * w).sum((1, 2)), float((w.sum(1) * A).sum())


def register(obs, visits, sense="sound"):
    m = obs.merge(visits[["name", "site"]], on="name"); m = m[m.status != "unreadable"]; R = rates(sense); g = m.groupby("site"); n = g.size(); out = []
    for c, r in R.items():
        k = m[(m.status == "known") & (m.species == c)].groupby("site").size().reindex(n.index).fillna(0)
        if not k.sum(): continue
        p, a = presence(k, n, r["hit"], r["false"]); out += [dict(site=s, species=INFO[c]["common"], visits=int(n[s]), detections=int(k[s]), p_present=round(float(q), 3), verdict="present" if q > .9 else "probably gone" if q < .1 else "keep listening", calls_on=round(a, 2)) for s, q in zip(n.index, p)]
    return pd.DataFrame(out, columns=["site", "species", "visits", "detections", "p_present", "verdict", "calls_on"])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("observations"); a.add_argument("visits"); a.add_argument("--sense", default="sound"); a.add_argument("--out"); a = a.parse_args(); t = register(pd.read_csv(a.observations), pd.read_csv(a.visits), a.sense); t.to_csv(a.out, index=False) if a.out else print(t.to_string(index=False))


if __name__ == "__main__": main()
