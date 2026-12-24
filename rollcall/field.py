"""From plan to visit to a better plan.

A visit is evidence, not truth: a ranger can miss an animal, or mistake one. And seeing an animal today says little for certain about four surveys ago.
So a site is worth what a visit is expected to teach (the expected value of sample information), worked out over both possible results of looking for each species.
Results are kept in a log that is only ever added to. A result counts once somebody has reviewed it, a retracted one stops counting, and everything can be replayed.

    python -m rollcall.field plan                                                 what to do next, inside what is left of the 30 units
    python -m rollcall.field assign SITE-114 --by ravi
    python -m rollcall.field result SITE-114 --seen SP04 --not-seen SP07,SP03 --by ravi [--unusable]
    python -m rollcall.field review R-0001 --by meena [--reject "wrong site"]     only now do the odds change
    python -m rollcall.field retract R-0001 --by meena --why "photo was of another site"
    python -m rollcall.field status
"""
import argparse, datetime, json, sqlite3, sys
from pathlib import Path
import numpy as np, pandas as pd
from .ghost_model import PATHS
ROOT = Path(__file__).parents[1]; NOW, WAS = PATHS[:, 3] == 1, PATHS[:, 0] == 1; LOST = WAS & ~NOW
FIND, TRUE_NO = .85, .98          # assumed, not measured: a proper visit finds a species that is there 85% of the time, and reports an absent one 2% of the time
AGAIN = .5                        # a second look at the same site is not independent of the first, so it counts half


def after(path, seen, find=FIND, true_no=TRUE_NO, weight=1.):
    """Histories after one look for a species. seen: True, False, or None when the look was unusable, which changes nothing."""
    path = np.asarray(path, float)
    if seen is None: return path
    l = np.where(NOW, find, 1 - true_no) if seen else np.where(NOW, 1 - find, true_no); p = path * l ** weight; return p / p.sum(-1, keepdims=True)


def risk(path):
    """Chance of being wrong about "is it here now?" plus chance of being wrong about "was it lost?"."""
    q, l = path[..., NOW].sum(-1), path[..., LOST].sum(-1); return np.minimum(q, 1 - q) + np.minimum(l, 1 - l)


def worth(path, find=FIND, true_no=TRUE_NO):
    """How much of that risk one look is expected to remove. Never negative: a look that could not change any decision is worth nothing."""
    path = np.asarray(path, float); q = path[..., NOW].sum(-1); yes = q * find + (1 - q) * (1 - true_no); return np.maximum(risk(path) - yes * risk(after(path, True, find, true_no)) - (1 - yes) * risk(after(path, False, find, true_no)), 0)


def choose(value, cost, region, budget, need):
    """Exact best set of sites inside the budget with at least need[r] in region r. An impossible request is an error, never a quietly broken plan."""
    from scipy.optimize import milp, LinearConstraint
    value, cost, region = np.asarray(value, float), np.asarray(cost, float), np.asarray(region); short = [r for r, n in need.items() if n > (region == r).sum()]
    if short: raise ValueError(f"Not enough unvisited sites left in {', '.join(short)}")
    if not len(value): return np.zeros(0, bool)
    con = [LinearConstraint(cost, ub=budget)] + [LinearConstraint((region == r).astype(float), lb=n) for r, n in need.items() if n > 0]; r = milp(-(value + 1e-9), constraints=con, integrality=np.ones(len(value)), bounds=(0, 1))
    if r.x is None: raise ValueError(f"No plan fits: {budget:g} units are left and the regions still need {need}")
    return r.x.round().astype(bool)


class Mission:
    def __init__(self, log=None, data=ROOT / "data/ghost", results=ROOT / "outputs/ghost", budget=30, per_region=2):
        z = np.load(Path(results) / "histories.npz"); self.sites, self.species, self.start = z["sites"].astype(str), z["species"].astype(str), z["path"].astype(float); self.weight, self.blind = z["weight"].astype(float), z["blind"]; s = pd.read_csv(Path(data) / "sites.csv").set_index("site_id").loc[self.sites]; self.region, self.cost = s.region.to_numpy().astype(str), s.audit_cost.to_numpy(float); self.budget, self.per_region = budget, per_region
        self.db = sqlite3.connect(str(log) if log else ":memory:", isolation_level=None); self.db.execute("create table if not exists events (n integer primary key autoincrement, id text unique, kind text, site text, body text, by text, at text)")

    # ---- the log: rows are added, never changed ----
    def events(self): return [dict(n=n, id=i, kind=k, site=s, by=b, at=a, **json.loads(j)) for n, i, k, s, j, b, a in self.db.execute("select n, id, kind, site, body, by, at from events order by n")]

    def add(self, kind, site, by, id=None, **body):
        if not str(by or "").strip(): raise ValueError("Say who did this")
        body = json.dumps(body, sort_keys=True); self.db.execute("begin immediate")
        try:
            id = id or f"{kind[0].upper()}-{self.db.execute('select count(*) from events where kind = ?', (kind,)).fetchone()[0] + 1:04d}"; old = self.db.execute("select kind, site, body from events where id = ?", (id,)).fetchone()
            if old and old != (kind, site, body): raise ValueError(f"{id} is already in the log with different contents")          # the same event sent twice is harmless; a different one is not
            if not old: self.db.execute("insert into events (id, kind, site, body, by, at) values (?, ?, ?, ?, ?, ?)", (id, kind, site, body, str(by).strip(), datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")))
            self.db.execute("commit"); return id
        except BaseException: self.db.execute("rollback"); raise

    def _site(self, site):
        if site not in self.sites: raise ValueError(f"There is no site {site}")
        return int(np.where(self.sites == site)[0][0])

    def assign(self, site, by, id=None):
        i = self._site(site); s = self.state()
        if site in s["assigned"] or (id and any(e["id"] == id for e in self.events())): return self.add("assign", site, by, id or s["assigned"][site], cost=float(self.cost[i]))
        if self.cost[i] > s["left"]: raise ValueError(f"{site} costs {self.cost[i]:g} units and only {s['left']:g} are left")
        return self.add("assign", site, by, id, cost=float(self.cost[i]))

    def result(self, site, by, seen=(), not_seen=(), usable=True, cost=None, note="", id=None):
        i = self._site(site); seen, not_seen = sorted(set(seen)), sorted(set(not_seen)); bad = [x for x in seen + not_seen if x not in self.species]
        if bad: raise ValueError(f"Unknown species: {', '.join(bad)}")
        if set(seen) & set(not_seen): raise ValueError("A species cannot be both seen and not seen on one visit")
        return self.add("result", site, by, id, seen=seen, not_seen=not_seen, usable=bool(usable), cost=float(self.cost[i] if cost is None else cost), note=str(note)[:500])

    def _result(self, ref):
        e = next((e for e in self.events() if e["id"] == ref and e["kind"] == "result"), None)
        if not e: raise ValueError(f"There is no result {ref}")
        return e

    def review(self, ref, by, reject=None):
        e = self._result(ref)
        if e["by"] == str(by).strip(): raise ValueError("Somebody else has to review it")
        return self.add("verdict", e["site"], by, f"V-{ref}", ref=ref, accept=not reject, why=reject or "")

    def retract(self, ref, by, why):
        if not str(why or "").strip(): raise ValueError("Say why")
        return self.add("retraction", self._result(ref)["site"], by, f"X-{ref}", ref=ref, why=why)

    # ---- what the log adds up to ----
    def state(self):
        """Replays the whole log from the beginning, so the same log always gives the same answer."""
        E = self.events(); verdict = {e["ref"]: e["accept"] for e in E if e["kind"] == "verdict"}; gone = {e["ref"] for e in E if e["kind"] == "retraction"}; path = self.start.copy(); looks = {}; counted = []; results = [e for e in E if e["kind"] == "result"]
        for e in results:
            if not verdict.get(e["id"]) or e["id"] in gone or not e["usable"]: continue
            i = self._site(e["site"]); counted.append(e["id"])
            for x, v in [(x, True) for x in e["seen"]] + [(x, False) for x in e["not_seen"]]: j = i * len(self.species) + int(np.where(self.species == x)[0][0]); path[j] = after(path[j], v, weight=AGAIN ** looks.get(j, 0)); looks[j] = looks.get(j, 0) + 1
        visited = {e["site"] for e in results}; assigned = {e["site"]: e["id"] for e in E if e["kind"] == "assign" and e["site"] not in visited}; spent = sum(e["cost"] for e in results); held = sum(e["cost"] for e in E if e["kind"] == "assign" and e["site"] in assigned)
        done = {e["site"] for e in results if e["usable"] and e["id"] not in gone and verdict.get(e["id"], True)}; return dict(path=path, counted=counted, waiting=[e["id"] for e in results if e["id"] not in verdict and e["id"] not in gone], retracted=sorted(gone), visited=visited, done=done, assigned=assigned, spent=spent, held=held, left=self.budget - spent - held)

    def site_worth(self, path, **k): v = self.weight * worth(path, **k); return v.reshape(len(self.sites), -1)

    def plan(self, **k):
        """The best use of what is left: visited and assigned sites are out, their units are gone, and each region still gets its two sites."""
        s = self.state(); v = self.site_worth(s["path"], **k); busy = s["visited"] | set(s["assigned"]); free = np.where(self.blind & ~np.isin(self.sites, list(busy)))[0]; need = {str(r): max(0, self.per_region - sum(self.region[self._site(x)] == r for x in s["done"] | set(s["assigned"]))) for r in sorted(set(self.region))}
        pick = free[choose(v[free].sum(1), self.cost[free], self.region[free], s["left"], need)]; q, l = s["path"][:, NOW].sum(1).reshape(v.shape), s["path"][:, LOST].sum(1).reshape(v.shape); rows = []
        for i in sorted(pick, key=lambda i: -v[i].sum()): top = np.argsort(-v[i])[:3]; rows.append(dict(site_id=str(self.sites[i]), region=str(self.region[i]), cost=int(self.cost[i]), value=round(float(v[i].sum()), 3), look_for="; ".join(f"{self.species[j]} (present now {q[i, j]:.0%}, lost {l[i, j]:.0%})" for j in top)))
        return rows

    def table(self):
        s = self.state(); q, l = s["path"][:, NOW].sum(1), s["path"][:, LOST].sum(1); q0, l0 = self.start[:, NOW].sum(1), self.start[:, LOST].sum(1); n = len(self.species)
        return pd.DataFrame(dict(site_id=np.repeat(self.sites, n), region=np.repeat(self.region, n), species_id=np.tile(self.species, len(self.sites)), present_now_before=q0.round(4), present_now=q.round(4), lost_before=l0.round(4), lost=l.round(4)))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("what", choices=["plan", "assign", "result", "review", "retract", "status"]); a.add_argument("ref", nargs="?"); a.add_argument("--log", default="field_log.sqlite"); a.add_argument("--by", default=""); a.add_argument("--seen", default=""); a.add_argument("--not-seen", default=""); a.add_argument("--unusable", action="store_true"); a.add_argument("--cost", type=float); a.add_argument("--note", default=""); a.add_argument("--reject"); a.add_argument("--why"); a.add_argument("--out"); a = a.parse_args(); cut = lambda t: [x.strip().upper() for x in t.split(",") if x.strip()]
    try:
        M = Mission(a.log)
        if a.what in ("assign", "result", "review", "retract") and not a.ref: raise ValueError("Say which site or which result")
        if a.what == "assign": print("assigned", M.assign(a.ref, a.by))
        if a.what == "result": print("recorded", M.result(a.ref, a.by, cut(a.seen), cut(a.not_seen), not a.unusable, a.cost, a.note), "- it counts once somebody else reviews it")
        if a.what == "review": print("reviewed", M.review(a.ref, a.by, a.reject))
        if a.what == "retract": print("retracted", M.retract(a.ref, a.by, a.why))
        s = M.state(); print(f"units: {s['spent']:g} spent, {s['held']:g} held, {s['left']:g} left | counted {s['counted']} | waiting for review {s['waiting']} | retracted {s['retracted']}")
        if a.what in ("plan", "review", "retract"): p = pd.DataFrame(M.plan()); print(p.to_string(index=False) if len(p) else "Nothing left to visit inside the budget"); a.out and p.to_csv(a.out, index=False)
        if a.what == "status": t = M.table(); c = t[(t.present_now - t.present_now_before).abs() > .001]; print(c.to_string(index=False) if len(c) else "No reviewed result has changed anything yet"); a.out and t.to_csv(a.out, index=False)
    except ValueError as e: sys.exit(str(e))


if __name__ == "__main__": main()
