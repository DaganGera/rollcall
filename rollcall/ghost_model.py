"""Varugai (the class keeps its first name, RollCall): an occupancy model that lets the resident species report on the sensor.

For each site and species there are 16 possible presence histories over four waves, so the posterior is
computed exactly by enumeration. Each site x wave x sensor carries a hidden health state (hearing loss and
false-alarm inflation) that is inferred from every *other* species there, never from the species in question.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from .ghost_data import HABITAT, WEATHER

PATHS = np.array([[(k >> (3 - t)) & 1 for t in range(4)] for k in range(16)])      # 16 x 4
HEARING = np.array([1, .8, .6, .4, .25, .1, .02]); ALARM = np.array([1, 2.5, 5.])
HEALTH = np.array([(a, b) for b in ALARM for a in HEARING])


def ridge_logit(X, y, w=None, lam=1., prior=None, steps=12):
    """Weighted ridge logistic regression by Newton steps; the first column is an unpenalised intercept."""
    w = np.ones(len(y)) if w is None else w
    b = np.zeros(X.shape[1]); R = np.eye(X.shape[1]) * lam; R[0, 0] = 1e-3
    b0 = np.zeros_like(b) if prior is None else prior
    b[0] = np.log((w @ y + .5) / (w @ (1 - y) + .5)) if prior is None else prior[0]
    for _ in range(steps):
        p = expit(X @ b); g = X.T @ (w * (y - p)) - R @ (b - b0); H = (X * (w * p * (1 - p) + 1e-9)[:, None]).T @ X + R
        st = np.linalg.solve(H, g); b = b + np.clip(st, -4, 4)
        if np.abs(st).max() < 1e-4: break
    return b


def look_features(m, species, firmware_known=True):
    a = (m.modality == "audio").to_numpy(float); c = 1 - a
    f = m.firmware.map({"F1": 0., "F2": 1.}).fillna(.5).to_numpy()
    L = np.log(np.clip(m.effort.to_numpy(float), .01, 1)); suit = np.where(a == 1, m.audio_suitability, m.camera_suitability)
    cols = [np.ones(len(m)), a, f, a * f, L * a, L * c, 2 * (suit - .5) * a, 2 * (suit - .5) * c]
    for w in WEATHER: v = 2 * (m[w].to_numpy(float) - .4); cols += [v * a, v * c]
    for t in ("dawn", "night"):
        for g in ("bird", "nocturnal", "amphibian", "ground"): cols.append(((m.time_of_day == t) & m.guild.str.contains(g)).to_numpy(float))
    for s in species: k = (m.species_id == s).to_numpy(float); cols += [.5 * k * a, .5 * k * c]
    return np.column_stack(cols)


def site_features(grid, species):
    e = ((grid.elevation_m - 1320) / 420).to_numpy(); B = np.column_stack([2 * (grid[HABITAT].to_numpy(float) - .5), e, e ** 2 - 1, 2 * (grid.initial_isolation.to_numpy(float) - .5)])
    cols = [np.ones((len(grid), 1))] + [(grid.species_id == s).to_numpy(float)[:, None] for s in species] + [B]
    for g in sorted(grid.guild.unique()): cols.append(.7 * B * (grid.guild == g).to_numpy(float)[:, None])
    return np.hstack(cols)


def habitat_change(grid):
    """How the site changed since the wave before. Animals leave when a forest is being lost, not only when it is thin."""
    H = grid[HABITAT].to_numpy(float).reshape(-1, 4, len(HABITAT)); d = np.zeros_like(H); d[:, 1:] = H[:, 1:] - H[:, :-1]; return 6 * d.reshape(-1, len(HABITAT))


class SecondListener:
    """A plainer model that hears what the main one leaves out: answers that never arrived, and how strong a "no" was.

    Each look has one of five outcomes (no answer, seen, and a weak, middling or strong "not seen"), learned as a chain of yes/no questions,
    once for looks at a species that is there and once for one that is not. It learns from confirmed sites only."""
    def __init__(self, lam_look=2., lam_site=2.): self.lam_look, self.lam_site = lam_look, lam_site

    @staticmethod
    def _chain(m):
        y, s = m.y.to_numpy(float), m.score.fillna(.15).to_numpy(float); told = np.isfinite(y); no = told & (y == 0)
        return [(np.ones(len(m), bool), told), (told, y == 1), (no, s < .2), (no & (s >= .2), s < .4)]          # (asked of these looks, the answer)

    def fit(self, D, z, w, healthy=None):
        """healthy: the main model's belief that each sensor works. A suspect sensor is learned from less and believed less."""
        g = D["grid"]; m = pd.concat([D["looks"], D["silent"]], ignore_index=True) if len(D.get("silent", ())) else D["looks"]; sp = list(D["species"].species_id); X = look_features(m, sp); c = m.cell.to_numpy(); n = len(g); k = np.arange(n) % 4; trust = np.ones(len(m)) if healthy is None else healthy[((c // (4 * len(sp))) * 4 + c % 4) * 2 + (m.modality == "camera").to_numpy(int)]
        ll = np.zeros((2, n))
        for state in (0, 1):
            for ask, yes in self._chain(m):
                t = ask & (z[c] == state)
                if t.sum() < 20 or yes[t].all() or not yes[t].any(): continue
                p = np.clip(expit(X[ask] @ ridge_logit(X[t], yes[t].astype(float), (w[c] * trust)[t], self.lam_look)), 1e-4, 1 - 1e-4); ll[state] += np.bincount(c[ask], trust[ask] * np.where(yes[ask], np.log(p), np.log1p(-p)), n)
        O = np.hstack([site_features(g, sp), habitat_change(g)]); prev = np.r_[np.nan, z[:-1]]; f = lambda r: expit(O @ ridge_logit(O[r], z[r], w[r], self.lam_site)).reshape(-1, 4)
        s0, st, co = f((k == 0) & np.isfinite(z))[:, 0], f((k > 0) & (prev == 1) & np.isfinite(z)), f((k > 0) & (prev == 0) & np.isfinite(z)); path = np.where(PATHS[:, 0], np.log(s0)[:, None], np.log1p(-s0)[:, None])
        for t in (1, 2, 3): on = np.where(PATHS[:, t - 1], st[:, [t]], co[:, [t]]); path = path + np.where(PATHS[:, t], np.log(on), np.log1p(-on))
        path = path + (ll[1] - ll[0]).reshape(-1, 4) @ PATHS.T; self.path = np.exp(path - logsumexp(path, axis=1, keepdims=True)); return self


class RollCall:
    def __init__(self, rounds=3, roll_call=True, use_scores=True, unlabelled=True, health_prior=.8, lam_look=2., lam_site=1., u_weight=.5, second=.5):
        self.__dict__.update(locals()); del self.__dict__["self"]

    # ---- pieces -------------------------------------------------------------------------------------
    def _prepare(self, D):
        g, m = D["grid"], D["looks"]; sp = list(D["species"].species_id)
        self.X, self.O, self.cell, self.y, self.n = look_features(m, sp), site_features(g, sp), m.cell.to_numpy(), m.y.to_numpy(float), len(g)
        self.logit_s = np.where(m.score > 0, np.log(np.clip(m.score, .003, .997) / (1 - np.clip(m.score, .003, .997))), np.nan)
        site = self.cell // (4 * len(sp)); wave = self.cell % 4; self.sensor = (site * 4 + wave) * 2 + (m.modality == "camera").to_numpy(int)
        self.S, self.nsp = len(D["sites"]) * 8, len(sp); self.sc = self.sensor * self.nsp + (self.cell // 4) % self.nsp
        cs, cw, csp = np.arange(self.n) // (4 * self.nsp), np.arange(self.n) % 4, (np.arange(self.n) // 4) % self.nsp
        self.sc_of_cell = np.stack([((cs * 4 + cw) * 2 + k) * self.nsp + csp for k in (0, 1)], 1)
        self.odd_fw = ~m.firmware.isin(["F1", "F2"]).to_numpy()

    def _fit(self, q, w, wl, qt=None):
        """q: presence probability per cell; w: cell weight; wl: look-level weight."""
        X, y, c = self.X, self.y, self.cell; self.b1 = ridge_logit(X, y, wl * q[c], self.lam_look); self.b0 = ridge_logit(X, y, wl * (1 - q[c]), self.lam_look)
        O, k = self.O, np.arange(self.n) % 4; Q = q.reshape(-1, 4); base = ridge_logit(O, q, w, self.lam_site)
        pv = np.r_[0, q[:-1]]; later = k > 0; joint = qt if qt is not None else np.stack([(1 - pv) * (1 - q), (1 - pv) * q, pv * (1 - q), pv * q], 1)
        def tr(a, b):   # P(present now | previous state)
            N, P = joint[later, a], joint[later, b]; XX = np.vstack([O[later]] * 2); yy = np.r_[np.zeros(later.sum()), np.ones(later.sum())]; ww = np.r_[N, P] * np.r_[w[later], w[later]]
            return ridge_logit(XX, yy, ww, self.lam_site)
        self.a0 = ridge_logit(O[k == 0], q[k == 0], w[k == 0], self.lam_site, prior=base); self.stay, self.come = tr(2, 3), tr(0, 1)
        self.sd = {}
        if self.use_scores:
            ok = np.isfinite(self.logit_s)
            for yy in (0, 1):
                for zz in (0, 1):
                    r = ok & (y == yy); ww = (wl * (q[c] if zz else 1 - q[c]))[r]; A = X[r][:, :14]; t = self.logit_s[r]
                    b = np.linalg.solve((A * ww[:, None]).T @ A + np.eye(14) * 2, A.T @ (ww * t)); self.sd[yy, zz] = (b, np.sqrt((ww * (t - A @ b) ** 2).sum() / (ww.sum() + 1e-9)) + 1e-3)

    def _infer(self):
        X, y = self.X, self.y; p1, p0 = expit(X @ self.b1), expit(X @ self.b0); p0 = np.minimum(p0, .95); self.p1, self.p0 = p1, p0
        add = np.zeros(len(y))
        if self.use_scores:
            for yy in (0, 1):
                r = np.isfinite(self.logit_s) & (y == yy); A = X[r][:, :14]; l = [-.5 * ((self.logit_s[r] - A @ b) / s) ** 2 - np.log(s) for b, s in (self.sd[yy, 0], self.sd[yy, 1])]; add[r] = np.clip(l[1] - l[0], -2, 2)
        nsc = self.S * self.nsp; H = HEALTH if self.roll_call else HEALTH[:1]
        def ll(p): p = np.clip(p, 1e-4, .97); return np.bincount(self.sc, np.where(y == 1, np.log(p), np.log1p(-p)), nsc)
        L1 = np.array([ll(p1 * a + (1 - p1 * a) * np.minimum(p0 * (b - 1), .5)) for a, b in H]) + np.bincount(self.sc, add, nsc); L0 = np.array([ll(np.minimum(p0 * a * b, .9)) for a, b in H])
        s0 = expit(self.O @ self.a0).reshape(-1, 4)[:, 0]; st, co = expit(self.O @ self.stay).reshape(-1, 4), expit(self.O @ self.come).reshape(-1, 4)
        lp = np.where(PATHS[:, 0], np.log(s0)[:, None], np.log1p(-s0)[:, None])
        for t in (1, 2, 3):
            on = np.where(PATHS[:, t - 1], st[:, [t]], co[:, [t]]); lp = lp + np.where(PATHS[:, t], np.log(on), np.log1p(-on))
        prior = np.full(len(H), (1 - self.health_prior) / max(1, len(H) - 1)); prior[0] = self.health_prior if len(H) > 1 else 1.
        W = np.tile(prior[:, None], (1, nsc)); lodds = None
        for _ in range(6 if self.roll_call else 1):
            lW = np.log(W + 1e-300); r = logsumexp(lW + L1, axis=0) - logsumexp(lW + L0, axis=0)                 # evidence per sensor and species
            e = r[self.sc_of_cell].sum(1).reshape(-1, 4); path = lp + e @ PATHS.T; path -= logsumexp(path, axis=1, keepdims=True); P = np.exp(path); q = np.clip((P @ PATHS).ravel(), 1e-6, 1 - 1e-6)
            if not self.roll_call: break
            cav = np.log(q / (1 - q))[:, None] - r[self.sc_of_cell]; pi = np.full(nsc, .5); pi[self.sc_of_cell.ravel()] = expit(cav.ravel())   # what the rest of the evidence says
            ev = np.logaddexp(np.log(pi + 1e-9) + L1, np.log(1 - pi + 1e-9) + L0).reshape(len(H), self.S, self.nsp); tot = ev.sum(2)
            loo = tot[:, :, None] - ev + np.log(prior)[:, None, None]; loo = np.exp(loo - logsumexp(loo, axis=0)).reshape(len(H), nsc); W = .5 * W + .5 * loo
            full = tot + np.log(prior)[:, None]; self.health = np.exp(full - logsumexp(full, axis=0))
        self.path, self.q, self.evidence, self.health_grid = P, q, e, H
        lag = np.zeros((self.n, 4)); Pp = P
        for t in (1, 2, 3):
            for a in (0, 1):
                for b in (0, 1): lag[np.arange(t, self.n, 4), 2 * a + b] = Pp[:, (PATHS[:, t - 1] == a) & (PATHS[:, t] == b)].sum(1)
        self.lag = lag; return q

    # ---- public -------------------------------------------------------------------------------------
    def fit(self, D, train=None, weight=None):
        self._prepare(D); z = D["grid"].z.to_numpy(float).copy()
        if train is not None: z[~train] = np.nan
        lab = np.isfinite(z); base = np.ones(self.n) if weight is None else weight
        q = np.where(lab, z, .5); w = np.where(lab, base, 0.); self._fit(q, w, w[self.cell]); self._infer()
        for _ in range(self.rounds if self.unlabelled else 0):
            lagz = self.lag.copy(); zp = np.r_[np.nan, z[:-1]]; both = lab & np.isfinite(zp)
            for a in (0, 1):
                for b in (0, 1): lagz[both, 2 * a + b] = ((zp[both] == a) & (z[both] == b)).astype(float)
            q = np.where(lab, z, self.q); w = np.where(lab, base, self.u_weight); hw = np.ones(len(self.cell))
            if self.roll_call: hw = self.health[0][self.sensor]                   # do not learn normal behaviour from sick sensors
            self._fit(q, w, w[self.cell] * hw, lagz); self._infer()
        self.own_path = self.path
        if self.second: L = (1 - self.second) * np.log(self.path + 1e-12) + self.second * np.log(SecondListener().fit(D, z, base, self.health[0] if self.roll_call else None).path + 1e-12); self.path = np.exp(L - logsumexp(L, axis=1, keepdims=True)); self.q = np.clip((self.path @ PATHS).ravel(), 1e-6, 1 - 1e-6)
        return self
