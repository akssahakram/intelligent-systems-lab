#!/usr/bin/env python3
"""
Lab 6 - Tracking MULTIPLE INDISTINGUISHABLE agents:  Particle Filter  vs  Kalman Filter
==========================================================================================

World      : grid map (obstacles known to the system).  Positions are continuous (x = column,
             y = row, cell centres are integers).
Agents     : K agents.  Each knows its own start/goal and follows a route (shortest paths through
             a hub cell).  The system knows neither start nor goal.
             Routes are generated so that they ALWAYS INTERSECT (cross at a hub) or OVERLAP
             (share a corridor, both travelling directions).
Motion     : v' = v + a,  a ~ N(0, sig_a^2)         x' = x + v' + w,  w ~ N(0, sig_m^2)
             (sig_m = movement noise, sig_a = manoeuvre noise.  Known to both filters)
Sensor     : every step the system receives K position readings  z = x + N(0, sig_s^2)  in a
             RANDOM ORDER - it does not know which reading belongs to which agent
             (the data-association problem of the previous lab, now with K agents).
Filters    : * Kalman filter  : K linear-Gaussian filters, [x y vx vy], Hungarian (global nearest
                                neighbour) association on the Mahalanobis likelihood.
             * Particle filter: hundreds of thousands of particles split over the K tracks,
                                map knowledge (particles that hit a wall die), Hungarian
                                association on the particle-based predictive likelihood.
Score      : PATH ACCURACY = fraction of (agent, time) pairs whose estimated position is within
             tau (default 0.5 cell) of the truth, using the best one-to-one matching between the
             estimated tracks and the true agents over the whole run (agents are indistinguishable,
             so labels are arbitrary).   Goal: >= 90 %.
Benchmark  : finds the largest environment / number of agents / noise level for which each filter
             still reaches >= 90 % (intersecting or overlapping paths only).

Requires numpy and matplotlib (tkinter for the GUI; scipy optional).
Run:   python multi_agent_tracker_comparison.py
"""
import threading
import queue
import time
from collections import deque

import numpy as np

try:                                            # scipy is optional
      from scipy.optimize import linear_sum_assignment as _scipy_lsa  # type: ignore
except Exception:                               # pragma: no cover
    _scipy_lsa = None

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]       # N, E, S, W   (row, col)

AIMA_MAP = [                                    # map of the previous lab (4 x 16)
    "....#.....#...#.",
    "##..#.##.#.#.###",
    "#...#.##.....##.",
    "..#...#....#....",
]


# ----------------------------------------------------------------------------
# Assignment (Hungarian algorithm)
# ----------------------------------------------------------------------------
def _hungarian(cost):
    """Square assignment problem, O(n^3)  (used when scipy is not installed)."""
    n = cost.shape[0]
    INF = float("inf")
    u = [0.0] * (n + 1); v = [0.0] * (n + 1); p = [0] * (n + 1); way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    cols = np.zeros(n, int)
    for j in range(1, n + 1):
        cols[p[j] - 1] = j - 1
    return np.arange(n), cols


def lsa(cost):
    """Minimum-cost one-to-one assignment of a square cost matrix -> (rows, cols)."""
    cost = np.nan_to_num(np.asarray(cost, float), nan=1e9, posinf=1e9, neginf=-1e9)
    if _scipy_lsa is not None:
        r, c = _scipy_lsa(cost)
        return np.asarray(r), np.asarray(c)
    return _hungarian(cost)


# ----------------------------------------------------------------------------
# Maps
# ----------------------------------------------------------------------------
def free_at(free, x, y):
    """Vectorised: is the point (x = column, y = row) inside a free cell?"""
    H, W = free.shape
    c = np.rint(x).astype(np.int32)
    r = np.rint(y).astype(np.int32)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    return free[np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)] & ok


def largest_component(free):
    H, W = free.shape
    seen = np.zeros((H, W), bool)
    best = []
    for r0 in range(H):
        for c0 in range(W):
            if free[r0, c0] and not seen[r0, c0]:
                comp = [(r0, c0)]
                seen[r0, c0] = True
                dq = deque([(r0, c0)])
                while dq:
                    r, c = dq.popleft()
                    for dr, dc in DIRS:
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < H and 0 <= cc < W and free[rr, cc] and not seen[rr, cc]:
                            seen[rr, cc] = True
                            comp.append((rr, cc))
                            dq.append((rr, cc))
                if len(comp) > len(best):
                    best = comp
    out = np.zeros((H, W), bool)
    for r, c in best:
        out[r, c] = True
    return out


def make_map(map_type, size, density, seed):
    if map_type.startswith("AIMA"):
        return largest_component(np.array([[ch == "." for ch in row] for row in AIMA_MAP]))
    size = int(size)
    if map_type.startswith("Open"):
        return np.ones((size, size), bool)
    rng = np.random.default_rng(seed + 7919)
    free = rng.random((size, size)) >= density
    return largest_component(free)


def bfs_tree(free, src):
    """BFS distance and 'branch' (which neighbour of src the shortest path leaves through)."""
    H, W = free.shape
    dist = np.full((H, W), -1, np.int32)
    branch = np.full((H, W), -1, np.int8)
    dist[src] = 0
    dq = deque([src])
    while dq:
        r, c = dq.popleft()
        for i, (dr, dc) in enumerate(DIRS):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and free[rr, cc] and dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1
                branch[rr, cc] = i if (r, c) == src else branch[r, c]
                dq.append((rr, cc))
    return dist, branch


def route_to_src(dist, branch, cell):
    """Shortest path from `cell` down to the BFS source (list of (row, col))."""
    H, W = dist.shape
    r, c = cell
    path = [(r, c)]
    while dist[r, c] > 0:
        for dr, dc in DIRS:
            rr, cc = r + dr, c + dc
            if (0 <= rr < H and 0 <= cc < W and dist[rr, cc] == dist[r, c] - 1
                    and (dist[rr, cc] == 0 or branch[rr, cc] == branch[r, c])):
                r, c = rr, cc
                break
        path.append((r, c))
    return path


def pick_hub(free):
    """Free cell closest to the map centre that has >= 3 free neighbours."""
    H, W = free.shape
    cells = np.argwhere(free)
    pad = np.pad(free, 1)
    nb = (pad[:-2, 1:-1].astype(int) + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:])
    order = np.argsort(((cells - np.array([(H - 1) / 2, (W - 1) / 2])) ** 2).sum(1))
    for i in order:
        r, c = cells[i]
        if nb[r, c] >= 3:
            return (int(r), int(c))
    r, c = cells[order[0]]
    return (int(r), int(c))


def ring_pool(dist, d0, need, exclude_branch=None, branch=None):
    """Cells whose BFS distance is about d0 (band widened until >= need cells)."""
    dmax = int(dist.max())
    w = 0
    while True:
        lo, hi = max(1, d0 - w), min(dmax, d0 + w)
        m = (dist >= lo) & (dist <= hi)
        if exclude_branch is not None:
            m &= (branch != exclude_branch)
        cells = np.argwhere(m)
        if len(cells) >= need or (lo == 1 and hi == dmax):
            return cells
        w += 1


def build_routes(free, K, mode, gap, rng):
    """Routes + start delays.  Every route passes through a hub (intersecting) or through a shared
    corridor (overlapping), and arrivals at the hub are staggered by `gap` steps."""
    H, W = free.shape
    hub = pick_hub(free)
    dist1, br1 = bfs_tree(free, hub)
    maxd = int(dist1.max())
    d0 = int(np.clip(round(0.28 * max(H, W)), 3, 30))
    d0 = max(2, min(d0, maxd // 2))
    ranks = rng.permutation(K)
    routes, dtimes = [], []

    if mode.startswith("Inter"):
        pool = ring_pool(dist1, d0, 3 * K)
        if len(pool) < 2:
            raise ValueError("map too small / blocked for this scenario")
        starts = pool[rng.permutation(len(pool))[:K]]
        for k in range(K):
            s = tuple(starts[k])
            cand = [tuple(g) for g in pool if br1[g[0], g[1]] != br1[s[0], s[1]]]
            if not cand:
                cand = [tuple(g) for g in pool if tuple(g) != s]
            g = cand[rng.integers(len(cand))]
            leg1 = route_to_src(dist1, br1, s)                        # s -> hub
            leg2 = route_to_src(dist1, br1, g)[::-1]                  # hub -> g
            routes.append(leg1 + leg2[1:])
            dtimes.append(int(dist1[s]))
        base = max(dtimes)
        delays = [base + int(ranks[k] * gap) - dtimes[k] for k in range(K)]
    else:                                                              # overlapping corridor
        L = int(np.clip(round(0.2 * max(H, W)), 4, 16))
        L = max(2, min(L, maxd // 2))
        cand2 = np.argwhere(dist1 == L)
        if len(cand2) == 0:
            raise ValueError("map too small for an overlapping corridor")
        c2 = tuple(cand2[rng.integers(len(cand2))])
        b0 = int(br1[c2])
        corridor = route_to_src(dist1, br1, c2)[::-1]                  # hub -> c2
        dist2, br2 = bfs_tree(free, c2)
        bc = int(br2[hub])
        poolA = ring_pool(dist1, d0, 3 * K, b0, br1)                   # around hub, not corridor side
        poolB = ring_pool(dist2, d0, 3 * K, bc, br2)                   # around c2, not corridor side
        nF = (K + 1) // 2
        nR = K - nF
        sF = poolA[rng.permutation(len(poolA))[:nF]]
        sR = poolB[rng.permutation(len(poolB))[:nR]]
        entry = []
        order = []
        for k in range(K):
            if k < nF:                                                  # forward: hub -> c2
                s = tuple(sF[k % len(sF)])
                g = tuple(poolB[rng.integers(len(poolB))])
                r = route_to_src(dist1, br1, s) + corridor[1:] + route_to_src(dist2, br2, g)[::-1][1:]
                entry.append(int(dist1[s]))
            else:                                                       # reverse: c2 -> hub
                s = tuple(sR[(k - nF) % len(sR)])
                g = tuple(poolA[rng.integers(len(poolA))])
                r = route_to_src(dist2, br2, s) + corridor[::-1][1:] + route_to_src(dist1, br1, g)[::-1][1:]
                entry.append(int(dist2[s]))
            routes.append(r)
        base = max(entry)
        rk_f = rng.permutation(nF)
        rk_r = rng.permutation(max(nR, 1))
        delays = []
        for k in range(K):
            rk = rk_f[k] if k < nF else rk_r[k - nF]
            delays.append(base + int(rk * gap) - entry[k])
    return routes, delays


# ----------------------------------------------------------------------------
# Ground truth + sensor data
# ----------------------------------------------------------------------------
def simulate_truth(free, routes, delays, sig_m, sig_s, rng, tail=4):
    K = len(routes)
    W = [np.array([[c, r] for r, c in route], float) for route in routes]       # (x=col, y=row)
    T = int(max(d + len(r) - 1 for r, d in zip(routes, delays))) + tail
    X = np.zeros((T + 1, K, 2))
    pos = np.array([w[0] for w in W])
    wp = np.zeros(K, int)
    for t in range(T + 1):
        X[t] = pos
        if t == T:
            break
        anchor = np.zeros((K, 2))
        for k in range(K):                          # waypoint the agent is at / moving to (speed 1 cell/step)
            if t >= delays[k] and wp[k] < len(W[k]) - 1:
                wp[k] += 1
            anchor[k] = W[k][wp[k]]
        cand = anchor + sig_m * rng.standard_normal((K, 2))                  # movement noise ...
        ok = free_at(free, cand[:, 0], cand[:, 1]) & \
            free_at(free, 0.5 * (cand[:, 0] + pos[:, 0]), 0.5 * (cand[:, 1] + pos[:, 1]))
        new = np.where(ok[:, None], cand, anchor)                            # ... never through a wall
        pos = new
    Zt = X + sig_s * rng.standard_normal(X.shape)
    perm = np.array([rng.permutation(K) for _ in range(T + 1)])                # measurement i <- agent perm[i]
    Z = np.stack([Zt[t][perm[t]] for t in range(T + 1)])
    return X, Z, perm


def make_scenario(P):
    """P: dict(map_type, size, density, K, mode, gap, sig_m, sig_s, seed)."""
    rng = np.random.default_rng(int(P["seed"]))
    free = make_map(P["map_type"], P["size"], P["density"], int(P["seed"]))
    routes, delays = build_routes(free, int(P["K"]), P["mode"], P["gap"], rng)
    X, Z, perm = simulate_truth(free, routes, delays, P["sig_m"], P["sig_s"], rng)
    return dict(free=free, K=int(P["K"]), T=X.shape[0] - 1, X=X, Z=Z, perm=perm,
                routes=routes, delays=delays, P=dict(P))


# ----------------------------------------------------------------------------
# Kalman filter (K tracks, Hungarian association)
# ----------------------------------------------------------------------------
class KalmanTracker:
    name = "Kalman filter"

    def __init__(self, K, sig_m, sig_s, sig_a):
        self.K = K
        self.sig_s = sig_s
        F = np.eye(4)
        F[0, 2] = F[1, 3] = 1.0
        qa, qm = sig_a ** 2, sig_m ** 2                     # same model as the particle filter
        Q = np.zeros((4, 4))
        for a in (0, 1):
            Q[a, a] = qa + qm
            Q[a, a + 2] = Q[a + 2, a] = qa
            Q[a + 2, a + 2] = qa
        self.F, self.Q = F, Q
        self.R = sig_s ** 2 * np.eye(2)
        self.Hm = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    def init(self, Z0):
        K = self.K
        self.x = np.zeros((K, 4))
        self.x[:, :2] = Z0
        self.P = np.tile(np.diag([self.sig_s ** 2, self.sig_s ** 2, 0.5, 0.5]), (K, 1, 1))
        self.last_assign = np.arange(K)                 # first readings are taken in the order received
        return self.x[:, :2].copy()

    def step(self, Z):
        K = self.K
        self.x = self.x @ self.F.T                                            # predict
        self.P = self.F @ self.P @ self.F.T + self.Q
        Hx = self.x[:, :2]
        S = self.P[:, :2, :2] + self.R
        Sinv = np.linalg.inv(S)
        logdet = np.log(np.linalg.det(S))
        nu = Z[None, :, :] - Hx[:, None, :]                                   # (track, meas, 2)
        d2 = np.einsum("kji,kil,kjl->kj", nu, Sinv, nu)
        rows, cols = lsa(0.5 * (d2 + logdet[:, None]))                        # -log likelihood
        assign = np.empty(K, int)
        assign[rows] = cols
        self.last_assign = assign.copy()                # track k <- reading assign[k]
        nu_sel = Z[assign] - Hx
        Kg = self.P[:, :, :2] @ Sinv                                          # (K,4,2)
        self.x = self.x + np.einsum("kij,kj->ki", Kg, nu_sel)
        IKH = np.eye(4)[None] - Kg @ self.Hm
        self.P = IKH @ self.P @ np.transpose(IKH, (0, 2, 1)) + Kg @ self.R @ np.transpose(Kg, (0, 2, 1))
        self.P = 0.5 * (self.P + np.transpose(self.P, (0, 2, 1)))
        return self.x[:, :2].copy()

    def pos_cov(self):
        return self.P[:, :2, :2]


# ----------------------------------------------------------------------------
# Particle filter (hundreds of thousands of particles, split over the K tracks)
# ----------------------------------------------------------------------------
class ParticleTracker:
    name = "Particle filter"
    LOST = -60.0                                         # log-likelihood below which a track is re-seeded

    def __init__(self, free, K, n_total, sig_m, sig_s, sig_a, use_map=True, seed=0):
        self.free = free
        self.K = K
        self.Nk = max(200, int(n_total) // K)
        self.n_total = self.Nk * K
        self.sig_m, self.sig_s, self.sig_a = sig_m, sig_s, sig_a
        self.use_map = use_map
        self.rng = np.random.default_rng(seed + 12345)
        self.free_xy = np.argwhere(free)[:, ::-1].astype(np.float32)           # (x=col, y=row)
        self.pos = np.zeros((K, self.Nk, 2), np.float32)
        self.vel = np.zeros((K, self.Nk, 2), np.float32)
        self.logw = np.full((K, self.Nk), -np.log(self.Nk), np.float32)
        self.ess = float(self.Nk)

    def _spawn(self, k, z):
        """(Re)initialise track k around a measurement (system does not know the start)."""
        rng, Nk, s = self.rng, self.Nk, self.sig_s
        z = np.asarray(z, np.float32)
        pos = z + s * rng.standard_normal((Nk, 2)).astype(np.float32)
        if self.use_map:
            for _ in range(6):
                bad = ~free_at(self.free, pos[:, 0], pos[:, 1])
                if not bad.any():
                    break
                pos[bad] = z + s * rng.standard_normal((int(bad.sum()), 2)).astype(np.float32)
            ok = free_at(self.free, pos[:, 0], pos[:, 1])
            if not ok.any():                                           # reading deep inside a wall
                near = self.free_xy[np.argsort(((self.free_xy - z) ** 2).sum(1))[:5]]
                pos = near[rng.integers(0, len(near), Nk)] + 0.15 * rng.standard_normal((Nk, 2)).astype(np.float32)
                ok = free_at(self.free, pos[:, 0], pos[:, 1])
                if not ok.any():
                    ok[:] = True
        else:
            ok = np.ones(Nk, bool)
        self.pos[k] = pos
        self.vel[k] = 0.7 * rng.standard_normal((Nk, 2)).astype(np.float32)
        lw = np.full(Nk, -np.inf, np.float32)
        lw[ok] = -np.log(ok.sum())
        self.logw[k] = lw

    def init(self, Z0):
        for k in range(self.K):
            self._spawn(k, Z0[k])
        self.last_assign = np.arange(self.K)
        return self._estimate()

    def _estimate(self):
        w = np.exp(self.logw)
        w /= np.maximum(w.sum(1, keepdims=True), 1e-30)
        self.ess = float(np.mean(1.0 / np.maximum((w * w).sum(1, dtype=np.float64), 1e-30)))
        return np.einsum("kn,knd->kd", w, self.pos, dtype=np.float64)

    def step(self, Z):
        rng, K, Nk = self.rng, self.K, self.Nk
        Z = np.asarray(Z, np.float32)
        # ---- predict: v' = v + a,  x' = x + v' + w   (+ map: particles that hit a wall die)
        self.vel += self.sig_a * rng.standard_normal((K, Nk, 2), dtype=np.float32)
        step = self.vel + self.sig_m * rng.standard_normal((K, Nk, 2), dtype=np.float32)
        new = self.pos + step
        if self.use_map:
            mid = self.pos + 0.5 * step
            ok = free_at(self.free, new[..., 0], new[..., 1]) & free_at(self.free, mid[..., 0], mid[..., 1])
            self.logw = np.where(ok, self.logw, np.float32(-np.inf))
        self.pos = new
        # ---- measurement likelihood of every reading for every track
        dx = self.pos[:, :, None, 0] - Z[None, None, :, 0]
        dy = self.pos[:, :, None, 1] - Z[None, None, :, 1]
        a = self.logw[:, :, None] - (dx * dx + dy * dy) * np.float32(0.5 / self.sig_s ** 2)
        m = a.max(axis=1)
        msafe = np.where(np.isfinite(m), m, 0.0).astype(np.float32)
        S = np.exp(a - msafe[:, None, :]).sum(axis=1, dtype=np.float64)
        logL = np.where(S > 0, msafe + np.log(np.maximum(S, 1e-300)), -1e9)
        # ---- data association (Hungarian on -log predictive likelihood)
        rows, cols = lsa(-logL)
        assign = np.empty(K, int)
        assign[rows] = cols
        self.last_assign = assign.copy()                # track k <- reading assign[k]
        for k in range(K):
            j = assign[k]
            if logL[k, j] < self.LOST:
                self._spawn(k, Z[j])                                   # track lost -> re-seed
            else:
                self.logw[k] = (a[k, :, j] - np.float32(logL[k, j])).astype(np.float32)
        est = self._estimate()
        # ---- resample (systematic) when the effective sample size is low
        w = np.exp(self.logw)
        for k in range(K):
            ess_k = 1.0 / max(float((w[k].astype(np.float64) ** 2).sum()), 1e-30)
            if ess_k < 0.5 * Nk:
                cdf = np.cumsum(w[k].astype(np.float64))
                cdf /= cdf[-1]
                idx = np.minimum(np.searchsorted(cdf, (np.arange(Nk) + rng.random()) / Nk), Nk - 1)
                self.pos[k] = self.pos[k][idx]
                self.vel[k] = self.vel[k][idx]
                self.logw[k] = -np.log(Nk)
        return est

    def sample(self, n_per_track):
        n = min(n_per_track, self.Nk)
        return self.pos[:, :n, :]


# ----------------------------------------------------------------------------
# Running both filters on the same data + scoring
# ----------------------------------------------------------------------------
class Session:
    def __init__(self, sc, n_particles, sig_a=0.5, use_map=True):
        P = sc["P"]
        self.sc, self.K, self.T = sc, sc["K"], sc["T"]
        self.kf = KalmanTracker(self.K, P["sig_m"], P["sig_s"], sig_a)
        self.pf = ParticleTracker(sc["free"], self.K, n_particles, P["sig_m"], P["sig_s"], sig_a,
                                  use_map, int(P["seed"]))
        self.t = -1
        self.est = {"pf": np.zeros((self.T + 1, self.K, 2)), "kf": np.zeros((self.T + 1, self.K, 2))}
        self.ms = {"pf": np.zeros(self.T + 1), "kf": np.zeros(self.T + 1)}
        self.track_of_meas = {"pf": np.zeros((self.T + 1, self.K), int),
                              "kf": np.zeros((self.T + 1, self.K), int)}

    def advance(self):
        if self.t >= self.T:
            return False
        self.t += 1
        Z = self.sc["Z"][self.t]
        for key, tr in (("kf", self.kf), ("pf", self.pf)):
            t0 = time.perf_counter()
            e = tr.init(Z) if self.t == 0 else tr.step(Z)
            self.ms[key][self.t] = 1000 * (time.perf_counter() - t0)
            self.est[key][self.t] = e
            inv = np.empty(self.K, int)
            inv[tr.last_assign] = np.arange(self.K)     # reading i was given to track inv[i]
            self.track_of_meas[key][self.t] = inv
        return True

    def association(self, key, assign):
        """Data association over time.  Returns (real, system, accuracy): for every step and every
        reading slot, the agent the reading really came from, and the agent the filter assigned it to
        (filter tracks are mapped to agents with the same matching as the path accuracy)."""
        n = self.t + 1
        real = self.sc["perm"][:n]
        system = assign[self.track_of_meas[key][:n]]
        return real, system, float((real == system).mean())

    def score(self, key, tau):
        return score(self.est[key][:self.t + 1], self.sc["X"][:self.t + 1], tau)

    def mean_ms(self, key):
        return float(self.ms[key][:self.t + 1].mean()) if self.t >= 0 else 0.0


def score(est, X, tau):
    """Path accuracy with the best one-to-one matching of estimated tracks to true agents."""
    K = X.shape[1]
    d = np.linalg.norm(est[:, :, None, :] - X[:, None, :, :], axis=-1)           # (t, track, agent)
    rows, cols = lsa(d.sum(0))
    assign = np.empty(K, int)
    assign[rows] = cols
    dk = d[:, np.arange(K), assign]
    correct = dk <= tau
    return dict(acc=float(correct.mean()), acc_t=correct.mean(1), err_t=dk.mean(1),
                err=float(dk.mean()), assign=assign)


def run_trial(P, n_particles, sig_a=0.5, tau=0.5, use_map=True):
    sc = make_scenario(P)
    s = Session(sc, n_particles, sig_a, use_map)
    while s.advance():
        pass
    r_pf, r_kf = s.score("pf", tau), s.score("kf", tau)
    return dict(pf=r_pf["acc"], kf=r_kf["acc"], ms_pf=s.mean_ms("pf"), ms_kf=s.mean_ms("kf"),
                T=sc["T"], cells=int(sc["free"].sum()))


def capacity(xs, accs, target):
    """Largest value v such that the accuracy is >= target for every value <= v."""
    best = None
    for x, a in zip(xs, accs):
        if a is None or np.isnan(a) or a < target:
            break
        best = x
    return best


# ----------------------------------------------------------------------------
# Figures (matplotlib only, so they can be tested without a GUI)
# ----------------------------------------------------------------------------
def _cmap():
    import matplotlib
    try:
        return matplotlib.colormaps["tab20"]
    except Exception:                                   # older matplotlib
        import matplotlib.cm as cm
        return cm.get_cmap("tab20")


class LiveFigure:
    def __init__(self, fig):
        self.fig = fig
        gs = fig.add_gridspec(3, 2, height_ratios=[1.7, 0.85, 1.1], left=.045, right=.99, top=.95,
                              bottom=.07, hspace=.50, wspace=.14)
        self.ax = {"pf": fig.add_subplot(gs[0, 0]), "kf": fig.add_subplot(gs[0, 1])}
        self.ax_acc = fig.add_subplot(gs[1, 0])
        self.ax_err = fig.add_subplot(gs[1, 1])
        self.ax_as = fig.add_subplot(gs[2, :])

    def render(self, sess, opts, tau, target=90.0):
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Ellipse
        cm = _cmap()
        t, K = sess.t, sess.K
        free = sess.sc["free"]
        H, W = free.shape
        X = sess.sc["X"][:t + 1]
        cols = [cm(i % 20) for i in range(K)]
        titles = {"pf": f"Particle filter  ({sess.pf.n_total:,} particles)",
                  "kf": "Kalman filter"}
        res = {k: sess.score(k, tau) for k in ("pf", "kf")}
        for key in ("pf", "kf"):
            ax = self.ax[key]
            ax.clear()
            ax.imshow(~free, cmap=ListedColormap(["white", "#3a3a3a"]), vmin=0, vmax=1,
                      extent=(-.5, W - .5, H - .5, -.5), interpolation="nearest")
            est = sess.est[key][:t + 1]
            assign = res[key]["assign"]
            if opts.get("truth", True):
                for a in range(K):
                    ax.plot(X[:, a, 0], X[:, a, 1], "-", color=cols[a], lw=1.0, alpha=.35, zorder=2)
            for a in range(K):
                ax.plot(X[-1, a, 0], X[-1, a, 1], "o", mfc="none", mec=cols[a], ms=10, mew=1.6, zorder=6)
            for k in range(K):
                c = cols[assign[k]]
                ax.plot(est[:, k, 0], est[:, k, 1], "-", color=c, lw=2.0, zorder=4)
                ax.plot(est[-1, k, 0], est[-1, k, 1], "s", color=c, ms=5, zorder=7)
            if opts.get("meas", True):
                Z = sess.sc["Z"][t]
                ax.plot(Z[:, 0], Z[:, 1], "+", color="k", ms=6, alpha=.7, zorder=5)
            if key == "pf" and opts.get("particles", True):
                n = max(50, 3000 // K)
                smp = sess.pf.sample(n)
                for k in range(K):
                    ax.plot(smp[k, :, 0], smp[k, :, 1], ".", ms=1.2, alpha=.35,
                            color=cols[assign[k]], zorder=3)
            if key == "kf" and opts.get("cov", True):
                C = sess.kf.pos_cov()
                for k in range(K):
                    w_, v_ = np.linalg.eigh(C[k])
                    ang = np.degrees(np.arctan2(v_[1, 1], v_[0, 1]))
                    ax.add_patch(Ellipse(sess.kf.x[k, :2], 4 * np.sqrt(max(w_[1], 1e-9)),
                                         4 * np.sqrt(max(w_[0], 1e-9)), angle=ang, fill=False,
                                         ec=cols[assign[k]], lw=1.2, zorder=5))
            ax.set_xlim(-.5, W - .5)
            ax.set_ylim(H - .5, -.5)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            ms = sess.mean_ms(key)
            ax.set_title(f"{titles[key]}   |   accuracy {100 * res[key]['acc']:.1f} %   |   {ms:.0f} ms/step",
                         fontsize=10)
        steps = np.arange(t + 1)
        self.ax_acc.clear()
        self.ax_err.clear()
        for key, colr, lab in (("pf", "tab:blue", "Particle filter"), ("kf", "tab:orange", "Kalman filter")):
            cum = 100 * np.cumsum(res[key]["acc_t"]) / (steps + 1)
            self.ax_acc.plot(steps, cum, color=colr, lw=2, label=lab)
            self.ax_err.plot(steps, res[key]["err_t"], color=colr, lw=1.6, label=lab)
        self.ax_acc.axhline(target, ls="--", color="gray", lw=1)
        self.ax_acc.set_ylim(0, 105)
        self.ax_acc.set_xlim(0, max(sess.T, 1))
        self.ax_acc.set_title(f"Cumulative path accuracy (target {target:.0f} %)", fontsize=10)
        self.ax_acc.set_ylabel("%", fontsize=8)
        self.ax_acc.legend(fontsize=8, loc="lower right", frameon=False)
        self.ax_err.axhline(tau, ls="--", color="gray", lw=1)
        self.ax_err.set_xlim(0, max(sess.T, 1))
        self.ax_err.set_ylim(bottom=0)
        self.ax_err.set_title("Position error per step (mean over agents, cells)", fontsize=10)
        self.ax_err.legend(fontsize=8, loc="upper right", frameon=False)
        for a in (self.ax_acc, self.ax_err):
            a.set_xlabel("time step t", fontsize=8)
            a.tick_params(labelsize=8)
            a.grid(alpha=.3)
        self.draw_association(sess, res, cm)
        return res

    def draw_association(self, sess, res, cm):
        """Data association strip (like the real / system hypothesis strip of the previous lab):
        rows = the K readings received at a step, colour = the agent the reading belongs to."""
        from matplotlib.colors import ListedColormap
        ax = self.ax_as
        ax.clear()
        K, n = sess.K, sess.t + 1
        blocks, labels, wrong = [], [], []
        real = sess.sc["perm"][:n]
        blocks.append(real); labels.append("real")
        for key, name in (("pf", "particle"), ("kf", "kalman")):
            _, system, acc = sess.association(key, res[key]["assign"])
            res[key]["assoc"] = acc
            blocks.append(system); labels.append(f"{name}\n{100 * acc:.0f} %"); wrong.append(system != real)
        rows = 3 * K + 2
        img = np.full((rows, n), np.nan)
        centres = []
        for b, blk in enumerate(blocks):
            r0 = b * (K + 1)
            img[r0:r0 + K, :] = (blk.T % 20)
            centres.append(r0 + (K - 1) / 2)
        ax.imshow(np.ma.masked_invalid(img), cmap=ListedColormap([cm(i) for i in range(20)]),
                  vmin=-.5, vmax=19.5, aspect="auto", interpolation="nearest",
                  extent=(-.5, n - .5, rows - .5, -.5))
        for b, wmask in enumerate(wrong, start=1):
            ti, ri = np.nonzero(wmask)
            if len(ti):
                ax.plot(ti, ri + b * (K + 1), "x", color="k", ms=4 if K <= 10 else 3, mew=1)
        ax.set_yticks(centres)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlim(-.5, max(sess.T, 1) + .5)
        ax.set_xlabel("time step t", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.set_title("Data association: colour = agent each of the K readings (rows) came from; "
                     "x = filter assigned it to the wrong agent", fontsize=9)


class BenchFigure:
    TITLES = {"env": "Environment size", "agents": "Number of agents", "noise": "Noise level (sigma_s)"}
    XL = {"env": "map side (cells)", "agents": "agents K", "noise": "sigma_s  (cells; sigma_m scaled with it)"}

    def __init__(self, fig):
        self.fig = fig
        gs = fig.add_gridspec(1, 3, left=.06, right=.99, top=.88, bottom=.17, wspace=.25)
        self.ax = {k: fig.add_subplot(gs[0, i]) for i, k in enumerate(("env", "agents", "noise"))}

    def render(self, results, target=90.0):
        for key, ax in self.ax.items():
            ax.clear()
            r = results.get(key)
            if r:
                xs = r["x"]
                ax.plot(xs, [np.nan if v is None else v for v in r["pf"]], "o-", color="tab:blue",
                        label="Particle filter")
                ax.plot(xs, [np.nan if v is None else v for v in r["kf"]], "s-", color="tab:orange",
                        label="Kalman filter")
            ax.axhline(target, ls="--", color="gray", lw=1)
            ax.set_ylim(0, 105)
            ax.set_title(self.TITLES[key], fontsize=10)
            ax.set_xlabel(self.XL[key], fontsize=8)
            ax.set_ylabel("path accuracy (%)", fontsize=8)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=.3)
            if r:
                ax.legend(fontsize=8, loc="lower left", frameon=False)


# ----------------------------------------------------------------------------
# Benchmark worker (runs in a background thread)
# ----------------------------------------------------------------------------
def bench_worker(plan, base, n_particles, sig_a, tau, use_map, trials, q, stop):
    """plan: list of (which, values).  Puts ('point', which, i, value, pf, kf, ms_pf, ms_kf) in q."""
    ratio = base["sig_m"] / max(base["sig_s"], 1e-9)
    for which, values in plan:
        for i, v in enumerate(values):
            P = dict(base)
            if which == "env":
                P["size"] = int(v)
                P["map_type"] = P["map_type"] if not P["map_type"].startswith("AIMA") else "Random obstacles"
            elif which == "agents":
                P["K"] = int(v)
            else:
                P["sig_s"] = float(v)
                P["sig_m"] = float(v) * ratio
            pf, kf, mp, mk = [], [], [], []
            for tr in range(trials):
                if stop.is_set():
                    q.put(("stopped",))
                    return
                P["seed"] = int(base["seed"]) + 1000 * tr + 17 * i
                try:
                    r = run_trial(P, n_particles, sig_a, tau, use_map)
                except ValueError:
                    continue
                pf.append(r["pf"]); kf.append(r["kf"]); mp.append(r["ms_pf"]); mk.append(r["ms_kf"])
            if pf:
                q.put(("point", which, i, v, 100 * float(np.mean(pf)), 100 * float(np.mean(kf)),
                       float(np.mean(mp)), float(np.mean(mk))))
            else:
                q.put(("point", which, i, v, None, None, 0.0, 0.0))
    q.put(("done",))


# ----------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------
def main():
    import tkinter as tk
    from tkinter import ttk
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    class App:
        def __init__(self, root):
            self.root = root
            root.title("Multi-agent tracking: Particle filter vs Kalman filter")
            root.geometry(f"{min(1600, root.winfo_screenwidth() - 60)}x{min(900, root.winfo_screenheight() - 100)}")
            self.sess = None
            self.playing = False
            self.bench_q = None
            self.bench_stop = None
            self.bres = {}
            self.bench_plan = []
            self.bench_total = 0
            self.bench_done = 0

            V = tk
            self.map_type = V.StringVar(value="Random obstacles")
            self.size = V.IntVar(value=32)
            self.density = V.DoubleVar(value=0.20)
            self.K = V.IntVar(value=4)
            self.mode = V.StringVar(value="Intersecting")
            self.gap = V.IntVar(value=4)
            self.sig_m = V.DoubleVar(value=0.10)
            self.sig_s = V.DoubleVar(value=0.20)
            self.sig_a = V.DoubleVar(value=0.50)
            self.npart = V.IntVar(value=200000)
            self.tau = V.DoubleVar(value=0.5)
            self.seed = V.IntVar(value=1)
            self.use_map = V.BooleanVar(value=True)
            self.o_truth = V.BooleanVar(value=True)
            self.o_meas = V.BooleanVar(value=True)
            self.o_part = V.BooleanVar(value=True)
            self.o_cov = V.BooleanVar(value=True)
            self.stats = V.StringVar()
            self.status = V.StringVar()

            nb = ttk.Notebook(root)
            nb.pack(fill="both", expand=True)
            self.tab_live = ttk.Frame(nb)
            self.tab_bench = ttk.Frame(nb)
            nb.add(self.tab_live, text="  Live comparison  ")
            nb.add(self.tab_bench, text="  Capacity benchmark (>= 90 %)  ")
            self.build_live()
            self.build_bench()
            self.new_scenario()

        # ------------------------------------------------------------ live tab
        def build_live(self):
            outer = ttk.Frame(self.tab_live)
            outer.pack(side="left", fill="y")
            cv = tk.Canvas(outer, width=320, highlightthickness=0)
            sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
            cv.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
            cv.pack(side="left", fill="y", expand=True)
            left = ttk.Frame(cv, padding=8)
            cv.create_window((0, 0), window=left, anchor="nw")
            left.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
            cv.bind("<Enter>", lambda e: cv.bind_all(
                "<MouseWheel>", lambda ev: cv.yview_scroll(int(-ev.delta / 120), "units")))
            cv.bind("<Leave>", lambda e: cv.unbind_all("<MouseWheel>"))

            f = ttk.Frame(left); f.pack(fill="x", pady=(0, 4))
            self.play_btn = ttk.Button(f, text="Play", command=self.toggle_play)
            self.play_btn.grid(row=0, column=0, sticky="ew", padx=2, pady=2, ipady=3)
            ttk.Button(f, text="Step", command=self.step_once).grid(row=0, column=1, sticky="ew", padx=2, pady=2, ipady=3)
            ttk.Button(f, text="Run to end", command=self.run_to_end).grid(row=1, column=0, sticky="ew", padx=2, pady=2, ipady=3)
            ttk.Button(f, text="Reset filters", command=self.reset_filters).grid(row=1, column=1, sticky="ew", padx=2, pady=2, ipady=3)
            ttk.Button(f, text="New scenario (new seed)", command=self.new_seed).grid(
                row=2, column=0, columnspan=2, sticky="ew", padx=2, pady=2, ipady=3)
            f.columnconfigure(0, weight=1); f.columnconfigure(1, weight=1)

            def slider(parent, label, var, lo, hi, res, cmd):
                s = tk.Scale(parent, label=label, variable=var, from_=lo, to=hi, resolution=res,
                             orient="horizontal", length=275)
                s.pack(fill="x")
                s.bind("<ButtonRelease-1>", lambda e: cmd())
                return s

            f = ttk.LabelFrame(left, text="Environment", padding=6); f.pack(fill="x", pady=3)
            cb = ttk.Combobox(f, textvariable=self.map_type, state="readonly",
                              values=["Random obstacles", "Open grid", "AIMA 4x16 (lab 5 map)"])
            cb.pack(fill="x")
            cb.bind("<<ComboboxSelected>>", lambda e: self.new_scenario())
            slider(f, "Map side (cells)", self.size, 8, 128, 1, self.new_scenario)
            slider(f, "Obstacle density", self.density, 0.0, 0.35, 0.01, self.new_scenario)

            f = ttk.LabelFrame(left, text="Agents and paths (always crossing / overlapping)", padding=6)
            f.pack(fill="x", pady=3)
            slider(f, "Number of agents K", self.K, 2, 20, 1, self.new_scenario)
            cb = ttk.Combobox(f, textvariable=self.mode, state="readonly",
                              values=["Intersecting", "Overlapping"])
            cb.pack(fill="x")
            cb.bind("<<ComboboxSelected>>", lambda e: self.new_scenario())
            slider(f, "Arrival gap at the crossing (steps; 0 = all at once)", self.gap, 0, 8, 1, self.new_scenario)

            f = ttk.LabelFrame(left, text="Noise (known to both filters)", padding=6); f.pack(fill="x", pady=3)
            slider(f, "Movement noise sigma_m (cells)", self.sig_m, 0.01, 1.0, 0.01, self.new_scenario)
            slider(f, "Sensor noise sigma_s (cells)", self.sig_s, 0.02, 1.5, 0.01, self.new_scenario)
            slider(f, "Filter manoeuvre noise sigma_a", self.sig_a, 0.1, 1.0, 0.05, self.reset_filters)

            f = ttk.LabelFrame(left, text="Filters", padding=6); f.pack(fill="x", pady=3)
            slider(f, "Particles (total)", self.npart, 10000, 500000, 10000, self.reset_filters)
            slider(f, "Accuracy tolerance tau (cells)", self.tau, 0.25, 1.0, 0.05, self.redraw)
            ttk.Checkbutton(f, text="Particle filter uses the map", variable=self.use_map,
                            command=self.reset_filters).pack(anchor="w")

            f = ttk.LabelFrame(left, text="Display", padding=6); f.pack(fill="x", pady=3)
            for txt, v in (("True paths", self.o_truth), ("Sensor readings", self.o_meas),
                           ("Particles", self.o_part), ("Kalman 2-sigma ellipses", self.o_cov)):
                ttk.Checkbutton(f, text=txt, variable=v, command=self.redraw).pack(anchor="w")

            f = ttk.LabelFrame(left, text="Results", padding=6); f.pack(fill="x", pady=3)
            ttk.Label(f, textvariable=self.stats, font=("TkFixedFont", 9), justify="left").pack(anchor="w")
            tk.Label(left, textvariable=self.status, wraplength=290, justify="left", anchor="w",
                     fg="#222").pack(fill="x", pady=4)

            right = ttk.Frame(self.tab_live)
            right.pack(side="right", fill="both", expand=True)
            self.fig = Figure(figsize=(11, 8))
            self.live = LiveFigure(self.fig)
            self.canvas = FigureCanvasTkAgg(self.fig, master=right)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # --------------------------------------------------------- bench tab
        def build_bench(self):
            top = ttk.Frame(self.tab_bench, padding=8)
            top.pack(fill="x")
            self.b_env = tk.BooleanVar(value=True)
            self.b_agents = tk.BooleanVar(value=True)
            self.b_noise = tk.BooleanVar(value=True)
            self.v_env = tk.StringVar(value="12,16,24,32,48,64,96,128")
            self.v_agents = tk.StringVar(value="2,3,4,6,8,10,12,16,20")
            self.v_noise = tk.StringVar(value="0.05,0.1,0.2,0.3,0.4,0.5,0.7,1.0")
            self.b_trials = tk.IntVar(value=3)
            self.b_target = tk.DoubleVar(value=90.0)
            rows = (("Sweep environment size", self.b_env, self.v_env),
                    ("Sweep number of agents", self.b_agents, self.v_agents),
                    ("Sweep noise level (sigma_s, sigma_m scaled)", self.b_noise, self.v_noise))
            for i, (txt, bv, sv) in enumerate(rows):
                ttk.Checkbutton(top, text=txt, variable=bv).grid(row=i, column=0, sticky="w")
                ttk.Entry(top, textvariable=sv, width=40).grid(row=i, column=1, sticky="w", padx=6)
            ttk.Label(top, text="Trials per point").grid(row=0, column=2, padx=(20, 2))
            ttk.Spinbox(top, from_=1, to=20, textvariable=self.b_trials, width=5).grid(row=0, column=3)
            ttk.Label(top, text="Target accuracy %").grid(row=1, column=2, padx=(20, 2))
            ttk.Spinbox(top, from_=50, to=100, textvariable=self.b_target, width=5).grid(row=1, column=3)
            self.b_btn = ttk.Button(top, text="Start benchmark", command=self.toggle_bench)
            self.b_btn.grid(row=0, column=4, rowspan=2, padx=20, ipadx=10, ipady=6)
            self.b_prog = ttk.Progressbar(top, length=300)
            self.b_prog.grid(row=2, column=2, columnspan=3, sticky="w", padx=(20, 0))
            ttk.Label(top, text="All other settings (particles, tau, map, base K, base noise, crossing "
                                "mode) are taken from the Live tab.").grid(row=3, column=0, columnspan=5, sticky="w")
            self.b_status = tk.StringVar(value="Idle.")
            ttk.Label(top, textvariable=self.b_status).grid(row=4, column=0, columnspan=5, sticky="w")
            self.bfig = Figure(figsize=(11, 4.2))
            self.bench = BenchFigure(self.bfig)
            self.bcanvas = FigureCanvasTkAgg(self.bfig, master=self.tab_bench)
            self.bcanvas.get_tk_widget().pack(fill="both", expand=True)
            self.b_summary = tk.StringVar()
            tk.Label(self.tab_bench, textvariable=self.b_summary, font=("TkFixedFont", 10),
                     justify="left", anchor="w").pack(fill="x", padx=10, pady=6)
            self.bench.render({})

        # ------------------------------------------------------------ logic
        def params(self):
            return dict(map_type=self.map_type.get(), size=self.size.get(), density=self.density.get(),
                        K=self.K.get(), mode=self.mode.get(), gap=self.gap.get(),
                        sig_m=self.sig_m.get(), sig_s=self.sig_s.get(), seed=self.seed.get())

        def say(self, msg):
            self.status.set(msg)

        def new_seed(self):
            self.seed.set(int(np.random.randint(0, 99999)))
            self.new_scenario()

        def new_scenario(self):
            self.playing = False
            self.play_btn.config(text="Play")
            self.say("Building scenario ...")
            self.root.update_idletasks()
            try:
                self.sc = make_scenario(self.params())
            except ValueError as e:
                self.say(f"Cannot build scenario: {e}. Increase the map size or lower the density.")
                return
            self.build_session(0)

        def build_session(self, upto):
            self.sess = Session(self.sc, self.npart.get(), self.sig_a.get(), self.use_map.get())
            self.sess.advance()
            while self.sess.t < upto and self.sess.advance():
                pass
            self.say(f"{self.sc['K']} agents, {int(self.sc['free'].sum())} free cells, "
                     f"{self.sc['T']} time steps, {self.sess.pf.n_total:,} particles.")
            self.redraw()

        def reset_filters(self):
            if self.sess is None:
                return
            keep = self.sess.t
            self.playing = False
            self.play_btn.config(text="Play")
            self.build_session(keep)

        def opts(self):
            return dict(truth=self.o_truth.get(), meas=self.o_meas.get(),
                        particles=self.o_part.get(), cov=self.o_cov.get())

        def redraw(self):
            if self.sess is None:
                return
            res = self.live.render(self.sess, self.opts(), self.tau.get())
            s = self.sess
            self.stats.set(
                f"t = {s.t} / {s.T}\n"
                f"{'':16s}{'PF':>9s}{'KF':>9s}\n"
                f"{'path accuracy %':16s}{100*res['pf']['acc']:9.1f}{100*res['kf']['acc']:9.1f}\n"
                f"{'association %':16s}{100*res['pf']['assoc']:9.1f}{100*res['kf']['assoc']:9.1f}\n"
                f"{'mean error':16s}{res['pf']['err']:9.2f}{res['kf']['err']:9.2f}\n"
                f"{'ms / step':16s}{s.mean_ms('pf'):9.0f}{s.mean_ms('kf'):9.1f}\n"
                f"{'PF eff. sample':16s}{s.pf.ess:9.0f}  (of {s.pf.Nk:,} / track)")
            self.canvas.draw_idle()

        def step_once(self):
            if self.sess and self.sess.advance():
                self.redraw()

        def run_to_end(self):
            if not self.sess:
                return
            self.say("Running to the end ...")
            self.root.update_idletasks()
            while self.sess.advance():
                pass
            self.say("Finished.")
            self.redraw()

        def toggle_play(self):
            if not self.sess:
                return
            self.playing = not self.playing
            self.play_btn.config(text="Pause" if self.playing else "Play")
            if self.playing:
                if self.sess.t >= self.sess.T:
                    self.build_session(0)
                self.tick()

        def tick(self):
            if not self.playing:
                return
            if not self.sess.advance():
                self.playing = False
                self.play_btn.config(text="Play")
                return
            self.redraw()
            self.root.after(5, self.tick)

        # --------------------------------------------------------- benchmark
        @staticmethod
        def parse(s, cast):
            return [cast(float(x)) if cast is int else float(x) for x in s.replace(";", ",").split(",") if x.strip()]

        def toggle_bench(self):
            if self.bench_q is not None:                      # running -> stop
                self.bench_stop.set()
                self.b_status.set("Stopping ...")
                return
            plan = []
            try:
                if self.b_env.get():
                    plan.append(("env", self.parse(self.v_env.get(), int)))
                if self.b_agents.get():
                    plan.append(("agents", self.parse(self.v_agents.get(), int)))
                if self.b_noise.get():
                    plan.append(("noise", self.parse(self.v_noise.get(), float)))
            except ValueError:
                self.b_status.set("Cannot read the value lists (use comma separated numbers).")
                return
            if not plan:
                self.b_status.set("Tick at least one sweep.")
                return
            self.bench_plan = plan
            self.bres = {w: dict(x=list(v), pf=[None] * len(v), kf=[None] * len(v),
                                 ms_pf=[0.0] * len(v), ms_kf=[0.0] * len(v)) for w, v in plan}
            self.bench_total = sum(len(v) for _, v in plan)
            self.bench_done = 0
            self.b_prog.config(maximum=self.bench_total, value=0)
            self.bench_q = queue.Queue()
            self.bench_stop = threading.Event()
            self.b_btn.config(text="Stop benchmark")
            base = self.params()
            thr = threading.Thread(target=bench_worker, daemon=True,
                                   args=(plan, base, self.npart.get(), self.sig_a.get(), self.tau.get(),
                                         self.use_map.get(), int(self.b_trials.get()), self.bench_q,
                                         self.bench_stop))
            thr.start()
            self.b_status.set("Running ...")
            self.root.after(300, self.poll_bench)

        def poll_bench(self):
            if self.bench_q is None:
                return
            finished = False
            try:
                while True:
                    m = self.bench_q.get_nowait()
                    if m[0] == "point":
                        _, which, i, v, pf, kf, mp, mk = m
                        r = self.bres[which]
                        r["pf"][i], r["kf"][i], r["ms_pf"][i], r["ms_kf"][i] = pf, kf, mp, mk
                        self.bench_done += 1
                        self.b_prog.config(value=self.bench_done)
                        self.b_status.set(f"{self.bench_done} / {self.bench_total} points done "
                                          f"(last: {which} = {v})")
                    else:
                        finished = True
                        self.b_status.set("Done." if m[0] == "done" else "Stopped.")
            except queue.Empty:
                pass
            self.update_bench_plot()
            if finished:
                self.bench_q = None
                self.b_btn.config(text="Start benchmark")
            else:
                self.root.after(500, self.poll_bench)

        def update_bench_plot(self):
            tgt = float(self.b_target.get())
            self.bench.render(self.bres, tgt)
            self.bcanvas.draw_idle()
            names = {"env": "Max environment (map side, cells)", "agents": "Max number of agents",
                     "noise": "Max noise (sigma_s, cells)"}
            lines = [f"{'':40s}{'Particle filter':>18s}{'Kalman filter':>16s}"]
            for which, r in self.bres.items():
                out = []
                for key in ("pf", "kf"):
                    cap = capacity(r["x"], r[key], tgt)
                    tested = [x for x, a in zip(r["x"], r[key]) if a is not None]
                    if cap is None:
                        out.append("none >= target" if tested else "-")
                    elif tested and cap == tested[-1] and len(tested) == len(r["x"]):
                        out.append(f">= {cap} (max tested)")
                    else:
                        out.append(f"{cap}")
                lines.append(f"{names[which]:40s}{out[0]:>18s}{out[1]:>16s}")
            self.b_summary.set("\n".join(lines))

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
