#!/usr/bin/env python3
"""
Interactive lab: Switching Kalman Filter (SKF) / Particle Filter (PF) vs ordinary Kalman filter (KF) for a 12-state quadcopter
==========================================================================================================================

Everything in the lab sheet (model, modes, noise, R multiplier, extension) PLUS:

  * LIVE: the flight is processed step by step (the filters only ever see z_1:t).  Press Play and every
    plot grows in real time; drag the time slider or CLICK on any time plot to jump to that moment.
  * 3D animation of the quadcopter: true path (black), ordinary KF (red), switching filter (blue), the
    measurements, and three little quadcopter models drawn with their roll / pitch / yaw.
    Drag with the mouse to rotate the 3D view, or use the camera buttons / auto-rotate.
  * Performance gap between KF and Switching Filter: live error curves with the gap shaded, gap bars, running
    improvement per variable group, and RMSE per flight mode.
  * NOISE MULTIPLIER SLIDER (R x k) is LIVE: moving it changes the sensor quality from the current
    moment of the flight onwards (the filters are told the new R).
  * Editable mode schedule (e.g.  H30 F40 T30 C30 H30), several presets, Filter variants (GPB2 / IMM / GPB1 / PF),
    sensor-quality sweep R, 2R, 4R, 8R with live updating plots, PNG export and a 3D GIF export.

Run the GUI :   python quadcopter_switching_kalman.py
Batch / no GUI: python quadcopter_switching_kalman.py --batch [--mult 1] [--trials 20] [--method GPB2] [--gif] [--out results]

Requires numpy and matplotlib (tkinter for the GUI; Pillow, installed with matplotlib, for the GIF).
"""
import argparse
import os
import re
import numpy as np

# ----------------------------------------------------------------------------------------------
# 1. Model (exactly as in the lab sheet)
# ----------------------------------------------------------------------------------------------
DT = 0.1
G = 9.81
NX = 12
MODES = ["H", "F", "T", "C"]
MODE_NAMES = ["Hover", "Forward", "Turn", "Climb"]
STATE_NAMES = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
STATE_UNITS = ["m", "m", "m", "m/s", "m/s", "m/s", "rad", "rad", "rad", "rad/s", "rad/s", "rad/s"]
OBS = [0, 1, 2, 8]                                   # the sensor sees x, y, z, psi

ALPHA = [0.98, 0.995, 0.99, 0.995]
BETA = [0.80, 0.90, 0.97, 0.90]


def make_F(alpha, beta):
    F = np.eye(NX)
    F[0, 3] = F[1, 4] = F[2, 5] = DT
    F[3, 3] = F[4, 4] = F[5, 5] = alpha
    F[3, 7] = G * DT
    F[4, 6] = -G * DT
    F[6, 9] = F[7, 10] = F[8, 11] = DT
    F[9, 9] = F[10, 10] = F[11, 11] = beta
    return F


F_ALL = np.array([make_F(a, b) for a, b in zip(ALPHA, BETA)])
B_ALL = np.zeros((4, NX))
B_ALL[1, 3] = 0.12
B_ALL[2, 11] = 0.06
B_ALL[3, 5] = 0.10
Q_STD = np.array([
    [0.002, 0.002, 0.002, 0.02, 0.02, 0.02, 0.001, 0.001, 0.002, 0.005, 0.005, 0.005],
    [0.003, 0.003, 0.003, 0.04, 0.03, 0.03, 0.002, 0.003, 0.003, 0.008, 0.008, 0.008],
    [0.003, 0.003, 0.003, 0.04, 0.04, 0.03, 0.003, 0.003, 0.004, 0.010, 0.010, 0.015],
    [0.003, 0.003, 0.003, 0.03, 0.03, 0.05, 0.002, 0.002, 0.003, 0.008, 0.008, 0.008],
])
Q_ALL = np.array([np.diag(s ** 2) for s in Q_STD])
HMAT = np.zeros((4, NX))
HMAT[np.arange(4), OBS] = 1.0
R_STD = np.array([0.5, 0.5, 0.3, np.deg2rad(3.0)])
R_BASE = np.diag(R_STD ** 2)
TRANS = np.array([[0.90, 0.08, 0.01, 0.01],
                  [0.05, 0.90, 0.04, 0.01],
                  [0.03, 0.04, 0.90, 0.03],
                  [0.05, 0.02, 0.03, 0.90]])
X0 = np.array([0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0], float)
SCHEDULE = [0] * 30 + [1] * 40 + [2] * 30 + [3] * 30 + [0] * 30
P0 = np.diag(np.array([0.1] * 6 + [0.05] * 6) ** 2)          # prior knowledge about x_0
GROUPS = {"position": [0, 1, 2], "velocity": [3, 4, 5], "attitude": [6, 7, 8], "rates": [9, 10, 11]}
GROUP_UNITS = {"position": "m", "velocity": "m/s", "attitude": "rad", "rates": "rad/s"}
NP_PARTICLES = 400                                           # Number of particles for PF


# ----------------------------------------------------------------------------------------------
# 2. Mode schedules
# ----------------------------------------------------------------------------------------------
def parse_schedule(text):
    items = re.findall(r"([HFTChft c])\s*(\d+)", text.replace(",", " "))
    items = [(m.strip().upper(), int(n)) for m, n in items if m.strip()]
    if not items:
        raise ValueError("use e.g.  H30 F40 T30 C30 H30")
    sched = []
    for m, n in items:
        sched += [MODES.index(m)] * n
    if not 10 <= len(sched) <= 1000:
        raise ValueError("the schedule must have between 10 and 1000 steps")
    return sched


def schedule_text(sched):
    out, start = [], 0
    for k in range(1, len(sched) + 1):
        if k == len(sched) or sched[k] != sched[start]:
            out.append(f"{MODES[sched[start]]}{k - start}")
            start = k
    return " ".join(out)


def random_schedule(seed, total=160):
    rng = np.random.default_rng(seed)
    sched, prev = [], -1
    while len(sched) < total:
        m = int(rng.choice([i for i in range(4) if i != prev]))
        sched += [m] * int(rng.integers(12, 41))
        prev = m
    return sched[:total]


PRESETS = {
    "Sheet: H-F-T-C-H": SCHEDULE,
    "Rapid switching": ([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10) * 4,
    "Reverse: H-C-T-F-H": [0] * 30 + [3] * 40 + [2] * 30 + [1] * 30 + [0] * 30,
    "Random": None,
}


# ----------------------------------------------------------------------------------------------
# 3. Filter steps (a filter only receives z_t, never x_t or s_t)
# ----------------------------------------------------------------------------------------------
def kf_batch(x, P, Fm, bm, Qm, z, R):
    """One predict + update for a batch of Kalman filters; returns mean, covariance, log-likelihood."""
    xp = np.einsum("bij,bj->bi", Fm, x) + bm
    Pp = Fm @ P @ np.swapaxes(Fm, 1, 2) + Qm
    S = Pp[:, OBS][:, :, OBS] + R
    PHt = Pp[:, :, OBS]
    Sinv = np.linalg.inv(S)
    K = PHt @ Sinv
    nu = z - xp[:, OBS]
    xn = xp + np.einsum("bij,bj->bi", K, nu)
    IKH = np.eye(NX) - K @ HMAT
    Pn = IKH @ Pp @ np.swapaxes(IKH, 1, 2) + K @ R @ np.swapaxes(K, 1, 2)       # Joseph form
    Pn = 0.5 * (Pn + np.swapaxes(Pn, 1, 2))
    _, logdet = np.linalg.slogdet(S)
    ll = -0.5 * (np.einsum("bi,bij,bj->b", nu, Sinv, nu) + logdet + 4 * np.log(2 * np.pi))
    return xn, Pn, ll


_II, _JJ = [a.ravel() for a in np.meshgrid(range(4), range(4), indexing="ij")]


def skf_step(xm, Pm, mu, z, R, method="GPB2"):
    """One step of the switching Kalman filter.  Returns new per-mode means / covariances, the mode
    probabilities P(s_t | z_1:t) and the overall state estimate.
      GPB2 : 16 Kalman filters (every i->j pair) collapsed to 4 Gaussians
      IMM  : mix the 4 Gaussians, run 4 Kalman filters
      GPB1 : one shared Gaussian (coarse baseline)"""
    M = 4
    xm, Pm = xm.copy(), Pm.copy()
    if method == "GPB2":
        xb, Pb, ll = kf_batch(xm[_II], Pm[_II], F_ALL[_JJ], B_ALL[_JJ], Q_ALL[_JJ], z, R)
        logw = np.log(mu[_II] + 1e-300) + np.log(TRANS[_II, _JJ]) + ll
        w = np.exp(logw - logw.max())
        W = (w / w.sum()).reshape(M, M)
        mu = W.sum(0)
        xb, Pb = xb.reshape(M, M, NX), Pb.reshape(M, M, NX, NX)
        for j in range(M):
            wij = W[:, j] / max(mu[j], 1e-300)
            xm[j] = (wij[:, None] * xb[:, j]).sum(0)
            d = xb[:, j] - xm[j]
            Pm[j] = (wij[:, None, None] * (Pb[:, j] + d[:, :, None] * d[:, None, :])).sum(0)
    else:
        c = TRANS.T @ mu
        if method == "IMM":
            mix = TRANS * mu[:, None] / np.maximum(c[None, :], 1e-300)
            x0j = np.einsum("ij,ik->jk", mix, xm)
            d = xm[:, None, :] - x0j[None]
            P0j = np.einsum("ij,ijkl->jkl", mix, Pm[:, None] + d[..., :, None] * d[..., None, :])
        else:
            x0j, P0j = xm, Pm
        xn, Pn, ll = kf_batch(x0j, P0j, F_ALL, B_ALL, Q_ALL, z, R)
        logm = np.log(c + 1e-300) + ll
        mu = np.exp(logm - logm.max())
        mu /= mu.sum()
        xm, Pm = xn, Pn
        if method == "GPB1":
            xg = (mu[:, None] * xm).sum(0)
            d = xm - xg
            Pg = (mu[:, None, None] * (Pm + d[:, :, None] * d[:, None, :])).sum(0)
            xm, Pm = np.tile(xg, (M, 1)), np.tile(Pg, (M, 1, 1))
    est = (mu[:, None] * xm).sum(0)
    return xm, Pm, mu, est


def pf_step(pf_x, pf_s, pf_w, z, R, rng):
    """One step of the Particle Filter for the switching system."""
    Np = len(pf_x)
    # 1. Prediction / Transition
    for j in range(Np):
        curr_s = pf_s[j]
        next_s = rng.choice(4, p=TRANS[curr_s])
        pf_s[j] = next_s
        w_noise = rng.standard_normal(NX)
        pf_x[j] = F_ALL[next_s] @ pf_x[j] + B_ALL[next_s] + Q_STD[next_s] * w_noise

    # 2. Measurement Update & Weights
    innov = z - pf_x[:, OBS]
    invR = np.linalg.inv(R)
    _, logdetR = np.linalg.slogdet(R)
    mahal = np.einsum('bi,ij,bj->b', innov, invR, innov)
    log_weights = np.log(pf_w + 1e-300) - 0.5 * (mahal + logdetR + 4 * np.log(2 * np.pi))

    max_lw = log_weights.max()
    w = np.exp(log_weights - max_lw)
    w /= max(w.sum(), 1e-300)
    pf_w = w

    # 3. Estimation & Mode probabilities
    est = (pf_w[:, None] * pf_x).sum(0)
    mu = np.array([pf_w[pf_s == m].sum() for m in range(4)])
    mu /= max(mu.sum(), 1e-300)

    # Per-mode means and covariances for compatibility
    xm = np.zeros((4, NX))
    Pm = np.zeros((4, NX, NX))
    for m in range(4):
        mask = (pf_s == m)
        if mask.sum() > 0:
            wm = pf_w[mask]
            wm /= wm.sum()
            xm[m] = (wm[:, None] * pf_x[mask]).sum(0)
            d = pf_x[mask] - xm[m]
            Pm[m] = (wm[:, None, None] * (d[:, :, None] * d[:, None, :])).sum(0)
        else:
            xm[m] = est
            Pm[m] = P0

    # 4. Systematic Resampling
    Neff = 1.0 / (pf_w ** 2).sum()
    if Neff < Np / 2.0:
        positions = (rng.random() + np.arange(Np)) / Np
        cumulative_sum = np.cumsum(pf_w)
        i = 0
        new_x = np.zeros_like(pf_x)
        new_s = np.zeros_like(pf_s)
        for j, p in enumerate(positions):
            while p > cumulative_sum[i] and i < Np - 1:
                i += 1
            new_x[j] = pf_x[i]
            new_s[j] = pf_s[i]
        pf_x = new_x
        pf_s = new_s
        pf_w = np.ones(Np) / Np

    return pf_x, pf_s, pf_w, xm, Pm, mu, est


# ----------------------------------------------------------------------------------------------
# 4. Online engine: true flight (instructor) + both filters (students), advanced step by step
# ----------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, seed=1, schedule=None, method="GPB2"):
        self.seed, self.method = seed, method
        self.modes = np.array(SCHEDULE if schedule is None else schedule)
        T = self.T = len(self.modes)
        self.rng = np.random.default_rng(seed)
        w_eps = self.rng.standard_normal((T, NX))
        self.v_eps = self.rng.standard_normal((T, 4))
        X, x = np.zeros((T, NX)), X0.copy()
        for t in range(T):
            m = self.modes[t]
            x = F_ALL[m] @ x + B_ALL[m] + Q_STD[m] * w_eps[t]
            X[t] = x
        self.X, self.t = X, np.arange(T) * DT
        self.Z, self.mult = np.zeros((T, 4)), np.ones(T)
        self.kf, self.skf, self.mus = np.zeros((T, NX)), np.zeros((T, NX)), np.zeros((T, 4))
        self.s_kx, self.s_kP = np.zeros((T, NX)), np.zeros((T, NX, NX))
        self.s_xm, self.s_Pm, self.s_mu = np.zeros((T, 4, NX)), np.zeros((T, 4, NX, NX)), np.zeros((T, 4))

        # PF snapshot storage
        self.s_pf_x = np.zeros((T, NP_PARTICLES, NX))
        self.s_pf_s = np.zeros((T, NP_PARTICLES), dtype=int)
        self.s_pf_w = np.zeros((T, NP_PARTICLES))

        self._init_state()
        self.n = 0

    def _init_state(self):
        self.kx, self.kP = X0.copy(), P0.copy()
        self.xm, self.Pm, self.mu = np.tile(X0, (4, 1)), np.tile(P0, (4, 1, 1)), np.full(4, 0.25)
        # PF state init
        self.pf_x = self.rng.multivariate_normal(X0, P0, size=NP_PARTICLES)
        self.pf_s = self.rng.choice(4, size=NP_PARTICLES, p=[0.25, 0.25, 0.25, 0.25])
        self.pf_w = np.ones(NP_PARTICLES) / NP_PARTICLES

    def advance(self, mult):
        """Receive the next measurement (sensor noise R x mult) and update both filters."""
        if self.n >= self.T:
            return False
        n = self.n
        R = mult * R_BASE
        z = self.X[n, OBS] + np.sqrt(mult) * R_STD * self.v_eps[n]
        self.Z[n], self.mult[n] = z, mult

        # Ordinary KF
        x, P, _ = kf_batch(self.kx[None], self.kP[None], F_ALL[0][None], B_ALL[0][None], Q_ALL[0][None], z, R)
        self.kx, self.kP = x[0], P[0]

        # Switching Filter (SKF or PF)
        if self.method == "PF":
            self.pf_x, self.pf_s, self.pf_w, self.xm, self.Pm, self.mu, est = pf_step(
                self.pf_x, self.pf_s, self.pf_w, z, R, self.rng
            )
            self.s_pf_x[n], self.s_pf_s[n], self.s_pf_w[n] = self.pf_x.copy(), self.pf_s.copy(), self.pf_w.copy()
        else:
            self.xm, self.Pm, self.mu, est = skf_step(self.xm, self.Pm, self.mu, z, R, self.method)

        self.kf[n], self.skf[n], self.mus[n] = self.kx, est, self.mu
        self.s_kx[n], self.s_kP[n], self.s_xm[n], self.s_Pm[n], self.s_mu[n] = self.kx, self.kP, self.xm, self.Pm, self.mu
        self.n += 1
        return True

    def ensure(self, k, mult):
        while self.n <= k and self.advance(mult):
            pass

    def truncate(self, k):
        """Forget the filter history after step k (the future will be re-processed with new noise)."""
        k = int(min(max(k, 0), self.n - 1))
        self.kx, self.kP = self.s_kx[k].copy(), self.s_kP[k].copy()
        self.xm, self.Pm, self.mu = self.s_xm[k].copy(), self.s_Pm[k].copy(), self.s_mu[k].copy()
        if self.method == "PF":
            self.pf_x = self.s_pf_x[k].copy()
            self.pf_s = self.s_pf_s[k].copy()
            self.pf_w = self.s_pf_w[k].copy()
        self.n = k + 1

    def set_method(self, method):
        """Switch the filtering variant and re-process the data seen so far."""
        mults, n_old = self.mult[:self.n].copy(), self.n
        self.method, self.n = method, 0
        self._init_state()
        for i in range(n_old):
            self.advance(mults[i])

    def view(self, k, opts=None):
        k = int(min(max(k, 0), self.n - 1))
        s = slice(0, k + 1)
        v = dict(T=self.T, k=k, t=self.t, tk=self.t[s], X=self.X, Xk=self.X[s], modes=self.modes, mk=self.modes[s],
                 Z=self.Z[s], kf=self.kf[s], skf=self.skf[s], mus=self.mus[s], mult=self.mult[s],
                 method=self.method, o=dict(DEFAULT_OPTS, **(opts or {})))
        v["pred"] = v["mus"].argmax(1)
        analyse(v)
        return v


DEFAULT_OPTS = dict(truth=True, kf=True, skf=True, meas=True, ghost=True, quads=True, rotate=False)


def switch_points(modes):
    return [k for k in range(1, len(modes)) if modes[k] != modes[k - 1]]


def analyse(v):
    """Errors, RMSE, running improvement, per-mode RMSE, accuracy and detection delays up to step k."""
    Xk, k = v["Xk"], v["k"]
    ek, es = v["kf"] - Xk, v["skf"] - Xk
    v["rmse_kf"], v["rmse_skf"] = np.sqrt(np.mean(ek ** 2, 0)), np.sqrt(np.mean(es ** 2, 0))
    v["err"], v["cum"] = {}, {}
    n = np.arange(1, k + 2)
    for g, idx in GROUPS.items():
        v["err"][g] = (np.linalg.norm(ek[:, idx], axis=1), np.linalg.norm(es[:, idx], axis=1))
        v["cum"][g] = (np.sqrt(np.cumsum(np.mean(ek[:, idx] ** 2, 1)) / n),
                       np.sqrt(np.cumsum(np.mean(es[:, idx] ** 2, 1)) / n))
    v["by_mode"] = {}
    for g in ("position", "velocity"):
        idx = GROUPS[g]
        a, b = np.full(4, np.nan), np.full(4, np.nan)
        for m in range(4):
            msk = v["mk"] == m
            if msk.any():
                a[m] = np.sqrt(np.mean(ek[msk][:, idx] ** 2))
                b[m] = np.sqrt(np.mean(es[msk][:, idx] ** 2))
        v["by_mode"][g] = (a, b)
    v["acc_skf"] = float((v["pred"] == v["mk"]).mean())
    v["acc_kf"] = float((np.zeros_like(v["mk"]) == v["mk"]).mean())
    sw = switch_points(v["modes"])
    ends = sw[1:] + [len(v["modes"])]
    v["delays"] = []
    for s0, e in zip(sw, ends):
        label = f"{MODES[v['modes'][s0 - 1]]}->{MODES[v['modes'][s0]]} @{s0 * DT:.1f}s"
        if s0 > k:
            v["delays"].append((label, "upcoming"))
            continue
        found = next((t - s0 for t in range(s0, min(e, k + 1)) if v["pred"][t] == v["modes"][s0]), None)
        if found is not None:
            v["delays"].append((label, found))
        else:
            v["delays"].append((label, "missed" if e <= k + 1 else "pending"))


def run_to_end(seed=1, mult=1.0, method="GPB2", schedule=None):
    eng = Engine(seed, schedule, method)
    while eng.advance(mult):
        pass
    return eng


def run_extension(mults=(1, 2, 4, 8), trials=20, method="GPB2", seed=1, schedule=None, progress=None):
    """Monte-Carlo repeat with R, 2R, 4R, 8R (same flights for every R)."""
    out = {m: dict(kf={g: [] for g in GROUPS}, skf={g: [] for g in GROUPS}, acc=[], delay=[], found=[])
           for m in mults}
    ext = dict(mults=list(mults), trials=0, trials_total=trials, method=method, data=out)
    for tr in range(trials):
        for m in mults:
            v = run_to_end(seed + 1000 * tr, m, method, schedule).view(10 ** 6)
            o = out[m]
            for g, idx in GROUPS.items():
                o["kf"][g].append(float(np.sqrt(np.mean(v["rmse_kf"][idx] ** 2))))
                o["skf"][g].append(float(np.sqrt(np.mean(v["rmse_skf"][idx] ** 2))))
            o["acc"].append(v["acc_skf"])
            det = [d for _, d in v["delays"] if isinstance(d, int)]
            o["delay"].append(float(np.mean(det)) if det else np.nan)
            o["found"].append(len(det) / max(len(v["delays"]), 1))
        ext["trials"] = tr + 1
        if progress and progress(tr + 1, trials, ext):
            break
    return ext


# ----------------------------------------------------------------------------------------------
# 5. Plots
# ----------------------------------------------------------------------------------------------
MODE_FILL = ["#bdbdbd", "#a6d96a", "#fdae61", "#74add1"]
MODE_LINE = ["#4d4d4d", "#1a9850", "#f46d43", "#4575b4"]
C_TRUE, C_MEAS, C_KF, C_SKF = "black", "#9e9e9e", "#d62728", "#1f77b4"


def time_axis(ax, v, cursor=True):
    ax.set_xlim(0, v["T"] * DT)
    ax.grid(alpha=.3)
    ax.time_axis = True
    if cursor:
        ax.axvline(v["tk"][-1], color="orange", lw=1.6, zorder=6)


def shade(ax, v, label=False):
    t, modes = v["tk"], v["mk"]
    start = 0
    for k in range(1, len(modes) + 1):
        if k == len(modes) or modes[k] != modes[start]:
            ax.axvspan(t[start] - DT / 2, t[k - 1] + DT / 2, color=MODE_FILL[modes[start]], alpha=.28, lw=0)
            if label:
                ax.text((t[start] + t[k - 1]) / 2, 1.03, MODES[modes[start]], transform=ax.get_xaxis_transform(),
                        ha="center", fontsize=9, weight="bold")
            start = k


def ylim_from_truth(ax, v, i, pad=.25):
    col = v["X"][:, i]
    lo, hi = col.min(), col.max()
    p = max(pad * (hi - lo), 0.3 if i < 3 else 0.02)
    ax.set_ylim(lo - p, hi + p)


def legend_handles():
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=C_TRUE, lw=2, label="true"),
            Line2D([], [], color=C_MEAS, marker=".", ls="", label="measurement"),
            Line2D([], [], color=C_KF, ls="--", lw=1.8, label="ordinary KF (hover model)"),
            Line2D([], [], color=C_SKF, lw=1.8, label="switching filter (SKF/PF)")]


def _state_plot(ax, v, i, meas_col=None, label=False):
    o = v["o"]
    shade(ax, v, label)
    if o["ghost"]:
        ax.plot(v["t"], v["X"][:, i], color="k", alpha=.12, lw=1)
    if meas_col is not None and o["meas"]:
        ax.plot(v["tk"], v["Z"][:, meas_col], ".", color=C_MEAS, ms=3)
    if o["truth"]:
        ax.plot(v["tk"], v["Xk"][:, i], color=C_TRUE, lw=2)
    if o["kf"]:
        ax.plot(v["tk"], v["kf"][:, i], "--", color=C_KF, lw=1.6)
    if o["skf"]:
        ax.plot(v["tk"], v["skf"][:, i], color=C_SKF, lw=1.6)
    time_axis(ax, v)
    ylim_from_truth(ax, v, i)
    ax.set_ylabel(f"{STATE_NAMES[i]} ({STATE_UNITS[i]})")


def fig_positions(fig, v):
    fig.clear()
    axs = fig.subplots(3, 1, sharex=True)
    for i, ax in enumerate(axs):
        _state_plot(ax, v, i, meas_col=i, label=(i == 0))
    axs[-1].set_xlabel("time (s)")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"A. Position estimation   (R x {v['mult'][-1]:g} now,  Method = {v['method']})", fontsize=11)
    fig.subplots_adjust(left=.08, right=.98, top=.91, bottom=.10, hspace=.12)


def fig_hidden(fig, v):
    fig.clear()
    axs = fig.subplots(3, 2, sharex=True)
    idx = [[3, 6], [4, 7], [5, 8]]
    for r in range(3):
        for c in range(2):
            i = idx[r][c]
            _state_plot(axs[r, c], v, i, meas_col=3 if i == 8 else None, label=(r == 0))
    axs[-1, 0].set_xlabel("time (s)")
    axs[-1, 1].set_xlabel("time (s)")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("B. Hidden-state estimation   (only psi is measured)", fontsize=11)
    fig.subplots_adjust(left=.08, right=.98, top=.91, bottom=.10, hspace=.12, wspace=.22)


def draw_mode_probs(ax, v, legend=True):
    ax.clear()
    shade(ax, v, label=True)
    for s in range(4):
        ax.plot(v["tk"], v["mus"][:, s], color=MODE_LINE[s], lw=2, label=f"P({MODES[s]})")
    for s0 in switch_points(v["modes"]):
        if s0 <= v["k"]:
            ax.axvline(s0 * DT, color="k", ls=":", lw=1)
    time_axis(ax, v)
    ax.set_ylim(-.02, 1.05)
    ax.set_ylabel("P(s_t | z_1:t)", fontsize=8)
    if legend:
        ax.legend(ncol=4, fontsize=8, loc="upper right")


def fig_modes(fig, v):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.clear()
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=.35, left=.07, right=.98, top=.90, bottom=.17)
    ax = fig.add_subplot(gs[0])
    draw_mode_probs(ax, v)
    ax.set_title(f"C. Mode inference   ({v['method']} Accuracy: {100 * v['acc_skf']:.1f}%)", fontsize=11, pad=22)
    ax2 = fig.add_subplot(gs[1])
    img = np.full((2, v["T"]), np.nan)
    img[0, :v["k"] + 1], img[1, :v["k"] + 1] = v["mk"], v["pred"]
    ax2.imshow(np.ma.masked_invalid(img), cmap=ListedColormap(MODE_FILL), vmin=-.5, vmax=3.5, aspect="auto",
               interpolation="nearest", extent=(-DT / 2, v["T"] * DT - DT / 2, 2, 0))
    wrong = np.nonzero(v["pred"] != v["mk"])[0]
    ax2.plot(v["tk"][wrong], np.full(len(wrong), 1.5), "x", color="k", ms=3)
    ax2.set_yticks([.5, 1.5])
    ax2.set_yticklabels(["true", "Filter argmax"], fontsize=8)
    ax2.set_xlabel("time (s)")
    time_axis(ax2, v)
    fig.legend(handles=[Patch(color=MODE_FILL[s], label=MODE_NAMES[s]) for s in range(4)] +
                       [Line2D([], [], marker="x", color="k", ls="", label="wrong")],
               ncol=5, fontsize=8, loc="lower center", frameon=False)


def metrics_text(v):
    L = [f"{'variable':14s}{'KF':>9s}{'Filter':>9s}{'gain %':>8s}"]
    for i in range(NX):
        a, b = v["rmse_kf"][i], v["rmse_skf"][i]
        L.append(f"{STATE_NAMES[i] + ' [' + STATE_UNITS[i] + ']':14s}{a:9.4f}{b:9.4f}{100 * (a - b) / max(a, 1e-12):8.1f}")
    L += ["", f"mode accuracy so far: {v['method']} = {100 * v['acc_skf']:.1f} %", "detection delay [steps] (1 step = 0.1 s):"]
    for lab, d in v["delays"]:
        L.append(f"   {lab:15s}: {d}")
    return "\n".join(L)


def fig_metrics(fig, v):
    fig.clear()
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], left=.07, right=.99, top=.90, bottom=.12, wspace=.10)
    ax = fig.add_subplot(gs[0])
    x = np.arange(NX)
    ax.bar(x - .2, v["rmse_kf"], .4, color=C_KF, label="ordinary KF")
    ax.bar(x + .2, v["rmse_skf"], .4, color=C_SKF, label=f"{v['method']}")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 3)
    ax.set_xticks(x)
    ax.set_xticklabels(STATE_NAMES, fontsize=8)
    ax.set_ylabel("RMSE up to now (log scale, mixed units)")
    ax.grid(alpha=.3, axis="y")
    ax.legend(fontsize=9)
    ax.set_title(f"D. RMSE of all 12 state variables  (t = {v['tk'][-1]:.1f} s)", fontsize=11)
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    ax2.text(0, 1, metrics_text(v), family="monospace", fontsize=8.5, va="top")


def fill_gap(ax, v, a, b):
    t = v["tk"]
    ax.fill_between(t, a, b, where=a >= b, color="#d62728", alpha=.25, lw=0, interpolate=True)
    ax.fill_between(t, a, b, where=a < b, color="#2ca02c", alpha=.35, lw=0, interpolate=True)


def draw_err(ax, v, g, title, legend=True):
    ax.clear()
    shade(ax, v)
    a, b = v["err"][g]
    fill_gap(ax, v, a, b)
    ax.plot(v["tk"], a, "--", color=C_KF, lw=1.6, label="ordinary KF")
    ax.plot(v["tk"], b, color=C_SKF, lw=1.8, label=f"{v['method']}")
    time_axis(ax, v)
    ax.set_ylim(bottom=0)
    ax.set_title(title, fontsize=9)
    if legend:
        ax.legend(fontsize=8, loc="upper left")


def draw_mode_bars(ax, v):
    ax.clear()
    mu = v["mus"][-1]
    tm, sm = v["mk"][-1], int(np.argmax(mu))
    bars = ax.bar(range(4), mu, color=MODE_LINE, alpha=.85)
    bars[tm].set_edgecolor("black")
    bars[tm].set_linewidth(3)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{MODES[i]}\n{MODE_NAMES[i]}" for i in range(4)], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_title("P(mode) now   (thick frame = true mode)", fontsize=9)
    ea, eb = v["err"]["position"][0][-1], v["err"]["position"][1][-1]
    ax.text(1.02, .5, f"t = {v['tk'][-1]:.1f} s\ntrue: {MODES[tm]}  {v['method']}: {MODES[sm]}\n\n"
                      f"pos error\n KF   {ea:.2f} m\n Filter {eb:.2f} m\n gap  {ea - eb:+.2f} m",
            transform=ax.transAxes, fontsize=8.5, family="monospace", va="center")


def fig_gap(fig, v):
    fig.clear()
    gs = fig.add_gridspec(2, 3, hspace=.50, wspace=.32, left=.06, right=.985, top=.89, bottom=.09)
    draw_err(fig.add_subplot(gs[0, 0]), v, "position", "Position error |x_hat - x|  (m)")
    draw_err(fig.add_subplot(gs[0, 1]), v, "velocity", "Velocity error  (m/s)", legend=False)
    ax = fig.add_subplot(gs[0, 2])
    a, b = v["err"]["position"]
    gap = a - b
    ax.bar(v["tk"], gap, width=DT * .9, color=np.where(gap > 0, "#2ca02c", "#d62728"))
    ax.plot(v["tk"], np.cumsum(gap) / np.arange(1, len(gap) + 1), color="k", lw=1.5, label="running mean")
    ax.axhline(0, color="k", lw=.8)
    time_axis(ax, v)
    ax.set_title("Gap = KF err - Filter err  (green: Filter better)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    ax = fig.add_subplot(gs[1, 0])
    for g, c in zip(GROUPS, ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]):
        ka, sb = v["cum"][g]
        ax.plot(v["tk"], 100 * (1 - sb / np.maximum(ka, 1e-12)), color=c, lw=1.6, label=g)
    ax.axhline(0, color="k", lw=.8)
    time_axis(ax, v)
    ax.set_ylim(-60, 100)
    ax.set_title(f"{v['method']} improvement over KF in running RMSE (%)", fontsize=9)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    for col, g, unit in ((1, "position", "m"), (2, "velocity", "m/s")):
        ax = fig.add_subplot(gs[1, col])
        ka, sb = v["by_mode"][g]
        x = np.arange(4)
        ax.bar(x - .2, ka, .4, color=C_KF, label="ordinary KF")
        ax.bar(x + .2, sb, .4, color=C_SKF, label=f"{v['method']}")
        ax.set_xticks(x)
        ax.set_xticklabels(MODE_NAMES, fontsize=8)
        ax.set_title(f"{g} RMSE per true flight mode ({unit})", fontsize=9)
        ax.grid(alpha=.3, axis="y")
        if col == 1:
            ax.legend(fontsize=8)
    fig.suptitle(f"Performance gap: ordinary KF vs {v['method']}   (t = {v['tk'][-1]:.1f} s, "
                 f"R x {v['mult'][-1]:g})", fontsize=11)


# ---------------------------------- 3D ---------------------------------------------------------
def rotation(phi, theta, psi):
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    Rz = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]])
    Ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
    Rx = np.array([[1, 0, 0], [0, cf, -sf], [0, sf, cf]])
    return Rz @ Ry @ Rx


class Live3D:
    def __init__(self, ax, v):
        self.ax = ax
        pos = v["X"][:, :3]
        lo, hi = pos.min(0), pos.max(0)
        rng_ = np.maximum(hi - lo, 1.0)
        pad = 0.10 * rng_ + 0.8
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_zlim(min(lo[2] - pad[2], 0), hi[2] + pad[2])
        asp = np.maximum(rng_ + 2 * pad, 0.3 * (rng_ + 2 * pad).max())
        ax.set_box_aspect(asp / asp.max() * 1.0)
        self.L = 0.035 * (rng_ + 2 * pad).max()
        ax.set_xlabel("x (m)", fontsize=8)
        ax.set_ylabel("y (m)", fontsize=8)
        ax.set_zlabel("z (m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.view_init(elev=24, azim=-58)
        self.ghost, = ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color="gray", alpha=.3, lw=1)
        self.l_true, = ax.plot([], [], [], color=C_TRUE, lw=2.4)
        self.l_kf, = ax.plot([], [], [], "--", color=C_KF, lw=1.8)
        self.l_skf, = ax.plot([], [], [], color=C_SKF, lw=2.0)
        self.l_meas, = ax.plot([], [], [], ".", color=C_MEAS, ms=3)
        self.quad = {}
        for name, col in (("true", C_TRUE), ("kf", C_KF), ("skf", C_SKF)):
            arms = [ax.plot([], [], [], "-", color=col, lw=3)[0] for _ in range(2)]
            rotors, = ax.plot([], [], [], "o", color=col, ms=5)
            nose, = ax.plot([], [], [], "o", color="gold", mec=col, ms=6)
            shadow, = ax.plot([], [], [], ":", color=col, lw=1)
            self.quad[name] = (arms, rotors, nose, shadow)
        self.zmin = ax.get_zlim()[0]

    def _quad(self, name, p, ang, show):
        arms, rotors, nose, shadow = self.quad[name]
        L = self.L
        pts = rotation(*ang) @ np.array([[-L, L, 0, 0, 1.6 * L], [0, 0, -L, L, 0], [0, 0, 0, 0, 0]]) + p[:, None]
        for a, (i, j) in zip(arms, ((0, 1), (2, 3))):
            a.set_data_3d(pts[0, [i, j]], pts[1, [i, j]], pts[2, [i, j]])
            a.set_visible(show)
        rotors.set_data_3d(pts[0, :4], pts[1, :4], pts[2, :4]); rotors.set_visible(show)
        nose.set_data_3d(pts[0, 4:5], pts[1, 4:5], pts[2, 4:5]); nose.set_visible(show)
        shadow.set_data_3d([p[0], p[0]], [p[1], p[1]], [p[2], self.zmin]); shadow.set_visible(show)

    def set_view(self, elev, azim):
        self.ax.view_init(elev=elev, azim=azim)

    def update(self, v):
        o = v["o"]
        Xk = v["Xk"]
        self.ghost.set_visible(o["ghost"])
        self.l_true.set_data_3d(Xk[:, 0], Xk[:, 1], Xk[:, 2]); self.l_true.set_visible(o["truth"])
        self.l_kf.set_data_3d(v["kf"][:, 0], v["kf"][:, 1], v["kf"][:, 2]); self.l_kf.set_visible(o["kf"])
        self.l_skf.set_data_3d(v["skf"][:, 0], v["skf"][:, 1], v["skf"][:, 2]); self.l_skf.set_visible(o["skf"])
        self.l_meas.set_data_3d(v["Z"][:, 0], v["Z"][:, 1], v["Z"][:, 2]); self.l_meas.set_visible(o["meas"])
        for name, arr, show in (("true", Xk, o["truth"]), ("kf", v["kf"], o["kf"]), ("skf", v["skf"], o["skf"])):
            self._quad(name, arr[-1, :3], arr[-1, 6:9], o["quads"] and show)
        if o["rotate"]:
            self.ax.view_init(elev=self.ax.elev, azim=self.ax.azim + 1.2)
        tm, sm = int(v["mk"][-1]), int(v["pred"][-1])
        self.ax.set_title(f"t = {v['tk'][-1]:.1f} s    true mode {MODES[tm]} ({MODE_NAMES[tm]})    "
                          f"{v['method']} thinks {MODES[sm]}    KF assumes H", fontsize=9)


class Dashboard:
    def __init__(self, fig, v):
        fig.clear()
        gs = fig.add_gridspec(3, 2, width_ratios=[1.55, 1], height_ratios=[1.1, 1.1, .9], left=.01, right=.985,
                              top=.95, bottom=.07, wspace=.12, hspace=.60)
        self.l3 = Live3D(fig.add_subplot(gs[:, 0], projection="3d"), v)
        self.axp, self.axe, self.axb = (fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]),
                                        fig.add_subplot(gs[2, 1]))
        from matplotlib.lines import Line2D
        fig.legend(handles=legend_handles() + [Line2D([], [], color="gold", marker="o", mec="k", ls="", label="nose (heading)")],
                   loc="lower center", ncol=5, fontsize=8, frameon=False)

    def update(self, v):
        self.l3.update(v)
        draw_mode_probs(self.axp, v)
        self.axp.set_title("Mode inference  P(mode | z_1:t)", fontsize=9)
        draw_err(self.axe, v, "position", "Position error (m) - red: KF worse, green: Filter better")
        draw_mode_bars(self.axb, v)


# ---------------------------------- extension ---------------------------------------------------
def extension_text(ext):
    ms = ext["mults"]
    L = [f"{'':14s}" + "".join(f"{('R' if m == 1 else str(m) + 'R'):>9s}" for m in ms)]

    def row(name, fn):
        return f"{name:14s}" + "".join(f"{fn(ext['data'][m]):9.3f}" for m in ms)
    for g in GROUPS:
        L.append(row(f"{g[:8]} KF", lambda o, g=g: np.mean(o["kf"][g])))
        L.append(row(f"{g[:8]} Filter", lambda o, g=g: np.mean(o["skf"][g])))
    L.append(row("mode acc %", lambda o: 100 * np.mean(o["acc"])))
    L.append(row("delay steps", lambda o: np.nanmean(o["delay"]) if np.isfinite(o["delay"]).any() else np.nan))
    L.append(row("found frac", lambda o: np.mean(o["found"])))
    return "\n".join(L)


def fig_extension(fig, ext):
    fig.clear()
    if ext is None or ext["trials"] == 0:
        fig.text(.5, .5, "Press 'Run sweep: R, 2R, 4R, 8R'  - the plots fill in live while it runs",
                 ha="center", va="center", fontsize=12)
        return
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, .85], hspace=.55, wspace=.30, left=.06, right=.99,
                          top=.92, bottom=.04)
    ms, d = ext["mults"], ext["data"]
    axes = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(6)]
    for ax, g in zip(axes[:4], GROUPS):
        ax.errorbar(ms, [np.mean(d[m]["kf"][g]) for m in ms], [np.std(d[m]["kf"][g]) for m in ms], color=C_KF,
                    marker="o", ls="--", capsize=3, label="ordinary KF")
        ax.errorbar(ms, [np.mean(d[m]["skf"][g]) for m in ms], [np.std(d[m]["skf"][g]) for m in ms], color=C_SKF,
                    marker="o", capsize=3, label=f"{ext['method']}")
        ax.set_title(f"RMSE {g} ({GROUP_UNITS[g]})", fontsize=9)
    axes[4].errorbar(ms, [100 * np.mean(d[m]["acc"]) for m in ms], [100 * np.std(d[m]["acc"]) for m in ms],
                     color=C_SKF, marker="o", capsize=3)
    axes[4].set_title(f"{ext['method']} mode accuracy (%)", fontsize=9)
    axes[4].set_ylim(0, 100)
    axes[5].errorbar(ms, [np.nanmean(d[m]["delay"]) if np.isfinite(d[m]["delay"]).any() else np.nan for m in ms],
                     [np.nanstd(d[m]["delay"]) if np.isfinite(d[m]["delay"]).any() else 0 for m in ms],
                     color=C_SKF, marker="o", capsize=3)
    axes[5].set_title("Mean detection delay (steps)", fontsize=9)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ms)
        ax.set_xticklabels([("R" if m == 1 else f"{m}R") for m in ms], fontsize=8)
        ax.grid(alpha=.3)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=8)
    axt = fig.add_subplot(gs[2, :])
    axt.axis("off")
    axt.text(0, 1, extension_text(ext), family="monospace", fontsize=8, va="top")
    fig.suptitle(f"Extension: sensor quality   ({ext['trials']}/{ext['trials_total']} Monte-Carlo trials, "
                 f"Method = {ext['method']}, bars = std)", fontsize=11)


# ----------------------------------------------------------------------------------------------
# 6. Export helpers + batch mode
# ----------------------------------------------------------------------------------------------
def save_gif(eng, path, opts=None, step=2, fps=15):
    from matplotlib.figure import Figure
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(8, 6))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, projection="3d")
    live = Live3D(ax, eng.view(eng.T - 1, opts))
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    frames = list(range(0, eng.T, step)) + [eng.T - 1]
    anim = FuncAnimation(fig, lambda i: live.update(eng.view(i, opts)), frames=frames)
    anim.save(path, writer=PillowWriter(fps=fps))


def save_all_figures(eng, out, opts=None, ext=None, dpi=110):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    os.makedirs(out, exist_ok=True)
    v = eng.view(eng.T - 1, opts)
    jobs = [("A_positions", fig_positions, (14, 9)), ("B_hidden_states", fig_hidden, (14, 9)),
            ("C_mode_inference", fig_modes, (14, 7)), ("D_rmse_metrics", fig_metrics, (14, 7)),
            ("F_performance_gap", fig_gap, (15, 8))]
    for name, fn, size in jobs:
        f = Figure(figsize=size)
        FigureCanvasAgg(f)
        fn(f, v)
        f.savefig(os.path.join(out, name + ".png"), dpi=dpi)
    f = Figure(figsize=(15, 8.5))
    FigureCanvasAgg(f)
    Dashboard(f, v).update(v)
    f.savefig(os.path.join(out, "G_dashboard_3d.png"), dpi=dpi)
    if ext is not None:
        f = Figure(figsize=(15, 9))
        FigureCanvasAgg(f)
        fig_extension(f, ext)
        f.savefig(os.path.join(out, "E_sensor_quality.png"), dpi=dpi)


def batch(mult, trials, method, out, seed, gif):
    eng = run_to_end(seed, mult, method)
    v = eng.view(eng.T - 1)
    print(metrics_text(v))
    ext = run_extension(trials=trials, method=method, seed=seed)
    print("\nSensor-quality extension (mean over", trials, "trials)\n" + extension_text(ext))
    save_all_figures(eng, out, ext=ext)
    if gif:
        save_gif(eng, os.path.join(out, "H_3d_animation.gif"))
    print("\nFiles written to", os.path.abspath(out))


# ----------------------------------------------------------------------------------------------
# 7. GUI
# ----------------------------------------------------------------------------------------------
def gui():
    import tkinter as tk
    from tkinter import ttk, filedialog
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    class App:
        def __init__(self, root):
            self.root = root
            root.title("Quadcopter: switching filter (SKF/PF) vs ordinary Kalman filter (live)")
            root.geometry(f"{min(1650, root.winfo_screenwidth() - 50)}x{min(950, root.winfo_screenheight() - 90)}")
            V = tk
            self.mult = V.DoubleVar(value=1.0)
            self.seed = V.IntVar(value=1)
            self.method = V.StringVar(value="GPB2")
            self.sched_txt = V.StringVar(value=schedule_text(SCHEDULE))
            self.preset = V.StringVar(value="Sheet: H-F-T-C-H")
            self.trials = V.IntVar(value=20)
            self.speed = V.DoubleVar(value=1.0)
            self.kvar = V.IntVar(value=0)
            self.loop = V.BooleanVar(value=False)
            self.o = {n: V.BooleanVar(value=DEFAULT_OPTS[n]) for n in DEFAULT_OPTS}
            self.summary, self.status = V.StringVar(), V.StringVar()
            self.playing, self.accum, self.k = False, 0.0, 0
            self.engine, self.dash, self.ext = None, None, None
            self._updating, self.stop_sweep = False, False
            self.view = None
            self.build_controls()
            self.build_tabs()
            self.new_engine()

        def build_controls(self):
            outer = ttk.Frame(self.root)
            outer.pack(side="left", fill="y")
            cv = tk.Canvas(outer, width=330, highlightthickness=0)
            sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
            cv.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
            cv.pack(side="left", fill="y", expand=True)
            left = ttk.Frame(cv, padding=8)
            cv.create_window((0, 0), window=left, anchor="nw")
            left.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
            cv.bind("<Enter>", lambda e: cv.bind_all("<MouseWheel>", lambda ev: cv.yview_scroll(int(-ev.delta / 120), "units")))
            cv.bind("<Leave>", lambda e: cv.unbind_all("<MouseWheel>"))

            f = ttk.LabelFrame(left, text="Sensor noise multiplier  (R x k)   - LIVE", padding=6)
            f.pack(fill="x", pady=3)
            sc = tk.Scale(f, label="k  (applies from current moment)", variable=self.mult,
                          from_=0.25, to=16, resolution=0.25, orient="horizontal", length=290)
            sc.pack(fill="x")
            sc.bind("<ButtonRelease-1>", lambda e: self.apply_mult())
            row = ttk.Frame(f); row.pack(fill="x")
            for k in (1, 2, 4, 8):
                ttk.Button(row, text=("R" if k == 1 else f"{k}R"), width=5,
                           command=lambda k=k: self.set_mult(k)).pack(side="left", padx=2, pady=3)

            f = ttk.LabelFrame(left, text="Flight (hidden mode schedule)", padding=6)
            f.pack(fill="x", pady=3)
            cb = ttk.Combobox(f, textvariable=self.preset, values=list(PRESETS), state="readonly")
            cb.pack(fill="x")
            cb.bind("<<ComboboxSelected>>", lambda e: self.use_preset())
            ttk.Entry(f, textvariable=self.sched_txt).pack(fill="x", pady=3)
            ttk.Label(f, text="e.g.  H30 F40 T30 C30 H30   (H, F, T, C)",
                      font=("TkDefaultFont", 8)).pack(anchor="w")
            ttk.Button(f, text="Apply schedule / restart flight", command=self.new_engine).pack(fill="x", pady=3, ipady=2)
            r = ttk.Frame(f); r.pack(fill="x")
            ttk.Label(r, text="Seed").pack(side="left")
            ttk.Spinbox(r, from_=0, to=99999, textvariable=self.seed, width=7, command=self.new_engine).pack(side="left", padx=4)
            ttk.Button(r, text="New noise sample", command=self.new_seed).pack(side="left")

            f = ttk.LabelFrame(left, text="Switching Filter Algorithm", padding=6)
            f.pack(fill="x", pady=3)
            cb = ttk.Combobox(f, textvariable=self.method, values=["GPB2", "IMM", "GPB1", "PF"], state="readonly")
            cb.pack(fill="x")
            cb.bind("<<ComboboxSelected>>", lambda e: self.change_method())

            f = ttk.LabelFrame(left, text="Display", padding=6)
            f.pack(fill="x", pady=3)
            for txt, key in (("True flight", "truth"), ("Ordinary KF", "kf"), ("Switching Filter", "skf"),
                             ("Measurements", "meas"), ("Ghost of whole true path", "ghost"),
                             ("Quadcopter models (roll / pitch / yaw)", "quads"), ("Auto-rotate 3D camera", "rotate")):
                ttk.Checkbutton(f, text=txt, variable=self.o[key], command=self.refresh).pack(anchor="w")
            r = ttk.Frame(f); r.pack(fill="x", pady=3)
            for txt, el, az in (("Iso", 24, -58), ("Top", 90, -90), ("Side", 0, -90), ("Front", 0, 0)):
                ttk.Button(r, text=txt, width=6, command=lambda el=el, az=az: self.camera(el, az)).pack(side="left", padx=2)

            f = ttk.LabelFrame(left, text="Live results", padding=6)
            f.pack(fill="x", pady=3)
            ttk.Label(f, textvariable=self.summary, font=("TkFixedFont", 9), justify="left").pack(anchor="w")

            f = ttk.LabelFrame(left, text="Sensor-quality sweep (R, 2R, 4R, 8R)", padding=6)
            f.pack(fill="x", pady=3)
            r = ttk.Frame(f); r.pack(fill="x")
            ttk.Label(r, text="Trials").pack(side="left")
            ttk.Spinbox(r, from_=1, to=200, textvariable=self.trials, width=5).pack(side="left", padx=4)
            ttk.Button(r, text="Run sweep", command=self.run_sweep).pack(side="left", padx=2)
            ttk.Button(r, text="Stop", command=self.stop).pack(side="left", padx=2)
            ttk.Button(left, text="Save all figures (PNG)", command=self.save_all).pack(fill="x", pady=2, ipady=3)
            ttk.Button(left, text="Save 3D animation (GIF)", command=self.save_gif_btn).pack(fill="x", pady=2, ipady=3)
            tk.Label(left, textvariable=self.status, wraplength=300, justify="left", anchor="w").pack(fill="x", pady=4)

        def build_tabs(self):
            right = ttk.Frame(self.root)
            right.pack(side="right", fill="both", expand=True)
            bar = ttk.Frame(right, padding=(4, 4))
            bar.pack(side="top", fill="x")
            ttk.Button(bar, text="|<", width=3, command=lambda: self.seek(0)).pack(side="left")
            ttk.Button(bar, text="<", width=3, command=lambda: self.seek(self.k - 1)).pack(side="left")
            self.play_btn = ttk.Button(bar, text="Play", width=8, command=self.toggle_play)
            self.play_btn.pack(side="left", padx=2)
            ttk.Button(bar, text=">", width=3, command=lambda: self.seek(self.k + 1)).pack(side="left")
            ttk.Button(bar, text=">|", width=3, command=lambda: self.seek(10 ** 6)).pack(side="left")
            ttk.Checkbutton(bar, text="Loop", variable=self.loop).pack(side="left", padx=6)
            ttk.Button(bar, text="Re-run from t = 0 with current noise", command=self.restart).pack(side="left", padx=6)
            tk.Scale(bar, label="speed x", variable=self.speed, from_=0.25, to=8, resolution=0.25, orient="horizontal",
                     length=140).pack(side="right")
            self.tscale = tk.Scale(right, label="time step  (click any time plot to jump)", variable=self.kvar,
                                   from_=0, to=159, orient="horizontal", command=self.on_scale)
            self.tscale.pack(side="bottom", fill="x")
            self.nb = ttk.Notebook(right)
            self.nb.pack(fill="both", expand=True)
            self.nb.bind("<<NotebookTabChanged>>", lambda e: self.draw_active())
            self.tabs = []
            specs = [("Live dashboard + 3D", "dash"), ("A  Positions", fig_positions), ("B  Hidden states", fig_hidden),
                     ("C  Mode inference", fig_modes), ("D  RMSE", fig_metrics), ("Performance gap", fig_gap),
                     ("Sensor-quality sweep", "ext")]
            for title, fn in specs:
                fr = ttk.Frame(self.nb)
                self.nb.add(fr, text="  " + title + "  ")
                fig = Figure(figsize=(11, 7.5))
                cvs = FigureCanvasTkAgg(fig, master=fr)
                cvs.get_tk_widget().pack(fill="both", expand=True)
                NavigationToolbar2Tk(cvs, fr)
                cvs.mpl_connect("button_press_event", self.on_click)
                self.tabs.append((fig, cvs, fn))

        def new_seed(self):
            self.seed.set(int(np.random.randint(0, 99999)))
            self.new_engine()

        def use_preset(self):
            p = PRESETS[self.preset.get()]
            if p is None:
                p = random_schedule(int(np.random.randint(0, 99999)))
            self.sched_txt.set(schedule_text(p))
            self.new_engine()

        def new_engine(self):
            try:
                sched = parse_schedule(self.sched_txt.get())
            except ValueError as e:
                self.status.set(f"Schedule error: {e}")
                return
            self.playing = False
            self.play_btn.config(text="Play")
            self.engine = Engine(int(self.seed.get()), sched, self.method.get())
            self.engine.advance(float(self.mult.get()))
            self.k = 0
            self.tscale.config(to=self.engine.T - 1)
            self.dash = None
            self.status.set(f"New flight: {schedule_text(sched)}  ({self.engine.T} steps = {self.engine.T * DT:.1f} s)")
            self.refresh()

        def restart(self):
            self.engine = Engine(self.engine.seed, list(self.engine.modes), self.method.get())
            self.engine.advance(float(self.mult.get()))
            self.k = 0
            self.refresh()

        def change_method(self):
            self.engine.set_method(self.method.get())
            self.refresh()

        def set_mult(self, k):
            self.mult.set(k)
            self.apply_mult()

        def apply_mult(self):
            self.engine.truncate(self.k)
            self.status.set(f"Sensor noise R x {self.mult.get():g} from t = {self.k * DT:.1f} s onwards.")
            self.refresh()

        def on_scale(self, val):
            if not self._updating:
                self.seek(int(float(val)))

        def seek(self, k):
            k = int(min(max(k, 0), self.engine.T - 1))
            self.engine.ensure(k, float(self.mult.get()))
            self.k = k
            self.refresh()

        def on_click(self, event):
            if event.inaxes is not None and getattr(event.inaxes, "time_axis", False) and event.xdata is not None \
                    and event.button == 1:
                self.playing = False
                self.play_btn.config(text="Play")
                self.seek(int(round(event.xdata / DT)))

        def toggle_play(self):
            self.playing = not self.playing
            self.play_btn.config(text="Pause" if self.playing else "Play")
            if self.playing:
                if self.k >= self.engine.T - 1:
                    self.seek(0)
                self.tick()

        def tick(self):
            if not self.playing:
                return
            self.accum += 0.5 * float(self.speed.get())
            n = int(self.accum)
            self.accum -= n
            if n:
                if self.k >= self.engine.T - 1:
                    if self.loop.get():
                        self.engine.truncate(0)
                        self.k = 0
                    else:
                        self.playing = False
                        self.play_btn.config(text="Play")
                        return
                else:
                    k = min(self.k + n, self.engine.T - 1)
                    self.engine.ensure(k, float(self.mult.get()))
                    self.k = k
                self.refresh()
            self.root.after(50, self.tick)

        def opts(self):
            return {n: v.get() for n, v in self.o.items()}

        def refresh(self):
            if self.engine is None:
                return
            self.view = v = self.engine.view(self.k, self.opts())
            self._updating = True
            self.kvar.set(self.k)
            self._updating = False
            ea, eb = v["err"]["position"][0][-1], v["err"]["position"][1][-1]
            ca, cb_ = v["cum"]["position"][0][-1], v["cum"]["position"][1][-1]
            va, vb = v["cum"]["velocity"][0][-1], v["cum"]["velocity"][1][-1]
            tm, sm = int(v["mk"][-1]), int(v["pred"][-1])
            self.summary.set(
                f"t = {v['tk'][-1]:.1f} s   noise R x {v['mult'][-1]:g}\n"
                f"true mode {MODES[tm]}   {v['method']} mode {MODES[sm]} (P={v['mus'][-1][sm]:.2f})\n"
                f"pos error   KF {ea:.2f}  Filter {eb:.2f}  gap {ea - eb:+.2f} m\n"
                f"RMSE pos    KF {ca:.3f}  Filter {cb_:.3f} m  ({100 * (1 - cb_ / max(ca, 1e-12)):+.0f} %)\n"
                f"RMSE vel    KF {va:.3f}  Filter {vb:.3f} m/s ({100 * (1 - vb / max(va, 1e-12)):+.0f} %)\n"
                f"mode accuracy: {v['method']} {100 * v['acc_skf']:.1f}%, KF {100 * v['acc_kf']:.1f}%")
            self.draw_active()

        def active(self):
            try:
                i = self.nb.index(self.nb.select())
                return i if isinstance(i, int) else 0
            except Exception:
                return 0

        def draw_tab(self, i):
            fig, cvs, fn = self.tabs[i]
            v = self.view
            if fn == "dash":
                if self.dash is None:
                    self.dash = Dashboard(fig, v)
                self.dash.update(v)
            elif fn == "ext":
                fig_extension(fig, self.ext)
            else:
                fn(fig, v)
            cvs.draw_idle()

        def draw_active(self):
            if self.view is not None:
                self.draw_tab(self.active())

        def camera(self, el, az):
            if self.dash is not None:
                self.dash.l3.set_view(el, az)
                self.tabs[0][1].draw_idle()

        def stop(self):
            self.stop_sweep = True

        def run_sweep(self):
            self.stop_sweep = False
            try:
                sched = parse_schedule(self.sched_txt.get())
            except ValueError:
                sched = None

            def progress(n, total, ext):
                self.ext = ext
                self.status.set(f"Sweep: trial {n} / {total}")
                self.draw_tab(len(self.tabs) - 1)
                self.nb.select(len(self.tabs) - 1)
                self.root.update()
                return self.stop_sweep
            self.ext = None
            run_extension(trials=int(self.trials.get()), method=self.method.get(), seed=int(self.seed.get()),
                          schedule=sched, progress=progress)
            self.status.set("Sweep finished." if not self.stop_sweep else "Sweep stopped.")

        def full_engine(self):
            e = Engine(self.engine.seed, list(self.engine.modes), self.method.get())
            mults = self.engine.mult[:self.engine.n]
            for i in range(e.T):
                e.advance(float(mults[i]) if i < len(mults) else float(self.mult.get()))
            return e

        def save_all(self):
            d = filedialog.askdirectory(title="Folder for the figures")
            if d:
                self.status.set("Saving ...")
                self.root.update_idletasks()
                save_all_figures(self.full_engine(), d, self.opts(), self.ext)
                self.status.set(f"Figures saved to {d}")

        def save_gif_btn(self):
            f = filedialog.asksaveasfilename(defaultextension=".gif", filetypes=[("GIF", "*.gif")])
            if f:
                self.status.set("Rendering the 3D animation ... (about half a minute)")
                self.root.update_idletasks()
                save_gif(self.full_engine(), f, self.opts())
                self.status.set(f"Animation saved to {f}")

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Interactive Switching Filter / PF vs KF quadcopter lab")
    ap.add_argument("--batch", action="store_true", help="no GUI: print tables and save PNG figures")
    ap.add_argument("--mult", type=float, default=1.0, help="sensor-noise multiplier (R x k)")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--method", default="GPB2", choices=["GPB2", "IMM", "GPB1", "PF"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gif", action="store_true", help="(batch) also write the 3D animation GIF")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.batch:
        import matplotlib
        matplotlib.use("Agg")
        batch(a.mult, a.trials, a.method, a.out, a.seed, a.gif)
    else:
        gui()
