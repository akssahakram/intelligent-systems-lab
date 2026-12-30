import math
from collections import deque

import numpy as np

try:
    import tkinter as tk
    from tkinter import ttk
except ImportError:          # allows headless use of SlamSim
    tk = ttk = None

# ----------------------------------------------------------------------------
GRID_SIZE = 20
CELL_SIZE = 22
CANVAS_DIM = GRID_SIZE * CELL_SIZE
FOV = 3                      # field of view: FOV x FOV cells around the robot
FOV_R = FOV // 2

L_OCC, L_FREE = 0.85, -0.40  # log-odds increments
L_MAX, L_MIN = 5.0, -5.0     # (occupied  <=>  log-odds > 0)

MAX_STEPS = 3000
TRAIL_LEN = 600

DIRS = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}   # 4-connected only
DIR_TO_HEADING = {v: k for k, v in DIRS.items()}

# ---- tilt / beam sensor ----------------------------------------------------
TILT_STEP = 15               # tilt changes in 15 degree steps (CW = +, CCW = -)
TILT_MAX = 45                # |tilt| never exceeds this
N_BEAMS = 24                 # 24 beams x 15 deg = 360 deg, so a 15 deg tilt
                             # simply shifts the scan by exactly one beam
WIN_R = FOV / 2.0            # half size of the 3x3 window (1.5 cells)
BEAM_DT = 0.05
SENSOR_NOISE = 0.02          # default range noise (cells)
DROPOUT_PROB = 0.003         # default probability that a beam returns garbage
HIT_DEPTH = 0.10
FREE_MARGIN = 0.15
MATCH_SIGMA = 0.02
MATCH_CAP = 0.15 ** 2
SKIP_COST = 0.5 * MATCH_CAP / (2.0 * MATCH_SIGMA ** 2)   # beam crossing unmapped cells
POS_PENALTY = 40.0           # moving the position needs strong evidence
TILT_PENALTY = 4.0           # prefer "original orientation" on ties
SIM_SCALE = 100.0            # cost -> similarity:  S = 100 * exp(-cost / SIM_SCALE)

# candidate poses: 5 positions x 3 orientations (rows x columns of the table)
POS_NAMES = ["Intended position", "Up one cell", "Down one cell", "Left one cell", "Right one cell"]
TILT_NAMES = ["Intended orientation", "15\u00b0 CW", "15\u00b0 CCW"]
POS_OFFS = np.array([(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)], dtype=np.intp)
TILT_DELTAS = np.array([0, TILT_STEP, -TILT_STEP])

ANG = np.arange(N_BEAMS) * (360.0 / N_BEAMS)                   # world beam angles
COS, SIN = np.cos(np.radians(ANG)), np.sin(np.radians(ANG))
MAXLEN = WIN_R / np.maximum(np.abs(COS), np.abs(SIN))          # edge of the 3x3 window
T_BEAM = np.arange(BEAM_DT, MAXLEN.max() + 1e-9, BEAM_DT)
BDX, BDY = COS[:, None] * T_BEAM, SIN[:, None] * T_BEAM
BVALID = T_BEAM[None, :] <= MAXLEN[:, None] + 1e-9
T_FREE = np.arange(0.0, MAXLEN.max(), 0.1)
FDX, FDY = COS[:, None] * T_FREE, SIN[:, None] * T_FREE

# ---- perception panel ------------------------------------------------------
PERC_N = 5                                   # 5x5 local cells around the robot
PERC_DIM = 300
PERC_CELL = PERC_DIM // PERC_N


def tilt_name(t):
    return "Original (0\u00b0)" if t == 0 else (f"CW {t}\u00b0" if t > 0 else f"CCW {-t}\u00b0")


def beam_shift(heading, tilt):
    """Index shift between body-frame beams and world-frame beams."""
    return int(round((heading + tilt) / (360.0 / N_BEAMS))) % N_BEAMS


def similarity_table(cost):
    """Turn the pose-matching cost matrix into the similarity table S (0..100).
    Impossible poses are returned as -1.  Higher S = better match."""
    s = np.rint(100.0 * np.exp(-cost / SIM_SCALE)).astype(int)
    s[cost >= 1e3] = -1
    return s


def cast(cells, occ_pad, known_pad=None):
    """World-frame ranges of all beams from each cell centre.
    cells: (P,2) ints, occ_pad: (G+2,G+2) bool.  Returns ranges (P,N), hit (P,N)
    and, if known_pad is given, the distance to the first unknown cell (P,N)."""
    G = GRID_SIZE
    xs = cells[:, 0, None, None] + 0.5 + BDX[None]
    ys = cells[:, 1, None, None] + 0.5 + BDY[None]
    xi = np.clip(np.floor(xs).astype(np.intp), -1, G) + 1
    yi = np.clip(np.floor(ys).astype(np.intp), -1, G) + 1
    occ = occ_pad[yi, xi] & BVALID[None]
    hit = occ.any(axis=2)
    first = occ.argmax(axis=2)
    ranges = np.where(hit, T_BEAM[first], MAXLEN[None, :])
    if known_pad is None:
        return ranges, hit
    unk = ~known_pad[yi, xi] & BVALID[None]
    unk_dist = np.where(unk.any(axis=2), T_BEAM[unk.argmax(axis=2)], np.inf)
    return ranges, hit, unk_dist


# ---- preset worlds (20 x 20) -------------------------------------------------
def _empty():
    w = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int8)
    w[0, :] = w[-1, :] = 1
    w[:, 0] = w[:, -1] = 1
    return w


def _cross_room():
    w = _empty()
    w[6:15, 7] = 1
    w[10, 6:15] = 1
    w[5, 12:16] = 1
    w[15, 12:16] = 1
    return w


def _four_rooms():
    w = _empty()
    w[10, 1:19] = 1
    w[1:19, 10] = 1
    for r, c in ((10, 4), (10, 15), (4, 10), (15, 10)):      # doors
        w[r, c] = 0
    return w


def _maze():
    w = _empty()
    w[4, 1:16] = 1
    w[8, 4:19] = 1
    w[12, 1:16] = 1
    w[16, 4:19] = 1
    return w


def _random():
    w = _empty()
    mask = np.random.default_rng().random((GRID_SIZE, GRID_SIZE)) < 0.14
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = False
    w[mask] = 1
    w[1:3, 1:3] = 0                                            # keep the start area free
    return w


PRESETS = {
    "Cross room": _cross_room,
    "Empty room": _empty,
    "Four rooms": _four_rooms,
    "Maze corridors": _maze,
    "Random obstacles": _random,
}
DEFAULT_START = (1, 1)                                         # top-left corner


def build_world(name="Cross room"):
    return PRESETS[name]()


def _dilate8(mask):
    G = GRID_SIZE
    p = np.pad(mask, 1, constant_values=False)
    out = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= p[1 + dy:G + 1 + dy, 1 + dx:G + 1 + dx]
    return out


# ============================================================================
class SlamSim:

    def __init__(self, slip=0.10, tilt_cw=0.10, tilt_ccw=0.10,
                 sensor_noise=SENSOR_NOISE, dropout=DROPOUT_PROB, seed=None):
        self.rng = np.random.default_rng(seed)
        self.slip = slip
        self.sensor_noise = sensor_noise   # std-dev of range noise (cells)
        self.dropout = dropout             # probability a beam returns a random value
        self.tilt_cw = tilt_cw      # probability per step of a 15 deg CW error
        self.tilt_ccw = tilt_ccw    # probability per step of a 15 deg CCW error
        self.load(build_world("Cross room"), DEFAULT_START)

    def load(self, world, start):
        """Install a new world / robot start cell and restart the SLAM run."""
        G = GRID_SIZE
        self.world = np.array(world, dtype=np.int8)
        self.start = (int(start[0]), int(start[1]))
        self.world_pad = np.ones((G + 2, G + 2), dtype=bool)
        self.world_pad[1:-1, 1:-1] = self.world == 1

        # cells a 3x3 sensor can ever see: reachable free cells + their
        # 8-neighbourhood
        reach = np.zeros((G, G), dtype=bool)
        dq = deque([self.start])
        reach[self.start[1], self.start[0]] = True
        while dq:
            x, y = dq.popleft()
            for dx, dy in DIRS.values():
                nx, ny = x + dx, y + dy
                if 0 <= nx < G and 0 <= ny < G and not reach[ny, nx] and self.world[ny, nx] == 0:
                    reach[ny, nx] = True
                    dq.append((nx, ny))
        self.observable = _dilate8(reach)
        self.reset()

    def reset(self):
        G = GRID_SIZE
        self.slam_map = np.zeros((G, G), dtype=np.float32)
        self.known = np.zeros((G, G), dtype=bool)
        self.true_cell = np.array(self.start, dtype=np.intp)
        self.est_cell = np.array(self.start, dtype=np.intp)
        self.dr = np.array(self.start, dtype=np.float64)     # raw odometry only
        self.heading = 0
        self.tilt = 0            # TRUE body tilt in degrees (CW positive)
        self.est_tilt = 0        # tilt estimated by the robot
        self.tilt_err = 0
        self.hyp_cost = np.zeros((len(POS_OFFS), len(TILT_DELTAS)))
        self.hyp_best = (0, 0)
        self.step_count = 0
        self.bumps = 0
        self.corrections = 0
        self.tilt_corrections = 0
        self.done = False
        self.target = None
        self.path = []
        self.slam_err = 0.0
        self.odom_err = 0.0
        self.true_trail = deque(maxlen=TRAIL_LEN)
        self.est_trail = deque(maxlen=TRAIL_LEN)
        r_b, hit_b = self._sense()
        self._integrate(self.est_cell, self.est_tilt, r_b, hit_b)
        self.last_scan = (r_b, hit_b)
        self._match(self.est_cell.copy(), r_b)               # fill the similarity table
        self.true_trail.append(tuple(self.true_cell))
        self.est_trail.append(tuple(self.est_cell))

    # ------------------------------------------------------------------
    def nudge_tilt(self, delta):
        """Manually rotate the TRUE robot by `delta` degrees (CW +, CCW -).
        The robot takes a new scan and re-scores its 15 pose hypotheses so the
        perception panel and the similarity table update live.  The robot's
        own estimate is NOT changed and it maps this scan with its OUTDATED pose,
        so the map gets distorted; it only corrects itself (by at most 15 deg per
        step) when it moves next."""
        self.tilt = int(np.clip(self.tilt + delta, -TILT_MAX, TILT_MAX))
        self.tilt_err = int(self.est_tilt - self.tilt)
        r_b, hit_b = self._sense()
        self.last_scan = (r_b, hit_b)
        self._match(self.est_cell.copy(), r_b)
        # the robot does not know it was rotated: it maps the scan with its
        # outdated pose estimate, which distorts the map (accuracy drops)
        self._integrate(self.est_cell, self.est_tilt, r_b, hit_b)

    def _sense(self):
        """Beam scan in the BODY frame (beam k points at heading+tilt+k*15 deg)."""
        r_w, hit_w = cast(self.true_cell[None, :], self.world_pad)
        s = beam_shift(self.heading, self.tilt)
        r_b = np.roll(r_w[0], -s) + self.rng.normal(0.0, self.sensor_noise, N_BEAMS)
        hit_b = np.roll(hit_w[0], -s).copy()
        bad = self.rng.random(N_BEAMS) < self.dropout          # spurious / garbage beams
        nb = int(bad.sum())
        if nb:
            r_b[bad] = self.rng.uniform(0.3, 1.5, nb)
            hit_b[bad] = self.rng.random(nb) < 0.5
        return r_b, hit_b

    def _match(self, pred, r_b):
        """Score the 15 candidate poses (5 positions x 3 orientations).
        Beams whose expected path crosses not-yet-mapped cells carry no
        information and get a neutral cost."""
        G = GRID_SIZE
        occ_pad = np.ones((G + 2, G + 2), dtype=bool)
        known_pad = np.ones((G + 2, G + 2), dtype=bool)
        occ_pad[1:-1, 1:-1] = self.slam_map > 0
        known_pad[1:-1, 1:-1] = self.known
        P = pred[None, :] + POS_OFFS                                  # (5, 2)
        expected, _, unk_dist = cast(P, occ_pad, known_pad)           # world frame

        tilts = self.est_tilt + TILT_DELTAS                           # original, CW, CCW
        cost = np.empty((len(P), len(tilts)))
        for c, t in enumerate(tilts):
            sh = beam_shift(self.heading, t)
            exp_b = np.roll(expected, -sh, axis=1)
            unk_b = np.roll(unk_dist, -sh, axis=1)
            d = r_b[None, :] - exp_b
            per_beam = np.minimum(d * d, MATCH_CAP) / (2.0 * MATCH_SIGMA ** 2)
            informative = unk_b > r_b[None, :] + 0.08
            n_inf = informative.sum(axis=1)
            mean = (per_beam * informative).sum(axis=1) / np.maximum(n_inf, 1)
            # normalise per informative beam so candidates that "see" fewer
            # mapped cells are not favoured; too little evidence = neutral cost
            cost[:, c] = N_BEAMS * np.where(n_inf >= 3, mean, SKIP_COST)
        cost += POS_PENALTY * (np.arange(len(P)) > 0)[:, None]
        cost += TILT_PENALTY * (np.arange(len(tilts)) > 0)[None, :]

        for i, (x, y) in enumerate(P):                                # impossible poses
            if not (1 <= x <= G - 2 and 1 <= y <= G - 2) or (self.known[y, x] and self.slam_map[y, x] > 0):
                cost[i, :] += 1e3
        cost[:, np.abs(tilts) > TILT_MAX] += 1e3

        i, c = np.unravel_index(int(np.argmin(cost)), cost.shape)
        self.hyp_cost, self.hyp_best = cost, (int(i), int(c))
        return P[i].astype(np.intp), int(tilts[c])

    def _integrate(self, cell, tilt, r_b, hit_b):
        """Ray-trace the scan from the ESTIMATED pose (cell, tilt) into the map."""
        G = GRID_SIZE
        s = beam_shift(self.heading, tilt)
        r_w, hit_w = np.roll(r_b, s), np.roll(hit_b, s)               # to world frame
        px, py = cell[0] + 0.5, cell[1] + 0.5

        xi = np.floor(px + FDX).astype(np.intp)
        yi = np.floor(py + FDY).astype(np.intp)
        lim = r_w - FREE_MARGIN * hit_w
        ok = (T_FREE[None, :] < lim[:, None]) & (xi >= 0) & (xi < G) & (yi >= 0) & (yi < G)
        flat = np.where(ok, yi * G + xi, -1)

        hx = np.floor(px + (r_w + HIT_DEPTH) * COS).astype(np.intp)
        hy = np.floor(py + (r_w + HIT_DEPTH) * SIN).astype(np.intp)
        hok = hit_w & (hx >= 0) & (hx < G) & (hy >= 0) & (hy < G)
        hflat = np.where(hok, hy * G + hx, -2)

        keep = ok.copy()
        keep[:, 1:] &= flat[:, 1:] != flat[:, :-1]
        keep &= flat != hflat[:, None]

        free_cnt = np.bincount(flat[keep], minlength=G * G)
        hit_cnt = np.bincount(hflat[hok], minlength=G * G)
        m = self.slam_map.reshape(-1)
        m += L_FREE * free_cnt + L_OCC * hit_cnt
        np.clip(m, L_MIN, L_MAX, out=m)
        k = self.known.reshape(-1)
        k |= (free_cnt > 0) | (hit_cnt > 0)

    # ------------------------------------------------------------------
    def _bfs(self, start, passable, goal, heading):
        G = GRID_SIZE
        s = start[1] * G + start[0]
        hx, hy = DIRS[heading]
        order = [(hx, hy)] + [d for d in DIRS.values() if d != (hx, hy)]
        prev = {s: -1}
        dq = deque([s])
        while dq:
            c = dq.popleft()
            if c != s and goal[c]:
                path = []
                while c != -1:
                    path.append((c % G, c // G))
                    c = prev[c]
                path.reverse()
                return path
            cx, cy = c % G, c // G
            for dx, dy in order:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < G and 0 <= ny < G:
                    n = ny * G + nx
                    if n not in prev and passable[n]:
                        prev[n] = c
                        dq.append(n)
        return None

    def _plan(self, cell, heading):
        G = GRID_SIZE
        passable = self.known & (self.slam_map <= 0)
        unk = np.pad(~self.known, 1, constant_values=False)
        nb = np.zeros((G, G), dtype=bool)
        for dy in (-1, 0, 1):                         # any of the 8 neighbours unknown
            for dx in (-1, 0, 1):
                if dx or dy:
                    nb |= unk[1 + dy:G + 1 + dy, 1 + dx:G + 1 + dx]
        frontier = passable & nb
        if not frontier.any():
            return None
        pl = passable.reshape(-1).tolist()
        path = None
        if self.target is not None and frontier[self.target[1], self.target[0]]:
            goal = [False] * (G * G)
            goal[self.target[1] * G + self.target[0]] = True
            path = self._bfs(cell, pl, goal, heading)
        if path is None:
            path = self._bfs(cell, pl, frontier.reshape(-1).tolist(), heading)
        return path

    # ------------------------------------------------------------------
    def step(self):
        """One robot step. Returns False when exploration is finished."""
        if self.done:
            return False
        G = GRID_SIZE
        ex = int(min(max(self.est_cell[0], 0), G - 1))
        ey = int(min(max(self.est_cell[1], 0), G - 1))
        path = self._plan((ex, ey), self.heading)
        if path is None or self.step_count >= MAX_STEPS:
            self.done, self.path, self.target = True, [], None
            return False
        self.path, self.target = path, path[-1]
        dx, dy = path[1][0] - ex, path[1][1] - ey
        self.heading = DIR_TO_HEADING[(dx, dy)]
        self.step_count += 1

        # --- true tilt error: 15 deg CW / CCW with independent probabilities ---
        u = self.rng.random()
        delta = 0
        if u < self.tilt_cw:
            delta = TILT_STEP                       # CW error
        elif u < self.tilt_cw + self.tilt_ccw:
            delta = -TILT_STEP                      # CCW error
        if delta:
            if abs(self.tilt + delta) > TILT_MAX:   # bounce off the +/-45 deg limit
                delta = -delta
            self.tilt += delta

        # --- true motion: exactly one cell, cardinal direction only ---
        tx, ty = self.true_cell[0] + dx, self.true_cell[1] + dy
        moved = self.world[ty, tx] == 0
        if moved:
            self.true_cell = np.array((tx, ty), dtype=np.intp)
            travelled = 1.0 + self.rng.normal(0.0, self.slip)      # noisy encoders
        else:                                                       # contact sensor
            travelled = 0.0
            self.bumps += 1
            bx, by = ex + dx, ey + dy
            if 0 <= bx < G and 0 <= by < G:
                self.slam_map[by, bx] = min(L_MAX, self.slam_map[by, bx] + 2 * L_OCC)
                self.known[by, bx] = True

        self.dr += np.array((dx, dy)) * travelled
        pred = np.array((ex + dx * (1 if moved else 0), ey + dy * (1 if moved else 0)), dtype=np.intp)

        # --- sense, search the 15 candidate poses, map ---
        r_b, hit_b = self._sense()
        self.last_scan = (r_b, hit_b)
        new_cell, new_tilt = self._match(pred, r_b)
        if not np.array_equal(new_cell, pred):
            self.corrections += 1
        if new_tilt != self.est_tilt:
            self.tilt_corrections += 1
        self.est_cell, self.est_tilt = new_cell, new_tilt
        self._integrate(self.est_cell, self.est_tilt, r_b, hit_b)

        self.true_trail.append(tuple(self.true_cell))
        self.est_trail.append(tuple(self.est_cell))
        self.slam_err = float(np.hypot(*(self.true_cell - self.est_cell)))
        self.odom_err = float(np.hypot(*(self.true_cell - self.dr)))
        self.tilt_err = int(self.est_tilt - self.tilt)
        return True

    def stats(self):
        occ_est = self.known & (self.slam_map > 0)
        occ_true = self.world == 1
        obs = self.observable
        # a cell is "correct" when it is known AND its free/occupied label matches the truth;
        # unknown cells inside the observable region count as wrong.
        correct = obs & self.known & (occ_est == occ_true)
        n_obs = max(1, int(obs.sum()))
        n_known = max(1, int((obs & self.known).sum()))
        return {
            "accuracy": 100.0 * correct.sum() / n_obs,
            "known_accuracy": 100.0 * correct.sum() / n_known,
            "coverage": 100.0 * (self.known & obs).sum() / n_obs,
            "recall": 100.0 * (occ_est & occ_true & obs).sum() / max(1, (occ_true & obs).sum()),
            "false_occ": int((occ_est & ~occ_true).sum()),
            "missed_obstacles": int((occ_true & obs & ~occ_est).sum()),
            "unknown_cells": int((obs & ~self.known).sum()),
        }


# ============================================================================
class SlamGUI:

    def __init__(self, root):
        self.root = root
        self.root.title("2D Grid SLAM - 20x20 world, 3x3 field of view, robot tilt")
        self.root.geometry("1360x940")
        self.sim = SlamSim(slip=0.10)
        self.is_running = False
        self.tool = tk.StringVar(value="obstacle")
        self._paint_value = None
        self._cell_cache = {}
        self._setup_ui()
        self._draw_ground_truth_static()
        self._init_overlays()
        self._render()

    # ------------------------------------------------------------------ UI
    def _setup_ui(self):
        left = ttk.Frame(self.root, padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y)
        right = ttk.Frame(self.root, padding=10)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="SLAM Controls", font=("Arial", 14, "bold")).pack(anchor=tk.W, pady=5)
        box = ttk.LabelFrame(left, text=" Simulation Controls ", padding=10)
        box.pack(fill=tk.X, pady=5)
        self.btn_toggle = ttk.Button(box, text="Start Exploration", command=self.toggle_simulation)
        self.btn_toggle.pack(fill=tk.X, pady=3)
        ttk.Button(box, text="Single Step Move", command=self.single_step).pack(fill=tk.X, pady=3)
        ttk.Button(box, text="Reset SLAM", command=self.reset_slam).pack(fill=tk.X, pady=3)

        pbox = ttk.LabelFrame(left, text=" Settings ", padding=10)
        pbox.pack(fill=tk.X, pady=5)
        ttk.Label(pbox, text="Wheel Slip Noise (encoders):").pack(anchor=tk.W)
        self.spin_slip = ttk.Spinbox(pbox, from_=0.0, to=0.5, increment=0.05, width=8)
        self.spin_slip.set("0.10")
        self.spin_slip.pack(anchor=tk.W, pady=2)
        ttk.Label(pbox, text="Sensor range noise (cells):").pack(anchor=tk.W)
        self.scale_noise = tk.Scale(pbox, from_=0.0, to=0.10, resolution=0.005,
                                    orient=tk.HORIZONTAL, length=200)
        self.scale_noise.set(SENSOR_NOISE)
        self.scale_noise.pack(anchor=tk.W, pady=2)
        ttk.Label(pbox, text="Spurious beam probability:").pack(anchor=tk.W)
        self.scale_drop = tk.Scale(pbox, from_=0.0, to=0.10, resolution=0.001,
                                   orient=tk.HORIZONTAL, length=200)
        self.scale_drop.set(DROPOUT_PROB)
        self.scale_drop.pack(anchor=tk.W, pady=2)
        ttk.Label(pbox, text="CW tilt error probability (per step):").pack(anchor=tk.W)
        self.scale_cw = tk.Scale(pbox, from_=0.0, to=1.0, resolution=0.05,
                                 orient=tk.HORIZONTAL, length=200)
        self.scale_cw.set(0.10)
        self.scale_cw.pack(anchor=tk.W, pady=2)
        ttk.Label(pbox, text="CCW tilt error probability (per step):").pack(anchor=tk.W)
        self.scale_ccw = tk.Scale(pbox, from_=0.0, to=1.0, resolution=0.05,
                                  orient=tk.HORIZONTAL, length=200)
        self.scale_ccw.set(0.10)
        self.scale_ccw.pack(anchor=tk.W, pady=2)
        ttk.Label(pbox, text=f"Field of view: {FOV}x{FOV} cells").pack(anchor=tk.W, pady=2)
        ttk.Label(pbox, text="Speed (steps per frame):").pack(anchor=tk.W)
        self.combo_speed = ttk.Combobox(pbox, values=[1, 2, 5, 10], state="readonly", width=8)
        self.combo_speed.set(1)
        self.combo_speed.pack(anchor=tk.W, pady=2)

        nbox = ttk.LabelFrame(left, text=" Manual Pose Error (live) ", padding=10)
        nbox.pack(fill=tk.X, pady=5)
        row = ttk.Frame(nbox)
        row.pack(fill=tk.X)
        ttk.Button(row, text="Rotate 15\u00b0 CCW",
                   command=lambda: self.nudge_tilt(-TILT_STEP)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 2))
        ttk.Button(row, text="Rotate 15\u00b0 CW",
                   command=lambda: self.nudge_tilt(TILT_STEP)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(2, 0))
        ttk.Button(nbox, text="Zero true tilt", command=lambda: self.nudge_tilt(-self.sim.tilt)).pack(fill=tk.X, pady=(4, 0))

        mbox = ttk.LabelFrame(left, text=" Map Editor ", padding=10)
        mbox.pack(fill=tk.X, pady=5)
        ttk.Label(mbox, text="Preset map:").pack(anchor=tk.W)
        self.combo_map = ttk.Combobox(mbox, values=list(PRESETS) + ["Custom"],
                                      state="readonly", width=20)
        self.combo_map.set("Cross room")
        self.combo_map.pack(anchor=tk.W, pady=2)
        self.combo_map.bind("<<ComboboxSelected>>", self._on_preset)
        ttk.Radiobutton(mbox, text="Click ground truth: draw / erase obstacles",
                        variable=self.tool, value="obstacle").pack(anchor=tk.W)
        ttk.Radiobutton(mbox, text="Click ground truth: place robot",
                        variable=self.tool, value="robot").pack(anchor=tk.W)
        ttk.Button(mbox, text="Clear all obstacles", command=self._clear_obstacles).pack(fill=tk.X, pady=(4, 0))

        ttk.Label(left, text="Telemetry Log", font=("Arial", 11, "bold")).pack(anchor=tk.W, pady=(8, 4))
        self.txt_log = tk.Text(left, width=42, height=8, font=("Consolas", 8), wrap=tk.NONE)
        self.txt_log.pack(fill=tk.BOTH, expand=True)

        # ---- right side, top row: ground truth + SLAM map ----
        maps = ttk.Frame(right)
        maps.pack(side=tk.TOP, fill=tk.X)

        fr_gt = ttk.Frame(maps)
        fr_gt.pack(side=tk.LEFT, padx=6)
        ttk.Label(fr_gt, text="Ground Truth (click to edit)", font=("Arial", 11, "bold")).pack()
        self.cv_gt = tk.Canvas(fr_gt, width=CANVAS_DIM, height=CANVAS_DIM, bg="white",
                               highlightthickness=1, highlightbackground="#444")
        self.cv_gt.pack()
        self.cv_gt.bind("<Button-1>", self._gt_press)
        self.cv_gt.bind("<B1-Motion>", self._gt_drag)
        self.cv_gt.bind("<ButtonRelease-1>", self._gt_release)

        fr_slam = ttk.Frame(maps)
        fr_slam.pack(side=tk.LEFT, padx=6)
        ttk.Label(fr_slam, text="SLAM Map (robot's belief)", font=("Arial", 11, "bold")).pack()
        self.cv_slam = tk.Canvas(fr_slam, width=CANVAS_DIM, height=CANVAS_DIM, bg="white",
                                 highlightthickness=1, highlightbackground="#444")
        self.cv_slam.pack()
        self.var_acc = tk.StringVar()
        ttk.Label(fr_slam, textvariable=self.var_acc, font=("Arial", 11, "bold")).pack(anchor=tk.W, pady=(4, 0))
        self.pb_acc = ttk.Progressbar(fr_slam, length=CANVAS_DIM, maximum=100)
        self.pb_acc.pack(anchor=tk.W)

        # ---- right side, bottom row: perception + similarity table ----
        bottom = ttk.Frame(right)
        bottom.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))

        fr_perc = ttk.Frame(bottom)
        fr_perc.pack(side=tk.LEFT, padx=6, anchor=tk.N)
        ttk.Label(fr_perc, text="(b) Actual perception of the robot", font=("Arial", 11, "bold")).pack()
        self.cv_perc = tk.Canvas(fr_perc, width=PERC_DIM, height=PERC_DIM, bg="white",
                                 highlightthickness=1, highlightbackground="#444")
        self.cv_perc.pack()

        fr_tab = ttk.Frame(bottom)
        fr_tab.pack(side=tk.LEFT, padx=6, anchor=tk.N, fill=tk.X, expand=True)
        tab = ttk.LabelFrame(fr_tab, text=" Table 9.1  Similarity S of the sensor-based map with the current map ",
                             padding=6)
        tab.pack(fill=tk.X)
        tk.Label(tab, text="").grid(row=0, column=0)
        for c, n in enumerate(TILT_NAMES):
            tk.Label(tab, text=n, font=("Arial", 10)).grid(row=0, column=c + 1, padx=4, pady=2, sticky="we")
        self.tab_labels = []
        for r, n in enumerate(POS_NAMES):
            tk.Label(tab, text=n, anchor="w", width=16, font=("Arial", 10)).grid(row=r + 1, column=0, sticky="w")
            row_labels = []
            for c in range(len(TILT_NAMES)):
                lb = tk.Label(tab, text="-", width=16, relief=tk.GROOVE, font=("Arial", 11))
                lb.grid(row=r + 1, column=c + 1, padx=2, pady=1)
                row_labels.append(lb)
            self.tab_labels.append(row_labels)
        self.var_choice = tk.StringVar()
        ttk.Label(tab, textvariable=self.var_choice, font=("Arial", 10, "italic")).grid(
            row=len(POS_NAMES) + 1, column=0, columnspan=4, sticky="w", pady=(6, 0))

        sbox = ttk.LabelFrame(fr_tab, text=" Status ", padding=6)
        sbox.pack(fill=tk.X, pady=(8, 0))
        self.var_status = tk.StringVar()
        ttk.Label(sbox, textvariable=self.var_status, font=("Consolas", 9), justify=tk.LEFT).pack(anchor=tk.W)

        legend = ("Ground truth: black dot + arrow = true robot (arrow includes the tilt error), grey line = intended "
                  "heading, green ring = SLAM estimate, red dot = raw odometry.\n"
                  "SLAM map: grey = unknown, white = free, black = occupied.  "
                  "Perception: '?' = unseen, grey = obstacle, thick line = measured boundary.")
        ttk.Label(right, text=legend, justify=tk.LEFT, wraplength=820).pack(anchor=tk.W, pady=(8, 0))

    # ------------------------------------------------------------ drawing
    @staticmethod
    def _ctr(cell):
        return (cell[0] + 0.5) * CELL_SIZE, (cell[1] + 0.5) * CELL_SIZE

    @staticmethod
    def _tip(cx, cy, heading, tilt, length):
        a = math.radians(heading + tilt)
        return cx + length * math.cos(a), cy + length * math.sin(a)

    @staticmethod
    def _set_line(cv, item, pts):
        if len(pts) < 2:
            cv.coords(item, -10, -10, -10, -10)
        else:
            flat = []
            for p in pts:
                flat.extend(p)
            cv.coords(item, *flat)

    def _draw_ground_truth_static(self):
        """Create (first call) or recolour (later calls) the ground-truth cells."""
        G = GRID_SIZE
        if not hasattr(self, "gt_rects"):
            self.gt_rects = [[None] * G for _ in range(G)]
            for y in range(G):
                for x in range(G):
                    self.gt_rects[y][x] = self.cv_gt.create_rectangle(
                        x * CELL_SIZE, y * CELL_SIZE, (x + 1) * CELL_SIZE, (y + 1) * CELL_SIZE,
                        fill="white", outline="#dddddd")
        w = self.sim.world
        for y in range(G):
            for x in range(G):
                self.cv_gt.itemconfig(self.gt_rects[y][x],
                                      fill="#555555" if w[y, x] == 1 else "white")

    def _init_overlays(self):
        G = GRID_SIZE
        # SLAM map cells
        self.sl_rects = [[None] * G for _ in range(G)]
        for y in range(G):
            for x in range(G):
                self.sl_rects[y][x] = self.cv_slam.create_rectangle(
                    x * CELL_SIZE, y * CELL_SIZE, (x + 1) * CELL_SIZE, (y + 1) * CELL_SIZE,
                    fill="#9a9a9a", outline="#dddddd")
        # ground-truth overlays
        g = self.cv_gt
        self.gt_fov = g.create_rectangle(0, 0, 0, 0, outline="#1e88e5", dash=(3, 3), width=2)
        self.gt_trail = g.create_line(-10, -10, -10, -10, fill="#90caf9", width=2)
        self.gt_dr = g.create_oval(0, 0, 0, 0, fill="#e53935", outline="")
        self.gt_est = g.create_oval(0, 0, 0, 0, outline="#2e7d32", width=2)
        self.gt_intent = g.create_line(0, 0, 0, 0, fill="#9e9e9e", width=2, dash=(3, 2))
        self.gt_true = g.create_oval(0, 0, 0, 0, fill="#111111", outline="")
        self.gt_head = g.create_line(0, 0, 0, 0, fill="#111111", width=3, arrow=tk.LAST, arrowshape=(9, 11, 4))
        # SLAM overlays
        s = self.cv_slam
        self.sl_trail = s.create_line(-10, -10, -10, -10, fill="#66bb6a", width=2)
        self.sl_path = s.create_line(-10, -10, -10, -10, fill="#fb8c00", width=2, dash=(4, 3))
        self.sl_target = s.create_rectangle(0, 0, 0, 0, outline="#fb8c00", width=2)
        self.sl_est = s.create_oval(0, 0, 0, 0, fill="#111111", outline="")
        self.sl_head = s.create_line(0, 0, 0, 0, fill="#111111", width=3, arrow=tk.LAST, arrowshape=(9, 11, 4))

    @staticmethod
    def _cell_color(known, logodds):
        if not known:
            return "#9a9a9a"
        if logodds > 0:
            v = int(90 * (1.0 - min(logodds, L_MAX) / L_MAX))
        else:
            v = 255 - int(min(-logodds, -L_MIN) / -L_MIN * 20)
        return f"#{v:02x}{v:02x}{v:02x}"

    def _draw_perception(self):
        """Robot's raw perception: the scan is drawn as the robot *thinks* it was
        taken (facing 'up', no tilt compensation), so a tilt error makes the
        surroundings look rotated - exactly like panel (b) of the figure."""
        cv = self.cv_perc
        cv.delete("all")
        s = self.sim
        r_b, hit_b = s.last_scan
        N, pc = PERC_N, PERC_CELL
        half = N / 2.0
        state = np.zeros((N, N), dtype=np.int8)         # 0 unknown, 1 free, 2 occupied
        pts = [None] * N_BEAMS
        for k in range(N_BEAMS):
            a = math.radians(-90.0 + k * (360.0 / N_BEAMS))   # beam 0 = straight ahead ("up")
            ca, sa = math.cos(a), math.sin(a)
            r, h = float(r_b[k]), bool(hit_b[k])
            lim = r - FREE_MARGIN * h
            t = 0.0
            while t < lim:
                cx, cy = int(math.floor(half + t * ca)), int(math.floor(half + t * sa))
                if 0 <= cx < N and 0 <= cy < N and state[cy, cx] == 0:
                    state[cy, cx] = 1
                t += 0.1
            if h:
                cx = int(math.floor(half + (r + HIT_DEPTH) * ca))
                cy = int(math.floor(half + (r + HIT_DEPTH) * sa))
                if 0 <= cx < N and 0 <= cy < N:
                    state[cy, cx] = 2
                pts[k] = ((half + r * ca) * pc, (half + r * sa) * pc)
        for cy in range(N):
            for cx in range(N):
                v = state[cy, cx]
                fill = "#9e9e9e" if v == 2 else ("white" if v == 1 else "#f5f5f5")
                cv.create_rectangle(cx * pc, cy * pc, (cx + 1) * pc, (cy + 1) * pc, fill=fill, outline="#555555")
                if v == 0:
                    cv.create_text((cx + 0.5) * pc, (cy + 0.5) * pc, text="?", font=("Arial", 16))
        for k in range(N_BEAMS):                        # measured boundary
            k2 = (k + 1) % N_BEAMS
            if pts[k] is not None and pts[k2] is not None:
                cv.create_line(*pts[k], *pts[k2], fill="black", width=4)
        c0 = half * pc
        R = WIN_R * pc
        cv.create_oval(c0 - R, c0 - R, c0 + R, c0 + R, outline="#444444", dash=(5, 4))   # sensor range
        cv.create_oval(c0 - 8, c0 - 8, c0 + 8, c0 + 8, fill="black")                     # robot
        cv.create_line(c0, c0, c0, c0 - 26, fill="black", width=3, arrow=tk.LAST, arrowshape=(9, 11, 4))
        cv.create_text(6, 6, anchor="nw", font=("Arial", 10, "bold"),
                       text=f"True tilt: {tilt_name(s.tilt)}\nEstimated: {tilt_name(s.est_tilt)}")

    def _render(self):
        s = self.sim
        G = GRID_SIZE
        r = CELL_SIZE * 0.32
        arrow_len = CELL_SIZE * 0.85

        # ---- ground truth canvas ----
        tcx, tcy = self._ctr(s.true_cell)
        self.cv_gt.coords(self.gt_true, tcx - r, tcy - r, tcx + r, tcy + r)
        ix, iy = self._tip(tcx, tcy, s.heading, 0, arrow_len)
        self.cv_gt.coords(self.gt_intent, tcx, tcy, ix, iy)
        tx, ty = self._tip(tcx, tcy, s.heading, s.tilt, arrow_len)
        self.cv_gt.coords(self.gt_head, tcx, tcy, tx, ty)
        x0, y0 = s.true_cell
        self.cv_gt.coords(self.gt_fov, (x0 - FOV_R) * CELL_SIZE, (y0 - FOV_R) * CELL_SIZE,
                          (x0 + FOV_R + 1) * CELL_SIZE, (y0 + FOV_R + 1) * CELL_SIZE)
        ecx, ecy = self._ctr(s.est_cell)
        re = r * 1.45
        self.cv_gt.coords(self.gt_est, ecx - re, ecy - re, ecx + re, ecy + re)
        dcx, dcy = self._ctr(s.dr)
        self.cv_gt.coords(self.gt_dr, dcx - 3, dcy - 3, dcx + 3, dcy + 3)
        self._set_line(self.cv_gt, self.gt_trail, [self._ctr(c) for c in s.true_trail])

        # ---- SLAM canvas ----
        m, k = s.slam_map, s.known
        for y in range(G):
            row = self.sl_rects[y]
            for x in range(G):
                col = self._cell_color(bool(k[y, x]), float(m[y, x]))
                if self._cell_cache.get((x, y)) != col:
                    self._cell_cache[(x, y)] = col
                    self.cv_slam.itemconfig(row[x], fill=col)
        self._set_line(self.cv_slam, self.sl_trail, [self._ctr(c) for c in s.est_trail])
        self._set_line(self.cv_slam, self.sl_path, [self._ctr(c) for c in s.path])
        if s.target is not None:
            tx0, ty0 = s.target
            self.cv_slam.coords(self.sl_target, tx0 * CELL_SIZE + 2, ty0 * CELL_SIZE + 2,
                                (tx0 + 1) * CELL_SIZE - 2, (ty0 + 1) * CELL_SIZE - 2)
        else:
            self.cv_slam.coords(self.sl_target, -10, -10, -10, -10)
        self.cv_slam.coords(self.sl_est, ecx - r, ecy - r, ecx + r, ecy + r)
        hx, hy = self._tip(ecx, ecy, s.heading, s.est_tilt, arrow_len)
        self.cv_slam.coords(self.sl_head, ecx, ecy, hx, hy)

        # ---- perception panel ----
        self._draw_perception()

        # ---- similarity table (Table 9.1) ----
        S = similarity_table(s.hyp_cost)
        bi, bc = s.hyp_best
        for i, row in enumerate(self.tab_labels):
            for c, lb in enumerate(row):
                txt = "-" if S[i, c] < 0 else str(S[i, c])
                if (i, c) == (bi, bc):
                    lb.config(text=txt, font=("Arial", 11, "bold"), bg="#a5d6a7")
                else:
                    lb.config(text=txt, font=("Arial", 11), bg="#f7f7f7")
        self.var_choice.set(f"Chosen pose (bold): {POS_NAMES[bi]}, {TILT_NAMES[bc]}   "
                            f"[S = 100\u00b7exp(-cost/{SIM_SCALE:.0f}), higher = better match]")

        # ---- accuracy + status ----
        st = s.stats()
        self.var_acc.set(f"Map accuracy: {st['accuracy']:.1f}%   (of known cells: {st['known_accuracy']:.1f}%)")
        self.pb_acc["value"] = st["accuracy"]
        state = "FINISHED" if s.done else ("running" if self.is_running else "idle")
        self.var_status.set(
            f"Step {s.step_count:<4d} Heading {s.heading:3d}\u00b0  Bumps {s.bumps:<3d} State: {state}\n"
            f"True tilt: {tilt_name(s.tilt):<14s} Est tilt: {tilt_name(s.est_tilt):<14s} Err: {s.tilt_err:+d}\u00b0\n"
            f"SLAM pos err: {s.slam_err:.2f}  Odometry err: {s.odom_err:.2f} cells\n"
            f"Pos fixes: {s.corrections}  Tilt fixes: {s.tilt_corrections}\n"
            f"Coverage {st['coverage']:.1f}%  Recall {st['recall']:.1f}%\n"
            f"False occ {st['false_occ']}  Missed {st['missed_obstacles']}  Unknown {st['unknown_cells']}")

    # ------------------------------------------------------------ logging
    def _log(self, msg):
        self.txt_log.insert(tk.END, msg + "\n")
        n = int(self.txt_log.index("end-1c").split(".")[0])
        if n > 500:
            self.txt_log.delete("1.0", f"{n - 500}.0")
        self.txt_log.see(tk.END)

    # ------------------------------------------------------------ control
    def _apply_settings(self):
        try:
            self.sim.slip = min(max(float(self.spin_slip.get()), 0.0), 1.0)
        except ValueError:
            pass
        self.sim.sensor_noise = float(self.scale_noise.get())
        self.sim.dropout = float(self.scale_drop.get())
        self.sim.tilt_cw = float(self.scale_cw.get())
        self.sim.tilt_ccw = float(self.scale_ccw.get())

    def _do_step(self):
        s = self.sim
        prev_c, prev_t = s.corrections, s.tilt_corrections
        ok = s.step()
        if ok:
            flag = ""
            if s.corrections != prev_c:
                flag += " POS-FIX"
            if s.tilt_corrections != prev_t:
                flag += " TILT-FIX"
            self._log(f"{s.step_count:4d} h{s.heading:3d} tilt {s.tilt:+3d}/{s.est_tilt:+3d} "
                      f"slam {s.slam_err:.2f} odo {s.odom_err:.2f}{flag}")
        else:
            self._log("Exploration finished.")
        return ok

    def _stop(self):
        self.is_running = False
        self.btn_toggle.config(text="Start Exploration")

    def toggle_simulation(self):
        if self.is_running:
            self._stop()
            self._render()
            return
        if self.sim.done:
            self.sim.reset()
            self.txt_log.delete("1.0", tk.END)
        self.is_running = True
        self.btn_toggle.config(text="Pause Exploration")
        self._tick()

    def _tick(self):
        if not self.is_running:
            return
        self._apply_settings()
        try:
            n = int(self.combo_speed.get())
        except ValueError:
            n = 1
        for _ in range(n):
            if not self._do_step():
                self._stop()
                break
        self._render()
        if self.is_running:
            self.root.after(50, self._tick)

    def single_step(self):
        if self.is_running:
            self._stop()
        self._apply_settings()
        self._do_step()
        self._render()

    def reset_slam(self):
        self._stop()
        self._apply_settings()
        self.sim.reset()
        self.txt_log.delete("1.0", tk.END)
        self._render()

    def nudge_tilt(self, delta):
        """Manually rotate the true robot; perception + table update immediately."""
        if delta == 0:
            return
        self.sim.nudge_tilt(delta)
        self._log(f"manual tilt {delta:+d}\u00b0 -> true tilt {self.sim.tilt:+d}\u00b0")
        self._render()

    # --------------------------------------------------------- map editor
    def _reload(self, world, start):
        self._stop()
        self._apply_settings()
        self.sim.load(world, start)
        self._draw_ground_truth_static()
        self.txt_log.delete("1.0", tk.END)
        self._render()

    def _on_preset(self, _event=None):
        name = self.combo_map.get()
        if name == "Custom":
            return
        self._reload(build_world(name), DEFAULT_START)

    def _clear_obstacles(self):
        self.combo_map.set("Custom")
        self._reload(_empty(), self.sim.start)

    @staticmethod
    def _is_border(x, y):
        return x in (0, GRID_SIZE - 1) or y in (0, GRID_SIZE - 1)

    def _cell_from_event(self, e):
        x, y = e.x // CELL_SIZE, e.y // CELL_SIZE
        if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
            return int(x), int(y)
        return None

    def _gt_press(self, e):
        c = self._cell_from_event(e)
        self._paint_value = None
        if c is None:
            return
        x, y = c
        if self.tool.get() == "robot":
            if not self._is_border(x, y) and self.sim.world[y, x] == 0:
                self.combo_map.set("Custom")
                self._reload(self.sim.world, (x, y))
            return
        if self._is_border(x, y) or (x, y) == self.sim.start:
            return
        self._paint_value = 0 if self.sim.world[y, x] == 1 else 1
        self._paint(c)

    def _gt_drag(self, e):
        if self._paint_value is None or self.tool.get() != "obstacle":
            return
        c = self._cell_from_event(e)
        if c is not None:
            self._paint(c)

    def _gt_release(self, _e):
        self._paint_value = None

    def _paint(self, c):
        x, y = c
        if self._is_border(x, y) or (x, y) == self.sim.start:
            return
        if self.sim.world[y, x] == self._paint_value:
            return
        world = self.sim.world.copy()
        world[y, x] = self._paint_value
        self.combo_map.set("Custom")
        self._reload(world, self.sim.start)


# ============================================================================
def main():
    if tk is None:
        # headless demo
        sim = SlamSim(seed=0)
        while sim.step():
            pass
        print(f"Finished after {sim.step_count} steps")
        for k, v in sim.stats().items():
            print(f"  {k}: {v}")
        return
    root = tk.Tk()
    SlamGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
