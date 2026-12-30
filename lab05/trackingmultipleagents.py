#!/usr/bin/env python3
"""
Two INDISTINGUISHABLE agents (A, B) on an editable 4x16 grid, tracked with an HMM.

Hidden state  : (x_A, x_B, w_t)
   w_x : evidence slot 1 comes from A, slot 2 from B
   w_y : evidence slot 1 comes from B, slot 2 from A
Evidence      : e_t1, e_t2 = 4-bit readings (N,E,S,W; 1 = wall/obstacle), each bit
                flipped with probability eps_s
Motion model  : intended move w.p. 1-eps_m, else uniformly to the other free
                neighbours (eps_m / N each)
Sensor model  : P(e1,e2 | xA,xB,w) = P(e1|x_slot1) * P(e2|x_slot2)

Inference (exact, joint state):
   FILTERING : P(xA_t, xB_t, w_t | e_1:t)    forward pass
   SMOOTHING : P(xA_t, xB_t, w_t | e_1:T)    forward-backward

Scenarios : 1) Non-overlapping paths  2) Overlapping paths  3) Close start & goal
GUI       : click-to-edit map (add / remove obstacles, reset map) and click-to-place
            start / goal of A and B.

Requires: numpy, matplotlib, tkinter.   Run:  python trackingmultipleagents.py
"""
from collections import deque
import numpy as np

# ----------------------------------------------------------------------------
# Default map  ('#' obstacle, '.' free) -- transcribed from the AIMA figure
# ----------------------------------------------------------------------------
DEFAULT_MAP = [
    "....#.....#...#.",
    "##..#.##.#.#.###",
    "#...#.##.....##.",
    "..#...#....#....",
]
ROWS, COLS = 4, 16
DEFAULT_FREE = np.array([[ch == "." for ch in row] for row in DEFAULT_MAP])

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]          # N, E, S, W
POP = np.array([bin(x).count("1") for x in range(16)])

# (A start, A goal, B start, B goal) as (row, col)
SCENARIOS = {
    "1. Non-overlapping paths": ((0, 0), (0, 9), (3, 15), (0, 12)),
    "2. Overlapping paths": ((0, 0), (3, 15), (3, 14), (0, 1)),
    "3. Close start & goal": ((3, 3), (2, 5), (3, 4), (1, 5)),
}


# ----------------------------------------------------------------------------
# Environment: everything that depends on the (editable) map
# ----------------------------------------------------------------------------
class Env:
    def __init__(self, free):
        self.free = np.array(free, bool)
        self.cells = [(r, c) for r in range(ROWS) for c in range(COLS) if self.free[r, c]]
        self.idx = {rc: i for i, rc in enumerate(self.cells)}
        self.n = len(self.cells)
        self.coord = np.array(self.cells, float).reshape(-1, 2)
        self.nbrs = [[self.idx.get((r + dr, c + dc)) for dr, dc in DIRS]
                     for r, c in self.cells]
        self.read = np.array([self._reading(i) for i in range(self.n)], int)

    def _reading(self, i):
        bits = 0
        for d in range(4):
            bits = (bits << 1) | (1 if self.nbrs[i][d] is None else 0)
        return bits

    def build_T(self, em):
        """T[u,i,j] = P(x_t=j | x_{t-1}=i, u), u in N,E,S,W,stay."""
        n = self.n
        T = np.zeros((5, n, n))
        for i in range(n):
            for u in range(5):
                intended = i if u == 4 else self.nbrs[i][u]
                if intended is None:
                    intended = i
                others = [j for j in self.nbrs[i] if j is not None and j != intended]
                T[u, i, intended] += 1 - em
                if others:
                    for j in others:
                        T[u, i, j] += em / len(others)
                else:
                    T[u, i, i] += em
        return T

    def build_T_unknown(self):
        """Action-agnostic model: uniform over {stay} + free neighbours."""
        T = np.zeros((self.n, self.n))
        for i in range(self.n):
            js = [i] + [j for j in self.nbrs[i] if j is not None]
            T[i, js] = 1.0 / len(js)
        return T

    def sensor_table(self, es):
        """Ltab[e, i] = P(4-bit reading e | true cell i)."""
        d = POP[np.bitwise_xor.outer(np.arange(16), self.read)]
        return es ** d * (1 - es) ** (4 - d)

    def dist_to(self, goal):
        dist = np.full(self.n, -1)
        dist[goal] = 0
        q = deque([goal])
        while q:
            i = q.popleft()
            for j in self.nbrs[i]:
                if j is not None and dist[j] < 0:
                    dist[j] = dist[i] + 1
                    q.append(j)
        return dist

    def plan_action(self, i, dist):
        if dist[i] <= 0:
            return 4
        for d in range(4):
            j = self.nbrs[i][d]
            if j is not None and dist[j] == dist[i] - 1:
                return d
        return 4


# ----------------------------------------------------------------------------
# Simulation of ground truth + evidence
# ----------------------------------------------------------------------------
def simulate(env, scn, T, em, es, p_stay, seed):
    rng = np.random.default_rng(seed)
    sa, ga, sb, gb = scn
    dists = [env.dist_to(ga), env.dist_to(gb)]
    Tm = env.build_T(em)
    xs = np.zeros((2, T + 1), int)
    us = np.zeros((2, T), int)
    xs[:, 0] = (sa, sb)
    for t in range(T):
        for k in range(2):
            u = env.plan_action(xs[k, t], dists[k])
            us[k, t] = u
            xs[k, t + 1] = rng.choice(env.n, p=Tm[u, xs[k, t]])
    ws = np.zeros(T + 1, int)
    ws[0] = rng.integers(2)
    for t in range(1, T + 1):
        ws[t] = ws[t - 1] if rng.random() < p_stay else 1 - ws[t - 1]
    E = np.zeros((T + 1, 2), int)
    for t in range(T + 1):
        ra, rb = env.read[xs[0, t]], env.read[xs[1, t]]
        pair = (ra, rb) if ws[t] == 0 else (rb, ra)
        for k, e in enumerate(pair):
            for b in range(4):
                if rng.random() < es:
                    e ^= 1 << b
            E[t, k] = e
    return xs, us, ws, E


# ----------------------------------------------------------------------------
# HMM filtering + smoothing on the joint (xA, xB, w)
# ----------------------------------------------------------------------------
def infer(env, E, U, em, es, p_stay, known_actions, start=None):
    """alpha (filtered) and gamma (smoothed), shape (T+1, 2, n, n) = [t, w, xA, xB]."""
    n, T1 = env.n, E.shape[0]
    Tm, Tun = env.build_T(em), env.build_T_unknown()
    Lt = env.sensor_table(es)
    Lx = np.array([np.outer(Lt[e1], Lt[e2]) for e1, e2 in E])    # w_x
    Ly = np.array([np.outer(Lt[e2], Lt[e1]) for e1, e2 in E])    # w_y
    L = np.stack([Lx, Ly], 1)
    Pw = np.array([[p_stay, 1 - p_stay], [1 - p_stay, p_stay]])

    TA = (lambda t: Tm[U[0, t]]) if known_actions else (lambda t: Tun)
    TB = (lambda t: Tm[U[1, t]]) if known_actions else (lambda t: Tun)

    prior = np.full((n, n), 1.0 / n ** 2)
    if start is not None:
        prior = np.zeros((n, n)); prior[start] = 1.0

    alpha = np.zeros((T1, 2, n, n))
    a0 = 0.5 * prior[None] * L[0]
    alpha[0] = a0 / a0.sum()
    for t in range(1, T1):
        A, B = TA(t - 1), TB(t - 1)
        prop = np.stack([A.T @ alpha[t - 1][w] @ B for w in (0, 1)])
        pred = np.einsum("wv,wab->vab", Pw, prop)
        a = pred * L[t]
        alpha[t] = a / a.sum()

    beta = np.ones_like(alpha)
    for t in range(T1 - 2, -1, -1):
        A, B = TA(t), TB(t)
        X = L[t + 1] * beta[t + 1]
        Y = np.stack([A @ X[w] @ B.T for w in (0, 1)])
        b = np.einsum("wv,vab->wab", Pw, Y)
        beta[t] = b / b.sum()

    gamma = alpha * beta
    gamma /= gamma.sum(axis=(1, 2, 3), keepdims=True)
    return alpha, gamma


def decode(env, post, truth):
    """MAP pair of cells per step -> two tracks (labels kept consistent by continuity,
    then globally aligned with the true A/B for scoring) and P(w_t = w_x | MAP pair)."""
    T1 = post.shape[0]
    J = post.sum(1)
    est = np.zeros((2, T1), int)
    pw = np.zeros(T1)
    man = lambda p, q: np.abs(env.coord[p] - env.coord[q]).sum()
    for t in range(T1):
        a, b = np.unravel_index(np.argmax(J[t]), J[t].shape)
        if t > 0:
            keep = man(a, est[0, t - 1]) + man(b, est[1, t - 1])
            swap = man(b, est[0, t - 1]) + man(a, est[1, t - 1])
            if swap < keep:
                a, b = b, a
        est[:, t] = (a, b)
        p0, p1 = post[t, 0, a, b], post[t, 1, a, b]
        pw[t] = p0 / (p0 + p1 + 1e-300)

    def err(e):
        return sum(np.linalg.norm(env.coord[e[k]] - env.coord[truth[k]], axis=1).sum()
                   for k in range(2))
    if err(est[::-1]) < err(est):            # A/B label swap is unobservable
        est = est[::-1].copy()
        pw = 1 - pw
    return est, pw


def decode_smooth(env, post, truth):
    """Smoothed path with LEGAL moves only (stay / 4-neighbour, no jumps).
    Maximises  sum_t log P(xA_t, xB_t | e_1:T)  over all legal joint paths (DP)."""
    n, T1 = env.n, post.shape[0]
    J = post.sum(1)
    logJ = np.log(J + 1e-300)
    adj = [np.array([i] + [j for j in env.nbrs[i] if j is not None]) for i in range(n)]
    ar = np.arange(n)
    S = logJ[0].copy()
    IA = np.zeros((T1, n, n), int)
    IB = np.zeros((T1, n, n), int)
    for t in range(1, T1):
        m1 = np.empty((n, n))
        for a in range(n):                        # best previous a' for each (a, b')
            sub = S[adj[a]]
            k = sub.argmax(0)
            m1[a] = sub[k, ar]
            IA[t, a] = adj[a][k]
        m2 = np.empty((n, n))
        for b in range(n):                        # best previous b' for each (a, b)
            sub = m1[:, adj[b]]
            k = sub.argmax(1)
            m2[:, b] = sub[ar, k]
            IB[t, :, b] = adj[b][k]
        S = m2 + logJ[t]
    est = np.zeros((2, T1), int)
    a, b = np.unravel_index(np.argmax(S), S.shape)
    est[:, T1 - 1] = (a, b)
    for t in range(T1 - 1, 0, -1):
        bp = IB[t, a, b]
        ap = IA[t, a, bp]
        a, b = ap, bp
        est[:, t - 1] = (a, b)
    pw = np.array([post[t, 0, est[0, t], est[1, t]] /
                   (post[t, 0, est[0, t], est[1, t]] + post[t, 1, est[0, t], est[1, t]] + 1e-300)
                   for t in range(T1)])

    def err(e):
        return sum(np.linalg.norm(env.coord[e[k]] - env.coord[truth[k]], axis=1).sum()
                   for k in range(2))
    if err(est[::-1]) < err(est):            # A/B label swap is unobservable
        est = est[::-1].copy()
        pw = 1 - pw
    return est, pw


def fill_route(env, path):
    """Join consecutive estimates that are not neighbours by the shortest route through
    free cells, so the drawn path is continuous and only makes orthogonal moves."""
    out = [int(path[0])]
    for q in path[1:]:
        q = int(q); cur = out[-1]
        if np.abs(env.coord[cur] - env.coord[q]).sum() <= 1.01:
            out.append(q); continue
        d = env.dist_to(q)
        if d[cur] < 0:
            out.append(q); continue
        while cur != q:
            cur = min((j for j in env.nbrs[cur] if j is not None and d[j] >= 0), key=lambda j: d[j])
            out.append(cur)
    return np.array(out)


def path_errors(env, est, truth):
    d = np.stack([np.linalg.norm(env.coord[est[k]] - env.coord[truth[k]], axis=1)
                  for k in range(2)])
    return d.mean(0), float((est == truth).mean())


def run_experiment(env, scn, T, em, es, p_stay, known_actions, known_start, seed):
    xs, us, ws, E = simulate(env, scn, T, em, es, p_stay, seed)
    start = (xs[0, 0], xs[1, 0]) if known_start else None
    alpha, gamma = infer(env, E, us, em, es, p_stay, known_actions, start)
    est_f, pw_f = decode(env, alpha, xs)
    est_s, pw_s = decode_smooth(env, gamma, xs)
    return dict(env=env, T=T, xs=xs, ws=ws, E=E, alpha=alpha, gamma=gamma,
                est_f=est_f, est_s=est_s, pw_f=pw_f, pw_s=pw_s,
                err_f=path_errors(env, est_f, xs), err_s=path_errors(env, est_s, xs))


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
    from matplotlib.gridspec import GridSpec
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D

    CA, CB = "#1f77b4", "#d62728"
    COL = {"A": CA, "B": CB}
    OFF = {"A": -0.13, "B": 0.13}
    DARK = {"A": "#08306b", "B": "#7f0000"}
    KEYS = ("As", "Ag", "Bs", "Bg")

    class App:
        def __init__(self, root):
            self.root = root
            root.title("Two indistinguishable agents - HMM filtering & smoothing")
            root.geometry(f"{min(1480, root.winfo_screenwidth()-60)}x{min(820, root.winfo_screenheight()-120)}")
            self.grid = DEFAULT_FREE.copy()
            self.pos = {}
            self.res = None
            self.playing = False
            self.dragging = False

            self.scn = tk.StringVar()
            self.tool = tk.StringVar(value="view")
            self.em = tk.DoubleVar(value=0.10)
            self.es = tk.DoubleVar(value=0.10)
            self.pstay = tk.DoubleVar(value=0.5)
            self.T = tk.IntVar(value=40)
            self.seed = tk.IntVar(value=1)
            self.known_actions = tk.BooleanVar(value=True)
            self.known_start = tk.BooleanVar(value=False)
            self.show_truth = tk.BooleanVar(value=True)
            self.show_f = tk.BooleanVar(value=True)
            self.show_s = tk.BooleanVar(value=True)
            self.mark_err = tk.BooleanVar(value=True)
            self.heat = tk.StringVar(value="smoother")
            self.t = tk.IntVar(value=0)
            self.stats = tk.StringVar()
            self.status = tk.StringVar()

            self.build_controls()
            self.build_plots()
            self.load_scenario(list(SCENARIOS)[0])

        # ------------------------------------------------------------ layout
        def build_controls(self):
            outer = ttk.Frame(self.root)
            outer.pack(side="left", fill="y")
            cv = tk.Canvas(outer, width=315, highlightthickness=0)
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

            self.play_btns = []
            rp = ttk.Frame(left)
            rp.pack(fill="x", pady=(0, 6))
            ttk.Button(rp, text="Run", command=self.run).pack(
                side="left", expand=True, fill="x", padx=2, ipady=4)
            b = ttk.Button(rp, text="Play", command=self.toggle_play)
            b.pack(side="left", expand=True, fill="x", padx=2, ipady=4)
            self.play_btns.append(b)

            f = ttk.LabelFrame(left, text="Scenario", padding=6)
            f.pack(fill="x", pady=3)
            cb = ttk.Combobox(f, textvariable=self.scn, state="readonly", width=28,
                              values=list(SCENARIOS) + ["Custom"])
            cb.pack(fill="x")
            cb.bind("<<ComboboxSelected>>",
                    lambda e: self.load_scenario(self.scn.get()) if self.scn.get() in SCENARIOS
                    else self.run())

            f = ttk.LabelFrame(left, text="Map editor  (click / drag on the map)", padding=6)
            f.pack(fill="x", pady=3)
            tools = [("View only", "view"), ("Add obstacle", "add"), ("Remove obstacle", "remove"),
                     ("Set A start", "As"), ("Set A goal", "Ag"),
                     ("Set B start", "Bs"), ("Set B goal", "Bg")]
            for i, (txt, v) in enumerate(tools):
                ttk.Radiobutton(f, text=txt, value=v, variable=self.tool).grid(
                    row=i // 2, column=i % 2, sticky="w", padx=2)
            bf = ttk.Frame(f); bf.grid(row=4, column=0, columnspan=2, pady=(6, 0), sticky="w")
            ttk.Button(bf, text="Reset map", command=self.reset_map).pack(side="left", padx=2)
            ttk.Button(bf, text="Clear all obstacles", command=self.clear_map).pack(side="left", padx=2)

            f = ttk.LabelFrame(left, text="Noise & hypothesis", padding=6)
            f.pack(fill="x", pady=3)

            def slider(label, var, lo, hi, res):
                s = tk.Scale(f, label=label, variable=var, from_=lo, to=hi, resolution=res,
                             orient="horizontal", length=270)
                s.pack(fill="x")
                s.bind("<ButtonRelease-1>", lambda e: self.run())
            slider("Motion noise  eps_m", self.em, 0.01, 0.30, 0.01)
            slider("Sensor noise  eps_s", self.es, 0.01, 0.30, 0.01)
            slider("P(w_t = w_t-1)   (0.5 = random every step)", self.pstay, 0.0, 1.0, 0.05)
            slider("Time steps  T", self.T, 10, 80, 1)
            r = ttk.Frame(f); r.pack(fill="x", pady=2)
            ttk.Label(r, text="Seed").pack(side="left")
            ttk.Spinbox(r, from_=0, to=9999, textvariable=self.seed, width=6,
                        command=self.run).pack(side="left", padx=4)
            ttk.Button(r, text="New noise sample", command=self.new_seed).pack(side="left")

            f = ttk.LabelFrame(left, text="System knowledge", padding=6)
            f.pack(fill="x", pady=3)
            ttk.Checkbutton(f, text="Knows commanded actions u(t-1)",
                            variable=self.known_actions, command=self.run).pack(anchor="w")
            ttk.Checkbutton(f, text="Knows start cells",
                            variable=self.known_start, command=self.run).pack(anchor="w")

            f = ttk.LabelFrame(left, text="Display", padding=6)
            f.pack(fill="x", pady=3)
            for txt, v in (("Ground truth", self.show_truth), ("Filter path", self.show_f),
                           ("Smoother path", self.show_s),
                           ("Mark wrong estimates (x)", self.mark_err)):
                ttk.Checkbutton(f, text=txt, variable=v, command=self.draw).pack(anchor="w")
            h = ttk.Frame(f); h.pack(anchor="w", pady=(4, 0))
            ttk.Label(h, text="Belief heat-map:").pack(side="left")
            for txt, v in (("Off", "off"), ("Filter", "filter"), ("Smoother", "smoother")):
                ttk.Radiobutton(h, text=txt, value=v, variable=self.heat,
                                command=self.draw).pack(side="left")

            f = ttk.LabelFrame(left, text="Results", padding=6)
            f.pack(fill="x", pady=3)
            ttk.Label(f, textvariable=self.stats, font=("TkFixedFont", 9),
                      justify="left").pack(anchor="w")
            self.status_lbl = tk.Label(left, textvariable=self.status, wraplength=290,
                                       justify="left", anchor="w", fg="#444")
            self.status_lbl.pack(fill="x", pady=4)

        def build_plots(self):
            right = ttk.Frame(self.root)
            right.pack(side="right", fill="both", expand=True)

            top = ttk.Frame(right, padding=(4, 4))
            top.pack(side="top", fill="x")
            ttk.Button(top, text="Run / re-simulate", command=self.run).pack(side="left", padx=2)
            ttk.Button(top, text="New noise sample", command=self.new_seed).pack(side="left", padx=2)
            ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)
            ttk.Button(top, text="|<", width=3, command=lambda: self.step(-10**6)).pack(side="left")
            ttk.Button(top, text="<", width=3, command=lambda: self.step(-1)).pack(side="left")
            b = ttk.Button(top, text="Play", width=8, command=self.toggle_play)
            b.pack(side="left", padx=2)
            self.play_btns.append(b)
            ttk.Button(top, text=">", width=3, command=lambda: self.step(1)).pack(side="left")
            ttk.Button(top, text=">|", width=3, command=lambda: self.step(10**6)).pack(side="left")

            self.tscale = tk.Scale(right, label="time t", variable=self.t, from_=0, to=40,
                                   orient="horizontal", command=lambda v: self.draw())
            self.tscale.pack(side="bottom", fill="x")

            self.fig = Figure(figsize=(10, 7.5))
            gs = GridSpec(3, 2, height_ratios=[1.3, .8, .9], figure=self.fig)
            self.ax_map = self.fig.add_subplot(gs[0, :])
            self.ax_w = self.fig.add_subplot(gs[1, 0])      # data-association strips
            self.ax_pa = self.fig.add_subplot(gs[1, 1])     # path-accuracy strips
            self.ax_e = self.fig.add_subplot(gs[2, :])      # error curve
            self.fig.subplots_adjust(left=.07, right=.87, top=.95, bottom=.07,
                                     hspace=.75, wspace=.40)
            self.canvas = FigureCanvasTkAgg(self.fig, master=right)
            self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
            self.canvas.mpl_connect("button_press_event", self.on_press)
            self.canvas.mpl_connect("motion_notify_event", self.on_motion)
            self.canvas.mpl_connect("button_release_event", self.on_release)

        def step(self, d):
            if self.res is None:
                return
            self.t.set(max(0, min(self.res["T"], self.t.get() + d)))
            self.draw()

        # --------------------------------------------------------- map editing
        def cell_from_event(self, e):
            if e.inaxes is not self.ax_map or e.xdata is None or e.button != 1:
                return None
            r, c = int(round(e.ydata)), int(round(e.xdata))
            return (r, c) if 0 <= r < ROWS and 0 <= c < COLS else None

        def on_press(self, e):
            rc = self.cell_from_event(e)
            tool = self.tool.get()
            if rc is None or tool == "view":
                return
            if tool in ("add", "remove"):
                self.dragging = True
                self.paint(rc)
            else:
                if not self.grid[rc]:
                    self.say("That cell is an obstacle - pick a free cell.", True)
                    return
                self.pos[tool] = rc
                self.scn.set("Custom")
                self.run()

        def on_motion(self, e):
            if self.dragging:
                rc = self.cell_from_event(e)
                if rc:
                    self.paint(rc)

        def on_release(self, e):
            if self.dragging:
                self.dragging = False
                self.run()

        def paint(self, rc):
            want_free = self.tool.get() == "remove"
            if self.grid[rc] == want_free:
                return
            if not want_free and rc in self.pos.values():
                self.say("Can't put an obstacle on a start / goal cell.", True)
                return
            self.grid[rc] = want_free
            self.res = None                     # old results no longer match the map
            self.draw()

        def reset_map(self):
            self.grid = DEFAULT_FREE.copy()
            if self.scn.get() in SCENARIOS:
                self.load_scenario(self.scn.get())
            else:
                self.run()

        def clear_map(self):
            self.grid = np.ones((ROWS, COLS), bool)
            self.run()

        # ---------------------------------------------------------- scenarios
        def load_scenario(self, name):
            self.scn.set(name)
            self.pos = dict(zip(KEYS, SCENARIOS[name]))
            msg = self.validate()
            if msg is None:
                env = Env(self.grid)
                s = self.pos
                longest = max(env.dist_to(env.idx[s["Ag"]])[env.idx[s["As"]]],
                              env.dist_to(env.idx[s["Bg"]])[env.idx[s["Bs"]]])
                self.T.set(int(max(20, longest + 10)))
            self.t.set(0)
            self.run()

        def validate(self):
            for k in KEYS:
                if not self.grid[self.pos[k]]:
                    return f"{k[0]} {'start' if k[1]=='s' else 'goal'} is on an obstacle - move it."
            env = Env(self.grid)
            for a in "AB":
                s, g = env.idx[self.pos[a + "s"]], env.idx[self.pos[a + "g"]]
                if env.dist_to(g)[s] < 0:
                    return f"Agent {a}: goal is unreachable from its start - edit the map."
            return None

        def say(self, msg, bad=False):
            self.status.set(msg)
            self.status_lbl.config(fg="#b00020" if bad else "#444")

        # ----------------------------------------------------------- compute
        def new_seed(self):
            self.seed.set(int(np.random.randint(0, 9999)))
            self.run()

        def run(self):
            msg = self.validate()
            if msg:
                self.res = None
                self.stats.set("")
                self.say(msg, True)
                self.draw()
                return
            env = Env(self.grid)
            scn = (env.idx[self.pos["As"]], env.idx[self.pos["Ag"]],
                   env.idx[self.pos["Bs"]], env.idx[self.pos["Bg"]])
            self.res = R = run_experiment(env, scn, self.T.get(), self.em.get(), self.es.get(),
                                          self.pstay.get(), self.known_actions.get(),
                                          self.known_start.get(), self.seed.get())
            self.tscale.config(to=R["T"])
            self.t.set(min(self.t.get(), R["T"]))
            hf = ((R["pw_f"] > .5) == (R["ws"] == 0)).mean()
            hs = ((R["pw_s"] > .5) == (R["ws"] == 0)).mean()
            self.stats.set(
                f"{'':16s}{'filter':>8s}{'smoother':>10s}\n"
                f"{'mean error':16s}{R['err_f'][0].mean():8.2f}{R['err_s'][0].mean():10.2f}\n"
                f"{'path accuracy %':16s}{100*R['err_f'][1]:8.0f}{100*R['err_s'][1]:10.0f}\n"
                f"{'hypothesis %':16s}{100*hf:8.0f}{100*hs:10.0f}")
            self.say("Ready. Pick a tool above to edit the map or move start/goal.")
            self.draw()

        # -------------------------------------------------------------- play
        def toggle_play(self):
            if self.res is None:
                return
            self.playing = not self.playing
            for b in self.play_btns:
                b.config(text="Pause" if self.playing else "Play")
            if self.playing:
                if self.t.get() >= self.res["T"]:
                    self.t.set(0)
                self.tick()

        def tick(self):
            if not self.playing or self.res is None:
                return
            if self.t.get() >= self.res["T"]:
                self.toggle_play()
                return
            self.t.set(self.t.get() + 1)
            self.draw()
            self.root.after(250, self.tick)

        # ----------------------------------------------------------- drawing
        def draw(self):
            R = self.res
            t = min(self.t.get(), R["T"]) if R else 0
            self.draw_map(R, t)
            if R:
                self.draw_strips(R, t)
                self.draw_err(R, t)
            else:
                for ax in (self.ax_w, self.ax_pa, self.ax_e):
                    ax.clear(); ax.set_xticks([]); ax.set_yticks([])
                    ax.text(.5, .5, "no results", ha="center", va="center",
                            color="gray", transform=ax.transAxes)
            self.canvas.draw_idle()

        def draw_map(self, R, t):
            ax = self.ax_map
            ax.clear()
            ax.imshow(~self.grid, cmap=ListedColormap(["white", "#4d4d4d"]),
                      vmin=0, vmax=1, interpolation="nearest")
            for k in KEYS:                     # start (+) and goal (star) markers
                a, kind = k[0], k[1]
                r, c = self.pos[k]
                ax.plot(c + OFF[a], r + OFF[a], "P" if kind == "s" else "*",
                        ms=11 if kind == "s" else 17, color=COL[a], mec="k", mew=.8, zorder=6)

            if R:
                env = R["env"]
                if self.heat.get() != "off":
                    post = R["alpha"] if self.heat.get() == "filter" else R["gamma"]
                    J = post[t].sum(0)
                    occ_c = J.sum(1) + J.sum(0)
                    occ = np.full((ROWS, COLS), np.nan)
                    for i, (r, c) in enumerate(env.cells):
                        occ[r, c] = occ_c[i]
                    ax.imshow(np.ma.masked_invalid(occ), cmap="Oranges", vmin=0, vmax=1,
                              alpha=.7, interpolation="nearest", zorder=1)

                # each layer is drawn with its own small shift + colour so that
                # truth / filter / smoother never hide each other
                SHIFT = {"truth": 0.0, "filter": -0.09, "smooth": 0.09}

                def xy(path, a, upto, layer="truth", gaps=False):
                    p = path[:upto + 1]
                    o = OFF[a] + SHIFT[layer]
                    X, Y = env.coord[p, 1] + o, env.coord[p, 0] + o
                    if gaps and len(p) > 1:       # break the line at illegal jumps (no diagonals)
                        jump = np.abs(np.diff(env.coord[p], axis=0)).sum(1) > 1.01
                        idx = np.where(jump)[0] + 1
                        X, Y = np.insert(X, idx, np.nan), np.insert(Y, idx, np.nan)
                    return X, Y

                for k, a in enumerate("AB"):
                    col, dark = COL[a], DARK[a]
                    if self.show_truth.get():
                        ax.plot(*xy(R["xs"][k], a, R["T"]), "-", color=col, lw=1.2, alpha=.25,
                                zorder=2)
                        ax.plot(*xy(R["xs"][k], a, t), "-", color=col, lw=2.2, alpha=.55,
                                zorder=3)
                        ax.plot(*[v[-1:] for v in xy(R["xs"][k], a, t)], "o", ms=11, mfc=col,
                                mec="k", zorder=7)
                    if self.show_f.get():
                        fp = fill_route(env, R["est_f"][k][:t + 1])      # continuous, orthogonal
                        ax.plot(*xy(fp, a, len(fp) - 1, "filter"), "--", color=col, lw=1.8,
                                zorder=4)
                        ax.plot(*[v[-1:] for v in xy(fp, a, len(fp) - 1, "filter")], "s",
                                ms=15, mfc="none", mec=col, mew=2, zorder=8)
                    if self.show_s.get():
                        ax.plot(*xy(R["est_s"][k], a, t, "smooth"), ":", color=dark, lw=2.4,
                                marker="o", ms=4, mfc="white", mec=dark, zorder=5)
                        ax.plot(*[v[-1:] for v in xy(R["est_s"][k], a, t, "smooth")], "^",
                                ms=14, mfc=dark, mec="white", mew=1.2, zorder=9)
                if self.mark_err.get():
                    for est, layer, on in ((R["est_f"], "filter", self.show_f.get()),
                                           (R["est_s"], "smooth", self.show_s.get())):
                        if not on:
                            continue
                        for k, a in enumerate("AB"):
                            o = OFF[a] + SHIFT[layer]
                            bad = np.where(est[k][:t + 1] != R["xs"][k][:t + 1])[0]
                            if len(bad):
                                ax.plot(env.coord[est[k][bad], 1] + o, env.coord[est[k][bad], 0] + o,
                                        "x", color="k", ms=8, mew=2, zorder=10)
                w = R["ws"][t]
                ax.set_title(f"t = {t}     true hypothesis: "
                             f"{'w_x  (e1 from A, e2 from B)' if w == 0 else 'w_y  (e1 from B, e2 from A)'}"
                             f"     e_t1 = {R['E'][t,0]:04b}   e_t2 = {R['E'][t,1]:04b}",
                             fontsize=10)
            else:
                ax.set_title("Edit the map, then results update automatically", fontsize=10)

            ax.set_xlim(-.5, COLS - .5); ax.set_ylim(ROWS - .5, -.5)
            ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))
            ax.tick_params(labelsize=7)
            ax.set_xticks(np.arange(-.5, COLS, 1), minor=True)
            ax.set_yticks(np.arange(-.5, ROWS, 1), minor=True)
            ax.grid(which="minor", color="#c8c8c8", lw=.8)
            ax.tick_params(which="minor", length=0)
            hs = [Line2D([], [], color=CA, lw=3, label="Agent A"),
                  Line2D([], [], color=CB, lw=3, label="Agent B"),
                  Line2D([], [], color="gray", lw=2.2, alpha=.6, label="truth"),
                  Line2D([], [], color="gray", ls="--", lw=1.8, marker="s", mfc="none", label="filter (e_1:t)"),
                  Line2D([], [], color="k", ls=":", lw=2.4, marker="^", label="smoother (e_1:T)"),
                  Line2D([], [], color="k", ls="", marker="o", label="true pos now"),
                  Line2D([], [], color="k", ls="", marker="x", mew=2, label="wrong estimate"),
                  Line2D([], [], color="k", ls="", marker="P", label="start"),
                  Line2D([], [], color="k", ls="", marker="*", ms=11, label="goal")]
            ax.legend(handles=hs, loc="center left", bbox_to_anchor=(1.01, .5), fontsize=8,
                      frameon=False)

        def strip(self, ax, rows, labels, colors, letters, t, title):
            from matplotlib.patches import Rectangle
            ax.clear()
            Tn = rows.shape[1]
            ax.imshow(rows, cmap=ListedColormap(colors), vmin=0, vmax=1, aspect="auto",
                      interpolation="nearest", extent=(-.5, Tn - .5, len(rows) - .5, -.5))
            ax.set_xticks(np.arange(-.5, Tn, 1), minor=True)
            ax.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
            ax.grid(which="minor", color="white", lw=1.5)
            ax.tick_params(which="minor", length=0)
            ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels, fontsize=8)
            step = 1 if Tn <= 16 else (2 if Tn <= 40 else 5)
            ax.set_xticks(range(0, Tn, step)); ax.tick_params(axis="x", labelsize=7)
            if letters is not None and Tn <= 60:
                fs = max(5, min(9, 260 // Tn))
                for r in range(len(rows)):
                    for c in range(Tn):
                        ch, dark = letters[r][c]
                        ax.text(c, r, ch, ha="center", va="center", fontsize=fs,
                                color="white" if dark else "#263238", weight="bold")
            ax.add_patch(Rectangle((t - .5, -.5), 1, len(rows), fill=False, ec="orange", lw=2.2,
                                   zorder=5))
            ax.set_xlabel("time step t", fontsize=8)
            ax.set_title(title, fontsize=10, weight="bold")
            for sp in ax.spines.values():
                sp.set_visible(False)

        def draw_strips(self, R, t):
            from matplotlib.patches import Patch
            # ---- data-association hypothesis: real vs system (x = w_x, y = w_y) ----
            real = (R["ws"] == 1).astype(int)               # 0 -> x, 1 -> y
            sysf = (R["pw_f"] <= .5).astype(int)
            syss = (R["pw_s"] <= .5).astype(int)
            rows = np.array([real, sysf, syss])
            letters = [[("y" if v else "x", not v) for v in r] for r in rows]
            af, a_s = (sysf == real).mean(), (syss == real).mean()
            self.strip(self.ax_w, rows, ["real", f"filter\n{100*af:.0f}%", f"smoother\n{100*a_s:.0f}%"],
                       ["#455a64", "#b0bec5"], letters, t, "Data association hypothesis  w(t)")
            self.ax_w.legend(handles=[Patch(color="#455a64", label="w_x: e(1) from A, e(2) from B"),
                                      Patch(color="#b0bec5", label="w_y: e(1) from B, e(2) from A")],
                             loc="lower center", bbox_to_anchor=(.5, 1.18), ncol=2, fontsize=7,
                             frameon=False)
            # ---- path accuracy: is the estimated cell the true cell? ----
            xs = R["xs"]
            acc, labels = [], []
            for k, a in enumerate("AB"):
                for name, est in (("filter", R["est_f"]), ("smoother", R["est_s"])):
                    ok = (est[k] == xs[k]).astype(int)
                    acc.append(ok); labels.append(f"{a} {name}\n{100*ok.mean():.0f}%")
            acc = np.array(acc)
            self.strip(self.ax_pa, acc, labels, ["#e57373", "#81c784"], None, t,
                       "Path accuracy  (green = correct cell)")

        def draw_err(self, R, t):
            ax = self.ax_e
            ax.clear()
            x = np.arange(R["T"] + 1)
            ax.plot(x, R["err_f"][0], color="tab:blue", lw=1.6, label="filter")
            ax.plot(x, R["err_s"][0], color="tab:green", lw=1.6, label="smoother")
            ax.axvline(t, color="orange", lw=1.5)
            ax.set_xlim(-.5, R["T"] + .5); ax.set_ylim(bottom=0)
            ax.set_xlabel("t", fontsize=8); ax.set_ylabel("error (cells)", fontsize=8)
            ax.set_title("Path error vs. ground truth (mean of A and B)", fontsize=10)
            ax.tick_params(labelsize=8)
            ax.legend(fontsize=8, frameon=False)

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
