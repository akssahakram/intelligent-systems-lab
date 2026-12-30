"""
ROBOT LOCALIZATION USING HMM  -  interactive Tkinter + Matplotlib dashboard
Course : Intelligent Systems (Lab)

Problem
-------
A robot wanders randomly in a 4 x 16 maze (22 obstacles, 42 free cells = hidden states).
At every time step it scans N, S, E, W and receives a 4-bit reading that is corrupted by
i.i.d. bit-flip noise with probability epsilon.  The HMM forward algorithm (filtering)
maintains the belief P(x_t | e_1..t) and the position is estimated from it.

Models
------
Sensor    : P(e_t | x_t) = (1 - eps)^(4 - d) * eps^d,  d = Hamming distance(e_t, true signature)
            (a 16 x 1 vector for every state, 1 = obstacle/wall, 0 = free)
Motion    : P(x_t | x_{t-1}) = 1/N_t for each of the N_t free 4-neighbours, else 0
Prior     : uniform, 1/42 for every free cell
Estimator : 'map'   -> most probable cell  argmax_x b(x)
            'bayes' -> cell with the least expected Manhattan error  argmin_s sum_x b(x)|s-x|
Error     : Manhattan distance between estimated and true cell

Run:  python hmm_robot_localization.py
"""
import csv
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROWS, COLS = 4, 16
DIRS = [(-1, 0), (1, 0), (0, 1), (0, -1)]          # N, S, E, W  (order of the 4 sensor bits)
DIR_NAMES = "NSEW"
BIT_WEIGHTS = np.array([8, 4, 2, 1])                # N S E W  ->  e = 8N + 4S + 2E + W
HAMMING = np.array([[bin(a ^ b).count("1") for b in range(16)] for a in range(16)])

# '#' = obstacle (22), '.' = free cell (42)
DEFAULT_MAZE = [
    "..#...##.#..###.",
    "#..#.#....#...#.",
    "##.....##.......",
    "....##.#..##.#..",
]
DEFAULT_EPS_LIST = (0.01, 0.02, 0.05, 0.10, 0.20)


def bits_str(e):
    return " ".join(str((e >> k) & 1) for k in (3, 2, 1, 0))


# ==========================================================================
# HMM model
# ==========================================================================
class MazeModel:
    """Hidden states, sensor signatures, transition matrix T and Manhattan distance matrix D."""

    def __init__(self, walls):
        self.walls = np.array(walls, dtype=bool)
        self.cells = [(r, c) for r in range(ROWS) for c in range(COLS) if not self.walls[r, c]]
        self.n = len(self.cells)
        self.index = {cell: i for i, cell in enumerate(self.cells)}
        self.sig = np.array([self._signature(r, c) for r, c in self.cells])
        self.T = np.zeros((self.n, self.n))
        self.n_free_nbrs = np.zeros(self.n, dtype=int)
        for i, (r, c) in enumerate(self.cells):
            nbrs = [self.index[(r + dr, c + dc)] for dr, dc in DIRS if not self.blocked(r + dr, c + dc)]
            self.n_free_nbrs[i] = len(nbrs)
            if nbrs:
                self.T[i, nbrs] = 1.0 / len(nbrs)          # uniform over free neighbours
            else:
                self.T[i, i] = 1.0                         # isolated cell: robot cannot move
        self.cumT = np.cumsum(self.T, axis=1)
        self.cumT[:, -1] = 1.0
        xy = np.array(self.cells)
        self.D = np.abs(xy[:, None, 0] - xy[None, :, 0]) + np.abs(xy[:, None, 1] - xy[None, :, 1])

    def blocked(self, r, c):
        return r < 0 or r >= ROWS or c < 0 or c >= COLS or bool(self.walls[r, c])

    def _signature(self, r, c):
        e = 0
        for dr, dc in DIRS:
            e = (e << 1) | int(self.blocked(r + dr, c + dc))
        return e

    def sensor_matrix(self, eps):
        """L[e, i] = P(e_t = e | x_t = i) = (1-eps)^(4-d) * eps^d   (16 x n)."""
        d = HAMMING[:, self.sig]
        return (1.0 - eps) ** (4 - d) * eps ** d

    def sensor_vector(self, i, eps):
        """The 16 x 1 probability vector P(e_t | x_t = i)."""
        return self.sensor_matrix(eps)[:, i]


def estimate(B, model, mode):
    """Estimated state index for each belief row of B (runs x n)."""
    B = np.atleast_2d(B)
    if mode == "bayes":
        return (B @ model.D).argmin(axis=1)       # minimises expected Manhattan error
    return B.argmax(axis=1)                       # MAP


def normalise(B, n):
    s = B.sum(axis=-1, keepdims=True)
    return np.where(s > 0, B / np.where(s > 0, s, 1.0), 1.0 / n)


def sample_next(model, x, rng):
    u = rng.random(np.shape(x))
    return np.minimum((model.cumT[x] < np.expand_dims(u, -1)).sum(-1), model.n - 1)


def sample_obs(model, x, eps, rng):
    flips = rng.random(np.shape(x) + (4,)) < eps
    return model.sig[x] ^ (flips.astype(int) @ BIT_WEIGHTS)


def run_monte_carlo(model, eps, steps, moves, runs, mode, rng, progress=None):
    """Vectorised Monte Carlo.  Returns errors (runs x steps)."""
    n = model.n
    Lm = model.sensor_matrix(eps)
    x = rng.integers(0, n, size=runs)                     # uniform start
    B = np.full((runs, n), 1.0 / n)                       # uniform prior
    errs = np.zeros((runs, steps))
    for t in range(steps):
        if t > 0:
            for _ in range(moves):
                x = sample_next(model, x, rng)
                B = B @ model.T                           # prediction step
        e = sample_obs(model, x, eps, rng)
        B = normalise(B * Lm[e], n)                       # correction step
        errs[:, t] = model.D[estimate(B, model, mode), x]
        if progress:
            progress(t + 1, steps)
    return errs


# ==========================================================================
# GUI
# ==========================================================================
BG = "#f4f6f9"
CELL = 46
X0, Y0 = 34, 26


class App:
    def __init__(self, root):
        self.root = root
        root.title("INTERACTIVE HMM ROBOT LOCALIZATION DASHBOARD")
        root.configure(bg=BG)
        self._style()
        self.walls = np.array([[ch == "#" for ch in row] for row in DEFAULT_MAZE])
        self.model = MazeModel(self.walls)
        self.rng = np.random.default_rng(2024)
        self.eps_var = tk.DoubleVar(value=0.05)
        self.steps_var = tk.IntVar(value=41)
        self.moves_var = tk.IntVar(value=1)
        self.runs_var = tk.IntVar(value=400)
        self.est_var = tk.StringVar(value="map")
        self.seed_var = tk.IntVar(value=2024)
        self.eps_list_var = tk.StringVar(value=", ".join(f"{e:.2f}" for e in DEFAULT_EPS_LIST))
        self.mc = {}                 # eps -> dict(mean, std, params)
        self.sens_keys = []
        self.auto_job = None
        self._build_ui()
        self.reset_trajectory()

    # ---------------------------------------------------------------- style
    def _style(self):
        st = ttk.Style()
        st.theme_use("clam")
        st.configure(".", background=BG, foreground="#1d2433")
        st.configure("TLabelframe", background=BG)
        st.configure("TLabelframe.Label", background=BG, font=("TkDefaultFont", 10, "bold"))
        st.configure("TButton", padding=5)
        st.configure("TNotebook", background=BG)
        st.configure("Treeview", rowheight=21, background="white", fieldbackground="white")
        st.configure("Treeview.Heading", font=("TkDefaultFont", 9, "bold"))

    # ------------------------------------------------------------------- UI
    def _build_ui(self):
        r = self.root
        tk.Label(r, text="INTERACTIVE HMM ROBOT LOCALIZATION DASHBOARD", bg=BG, fg="#12304f",
                 font=("TkDefaultFont", 17, "bold")).grid(row=0, column=0, columnspan=2, pady=(8, 4))
        # ---- control centre
        cc = ttk.LabelFrame(r, text=" Control Center ", padding=8)
        cc.grid(row=1, column=0, sticky="ns", padx=(10, 6), pady=4)
        ttk.Label(cc, text="Sensor noise \u03b5 (0 \u2013 0.5)").grid(row=0, column=0, sticky="w")
        ttk.Scale(cc, from_=0.0, to=0.5, variable=self.eps_var, length=200,
                  command=lambda _v: self._eps_changed()).grid(row=1, column=0, sticky="we")
        self.eps_lbl = ttk.Label(cc, text="\u03b5 = 0.050", font=("TkFixedFont", 10, "bold"))
        self.eps_lbl.grid(row=2, column=0, sticky="w", pady=(0, 6))

        def spin(row, text, var, lo, hi):
            ttk.Label(cc, text=text).grid(row=row, column=0, sticky="w")
            ttk.Spinbox(cc, from_=lo, to=hi, textvariable=var, width=8).grid(row=row + 1, column=0, sticky="w", pady=(0, 6))
        spin(3, "Steps T (observations)", self.steps_var, 1, 200)
        spin(5, "Moves per step", self.moves_var, 1, 10)
        spin(7, "Monte Carlo runs", self.runs_var, 1, 5000)
        spin(9, "Random seed", self.seed_var, 0, 99999)
        ttk.Label(cc, text="Estimator mode").grid(row=11, column=0, sticky="w")
        ttk.Combobox(cc, textvariable=self.est_var, values=["map", "bayes"], width=8,
                     state="readonly").grid(row=12, column=0, sticky="w", pady=(0, 6))
        ttk.Label(cc, text="\u03b5 list for noise comparison").grid(row=13, column=0, sticky="w")
        ttk.Entry(cc, textvariable=self.eps_list_var, width=26).grid(row=14, column=0, sticky="w", pady=(0, 8))
        for i, (txt, cmd) in enumerate([
                ("New Trajectory", self.reset_trajectory), ("Step", self.step),
                ("Auto Run \u25b6", self.toggle_auto), ("Run Monte Carlo (current \u03b5)", self.run_mc),
                ("Run Noise Sensitivity (all \u03b5)", self.run_sensitivity), ("Export CSV", self.export_csv),
                ("Default Maze", self.default_maze), ("Clear Results", self.clear_results)]):
            b = ttk.Button(cc, text=txt, command=cmd, width=28)
            b.grid(row=15 + i, column=0, pady=2)
            if txt.startswith("Auto"):
                self.auto_btn = b

        # ---- right side
        right = tk.Frame(r, bg=BG)
        right.grid(row=1, column=1, sticky="nsew", padx=(0, 10), pady=4)
        gf = ttk.LabelFrame(right, text=" Maze and belief  (click a cell to toggle wall / free) ", padding=4)
        gf.pack(fill="x")
        self.canvas = tk.Canvas(gf, width=X0 + COLS * CELL + 8, height=Y0 + ROWS * CELL + 8, bg="white",
                                highlightthickness=1, highlightbackground="#b8c0cc")
        self.canvas.pack(side="left")
        self.canvas.bind("<Button-1>", self.on_click)
        leg = tk.Frame(gf, bg="white")
        leg.pack(side="left", padx=8, anchor="n")
        for colour, text in [("#2b2f38", "Obstacle"), ("#9ec9ec", "Belief (darker = higher %)")]:
            row = tk.Frame(leg, bg="white")
            row.pack(anchor="w", pady=1)
            tk.Label(row, bg=colour, width=2, relief="solid", bd=1).pack(side="left")
            tk.Label(row, text=" " + text, bg="white", font=("TkDefaultFont", 9)).pack(side="left")
        for colour, text in [("#d62728", "\u25cf  True position"), ("#1a9850", "\u25a1  Estimated position")]:
            tk.Label(leg, text=text, fg=colour, bg="white", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.maze_info = tk.Label(leg, bg="white", fg="#444", justify="left", font=("TkDefaultFont", 9))
        self.maze_info.pack(anchor="w", pady=(8, 0))
        self.info = tk.Label(right, bg=BG, anchor="w", justify="left", font=("TkFixedFont", 10))
        self.info.pack(fill="x", pady=(4, 2))

        nb = ttk.Notebook(right)
        nb.pack(fill="both", expand=True)
        self.nb = nb
        # plots
        fr_plot = tk.Frame(nb, bg="white")
        nb.add(fr_plot, text="  Graphs  ")
        self.fig = Figure(figsize=(8.6, 3.8), dpi=100, facecolor="white")
        self.ax1 = self.fig.add_subplot(1, 2, 1)
        self.ax2 = self.fig.add_subplot(1, 2, 2)
        self.fig.subplots_adjust(left=0.065, right=0.99, bottom=0.14, top=0.89, wspace=0.2)
        self.fig_canvas = FigureCanvasTkAgg(self.fig, master=fr_plot)
        self.fig_canvas.get_tk_widget().pack(anchor="center", pady=2)   # fixed size: no resize feedback loop
        # data table
        fr_tab = tk.Frame(nb, bg="white")
        nb.add(fr_tab, text="  Data Table  ")
        self.tree = ttk.Treeview(fr_tab, show="headings", height=14)
        sb = ttk.Scrollbar(fr_tab, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        # sensor model
        fr_sen = tk.Frame(nb, bg="white")
        nb.add(fr_sen, text="  Sensor / Motion Model  ")
        self.sen_head = tk.Label(fr_sen, bg="white", anchor="w", justify="left", font=("TkFixedFont", 10))
        self.sen_head.pack(fill="x", padx=6, pady=4)
        self.sen_tree = ttk.Treeview(fr_sen, columns=("e", "d", "formula", "p"), show="headings", height=14)
        for col, txt, w in [("e", "e_t  (N S E W)", 110), ("d", "flipped bits d", 100),
                            ("formula", "(1-\u03b5)^(4-d) \u03b5^d", 160), ("p", "P(e_t | x_t)", 140)]:
            self.sen_tree.heading(col, text=txt)
            self.sen_tree.column(col, width=w, anchor="center")
        self.sen_tree.tag_configure("true", background="#d9f2d9")
        self.sen_tree.tag_configure("obs", background="#ffe3b3")
        self.sen_tree.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        # status bar
        sbar = tk.Frame(r, bg=BG)
        sbar.grid(row=2, column=0, columnspan=2, sticky="we", padx=10, pady=(0, 6))
        self.status = tk.Label(sbar, text="Ready.", bg=BG, anchor="w", font=("TkDefaultFont", 10))
        self.status.pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(sbar, length=240, mode="determinate")
        self.progress.pack(side="right")
        r.columnconfigure(1, weight=1)
        r.rowconfigure(1, weight=1)

    # ------------------------------------------------------------- helpers
    def eps(self):
        return float(min(max(self.eps_var.get(), 0.0), 0.5))

    def _eps_changed(self):
        self.eps_lbl.config(text=f"\u03b5 = {self.eps():.3f}")
        if hasattr(self, "ax1"):
            self.update_sensor_tab()
            self.draw_plots()

    def set_status(self, msg):
        self.status.config(text=msg)
        self.root.update_idletasks()

    def read_params(self):
        try:
            steps, moves, runs = int(self.steps_var.get()), int(self.moves_var.get()), int(self.runs_var.get())
            seed = int(self.seed_var.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Invalid input", "Steps, moves, runs and seed must be whole numbers.")
            return None
        if min(steps, moves, runs) < 1:
            messagebox.showerror("Invalid input", "Steps, moves per step and runs must be at least 1.")
            return None
        return steps, moves, runs, seed

    # --------------------------------------------------------- trajectory
    def reset_trajectory(self):
        self.stop_auto()
        self.t = 0
        self.true = int(self.rng.integers(0, self.model.n))
        self.belief = np.full(self.model.n, 1.0 / self.model.n)
        self.est = int(estimate(self.belief, self.model, self.est_var.get())[0])
        self.live_err = []
        self.last_obs = None
        self.draw_grid()
        self.update_info()
        self.update_sensor_tab()
        self.refresh_table()
        self.draw_plots()
        self.set_status("New trajectory: robot placed at a random free cell, belief reset to uniform 1/%d." % self.model.n)

    def step(self):
        p = self.read_params()
        if p is None:
            return False
        steps, moves, _runs, _seed = p
        if self.t >= steps:
            self.set_status(f"Trajectory finished ({steps} observations). Press 'New Trajectory'.")
            self.stop_auto()
            return False
        eps, m = self.eps(), self.model
        if self.t > 0:
            for _ in range(moves):
                self.true = int(sample_next(m, self.true, self.rng))
                self.belief = self.belief @ m.T
        e = int(sample_obs(m, self.true, eps, self.rng))
        self.belief = normalise(self.belief * m.sensor_matrix(eps)[e], m.n)
        self.est = int(estimate(self.belief, m, self.est_var.get())[0])
        self.t += 1
        self.last_obs = e
        self.live_err.append(int(m.D[self.est, self.true]))
        self.draw_grid()
        self.update_info()
        self.update_sensor_tab()
        self.refresh_table()
        self.draw_plots()
        return True

    def toggle_auto(self):
        if self.auto_job is not None:
            self.stop_auto()
        else:
            self.auto_btn.config(text="Pause \u23f8")
            self._auto_tick()

    def _auto_tick(self):
        if self.step():
            self.auto_job = self.root.after(250, self._auto_tick)
        else:
            self.stop_auto()

    def stop_auto(self):
        if self.auto_job is not None:
            self.root.after_cancel(self.auto_job)
            self.auto_job = None
        self.auto_btn.config(text="Auto Run \u25b6")

    # --------------------------------------------------------- maze editing
    def on_click(self, ev):
        c, r = (ev.x - X0) // CELL, (ev.y - Y0) // CELL
        if not (0 <= r < ROWS and 0 <= c < COLS) or ev.x < X0 or ev.y < Y0:
            return
        new = self.walls.copy()
        new[r, c] = not new[r, c]
        if (~new).sum() < 2:
            messagebox.showwarning("Maze", "At least two free cells are required.")
            return
        self.set_maze(new)
        self.set_status(f"Cell ({r}, {c}) toggled to {'obstacle' if self.walls[r, c] else 'free'}; "
                        "model rebuilt, results cleared.")

    def set_maze(self, walls):
        self.walls = np.array(walls, dtype=bool)
        self.model = MazeModel(self.walls)
        self.mc.clear()
        self.sens_keys = []
        self.reset_trajectory()

    def default_maze(self):
        self.set_maze(np.array([[ch == "#" for ch in row] for row in DEFAULT_MAZE]))
        self.set_status("Default 4 x 16 maze restored.")

    # --------------------------------------------------------- monte carlo
    def _progress(self, frac):
        self.progress["value"] = 100 * frac
        self.root.update_idletasks()

    def run_mc(self, eps=None):
        p = self.read_params()
        if p is None:
            return
        steps, moves, runs, seed = p
        eps = self.eps() if eps is None else eps
        rng = np.random.default_rng(seed)
        self.set_status(f"Monte Carlo: {runs} runs, eps={eps:.3f}, {steps} observations ...")
        errs = run_monte_carlo(self.model, eps, steps, moves, runs, self.est_var.get(), rng,
                               lambda a, b: self._progress(a / b))
        self.mc[round(eps, 4)] = {"mean": errs.mean(0), "std": errs.std(0),
                                  "params": (steps, moves, runs, self.est_var.get())}
        self._progress(0)
        self.set_status(f"Monte Carlo finished: eps={eps:.3f}, mean error {errs.mean(0)[0]:.2f} "
                        f"\u2192 {errs.mean(0)[-1]:.2f}.")
        self.refresh_table()
        self.draw_plots()

    def run_sensitivity(self):
        try:
            eps_list = [float(s) for s in self.eps_list_var.get().replace(";", ",").split(",") if s.strip()]
            assert eps_list and all(0 <= e <= 0.5 for e in eps_list)
        except (ValueError, AssertionError):
            messagebox.showerror("Invalid input", "\u03b5 list must be numbers between 0 and 0.5, e.g. 0.01, 0.05, 0.2")
            return
        p = self.read_params()
        if p is None:
            return
        steps, moves, runs, seed = p
        self.sens_keys = []
        for k, eps in enumerate(eps_list):
            rng = np.random.default_rng(seed + k)
            self.set_status(f"Noise sensitivity {k + 1}/{len(eps_list)}: eps={eps:.2f}, {runs} runs ...")
            errs = run_monte_carlo(self.model, eps, steps, moves, runs, self.est_var.get(), rng,
                                   lambda a, b, k=k: self._progress((k + a / b) / len(eps_list)))
            self.mc[round(eps, 4)] = {"mean": errs.mean(0), "std": errs.std(0),
                                      "params": (steps, moves, runs, self.est_var.get())}
            self.sens_keys.append(round(eps, 4))
        self._progress(0)
        self.set_status(f"Noise sensitivity finished for \u03b5 = {', '.join(f'{e:g}' for e in eps_list)}.")
        self.refresh_table()
        self.draw_plots()

    def clear_results(self):
        self.mc.clear()
        self.sens_keys = []
        self.refresh_table()
        self.draw_plots()
        self.set_status("Monte Carlo results cleared.")

    # ------------------------------------------------------------- drawing
    def draw_grid(self):
        cv, m = self.canvas, self.model
        cv.delete("all")
        for c in range(COLS):
            cv.create_text(X0 + c * CELL + CELL / 2, Y0 - 12, text=str(c), font=("TkDefaultFont", 10, "bold"))
        for r in range(ROWS):
            cv.create_text(X0 - 14, Y0 + r * CELL + CELL / 2, text=str(r), font=("TkDefaultFont", 10, "bold"))
        bmax = float(self.belief.max()) if self.belief.max() > 0 else 1.0
        for r in range(ROWS):
            for c in range(COLS):
                x1, y1 = X0 + c * CELL, Y0 + r * CELL
                if self.walls[r, c]:
                    cv.create_rectangle(x1, y1, x1 + CELL, y1 + CELL, fill="#2b2f38", outline="#888")
                    continue
                i = m.index[(r, c)]
                b = float(self.belief[i])
                k = (b / bmax) ** 0.6
                col = "#%02x%02x%02x" % (int(255 - k * (255 - 120)), int(255 - k * (255 - 175)), int(255 - k * (255 - 225)))
                cv.create_rectangle(x1, y1, x1 + CELL, y1 + CELL, fill=col, outline="#888")
                txt = f"{100 * b:.1f}" if b >= 0.0005 else ""
                cv.create_text(x1 + CELL / 2, y1 + CELL - 9, text=txt, font=("TkDefaultFont", 8))
        tr, tc = m.cells[self.true]
        cv.create_oval(X0 + tc * CELL + CELL / 2 - 9, Y0 + tr * CELL + 6, X0 + tc * CELL + CELL / 2 + 9, Y0 + tr * CELL + 24,
                       fill="#d62728", outline="#7a0f10", width=1)
        if self.t > 0:
            er, ec = m.cells[self.est]
            cv.create_rectangle(X0 + ec * CELL + 3, Y0 + er * CELL + 3, X0 + ec * CELL + CELL - 3,
                                Y0 + er * CELL + CELL - 3, outline="#1a9850", width=3)

    def update_info(self):
        m = self.model
        tr = m.cells[self.true]
        n_obs = int((self.walls).sum())
        self.maze_info.config(text=f"Obstacles: {n_obs}\nFree cells (states): {m.n}\nGrid: {ROWS} x {COLS}")
        if self.t == 0:
            self.info.config(text=f"Observation 0/{self.steps_var.get()}   true cell hidden from the filter, belief uniform "
                                  f"(1/{m.n} = {100 / m.n:.2f} %)\nPress 'Step' or 'Auto Run'.")
            return
        er = m.cells[self.est]
        self.info.config(text=(
            f"Observation {self.t}/{self.steps_var.get()}   true = {tr}   estimate ({self.est_var.get()}) = {er}   "
            f"Manhattan error = {self.live_err[-1]}\n"
            f"sensor reading e_t = {bits_str(self.last_obs)} (N S E W)   true signature = {bits_str(int(m.sig[self.true]))}   "
            f"flipped bits = {HAMMING[self.last_obs, m.sig[self.true]]}   max belief = {100 * self.belief.max():.1f} %"))

    def update_sensor_tab(self):
        m, eps = self.model, self.eps()
        i = self.true
        self.sen_head.config(text=(
            f"True state x_t = {m.cells[i]}   signature = {bits_str(int(m.sig[i]))} (N S E W)   \u03b5 = {eps:.3f}\n"
            f"Motion model: {m.n_free_nbrs[i]} free neighbour(s)  \u2192  each transition probability 1/{max(m.n_free_nbrs[i], 1)}"
            f" = {1 / max(m.n_free_nbrs[i], 1):.3f}, all others 0.   (green row = ideal reading, orange = last reading)"))
        self.sen_tree.delete(*self.sen_tree.get_children())
        vec = m.sensor_vector(i, eps)
        for e in range(16):
            d = int(HAMMING[e, m.sig[i]])
            tag = ("true",) if d == 0 else (("obs",) if e == self.last_obs else ())
            self.sen_tree.insert("", "end", values=(bits_str(e), d, f"(1-\u03b5)^{4 - d} \u03b5^{d}", f"{vec[e]:.6f}"), tags=tag)

    def refresh_table(self):
        steps = int(self.steps_var.get() or 1)
        cur = round(self.eps(), 4)
        cols = ["Obs", "Live error"]
        if cur in self.mc:
            cols += [f"MC mean (\u03b5={cur:g})", f"MC std (\u03b5={cur:g})"]
        extra = [k for k in self.sens_keys if k != cur or cur not in self.mc]
        cols += [f"mean \u03b5={k:g}" for k in extra]
        self.table_cols = cols
        self.tree.configure(columns=cols)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=110 if c != "Obs" else 60, anchor="center")
        self.tree.delete(*self.tree.get_children())
        n_rows = max([len(self.live_err)] + [len(v["mean"]) for v in self.mc.values()])
        self.table_rows = []
        for t in range(n_rows):
            row = [t + 1, self.live_err[t] if t < len(self.live_err) else ""]
            if cur in self.mc:
                mc = self.mc[cur]
                row += [f"{mc['mean'][t]:.4f}" if t < len(mc["mean"]) else "", f"{mc['std'][t]:.4f}" if t < len(mc["std"]) else ""]
            for k in extra:
                mc = self.mc[k]
                row.append(f"{mc['mean'][t]:.4f}" if t < len(mc["mean"]) else "")
            self.table_rows.append(row)
            self.tree.insert("", "end", values=row)

    def draw_plots(self):
        eps, cur = self.eps(), round(self.eps(), 4)
        a1, a2 = self.ax1, self.ax2
        a1.clear()
        a2.clear()
        # --- live run + Monte Carlo envelope
        if cur in self.mc:
            mc = self.mc[cur]
            x = np.arange(1, len(mc["mean"]) + 1)
            lo = np.maximum(mc["mean"] - mc["std"], 0)
            a1.fill_between(x, lo, mc["mean"] + mc["std"], color="#4c78a8", alpha=0.2, label="MC envelope (\u00b11 std)")
            a1.plot(x, mc["mean"], color="#1f4e8c", lw=2, label=f"MC average ({mc['params'][2]} runs)")
        if self.live_err:
            a1.plot(np.arange(1, len(self.live_err) + 1), self.live_err, color="#e8710a", marker="o", ms=4, lw=1.4,
                    label="Live run (current trajectory)")
        a1.set_xlim(0, max(int(self.steps_var.get() or 1), 2) + 1)
        a1.set_ylim(bottom=0)
        a1.set_title(f"Live run error and Monte Carlo average  (\u03b5 = {eps:g}, {self.est_var.get()})", fontsize=10)
        a1.set_xlabel("Number of observations")
        a1.set_ylabel("Localization error (Manhattan distance)")
        a1.grid(alpha=0.3)
        if a1.get_legend_handles_labels()[0]:
            a1.legend(fontsize=8)
        else:
            a1.text(0.5, 0.5, "Press 'Step' / 'Auto Run' or\n'Run Monte Carlo'", transform=a1.transAxes,
                    ha="center", va="center", color="#777")
        # --- noise sensitivity
        palette = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728", "#8c564b", "#17becf", "#7f7f7f"]
        for k, key in enumerate(self.sens_keys):
            mc = self.mc[key]
            a2.plot(np.arange(1, len(mc["mean"]) + 1), mc["mean"], color=palette[k % len(palette)], lw=2, label=f"\u03b5 = {key:g}")
        a2.set_title("Noise sensitivity: average error vs. observations", fontsize=10)
        a2.set_xlabel("Number of observations")
        a2.set_ylabel("Average localization error")
        a2.set_ylim(bottom=0)
        a2.grid(alpha=0.3)
        if self.sens_keys:
            a2.legend(fontsize=8, title=f"{self.mc[self.sens_keys[0]]['params'][2]} runs each", title_fontsize=8)
        else:
            a2.text(0.5, 0.5, "Press 'Run Noise Sensitivity'", transform=a2.transAxes, ha="center", va="center", color="#777")
        self.fig_canvas.draw_idle()

    # ---------------------------------------------------------------- CSV
    def export_csv(self, path=None):
        self.refresh_table()
        if not self.table_rows:
            messagebox.showinfo("Export CSV", "There is no data yet. Run a trajectory or a Monte Carlo experiment first.")
            return
        if path is None:
            path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")],
                                                initialfile="hmm_localization_results.csv")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(self.table_cols)
            w.writerows(self.table_rows)
        self.set_status(f"Saved {len(self.table_rows)} rows to {path}")


def main():
    root = tk.Tk()
    root.geometry("1350x900+0+0")
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
