"""
Part (c): MLP classification for quadcopter flight-mode recognition
Interactive dashboard (Tkinter + Matplotlib), NumPy-only MLP (float32, Adam, early stopping).

Requires: numpy, matplotlib, scikit-learn  (pandas only if you use "Load CSV")
Run:      python mlp_playground.py

Efficiency notes
- MLP is hand-written in NumPy float32 (no torch needed); forward/backward fully vectorised.
- Training runs in a background thread, so the GUI never freezes.
- Flights are generated once, split once by flight_id, standardised with TRAIN stats only.
- Test set is evaluated once per model, after training; selection uses validation loss only.
"""
import threading, queue, traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve, accuracy_score)

FEATS = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
BG, PANEL, FG, ACC, GRID = "#1b1d26", "#252837", "#e6e8ef", "#4cc9f0", "#3a3e52"
COLS = ["#4cc9f0", "#f72585", "#b5e48c", "#ffd166", "#c77dff", "#ff9f1c", "#90e0ef"]
matplotlib.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID, "axes.labelcolor": FG,
    "text.color": FG, "xtick.color": FG, "ytick.color": FG, "grid.color": GRID, "grid.alpha": .6,
    "legend.facecolor": PANEL, "legend.edgecolor": GRID, "axes.titlesize": 10, "font.size": 9})


# ------------------------------------------------------------------ data
def make_data(seed=0, noise=1.0, n_flights=50, T=120, dt=0.1):
    """50 flights x T samples. Modes: straight 50%, left 25%, right 25% (label 1 = any turn).
    Turns have r ~ +/-0.1 rad/s, so the turn class sits on BOTH sides of the straight region."""
    rng = np.random.default_rng(seed)
    X, Y, F = [], [], []
    sc = np.array([.05, .05, .05, .05, .05, .05, .03, .03, .03, .01, .01, .02])
    for f in range(n_flights):
        ns = rng.integers(3, 6)
        cuts = np.sort(rng.choice(np.arange(10, T - 10), ns - 1, replace=False))
        seg = np.searchsorted(cuts, np.arange(T), side="right")
        mode = rng.choice([0, 1, 2], ns, p=[.5, .25, .25])[seg]
        sgn = np.select([mode == 1, mode == 2], [1., -1.], 0.)
        # overlapping classes: weak turns (|r| down to .04), noisy straight flight, and yaw-rate lag at mode
        # changes (samples during a transition keep the new label but still look like the old mode)
        rt = sgn * rng.uniform(.04, .13, T) + rng.normal(0, .03, T)
        k = np.exp(-np.arange(12) / 4.); k /= k.sum()
        r = np.convolve(np.r_[np.full(11, rt[0]), rt], k, "valid")
        phi = 0.15 * sgn + rng.normal(0, .45, T)
        psi = rng.uniform(-np.pi, np.pi) + np.cumsum(r) * dt
        v = 2 + .2 * rng.standard_normal(T)
        vx, vy = v * np.cos(psi), v * np.sin(psi)
        x, y_ = np.cumsum(vx) * dt, np.cumsum(vy) * dt
        z = 10 + np.cumsum(rng.normal(0, .02, T))
        M = np.c_[x, y_, z, vx, vy, rng.normal(0, .1, T), phi, rng.normal(0, .1, T), psi,
                  rng.normal(0, .2, T), rng.normal(0, .2, T), r]
        M += noise * sc * rng.standard_normal(M.shape)
        X.append(M); Y.append(mode > 0); F.append(np.full(T, f))
    return np.vstack(X).astype(np.float32), np.concatenate(Y).astype(np.int8), np.concatenate(F)


def load_csv(path):
    import pandas as pd
    d = pd.read_csv(path)
    return d[FEATS].to_numpy(np.float32), d["label"].to_numpy(np.int8), d["flight_id"].to_numpy()


def build(cfg, raw):
    """Flight-level split + train-only standardisation (zero std -> scale 1)."""
    X, y, fid = raw
    ids = np.unique(fid)
    np.random.default_rng(cfg["seed"]).shuffle(ids)
    n = len(ids); ntr, nva = int(.7 * n), int(.15 * n)
    sp = {"tr": ids[:ntr], "va": ids[ntr:ntr + nva], "te": ids[ntr + nva:]}
    m = {k: np.isin(fid, v) for k, v in sp.items()}
    def std(A):
        mu, sd = A[m["tr"]].mean(0), A[m["tr"]].std(0)
        sd[sd == 0] = 1
        return mu, sd, {k: ((A[m[k]] - mu) / sd).astype(np.float32) for k in m}
    mu, sd, Xs = std(X)
    Xa = np.c_[X, np.abs(X[:, 11])]                      # optional |r| extension
    _, _, Xsa = std(Xa)
    return dict(ids=sp, mu=mu, sd=sd, Xs=Xs, Xsa=Xsa, y={k: y[m[k]] for k in m}, raw=X, m=m)


# ------------------------------------------------------------------ MLP (NumPy, Adam)
def bce(z, y):                                            # numerically stable logits-BCE
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


class MLP:
    def __init__(s, sizes, seed, wd, lr):
        rng = np.random.default_rng(seed)
        s.W = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
        s.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        s.mW = [np.zeros_like(w) for w in s.W]; s.vW = [np.zeros_like(w) for w in s.W]
        s.mb = [np.zeros_like(b) for b in s.b]; s.vb = [np.zeros_like(b) for b in s.b]
        s.wd, s.lr, s.t = wd, lr, 0

    def logits(s, X, cache=None):
        h = X
        for i, (W, b) in enumerate(zip(s.W, s.b)):
            if cache is not None: cache.append(h)
            h = h @ W + b
            if i < len(s.W) - 1: h = np.maximum(h, 0)     # ReLU on every hidden layer
        return h[:, 0]

    @staticmethod
    def _adam(p, m, v, g, lr, t, b1=.9, b2=.999, eps=1e-8):
        m *= b1; m += (1 - b1) * g
        v *= b2; v += (1 - b2) * g * g
        p -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)

    def step(s, X, y):
        c = []; z = s.logits(X, c)
        g = ((1 / (1 + np.exp(-z))) - y)[:, None].astype(np.float32) / len(y)
        s.t += 1
        for i in reversed(range(len(s.W))):
            gW = c[i].T @ g + s.wd * s.W[i]               # L2 / weight decay on weights
            gb = g.sum(0)
            if i > 0: g = (g @ s.W[i].T) * (c[i] > 0)
            s._adam(s.W[i], s.mW[i], s.vW[i], gW, s.lr, s.t)
            s._adam(s.b[i], s.mb[i], s.vb[i], gb, s.lr, s.t)

    def get(s): return [w.copy() for w in s.W], [b.copy() for b in s.b]
    def set(s, p): s.W, s.b = [w.copy() for w in p[0]], [b.copy() for b in p[1]]


def train_mlp(hl, D, cfg, seed, cb):
    net = MLP([12] + hl + [1], seed, cfg["wd"], cfg["lr"])
    Xtr, Xva = D["Xs"]["tr"], D["Xs"]["va"]
    ytr, yva = D["y"]["tr"].astype(np.float32), D["y"]["va"].astype(np.float32)
    rng = np.random.default_rng(seed); n = len(ytr); bs = min(cfg["bs"], n)
    sh = float(np.log(cfg["thr"] / (1 - cfg["thr"])))
    tr, va, ta, vaa, best, bad = [], [], [], [], (np.inf, 0, None), 0
    for ep in range(1, cfg["epochs"] + 1):
        p = rng.permutation(n)
        for i in range(0, n, bs):
            j = p[i:i + bs]; net.step(Xtr[j], ytr[j])
        ztr, zva = net.logits(Xtr), net.logits(Xva)
        tr.append(bce(ztr, ytr)); va.append(bce(zva, yva))
        ta.append(float(np.mean((ztr >= sh) == ytr))); vaa.append(float(np.mean((zva >= sh) == yva)))
        if va[-1] < best[0] - 1e-9: best, bad = (va[-1], ep, net.get()), 0
        else: bad += 1
        cb(ep)
        if bad >= cfg["pat"]: break
    net.set(best[2])                                       # restore best-validation checkpoint
    return net, dict(tr=tr, va=va, tra=ta, vaa=vaa, best=best[1], best_val=best[0], ran=len(tr))


def metrics(y, s, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return dict(acc=accuracy_score(y, pred), p=p, r=r, f=f, auc=roc_auc_score(y, s),
                cm=confusion_matrix(y, pred, labels=[0, 1]))


def run_all(cfg, raw, put):
    D = build(cfg, raw)
    # architectures: uniform-width stacks for each requested depth (+ optional custom per-layer sizes)
    models = [(f"MLP-{h}", [cfg["width"]] * h) for h in cfg["depths"]]
    if cfg["custom"]: models.append((f"Custom{list(cfg['custom'])}".replace(" ", ""), list(cfg["custom"])))
    cname = models[-1][0] if cfg["custom"] else None
    total = len(models); res = {}
    shift = float(np.log(cfg["thr"] / (1 - cfg["thr"])))   # prob >= thr  <=>  logit >= shift

    def add(name, f, sh, Xs, hist=None):
        o = dict(f=f, hist=hist, aug=Xs is D["Xsa"])
        for k in ("va", "te"):
            sc = f(Xs[k]); o[k] = metrics(D["y"][k], sc, sc >= sh)
        o["roc"] = roc_curve(D["y"]["te"], f(Xs["te"]))[:2]
        res[name] = o

    Xs, ytr = D["Xs"], D["y"]["tr"]
    lr = LogisticRegression(max_iter=3000).fit(Xs["tr"], ytr)
    add("LogReg (a)", lr.decision_function, shift, Xs)
    sv = LinearSVC(C=1.0, max_iter=50000).fit(Xs["tr"], ytr)
    add("Linear SVM (b)", sv.decision_function, 0.0, Xs)
    for i, (name, hl) in enumerate(models):
        put(("prog", i / total, f"Training {name} ..."))
        net, hist = train_mlp(hl, D, cfg, cfg["seed"] + i,
                              lambda ep, i=i, name=name: put(("prog", (i + ep / cfg["epochs"]) / total, f"{name}  epoch {ep}")))
        add(name, net.logits, shift, Xs, hist)
    if cfg["ext"]:
        m = LogisticRegression(max_iter=3000).fit(D["Xsa"]["tr"], ytr)
        add("LogReg + |r|", m.decision_function, shift, D["Xsa"])
    cand = [n for n, hl in models if hl]
    sel = min(cand, key=lambda n: res[n]["hist"]["best_val"])
    return dict(res=res, D=D, sel=sel, cfg=cfg, shift=shift, cname=cname)


# ------------------------------------------------------------------ GUI
class App:
    PARAMS = [("Seed", "seed", 42, int), ("Noise x", "noise", 1.0, float), ("Hidden width", "width", 16, int),
              ("Learning rate", "lr", 1e-3, float), ("Weight decay", "wd", 1e-4, float),
              ("Batch size", "bs", 64, int), ("Max epochs", "epochs", 300, int),
              ("Patience", "pat", 20, int), ("Threshold", "thr", 0.5, float)]

    def __init__(s, root):
        s.root, s.q, s.out, s.csv = root, queue.Queue(), None, None
        root.title("MLP Flight-Mode Recognition - Part (c)"); root.geometry("1380x860"); root.configure(bg=BG)
        st = ttk.Style(); st.theme_use("clam")
        st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL, bordercolor=GRID)
        st.configure("TNotebook", background=BG); st.configure("TNotebook.Tab", background=PANEL, foreground=FG, padding=(10, 4))
        st.map("TNotebook.Tab", background=[("selected", ACC)], foreground=[("selected", "#000")])
        st.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG, rowheight=24)
        st.configure("Treeview.Heading", background=GRID, foreground=FG)
        st.configure("TButton", background=GRID, foreground=FG); st.map("TButton", background=[("active", ACC)])
        st.configure("TCheckbutton", background=BG, foreground=FG); st.configure("TEntry", insertcolor=FG)

        side = ttk.Frame(root, padding=10); side.pack(side="left", fill="y")
        ttk.Label(side, text="Hyper-parameters", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
        s.v = {}
        for lab, key, dflt, _ in s.PARAMS:
            r = ttk.Frame(side); r.pack(fill="x", pady=1)
            ttk.Label(r, text=lab, width=14).pack(side="left")
            s.v[key] = tk.StringVar(value=str(dflt)); ttk.Entry(r, textvariable=s.v[key], width=9).pack(side="right")
        s.ext = tk.BooleanVar(value=True)
        for lab, key, dflt in (("Depths to compare (hidden layers)", "depths", "0,1,2,3"),
                               ("Custom model: neurons per layer", "custom", "")):
            ttk.Label(side, text=lab).pack(anchor="w", pady=(8, 0))
            s.v[key] = tk.StringVar(value=dflt); ttk.Entry(side, textvariable=s.v[key]).pack(fill="x")
        ttk.Label(side, text="e.g. depths 0,1,2,3   custom 32,16,8", foreground="#9aa0b8").pack(anchor="w")
        ttk.Checkbutton(side, text="LogReg + |r| extension", variable=s.ext).pack(anchor="w", pady=(6, 0))
        s.btn = ttk.Button(side, text="Generate data + Train all", command=s.start); s.btn.pack(fill="x", pady=(12, 3))
        ttk.Button(side, text="Load CSV (optional)", command=s.pick_csv).pack(fill="x")
        s.pb = ttk.Progressbar(side, maximum=1.0); s.pb.pack(fill="x", pady=(12, 3))
        s.status = ttk.Label(side, text="Ready.", wraplength=190); s.status.pack(anchor="w")
        ttk.Label(side, text="Split: 70/15/15 by flight_id\nScaler: train-only\nOptimiser: Adam, ReLU, BCE-logits\nEarly stop on val loss",
                  foreground="#9aa0b8", justify="left").pack(anchor="w", pady=14)

        s.nb = ttk.Notebook(root); s.nb.pack(side="right", fill="both", expand=True, padx=6, pady=6)
        s.tabs = {}
        for key, title in [("res", "Results"), ("f1", "Fig 1  Learning curves"), ("f2", "Fig 2  Validation"),
                           ("f3", "Fig 3  Confusion (test)"), ("f4", "Fig 4  Test metrics + ROC"),
                           ("f5", "Fig 5  Decision slice"), ("f6", "Fig 6  Accuracy curves"), ("dat", "Data")]:
            fr = ttk.Frame(s.nb); s.nb.add(fr, text=title); s.tabs[key] = fr
        r = s.tabs["res"]
        s.tree = ttk.Treeview(r, show="headings", height=14); s.tree.pack(fill="x", padx=6, pady=6)
        s.txt = tk.Text(r, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", font=("Consolas", 10), wrap="word")
        s.txt.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        s.fig, s.cv = {}, {}
        for k in ("f1", "f2", "f3", "f4", "f5", "f6", "dat"):
            s.fig[k], s.cv[k] = s.add_fig(s.tabs[k])
        bar = ttk.Frame(s.tabs["f5"]); bar.pack(side="top", fill="x", before=s.cv["f5"].get_tk_widget())
        ttk.Label(bar, text="Model:").pack(side="left", padx=6)
        s.cmb = ttk.Combobox(bar, state="readonly", width=18); s.cmb.pack(side="left")
        s.ov = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Overlay test samples", variable=s.ov, command=s.draw_slice).pack(side="left", padx=10)
        s.cmb.bind("<<ComboboxSelected>>", s.draw_slice)
        bar6 = ttk.Frame(s.tabs["f6"]); bar6.pack(side="top", fill="x", before=s.cv["f6"].get_tk_widget())
        ttk.Label(bar6, text="MLP:").pack(side="left", padx=6)
        s.cmb6 = ttk.Combobox(bar6, state="readonly", width=18); s.cmb6.pack(side="left")
        s.cmb6.bind("<<ComboboxSelected>>", s.draw_acc)
        root.after(60, s.poll)

    def add_fig(s, parent):
        fig = Figure(figsize=(9, 5), dpi=100, layout="constrained")
        cv = FigureCanvasTkAgg(fig, master=parent)
        NavigationToolbar2Tk(cv, parent).update()
        cv.get_tk_widget().pack(fill="both", expand=True)
        return fig, cv

    # ---- run control
    def pick_csv(s):
        p = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if p:
            try: s.csv = load_csv(p); s.status.config(text=f"Loaded {p.split('/')[-1]} ({len(s.csv[1])} rows)")
            except Exception as e: messagebox.showerror("CSV", f"Need columns {FEATS}+label+flight_id\n{e}")

    def start(s):
        try:
            cfg = {k: t(s.v[k].get()) for _, k, _, t in s.PARAMS}
            ints = lambda t: [int(x) for x in t.replace(" ", "").split(",") if x]
            cfg["depths"] = sorted(set(ints(s.v["depths"].get()))); cfg["custom"] = ints(s.v["custom"].get())
            assert cfg["width"] > 0 and all(d >= 0 for d in cfg["depths"]) and all(w > 0 for w in cfg["custom"])
            assert any(d > 0 for d in cfg["depths"]) or cfg["custom"]
        except (ValueError, AssertionError):
            return messagebox.showerror("Input", "Check fields: depths like 0,1,2; custom like 32,16; need at least one model with a hidden layer.")
        cfg["ext"] = s.ext.get(); s.btn.state(["disabled"])
        def work():
            try:
                raw = s.csv or make_data(cfg["seed"], cfg["noise"])
                s.q.put(("done", run_all(cfg, raw, s.q.put)))
            except Exception: s.q.put(("err", traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def poll(s):
        try:
            while True:
                k, *a = s.q.get_nowait(); v = a if k == "prog" else a[0]
                if k == "prog": s.pb["value"], s.status["text"] = v[0], v[1]
                elif k == "done": s.out = v; s.btn.state(["!disabled"]); s.pb["value"] = 1; s.status["text"] = "Done."; s.refresh()
                elif k == "err": s.btn.state(["!disabled"]); messagebox.showerror("Error", v)
        except queue.Empty: pass
        s.root.after(60, s.poll)

    # ---- drawing
    @staticmethod
    def bars(ax, names, series, ylim=(0, 1.05)):
        w = .8 / len(names)
        for i, n in enumerate(names):
            ax.bar(np.arange(len(series)) + i * w, [v[i] for v in series.values()], w, label=n, color=COLS[i % 7])
        ax.set_xticks(np.arange(len(series)) + .4 - w / 2); ax.set_xticklabels(list(series)); ax.set_ylim(*ylim)
        ax.grid(axis="y"); ax.legend(fontsize=7, ncol=2)

    def refresh(s):
        R, D = s.out["res"], s.out["D"]; names = list(R); sel = s.out["sel"]
        # table
        t = s.tree; t["columns"] = ["m"] + names
        for c in t["columns"]: t.heading(c, text=(c + (" *" if c == sel else "")) if c != "m" else "Metric"); t.column(c, width=150 if c == "m" else 118, anchor="center")
        t.delete(*t.get_children())
        f3 = lambda m, k: " / ".join(f"{x:.3f}" for x in (m["p"][k], m["r"][k], m["f"][k]))
        rows = [("Test accuracy", lambda n: f"{R[n]['te']['acc']:.3f}"),
                ("STRAIGHT P/R/F1", lambda n: f3(R[n]["te"], 0)), ("GENTLE TURN P/R/F1", lambda n: f3(R[n]["te"], 1)),
                ("Test ROC-AUC", lambda n: f"{R[n]['te']['auc']:.3f}"),
                ("Val accuracy", lambda n: f"{R[n]['va']['acc']:.3f}"), ("Val F1 (turn)", lambda n: f"{R[n]['va']['f'][1]:.3f}"),
                ("Val ROC-AUC", lambda n: f"{R[n]['va']['auc']:.3f}"),
                ("Best val loss", lambda n: f"{R[n]['hist']['best_val']:.4f}" if R[n]["hist"] else "-"),
                ("Best epoch / ran", lambda n: f"{R[n]['hist']['best']} / {R[n]['hist']['ran']}" if R[n]["hist"] else "-")]
        for lab, fn in rows: t.insert("", "end", values=[lab] + [fn(n) for n in names])
        s.report()
        s.draw_curves(); s.draw_val(); s.draw_cm(); s.draw_test(); s.draw_data()
        mods = [n for n in names if not R[n]["aug"]]
        s.cmb["values"] = mods; s.cmb.set(sel); s.draw_slice()
        ms = [n for n in names if R[n]["hist"]]
        s.cmb6["values"] = ms; s.cmb6.set(s.out["cname"] or sel); s.draw_acc()
        if s.out["cname"]:
            c = R[s.out["cname"]]; s.status["text"] = f"Done. {s.out['cname']}: val acc {c['va']['acc']:.3f}, test acc {c['te']['acc']:.3f}"

    def report(s):
        o, R, D, cfg = s.out, s.out["res"], s.out["D"], s.out["cfg"]
        ids = D["ids"]; ok = not (set(ids["tr"]) & set(ids["va"]) or set(ids["tr"]) & set(ids["te"]) or set(ids["va"]) & set(ids["te"]))
        se = R[o["sel"]]["te"]; low = int(np.argmin(se["r"]))
        L = [f"Seed {cfg['seed']} | noise x{cfg['noise']} | flights tr/va/te = {len(ids['tr'])}/{len(ids['va'])}/{len(ids['te'])} | "
             f"flight IDs disjoint: {ok}",
             f"Config: depths {cfg['depths']}, width {cfg['width']}, custom {cfg['custom'] or '-'}, ReLU, Adam lr {cfg['lr']}, wd {cfg['wd']}, batch {cfg['bs']}, max {cfg['epochs']} ep, "
             f"patience {cfg['pat']}, threshold {cfg['thr']}, seeds {cfg['seed']}+depth",
             f"Selected depth (lowest val loss, excl. control): {o['sel']}   (* in table)",
             (f"Control check: MLP-0 test acc {R['MLP-0']['te']['acc']:.3f} vs LogReg {R['LogReg (a)']['te']['acc']:.3f}" if "MLP-0" in R
              else "Control check: include depth 0 to verify the logistic-regression equivalence"),
             f"{o['sel']}: lower-recall class = {['STRAIGHT', 'GENTLE TURN'][low]} (recall {se['r'][low]:.3f}); "
             f"confusion (rows true, cols pred; TURN=1) = {se['cm'].tolist()}",
             "Linear models: expected ~chance, since turns lie on both sides of the straight band in (phi, r).",
             "Training loss alone cannot pick the model: compare best val loss above; test is read once."]
        if o["cname"]:
            c = R[o["cname"]]; L.append(f"Custom model {o['cname']} ({len(cfg['custom'])} hidden layer(s)): val acc {c['va']['acc']:.3f}, "
                                        f"test acc {c['te']['acc']:.3f}, test AUC {c['te']['auc']:.3f}, best epoch {c['hist']['best']}")
        if "LogReg + |r|" in R: L.append(f"Extension: LogReg + |r| test acc {R['LogReg + |r|']['te']['acc']:.3f}, AUC {R['LogReg + |r|']['te']['auc']:.3f}")
        s.txt.delete("1.0", "end"); s.txt.insert("end", "\n".join(L))

    def draw_curves(s):
        f = s.fig["f1"]; f.clear(); R = s.out["res"]; ms = [n for n in R if R[n]["hist"]]
        nc = min(3, len(ms)); nr = -(-len(ms) // nc); axs = np.atleast_1d(f.subplots(nr, nc, squeeze=False)).ravel()
        for ax, n in zip(axs, ms):
            h = R[n]["hist"]; e = np.arange(1, h["ran"] + 1)
            ax.plot(e, h["tr"], color=COLS[0], label="train"); ax.plot(e, h["va"], color=COLS[1], label="validation")
            ax.axvline(h["best"], ls="--", color=COLS[3]); ax.plot(h["best"], h["best_val"], "o", color=COLS[3], label=f"best ep {h['best']}")
            ax.set_title(n + (" (selected)" if n == s.out["sel"] else "")); ax.set_xlabel("epoch"); ax.set_ylabel("BCE"); ax.grid(); ax.legend(fontsize=7)
        for ax in axs[len(ms):]: ax.axis("off")
        s.cv["f1"].draw_idle()

    def draw_val(s):
        f = s.fig["f2"]; f.clear(); R = s.out["res"]; n = list(R); ax = f.subplots()
        s.bars(ax, n, {"Accuracy": [R[k]["va"]["acc"] for k in n], "F1 (TURN)": [R[k]["va"]["f"][1] for k in n],
                       "ROC-AUC": [R[k]["va"]["auc"] for k in n]})
        ax.set_title("Validation comparison (depth chosen by validation loss, not test)"); s.cv["f2"].draw_idle()

    def draw_cm(s):
        f = s.fig["f3"]; f.clear(); R = s.out["res"]; n = list(R)
        nr = -(-len(n) // 4); axs = np.atleast_1d(f.subplots(nr, 4, squeeze=False)).ravel()
        for ax, k in zip(axs, n):
            cm = R[k]["te"]["cm"]; ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2): ax.text(j, i, cm[i, j], ha="center", va="center", color="#fff" if cm[i, j] > cm.max() / 2 else "#000", fontsize=12)
            ax.set_xticks([0, 1], ["STRAIGHT", "TURN"]); ax.set_yticks([0, 1], ["STRAIGHT", "TURN"])
            ax.set_title(f"{k}  acc {R[k]['te']['acc']:.2f}", fontsize=9); ax.set_xlabel("predicted"); ax.set_ylabel("true")
        for ax in axs[len(n):]: ax.axis("off")
        f.suptitle("Test confusion matrices  (GENTLE TURN = 1; rows = true, cols = predicted)"); s.cv["f3"].draw_idle()

    def draw_test(s):
        f = s.fig["f4"]; f.clear(); R = s.out["res"]; n = list(R)
        a1, a2 = f.subplots(1, 2, gridspec_kw={"width_ratios": [2, 1]})
        g = lambda k, fn: fn(R[k]["te"])
        s.bars(a1, n, {"Acc": [g(k, lambda m: m["acc"]) for k in n], "P0": [g(k, lambda m: m["p"][0]) for k in n],
                       "R0": [g(k, lambda m: m["r"][0]) for k in n], "F0": [g(k, lambda m: m["f"][0]) for k in n],
                       "P1": [g(k, lambda m: m["p"][1]) for k in n], "R1": [g(k, lambda m: m["r"][1]) for k in n],
                       "F1": [g(k, lambda m: m["f"][1]) for k in n], "AUC": [g(k, lambda m: m["auc"]) for k in n]})
        a1.set_title("Test metrics (0 = STRAIGHT, 1 = GENTLE TURN)")
        for i, k in enumerate(n): a2.plot(*R[k]["roc"], color=COLS[i % 7], label=f"{k} ({R[k]['te']['auc']:.2f})")
        a2.plot([0, 1], [0, 1], ":", color="#888"); a2.set_xlabel("FPR"); a2.set_ylabel("TPR"); a2.set_title("Test ROC"); a2.grid(); a2.legend(fontsize=7)
        s.cv["f4"].draw_idle()

    def draw_slice(s, *_):
        if not s.out: return
        D, R = s.out["D"], s.out["res"]; fn = R[s.cmb.get()]["f"]
        f = s.fig["f5"]; f.clear(); ax = f.subplots()
        ph, rr = D["raw"][:, 6], D["raw"][:, 11]
        gp = np.linspace(ph.min() * 1.1, ph.max() * 1.1, 200); gr = np.linspace(rr.min() * 1.2, rr.max() * 1.2, 200)
        P, Rm = np.meshgrid(gp, gr)
        Z = np.zeros((P.size, 12), np.float32)                 # other 10 inputs at training mean (standardised 0)
        Z[:, 6] = (P.ravel() - D["mu"][6]) / D["sd"][6]; Z[:, 11] = (Rm.ravel() - D["mu"][11]) / D["sd"][11]
        p = (1 / (1 + np.exp(-fn(Z)))).reshape(P.shape)
        im = ax.pcolormesh(P, Rm, p, cmap="coolwarm", vmin=0, vmax=1, shading="auto")
        ax.contour(P, Rm, p, [.5], colors="white", linewidths=1.5)
        if s.ov.get():
            Xt, yt = D["raw"][D["m"]["te"]], D["y"]["te"]; i = np.random.default_rng(0).permutation(len(yt))[:700]
            ax.scatter(Xt[i, 6], Xt[i, 11], c=np.where(yt[i] == 1, COLS[3], COLS[0]), s=6, edgecolor="none", alpha=.8)
        f.colorbar(im, ax=ax, label="P(GENTLE TURN)")
        ax.set_xlabel("phi (rad)"); ax.set_ylabel("r (rad/s)")
        ax.set_title(f"{s.cmb.get()}: 2-feature slice of the 12-D model (others at train mean). Yellow = TURN, cyan = STRAIGHT")
        s.cv["f5"].draw_idle()

    def draw_acc(s, *_):
        if not s.out: return
        n = s.cmb6.get(); R = s.out["res"]; h = R[n]["hist"]; e = np.arange(1, h["ran"] + 1)
        f = s.fig["f6"]; f.clear(); a1, a2 = f.subplots(1, 2)
        a1.plot(e, h["tra"], color=COLS[0], label="train"); a1.plot(e, h["vaa"], color=COLS[1], label="validation")
        a1.axvline(h["best"], ls="--", color=COLS[3], label=f"best-val-loss epoch {h['best']}")
        a1.set_ylim(0, 1.02); a1.set_xlabel("epoch"); a1.set_ylabel("accuracy"); a1.grid(); a1.legend(fontsize=7, loc="lower right")
        a1.set_title(f"{n}: accuracy vs epoch (test acc at best epoch = {R[n]['te']['acc']:.3f})")
        a2.plot(e, h["tr"], color=COLS[0], label="train"); a2.plot(e, h["va"], color=COLS[1], label="validation")
        a2.axvline(h["best"], ls="--", color=COLS[3]); a2.set_xlabel("epoch"); a2.set_ylabel("BCE loss"); a2.grid(); a2.legend(fontsize=7)
        a2.set_title(f"{n}: loss vs epoch"); s.cv["f6"].draw_idle()

    def draw_data(s):
        D = s.out["D"]; f = s.fig["dat"]; f.clear(); a1, a2 = f.subplots(1, 2)
        X, y = D["raw"][D["m"]["tr"]], D["y"]["tr"]; i = np.random.default_rng(1).permutation(len(y))[:2500]
        for c, lab, col in ((0, "STRAIGHT", COLS[0]), (1, "GENTLE TURN", COLS[3])):
            k = i[y[i] == c]; a1.scatter(X[k, 6], X[k, 11], s=5, c=col, label=lab, alpha=.7, edgecolor="none")
        a1.set_xlabel("phi (rad)"); a1.set_ylabel("r (rad/s)"); a1.set_title("Training data: no single line separates the classes"); a1.legend(); a1.grid()
        cnt = {k: (len(D["ids"][k]), int(D["m"][k].sum())) for k in ("tr", "va", "te")}
        a2.bar(["train", "val", "test"], [cnt[k][1] for k in cnt], color=COLS[:3])
        for j, k in enumerate(cnt): a2.text(j, cnt[k][1], f"{cnt[k][0]} flights", ha="center", va="bottom")
        a2.set_title("Rows per split (flight-level split)"); a2.grid(axis="y"); s.cv["dat"].draw_idle()


if __name__ == "__main__":
    root = tk.Tk(); App(root); root.mainloop()
