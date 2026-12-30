"""
INTERACTIVE A* AND D* LITE DASHBOARD
Course : Intelligent Systems (Lab)
Task   : Implementation of A* and D* Lite on a 10x10 grid with random obstacles

Assumptions
-----------
* 10x10 grid, cell = (row, col); Start = (0, 0), Goal = (9, 9)
* 25-30 % of the cells are obstacles (random, but a path is guaranteed to exist)
* 4-connected movement (up, down, left, right), uniform step cost = 1
* Heuristic: Manhattan distance (admissible and consistent for this movement model)
* A* and D* Lite both work on exactly the same grid
* A* re-plans from scratch when the map changes; D* Lite repairs its old plan

Run:  python astar_dstar_dashboard.py [--seed 19]
"""
import argparse
import heapq
import math
import random
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from matplotlib.widgets import Button

N = 10
INF = math.inf
START = (0, 0)
GOAL = (N - 1, N - 1)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


# --------------------------------------------------------------------------
# Grid helpers
# --------------------------------------------------------------------------
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def neighbors(cell):
    r, c = cell
    for dr, dc in MOVES:
        nr, nc = r + dr, c + dc
        if 0 <= nr < N and 0 <= nc < N:
            yield (nr, nc)


def reachable(grid, start, goal):
    """Breadth-first check that the goal can be reached from the start."""
    seen, queue = {start}, [start]
    while queue:
        cur = queue.pop(0)
        if cur == goal:
            return True
        for nb in neighbors(cur):
            if nb not in seen and grid[nb] == 0:
                seen.add(nb)
                queue.append(nb)
    return False


def generate_grid(seed):
    """10x10 grid, 25-30 obstacles (25-30 %), start/goal free, path guaranteed."""
    rng = random.Random(seed)
    candidates = [(r, c) for r in range(N) for c in range(N) if (r, c) not in (START, GOAL)]
    while True:
        count = rng.randint(25, 30)
        grid = np.zeros((N, N), dtype=int)
        for cell in rng.sample(candidates, count):
            grid[cell] = 1
        if reachable(grid, START, GOAL):
            return grid


def heuristic_array(target):
    return np.array([[manhattan((r, c), target) for c in range(N)] for r in range(N)], dtype=float)


def make_frame(g, rhs, h, open_set, visited, current, expanded, path):
    """Snapshot of the search state used by the GUI to draw one step."""
    g_arr = np.full((N, N), INF)
    for cell, val in g.items():
        g_arr[cell] = val
    rhs_arr = None
    if rhs is not None:
        rhs_arr = np.full((N, N), INF)
        for cell, val in rhs.items():
            rhs_arr[cell] = val
        base = np.minimum(g_arr, rhs_arr)
    else:
        base = g_arr
    return {"g": g_arr, "rhs": rhs_arr, "h": h, "f": base + h, "open": set(open_set),
            "visited": set(visited), "current": current, "expanded": expanded, "path": path}


# --------------------------------------------------------------------------
# A* search
# --------------------------------------------------------------------------
def astar(grid, start=START, goal=GOAL):
    """Classic A*.  Returns dict(frames, path, expanded, time_ms, length)."""
    h = heuristic_array(goal)
    g = {start: 0}
    parent = {}
    heap = [(h[start], h[start], start)]
    open_set, closed = {start}, set()
    frames, expanded, snap_time, path = [], 0, 0.0, None
    t0 = time.perf_counter()

    def snap(cur, p=None):
        nonlocal snap_time
        s = time.perf_counter()
        frames.append(make_frame(g, None, h, open_set, closed, cur, expanded, p))
        snap_time += time.perf_counter() - s

    snap(None)
    while heap:
        _, _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        open_set.discard(cur)
        closed.add(cur)
        expanded += 1
        if cur == goal:
            path = [cur]
            while path[-1] != start:
                path.append(parent[path[-1]])
            path.reverse()
            snap(cur, path)
            break
        for nb in neighbors(cur):
            if grid[nb] or nb in closed:
                continue
            new_g = g[cur] + 1
            if new_g < g.get(nb, INF):
                g[nb] = new_g
                parent[nb] = cur
                heapq.heappush(heap, (new_g + h[nb], h[nb], nb))
                open_set.add(nb)
        snap(cur)
    elapsed = (time.perf_counter() - t0 - snap_time) * 1000
    if path is None:
        snap(None)
    return {"frames": frames, "path": path, "expanded": expanded, "time_ms": elapsed,
            "length": len(path) - 1 if path else None}


# --------------------------------------------------------------------------
# D* Lite (Koenig & Likhachev, 2002) - search runs backwards from the goal
# --------------------------------------------------------------------------
class DStarLite:
    def __init__(self, grid, start=START, goal=GOAL):
        self.grid = grid.copy()
        self.start, self.goal = start, goal
        self.km = 0
        self.g, self.rhs = {}, {}
        self.heap, self.in_queue = [], {}
        self.visited = set()
        self.h = heuristic_array(start)          # h(start, s)
        self.rhs[goal] = 0
        self._insert(goal)

    # -- helpers -----------------------------------------------------------
    def _g(self, s):
        return self.g.get(s, INF)

    def _rhs(self, s):
        return self.rhs.get(s, INF)

    def _key(self, s):
        m = min(self._g(s), self._rhs(s))
        return (m + manhattan(self.start, s) + self.km, m)

    def _cost(self, a, b):
        return INF if self.grid[a] or self.grid[b] else 1

    def _insert(self, s):
        k = self._key(s)
        self.in_queue[s] = k
        heapq.heappush(self.heap, (k, s))

    def _top_key(self):
        while self.heap and self.in_queue.get(self.heap[0][1]) != self.heap[0][0]:
            heapq.heappop(self.heap)                       # discard stale entries
        return self.heap[0][0] if self.heap else (INF, INF)

    def _update_vertex(self, u):
        if u != self.goal:
            self.rhs[u] = min((self._cost(u, s) + self._g(s) for s in neighbors(u)), default=INF)
        self.in_queue.pop(u, None)
        if self._g(u) != self._rhs(u):
            self._insert(u)

    def _frame(self, current, path=None, expanded=0):
        return make_frame(self.g, self.rhs, self.h, self.in_queue.keys(), self.visited,
                          current, expanded, path)

    # -- main loop -----------------------------------------------------------
    def compute(self):
        """ComputeShortestPath().  Returns dict(frames, path, expanded, time_ms, length)."""
        frames, expanded, snap_time = [], 0, 0.0
        t0 = time.perf_counter()
        while self._top_key() < self._key(self.start) or self._rhs(self.start) != self._g(self.start):
            k_old, u = heapq.heappop(self.heap)
            del self.in_queue[u]
            k_new = self._key(u)
            expanded += 1
            self.visited.add(u)
            if k_old < k_new:                                # key is out of date
                self.in_queue[u] = k_new
                heapq.heappush(self.heap, (k_new, u))
            elif self._g(u) > self._rhs(u):                  # over-consistent
                self.g[u] = self._rhs(u)
                for s in neighbors(u):
                    self._update_vertex(s)
            else:                                            # under-consistent
                self.g[u] = INF
                for s in list(neighbors(u)) + [u]:
                    self._update_vertex(s)
            s0 = time.perf_counter()
            frames.append(self._frame(u, None, expanded))
            snap_time += time.perf_counter() - s0
        elapsed = (time.perf_counter() - t0 - snap_time) * 1000
        path = self.extract_path()
        frames.append(self._frame(None, path, expanded))
        return {"frames": frames, "path": path, "expanded": expanded, "time_ms": elapsed,
                "length": len(path) - 1 if path else None}

    def extract_path(self):
        if self._g(self.start) == INF:
            return None
        path, cur = [self.start], self.start
        while cur != self.goal and len(path) <= N * N:
            best = min(neighbors(cur), key=lambda s: self._cost(cur, s) + self._g(s))
            if self._cost(cur, best) + self._g(best) == INF:
                return None
            path.append(best)
            cur = best
        return path if cur == self.goal else None

    def add_obstacle(self, cell):
        """Edge costs around `cell` became infinite: repair only the affected vertices."""
        self.grid[cell] = 1
        for s in [cell] + list(neighbors(cell)):
            self._update_vertex(s)
        return self.compute()


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
C_FREE, C_OBST = "#ffffff", "#2b2b2b"
C_OPEN, C_CLOSED, C_PATH = "#bfe3ff", "#ffe6a3", "#9be29b"
C_START, C_GOAL, C_CURRENT = "#6fcf6f", "#f19a9a", "#ff9f43"


def fmt(x):
    return "\u221e" if x == INF else str(int(x))


class Dashboard:
    def __init__(self, seed=19, interval=150):
        self.fig = plt.figure(figsize=(15, 9.5))
        self.fig.suptitle("INTERACTIVE A* AND D* LITE DASHBOARD", fontsize=21,
                          fontweight="bold", y=0.975)
        self.ax = self.fig.add_axes([0.06, 0.16, 0.44, 0.68])
        self.ax_bar = self.fig.add_axes([0.60, 0.55, 0.36, 0.29])
        self.ax_info = self.fig.add_axes([0.53, 0.15, 0.45, 0.32])
        self.ax_info.axis("off")
        self.status = self.fig.text(0.06, 0.105, "", fontsize=11, color="#333333")
        self._make_buttons()
        self.timer = self.fig.canvas.new_timer(interval=interval)
        self.timer.add_callback(self._tick)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.new_grid(seed)

    # -- setup ---------------------------------------------------------------
    def _make_buttons(self):
        specs = [("Run A*", self.run_astar), ("Run D* Lite", self.run_dstar),
                 ("Show Result", self.show_result), ("Add Obstacle: OFF", self.toggle_obstacle_mode),
                 ("Compare", self.compare), ("Reset Grid", self.reset)]
        self.buttons = {}
        w, gap, x = 0.135, 0.017, 0.06
        for label, cb in specs:
            b = Button(self.fig.add_axes([x, 0.025, w, 0.06]), label, color="#e8eef7", hovercolor="#cfdcf0")
            b.label.set_fontsize(11)
            b.on_clicked(lambda _e, f=cb: f())
            self.buttons[label.split(":")[0]] = b
            x += w + gap

    def new_grid(self, seed):
        self.seed = seed
        self.grid = generate_grid(seed)
        self.frames, self.idx = [], 0
        self.active, self.dstar = None, None
        self.results, self.replan, self.compare_data = {}, {}, None
        self.obstacle_mode = False
        self.buttons["Add Obstacle"].label.set_text("Add Obstacle: OFF")
        self.timer.stop()
        n = int(self.grid.sum())
        self._set_status(f"New grid generated (seed {seed}): {n} obstacles = {n}% of the cells.")
        self.render()

    def _set_status(self, msg):
        self.status.set_text(msg)

    # -- button actions ----------------------------------------------------------
    def run_astar(self, animate=True):
        res = astar(self.grid)
        self.results["A*"], self.active = res, "A*"
        self._play(res["frames"], animate)
        self._set_status("A* running ..." if animate else "A* finished.")

    def run_dstar(self, animate=True):
        self.dstar = DStarLite(self.grid)
        res = self.dstar.compute()
        self.results["D* Lite"], self.active = res, "D* Lite"
        self._play(res["frames"], animate)
        self._set_status("D* Lite running ..." if animate else "D* Lite finished.")

    def show_result(self):
        self.timer.stop()
        if self.frames:
            self.idx = len(self.frames) - 1
            self.render()

    def toggle_obstacle_mode(self):
        self.obstacle_mode = not self.obstacle_mode
        self.buttons["Add Obstacle"].label.set_text("Add Obstacle: " + ("ON" if self.obstacle_mode else "OFF"))
        self._set_status("Click any free cell of the grid to place a new obstacle."
                         if self.obstacle_mode else "Obstacle mode switched off.")
        self.fig.canvas.draw_idle()

    def reset(self):
        self.new_grid(random.randrange(1, 10_000))

    def compare(self):
        """Run both algorithms from scratch on the current grid and compare them."""
        a, d = astar(self.grid), DStarLite(self.grid).compute()
        self.compare_data = {"A*": a, "D* Lite": d}
        self._set_status("Comparison updated (both algorithms run from scratch on the current grid).")
        self.render()

    def add_obstacle(self, cell):
        if cell in (START, GOAL) or self.grid[cell]:
            self._set_status("Choose a free cell (start, goal and existing obstacles are not allowed).")
            return
        self.timer.stop()
        self.grid[cell] = 1
        self.replan = {"cell": cell}
        a = astar(self.grid)                                   # A*: replan from scratch
        self.replan["A*"] = a
        if self.dstar is not None:                             # D* Lite: incremental repair
            d = self.dstar.add_obstacle(cell)
            self.replan["D* Lite"] = d
        self.compare_data = None
        if self.active == "A*":
            self._play(a["frames"], True)
        elif self.active == "D* Lite":
            self._play(self.replan["D* Lite"]["frames"], True)
        else:
            self.render()
        msg = f"Obstacle added at {cell}. "
        if self.active:
            r = self.replan[self.active]
            msg += (f"{self.active} re-planned: {r['expanded']} nodes expanded." if r["path"]
                    else f"{self.active}: no path exists any more!")
        self._set_status(msg)

    # -- animation -----------------------------------------------------------------
    def _play(self, frames, animate):
        self.frames, self.idx = frames, 0
        self.timer.stop()
        if animate and len(frames) > 1:
            self.timer.start()
        else:
            self.idx = len(frames) - 1
        self.render()

    def _tick(self):
        if self.idx < len(self.frames) - 1:
            self.idx += 1
            self.render()
        else:
            self.timer.stop()
            self._set_status(f"{self.active} finished. Use 'Add Obstacle' to change the map or 'Compare'.")
            self.fig.canvas.draw_idle()

    def _on_click(self, event):
        if not self.obstacle_mode or event.inaxes is not self.ax or event.xdata is None:
            return
        cell = (int(round(event.ydata)), int(round(event.xdata)))
        if 0 <= cell[0] < N and 0 <= cell[1] < N:
            self.add_obstacle(cell)

    # -- drawing ---------------------------------------------------------------------
    def render(self):
        self._draw_grid()
        self._draw_bars()
        self._draw_info()
        self.fig.canvas.draw_idle()

    def _draw_grid(self):
        ax, fr = self.ax, (self.frames[self.idx] if self.frames else None)
        ax.clear()
        ax.set_xlim(-0.5, N - 0.5)
        ax.set_ylim(N - 0.5, -0.5)
        path = set(fr["path"]) if fr and fr["path"] else set()
        for r in range(N):
            for c in range(N):
                cell = (r, c)
                if self.grid[cell]:
                    color = C_OBST
                elif cell == START:
                    color = C_START
                elif cell == GOAL:
                    color = C_GOAL
                elif cell in path:
                    color = C_PATH
                elif fr and cell == fr["current"]:
                    color = C_CURRENT
                elif fr and cell in fr["open"]:
                    color = C_OPEN
                elif fr and cell in fr["visited"]:
                    color = C_CLOSED
                else:
                    color = C_FREE
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=color, edgecolor="#888888", lw=0.8))
                if self.grid[cell]:
                    continue
                self._cell_text(ax, cell, fr)
        if fr and fr["path"]:
            ys, xs = zip(*fr["path"])
            ax.plot(xs, ys, color="#7b1fa2", lw=2.5, alpha=0.45, marker="o", ms=3, zorder=3)
        ax.set_xticks(range(N))
        ax.set_yticks(range(N))
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.tick_params(labelsize=12, length=0)
        ax.set_xlabel("Column number", fontsize=12, fontweight="bold")
        ax.set_ylabel("Row number", fontsize=12, fontweight="bold")
        for s in ax.spines.values():
            s.set_linewidth(1.5)
        if fr:
            done = self.idx == len(self.frames) - 1
            state = "shortest path found" if fr["path"] else ("no path exists" if done else "searching")
            ax.set_title(f"{self.active}  |  step {self.idx}/{len(self.frames) - 1}  |  {state}",
                         fontsize=12, pad=48)
        else:
            ax.set_title("Grid ready - press Run A* or Run D* Lite", fontsize=12, pad=48)

    def _cell_text(self, ax, cell, fr):
        r, c = cell
        tag = "START" if cell == START else "GOAL" if cell == GOAL else ""
        if tag:
            ax.text(c - 0.46, r - 0.42, tag, fontsize=6.5, fontweight="bold", va="top", ha="left", color="#0b3d0b" if tag == "START" else "#5a0b0b")
        if fr is None:
            return
        dstar = fr["rhs"] is not None
        touched = (fr["g"][cell] < INF or (dstar and fr["rhs"][cell] < INF)
                   or cell in fr["open"] or cell in fr["visited"])
        if not touched:
            ax.text(c, r, f"h={fmt(fr['h'][cell])}", ha="center", va="center", fontsize=6.5, color="#aaaaaa")
            return
        lines = [f"f={fmt(fr['f'][cell])}", f"g={fmt(fr['g'][cell])}"]
        if dstar:
            lines.append(f"rhs={fmt(fr['rhs'][cell])}")
        lines.append(f"h={fmt(fr['h'][cell])}")
        ax.text(c, r + (0.05 if tag else 0), "\n".join(lines), ha="center", va="center", fontsize=6.8,
                family="monospace", color="#111111", linespacing=1.15, zorder=6)

    def _table_source(self):
        """Results shown in the table/chart: a fresh comparison, else the initial runs
        (initial runs are hidden once the map has changed, because they are outdated)."""
        if self.compare_data:
            return self.compare_data
        return {} if self.replan else self.results

    def _draw_bars(self):
        ax = self.ax_bar
        ax.clear()
        groups, a_vals, d_vals = [], [], []
        src = self._table_source()
        if "A*" in src and "D* Lite" in src:
            groups.append("Full planning\n(from scratch)" if self.compare_data else "Initial planning")
            a_vals.append(src["A*"]["expanded"])
            d_vals.append(src["D* Lite"]["expanded"])
        if "A*" in self.replan and "D* Lite" in self.replan:
            groups.append(f"Re-planning after\nobstacle at {self.replan['cell']}")
            a_vals.append(self.replan["A*"]["expanded"])
            d_vals.append(self.replan["D* Lite"]["expanded"])
        if not groups:
            ax.axis("off")
            ax.text(0.5, 0.5, "Performance comparison\n\nRun both algorithms (or press Compare)\nto see nodes expanded here.",
                    ha="center", va="center", fontsize=12, color="#666666", transform=ax.transAxes)
            return
        ax.axis("on")
        x = np.arange(len(groups))
        b1 = ax.bar(x - 0.19, a_vals, 0.38, label="A*", color="#4c78a8")
        b2 = ax.bar(x + 0.19, d_vals, 0.38, label="D* Lite", color="#f58518")
        for b in list(b1) + list(b2):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, int(b.get_height()), ha="center", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(groups, fontsize=10)
        ax.set_ylabel("Nodes expanded", fontsize=11)
        ax.set_title("Performance comparison (fewer is better)", fontsize=12)
        ax.set_ylim(0, max(a_vals + d_vals) * 1.2 + 1)
        ax.legend(fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)

    def _draw_info(self):
        ax = self.ax_info
        ax.clear()
        ax.axis("off")
        n = int(self.grid.sum())
        lines = [f"Grid      : {N}x{N}   Obstacles: {n} ({n}%)   Seed: {self.seed}",
                 f"Start/Goal: {START} -> {GOAL}   Moves: 4-connected, cost 1",
                 f"Heuristic : Manhattan distance", ""]
        src = self._table_source()
        if src:
            lines.append(f"{'Algorithm':<9}{'Expanded':>10}{'Path len':>10}{'Time (ms)':>11}")
            for name in ("A*", "D* Lite"):
                if name in src:
                    r = src[name]
                    ln = r["length"] if r["length"] is not None else "none"
                    lines.append(f"{name:<9}{r['expanded']:>10}{ln:>10}{r['time_ms']:>11.3f}")
            lines.append("")
        if "A*" in self.replan and "D* Lite" in self.replan:
            lines.append(f"After obstacle at {self.replan['cell']} (re-planning):")
            for name in ("A*", "D* Lite"):
                r = self.replan[name]
                ln = r["length"] if r["length"] is not None else "none"
                lines.append(f"{name:<9}{r['expanded']:>10}{ln:>10}{r['time_ms']:>11.3f}")
            lines.append("")
        lines.append("f = g + h  (D* Lite: f = min(g, rhs) + h, h measured from start)")
        ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=10, family="monospace",
                transform=ax.transAxes)
        handles = [Patch(fc=C_START, ec="#888", label="Start"), Patch(fc=C_GOAL, ec="#888", label="Goal"),
                   Patch(fc=C_OBST, ec="#888", label="Obstacle"), Patch(fc=C_OPEN, ec="#888", label="Open / frontier"),
                   Patch(fc=C_CLOSED, ec="#888", label="Expanded"), Patch(fc=C_CURRENT, ec="#888", label="Current node"),
                   Patch(fc=C_PATH, ec="#888", label="Shortest path")]
        ax.legend(handles=handles, loc="lower left", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0, -0.08))


def main():
    parser = argparse.ArgumentParser(description="Interactive A* and D* Lite dashboard")
    parser.add_argument("--seed", type=int, default=19, help="random seed for the obstacle layout")
    args = parser.parse_args()
    Dashboard(seed=args.seed)
    plt.show()


if __name__ == "__main__":
    main()
