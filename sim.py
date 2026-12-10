"""
PDE4431 CW2 - Shelf Loader simulator (matplotlib).

Interactive 3D simulation of a 4-joint R-R-R-P robot arm with a telescopic
forearm, picking three cubes from the floor and placing them in a three-level
bookcase.  All the kinematics, planning and collision checking come from
robot.py; this file only draws the results and handles the controls.

Run:
    python sim.py              interactive window
    python sim.py --record     render the full task to shelf_loader.mp4
"""
from __future__ import annotations

import math
import sys
import time

import matplotlib

if "--record" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, Slider, TextBox
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import robot as R

# arrow keys are used to jog the end effector, so free them from matplotlib's defaults
for key in ("keymap.back", "keymap.forward", "keymap.pan", "keymap.zoom", "keymap.save",
            "keymap.home", "keymap.xscale", "keymap.yscale", "keymap.grid", "keymap.grid_minor",
            "keymap.fullscreen"):
    plt.rcParams[key] = []

ORANGE, DARK = "#f08a24", "#33373c"
SINGULAR_W = 0.02      # manipulability below this is reported as near a singularity
WOOD, WOOD_D = "#c9a77c", "#a9875c"
CUBE_COLOURS = R.CUBE_COLOURS
DEG = R.DEG


# ------------------------------------------------------------------ geometry helpers
def box_faces(lo, hi):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    idx = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]
    return [[v[i] for i in f] for f in idx]


def turned_box(cx, cy, cz, sx, sy, sz, yaw):
    """Box of size (sx, sy, sz) centred at (cx, cy, cz), turned by yaw about z."""
    c, s = math.cos(yaw), math.sin(yaw)
    corners = []
    for dz in (-sz / 2, sz / 2):
        for dx, dy in ((-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)):
            corners.append((cx + c * dx - s * dy, cy + s * dx + c * dy, cz + dz))
    idx = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]
    return [[corners[i] for i in f] for f in idx]


def cube_faces(c, yaw=0.0):
    return turned_box(c[0], c[1], c[2], R.CUBE, R.CUBE, R.CUBE, yaw)


# ------------------------------------------------------------------ simulator
class ShelfLoader:
    def __init__(self):
        self.q = list(R.HOME)
        self.cubes = [list(c) for c in R.CUBES_START]
        self.carried = -1           # cube held in manual mode
        self.grip = False
        self.frames, self.k, self.paused = None, 0, False
        self.last_frames = None
        self.trail = []
        self._sync = False          # True while sliders are being set by code

        self.fig = plt.figure(figsize=(15.5, 8.6), facecolor="#f4f3ef")
        self.fig.canvas.manager.set_window_title("Shelf Loader - PDE4431 CW2") if hasattr(
            self.fig.canvas, "manager") and self.fig.canvas.manager else None
        self.ax = self.fig.add_axes([0.27, 0.22, 0.73, 0.78], projection="3d")
        self._build_scene()
        self._build_robot()
        self._build_panel()
        self._build_readouts()
        self.timer = self.fig.canvas.new_timer(interval=40)
        self.timer.add_callback(self._tick)
        self.timer.start()
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.refresh()

    # -------------------------------------------------------------- scene
    def _build_scene(self):
        ax = self.ax
        ax.computed_zorder = False      # draw in a fixed order so the arm is never hidden
        ax.set_xlim(-0.65, 1.0); ax.set_ylim(-0.8, 0.8); ax.set_zlim(0, 1.3)
        ax.set_box_aspect((1.65, 1.6, 1.3), zoom=1.15)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
        ax.view_init(elev=22, azim=-125)
        ax.set_facecolor("#f4f3ef")
        import numpy as np
        g = np.linspace(-0.75, 1.15, 2)
        X, Y = np.meshgrid(g, np.linspace(-0.95, 0.95, 2))
        ax.plot_surface(X, Y, np.zeros_like(X), color="#dedbd3", alpha=0.6, linewidth=0, zorder=0)
        for name, lo, hi in R.BOXES:
            colour = WOOD if "board" in name or name in ("plinth", "top") else WOOD_D
            ax.add_collection3d(Poly3DCollection(box_faces(lo, hi), facecolor=colour, zorder=2,
                                                 edgecolor="#6d5537", linewidths=0.3, alpha=0.95))
        for k, s in enumerate(R.SLOTS):
            ax.text(s[0] - 0.05, s[1], s[2] + 0.12, f"Slot {k + 1}", fontsize=8, ha="center", zorder=9)
        self.cube_art = []
        for k, c in enumerate(self.cubes):
            art = Poly3DCollection(cube_faces(c), facecolor=CUBE_COLOURS[k], edgecolor="k", linewidths=0.4, zorder=3)
            ax.add_collection3d(art)
            self.cube_art.append(art)

    def _build_robot(self):
        """Line model of the arm: links are lines, revolute joints are circles,
        the prismatic joint is a square and its sliding part is drawn in orange."""
        ax = self.ax
        line = lambda c, w, z, ls="-": ax.plot([], [], [], color=c, lw=w, ls=ls, zorder=z,
                                               solid_capstyle="round")[0]
        self.base_line = line(DARK, 5, 6)                 # floor -> shoulder (link 1)
        self.upper = line("#2457d6", 5, 6)                # shoulder -> elbow (link 2)
        self.fore = line("#2457d6", 5, 6)                 # elbow -> prismatic joint (fixed part)
        self.ext = line(ORANGE, 5, 7)                     # telescopic extension d4
        self.rev_joints = ax.plot([], [], [], "o", color="white", mec=DARK, mew=2.2, ms=11, zorder=8)[0]
        self.pris_joint = ax.plot([], [], [], "s", color="white", mec=ORANGE, mew=2.2, ms=10, zorder=8)[0]
        self.tip_dot = ax.plot([], [], [], "o", color=DARK, ms=6, zorder=9)[0]
        self.trail_line = ax.plot([], [], [], color="#2457d6", lw=1.0, alpha=0.7, zorder=5)[0]
        self.frame_quivers = []
        self.dome = []                    # workspace dome artists (built on first use)

    # -------------------------------------------------------------- control panel
    def _build_panel(self):
        f = self.fig
        f.text(0.012, 0.965, "Shelf Loader", fontsize=17, weight="bold")
        f.text(0.012, 0.94, "4-joint R-R-R-P arm with telescopic forearm", fontsize=9, color="#555")

        def btn(rect, label, cb, colour="white"):
            b = Button(f.add_axes(rect), label, color=colour, hovercolor="#e8eefc")
            b.label.set_fontsize(9.5)
            b.on_clicked(cb)
            return b

        f.text(0.012, 0.905, "Pick and place", fontsize=10, weight="bold", color="#444")
        self.task_btns = []
        for k in range(3):
            self.task_btns.append(btn([0.012, 0.86 - 0.045 * k, 0.235, 0.038],
                                      f"Pick {k + 1} & Place  (floor -> slot {k + 1})",
                                      lambda e, k=k: self.run_task([k])))
        self.b_all = btn([0.012, 0.725, 0.235, 0.04], "Run all three", lambda e: self.run_task([0, 1, 2]), "#cfdcff")
        self.b_pause = btn([0.012, 0.68, 0.075, 0.036], "Pause", self.toggle_pause)
        self.b_home = btn([0.092, 0.68, 0.075, 0.036], "Home", self.go_home)
        self.b_reset = btn([0.172, 0.68, 0.075, 0.036], "Reset", self.reset)
        self.s_speed = Slider(f.add_axes([0.07, 0.645, 0.13, 0.022]), "Speed", 0.25, 3.0, valinit=1.0,
                              valstep=0.25, color="#2457d6")

        f.text(0.012, 0.605, "Move the robot (forward kinematics)", fontsize=10, weight="bold", color="#444")
        names = ["θ1 base", "θ2 shoulder", "θ3 elbow", "d4 telescope"]
        self.sliders = []
        for i in range(4):
            rev = R.JOINTS[i][1] == "R"
            lo = R.QMIN[i] / DEG if rev else R.QMIN[i]
            hi = R.QMAX[i] / DEG if rev else R.QMAX[i]
            y = 0.565 - 0.038 * i if i < 3 else 0.44
            s = Slider(f.add_axes([0.085, y, 0.13, 0.022]), names[i], lo, hi,
                       valinit=self.q[i] / DEG if rev else self.q[i],
                       color="#f08a24" if i == 3 else "#2457d6", valfmt="%.1f°" if rev else "%.3f m")
            s.label.set_fontsize(8.5)
            s.on_changed(lambda v, i=i: self._on_slider(i, v))
            self.sliders.append(s)
        f.text(0.012, 0.468, "Extend the prismatic joint:", fontsize=8.5, color="#a0520f", weight="bold")
        self.b_grip = btn([0.012, 0.395, 0.115, 0.034], "Grab cube", self.toggle_grip)
        self.b_graph = btn([0.132, 0.395, 0.115, 0.034], "Joint graphs", self.show_graphs, "#ffe7cf")

        f.text(0.012, 0.36, "Move the end effector (inverse kinematics)", fontsize=10, weight="bold", color="#444")
        self.tb = []
        for k, lab in enumerate("XYZ"):
            tb = TextBox(f.add_axes([0.03 + 0.065 * k, 0.32, 0.045, 0.028]), lab + " ", initial="")
            self.tb.append(tb)
        self.b_go = btn([0.205, 0.32, 0.042, 0.028], "Go", self.go_xyz)
        f.text(0.012, 0.29, "or use the keys:  ← → ↑ ↓  move in X/Y,  Page Up / Page Down  move in Z",
               fontsize=7.8, color="#555")

        f.text(0.012, 0.255, "View", fontsize=10, weight="bold", color="#444")
        self.checks = CheckButtons(f.add_axes([0.012, 0.15, 0.235, 0.1]),
                                   ["joint frames", "end-effector path", "workspace dome", "orbit view"],
                                   [False, True, False, False])
        self.checks.on_clicked(self._on_check)

    def _build_readouts(self):
        f = self.fig
        self.status = f.text(0.012, 0.13, "", fontsize=9, color="#1f8a4c", wrap=True)
        self.ee_text = f.text(0.012, 0.025, "", fontsize=9, family="monospace", va="bottom")
        tax = f.add_axes([0.29, 0.015, 0.42, 0.17]); tax.axis("off")
        tax.set_title("Denavit-Hartenberg parameters (live)   - blue = joint variable", fontsize=9.5, loc="left", weight="bold")
        rows = R.dh_rows(self.q)
        self.table = tax.table(cellText=[[r[0], "", "", "", ""] for r in rows],
                               colLabels=["Axis (i)", "aᵢ (m)", "αᵢ (°)", "dᵢ (m)", "θᵢ (°)"],
                               loc="upper left", cellLoc="center", colWidths=[0.24, 0.19, 0.19, 0.19, 0.19])
        self.table.auto_set_font_size(False); self.table.set_fontsize(9); self.table.scale(1, 1.25)
        tx = f.add_axes([0.73, 0.015, 0.26, 0.17]); tx.axis("off")
        tx.set_title("⁰T₄  end-effector transform", fontsize=9.5, loc="left", weight="bold")
        self.T_text = tx.text(0, 0.9, "", family="monospace", fontsize=8.5, va="top")

    # -------------------------------------------------------------- drawing
    def refresh(self):
        q = self.q
        carrying = self.carried >= 0 or (self.frames is not None and self._frame()["carry"] >= 0)
        if self.carried >= 0:
            self.cubes[self.carried] = R.tip(q)
        fr = R.fk_all(q)
        sh, el, tp = R.skeleton(q)[1:]
        fwd = [fr[4][0][2], fr[4][1][2], fr[4][2][2]]
        at = lambda s: [el[i] + fwd[i] * s for i in range(3)]

        def seg(line, pts):
            xs, ys, zs = zip(*pts)
            line.set_data_3d(xs, ys, zs)
        base = [0.0, 0.0, 0.0]
        pj = at(R.D4)                                       # where the prismatic joint starts sliding
        seg(self.base_line, [base, sh])
        seg(self.upper, [sh, el])
        seg(self.fore, [el, pj])
        seg(self.ext, [pj, tp])
        seg(self.rev_joints, [base, sh, el])
        seg(self.pris_joint, [pj])
        seg(self.tip_dot, [tp])

        for k, art in enumerate(self.cube_art):
            yaw = q[0] if (k == self.carried or (self.frames and self._frame()["carry"] == k)) else 0.0
            art.set_verts(cube_faces(self.cubes[k], yaw))

        if self.checks.get_status()[1]:
            self.trail.append(tp)
            self.trail = self.trail[-400:]
            xs, ys, zs = zip(*self.trail)
            self.trail_line.set_data_3d(xs, ys, zs)
        else:
            self.trail_line.set_data_3d([], [], [])

        for qv in self.frame_quivers:
            qv.remove()
        self.frame_quivers = []
        if self.checks.get_status()[0]:
            for T in fr[1:]:
                o = [T[0][3], T[1][3], T[2][3]]
                for col, c in zip(range(3), ("r", "g", "b")):
                    self.frame_quivers.append(self.ax.quiver(*o, T[0][col], T[1][col], T[2][col],
                                                             length=0.1, color=c, lw=1.5, zorder=9))
        self._update_panel(carrying)
        self.fig.canvas.draw_idle()

    def _update_panel(self, carrying):
        q = self.q
        for r, row in enumerate(R.dh_rows(q), start=1):
            theta = f"{row[4]:.1f}" if r <= 3 else "0 (fixed)"     # no theta variable for the translational joint
            vals = [row[0], f"{row[1]:.3f}", f"{row[2]:.0f}", f"{row[3]:.3f}", theta]
            for c, v in enumerate(vals):
                cell = self.table[r, c]
                cell.get_text().set_text(v)
                var = (c == 4 and r <= 3) or (c == 3 and r == 4)
                cell.get_text().set_color("#2457d6" if var else "black")
                cell.get_text().set_weight("bold" if var else "normal")
        T = R.fk_all(q)[-1]
        self.T_text.set_text("\n".join("  ".join(f"{v:7.3f}" for v in row) for row in T))
        p = R.tip(q)
        held = {self.carried} if self.carried >= 0 else set()
        if self.frames:
            f = self._frame()
            held = {k for k in (f["carry"], f["touch"]) if k >= 0}
        rep = R.check(q, carrying, self.cubes, held)
        w = R.manipulability(q)
        self.ee_text.set_text(
            f"end effector  x {p[0]:6.3f}  y {p[1]:6.3f}  z {p[2]:6.3f} m\n"
            f"approach angle {R.approach_angle(q):6.1f}°\n"
            f"manipulability w {w:.3f}" + ("   NEAR SINGULARITY" if w < SINGULAR_W else "") + "\n"
            f"closest arm clearance {rep['gap'] * 1000:4.0f} mm\n"
            + ("SAFE" if rep["safe"] else "UNSAFE") + f" - tightest: {rep['worst']}")
        if not self._sync:
            self._sync = True
            for i, s in enumerate(self.sliders):
                s.set_val(q[i] / DEG if R.JOINTS[i][1] == "R" else q[i])
            self._sync = False
        for k, b in enumerate(self.task_btns):
            b.label.set_text(f"Pick {k + 1} & Place  " + ("(done)" if self.placed(k) else f"(floor -> slot {k + 1})"))

    def say(self, text, ok=True):
        self.status.set_text(text)
        self.status.set_color("#1f8a4c" if ok else "#d23b2e")
        self.fig.canvas.draw_idle()

    # -------------------------------------------------------------- task playback
    def placed(self, k):
        sx, sy, sz = R.SLOTS[k]
        c = self.cubes[k]
        return math.dist(c, (sx, sy, sz + R.CUBE / 2)) < 0.01

    def _frame(self):
        return self.frames[min(self.k, len(self.frames) - 1)]

    def run_task(self, indices):
        if self.frames:
            return
        if self.carried >= 0:
            return self.say("Release the cube you are holding first.", False)
        indices = [i for i in indices if not self.placed(i)]
        if not indices:
            return self.say("Those cubes are already on their shelves. Press Reset to start again.")
        frames, err = R.plan_task(indices, self.q, self.cubes)
        if err:
            return self.say("Cannot plan this move: " + err, False)
        self._start(frames)

    def go_home(self, _=None):
        if self.frames:
            return
        frames, err = R.plan_home(self.q, self.cubes, self.carried)
        if err:
            return self.say(err, False)
        self._start(frames)

    def _start(self, frames):
        self.frames, self.k, self.paused, self.trail = frames, 0, False, []
        self.last_frames = frames
        self.sim_t, self.wall = 0.0, time.perf_counter()     # playback runs in real time
        self.b_pause.label.set_text("Pause")

    def _tick(self):
        now = time.perf_counter()
        if self.checks.get_status()[3]:                     # orbit view: camera circles the cell
            self.ax.view_init(elev=self.ax.elev, azim=self.ax.azim + 0.8)
            if not self.frames:
                self.fig.canvas.draw_idle()
        if not self.frames or self.paused:
            self.wall = now
            return
        f = self._frame()
        self.q = list(f["q"])
        self.cubes = [list(c) for c in f["cubes"]]
        self.grip = f["grip"]
        self.say(f["phase"])
        self.refresh()
        if self.k >= len(self.frames) - 1:
            secs = len(self.frames) * R.DT
            gap = min(fr["gap"] for fr in self.frames)
            self.frames = None
            self.say(f"Done in {secs:.1f} s. Nothing touched; closest arm clearance {gap * 1000:.0f} mm.")
            return
        # advance by the real time since the last update (skips frames on slow machines)
        self.sim_t += (now - self.wall) * self.s_speed.val
        self.wall = now
        self.k = max(self.k + 1, int(self.sim_t / R.DT))

    def toggle_pause(self, _=None):
        if self.frames:
            self.paused = not self.paused
            self.b_pause.label.set_text("Resume" if self.paused else "Pause")

    def reset(self, _=None):
        self.frames = None
        self.q, self.cubes = list(R.HOME), [list(c) for c in R.CUBES_START]
        self.carried, self.grip, self.trail = -1, False, []
        self.b_grip.label.set_text("Grab cube")
        self.say("Scene reset.")
        self.refresh()

    # -------------------------------------------------------------- manual control
    def _held(self):
        if self.carried >= 0:
            return {self.carried}
        k = R.nearest_cube(self.q, self.cubes)
        return {k} if k >= 0 else set()

    def _try(self, q, label):
        """Move to q only if it is within limits and collision-free."""
        if not R.within_limits(q):
            self.say(f"{label}: outside the joint limits.", False)
            return False
        rep = R.check(q, self.carried >= 0, self.cubes, self._held())
        if not rep["safe"]:
            self.say(f"{label}: blocked, the {rep['worst']} would be too close.", False)
            return False
        self.q = q
        self.say(label)
        self.refresh()
        return True

    def _on_slider(self, i, v):
        if self._sync or self.frames:
            return
        q = list(self.q)
        q[i] = v * DEG if R.JOINTS[i][1] == "R" else v
        if not self._try(q, f"Joint {i + 1} moved (forward kinematics)"):
            self._sync = True
            self.sliders[i].set_val(self.q[i] / DEG if R.JOINTS[i][1] == "R" else self.q[i])
            self._sync = False

    def move_to(self, p, label):
        q, why = R.ik_position(*p, self.q, self.carried >= 0, self.cubes, self._held())
        if q is None:
            return self.say(f"Cannot reach ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}): {why}", False)
        if self._try(q, label):
            err = math.dist(R.tip(q), p) * 1000          # put the IK answer back through FK
            self.say(f"{label}. IK solution checked with FK: error {err:.6f} mm")

    def go_xyz(self, _=None):
        if self.frames:
            return
        try:
            p = [float(t.text) for t in self.tb]
        except ValueError:
            return self.say("Type numbers for X, Y and Z (metres).", False)
        self.move_to(p, f"Gripper moved to ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) by inverse kinematics")

    def _on_key(self, event):
        if self.frames or any(t.capturekeystrokes for t in self.tb):
            return
        step = {"left": (-0.01, 0, 0), "right": (0.01, 0, 0), "up": (0, 0.01, 0), "down": (0, -0.01, 0),
                "pageup": (0, 0, 0.01), "pagedown": (0, 0, -0.01)}.get(event.key)
        if step:
            p = [a + b for a, b in zip(R.tip(self.q), step)]
            self.move_to(p, "Gripper jogged by inverse kinematics")

    def toggle_grip(self, _=None):
        if self.frames:
            return
        if self.carried >= 0:
            c = self.cubes[self.carried]
            c[2] = self._support(c) + R.CUBE / 2          # the cube drops onto the surface below
            self.carried, self.grip = -1, False
            self.say("Cube released.")
        else:
            self.grip = True
            self.carried = R.nearest_cube(self.q, self.cubes)
            if self.carried < 0:
                self.grip = False
            self.say("Holding cube %d." % (self.carried + 1) if self.carried >= 0
                     else "No cube at the end effector - move the end effector onto a cube first.", self.carried >= 0)
        self.b_grip.label.set_text("Release cube" if self.grip else "Grab cube")
        self.refresh()

    def _build_dome(self):
        """Translucent dome = outer reach profile turned about the base axis over
        the base joint range (the gap behind the robot is the base joint limit)."""
        import numpy as np
        prof = [(0.0, 0.0)] + R.workspace_profile() + [(0.0, R.H + R.L1 + R.D4 + R.STROKE)]
        rr = np.array([p[0] for p in prof]); zz = np.array([p[1] for p in prof])
        th = np.linspace(R.QMIN[0], R.QMAX[0], 61)
        T, Rr = np.meshgrid(th, rr); _, Z = np.meshgrid(th, zz)
        X, Y = Rr * np.cos(T), Rr * np.sin(T)
        self.dome.append(self.ax.plot_surface(X, Y, Z, color="#6a4fd0", alpha=0.10, linewidth=0, zorder=1))
        self.dome.append(self.ax.plot_wireframe(X, Y, Z, rstride=4, cstride=6, color="#6a4fd0",
                                                linewidth=0.4, alpha=0.45, zorder=1))
        # reach circle on the floor
        self.dome.append(self.ax.plot(rr.max() * np.cos(th), rr.max() * np.sin(th), 0 * th,
                                      color="#6a4fd0", lw=1.2, ls="--", zorder=1)[0])

    def show_graphs(self, _=None):
        """Joint positions and velocities over the last animated motion."""
        fr = self.last_frames
        if not fr:
            return self.say("Run a pick-and-place first, then open the joint graphs.", False)
        t = [k * R.DT for k in range(len(fr))]
        units = ["deg", "deg", "deg", "m"]
        conv = [1 / DEG, 1 / DEG, 1 / DEG, 1.0]
        fig, axs = plt.subplots(4, 2, figsize=(11, 8), sharex=True)
        fig.suptitle("Joint motion during the last task (quintic profiles)", weight="bold")
        for i in range(4):
            q = [f["q"][i] * conv[i] for f in fr]
            v = [(q[k + 1] - q[k - 1]) / (2 * R.DT) if 0 < k < len(q) - 1 else 0.0 for k in range(len(q))]
            lo, hi = R.QMIN[i] * conv[i], R.QMAX[i] * conv[i]
            name = ["θ1 base", "θ2 shoulder", "θ3 elbow", "d4 telescope (prismatic)"][i]
            axs[i, 0].plot(t, q, color=ORANGE if i == 3 else "#2457d6")
            axs[i, 0].axhline(lo, ls=":", color="#d23b2e", lw=1); axs[i, 0].axhline(hi, ls=":", color="#d23b2e", lw=1)
            axs[i, 0].set_ylabel(f"{name}\n({units[i]})", fontsize=8)
            axs[i, 1].plot(t, v, color="#8e24aa")
            axs[i, 1].set_ylabel(f"velocity\n({units[i]}/s)", fontsize=8)
            # shade the moves where only the telescope works
            k0 = None
            for k, f in enumerate(fr + [{"phase": ""}]):
                tele = "prismatic only" in f["phase"]
                if tele and k0 is None:
                    k0 = k
                if not tele and k0 is not None:
                    for c in range(2):
                        axs[i, c].axvspan(t[k0], t[min(k, len(t) - 1)], color="#f08a24", alpha=0.12, lw=0)
                    k0 = None
        axs[0, 0].set_title("position (red dotted = joint limits)", fontsize=9)
        axs[0, 1].set_title("velocity (orange bands = telescope-only moves)", fontsize=9)
        axs[3, 0].set_xlabel("time (s)"); axs[3, 1].set_xlabel("time (s)")
        fig.tight_layout()
        fig.show()
        return fig

    @staticmethod
    def _support(c):
        z = 0.0
        for _, lo, hi in R.BOXES:
            if lo[0] < c[0] < hi[0] and lo[1] < c[1] < hi[1] and hi[2] <= c[2] - R.CUBE / 2 + 1e-6:
                z = max(z, hi[2])
        return z

    def _on_check(self, label):
        if label == "workspace dome":
            show = self.checks.get_status()[2]
            if show and not self.dome:
                self._build_dome()
            for art in self.dome:
                art.set_visible(show)
            # zoom out so the whole dome fits, and back in when it is hidden
            if show:
                self.ax.set_xlim(-1.2, 1.2); self.ax.set_ylim(-1.2, 1.2); self.ax.set_zlim(0, 1.8)
                self.ax.set_box_aspect((2.4, 2.4, 1.8), zoom=1.15)
            else:
                self.ax.set_xlim(-0.65, 1.0); self.ax.set_ylim(-0.8, 0.8); self.ax.set_zlim(0, 1.3)
                self.ax.set_box_aspect((1.65, 1.6, 1.3), zoom=1.15)
        if label == "end-effector path":
            self.trail = []
        self.refresh()


def record(path="shelf_loader.mp4", fps=25):
    """Render the full three-cube task to a video file (needs ffmpeg)."""
    from matplotlib.animation import FFMpegWriter
    sim = ShelfLoader()
    sim.timer.stop()
    frames, err = R.plan_task([0, 1, 2], R.HOME, R.CUBES_START)
    if err:
        raise SystemExit(err)
    step = max(1, round(1 / (fps * R.DT)))
    writer = FFMpegWriter(fps=fps, bitrate=5000)
    with writer.saving(sim.fig, path, dpi=110):
        for f in frames[::step] + [frames[-1]]:
            sim.q, sim.cubes, sim.grip = list(f["q"]), [list(c) for c in f["cubes"]], f["grip"]
            sim.say(f["phase"])
            sim.refresh()
            writer.grab_frame()
    print("saved", path)


if __name__ == "__main__":
    if "--record" in sys.argv:
        record()
    else:
        ShelfLoader()
        plt.show()
