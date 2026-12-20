"""
simulation.py  -  stick-diagram simulation of my PDE4431 CW2 robot

Run it with:   python simulation.py

What you can do in the window:
  * Pick 1 / Pick 2 / Pick 3   animate one cube going from the floor to its shelf
  * Run all                    do all three in a row
  * sliders                    move each joint yourself (forward kinematics)
  * x, y, z box + MoveJ/MoveL  send the end effector to a point (inverse kinematics),
                               either with a joint motion or in a straight line
  * Joint graphs               plot how every joint moved during the last run
  * Workspace                  show the points the end effector can reach
The D-H table on the right updates live as the robot moves.
"""

import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider, TextBox
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import robot as rb

CUBE_COLOURS = ["#e4572e", "#29a19c", "#f3a712"]


def box(lo, hi):
    """The 6 faces of a box from corner lo to corner hi (for Poly3DCollection)."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]
    return [[v[i] for i in f] for f in faces]


def cube_faces(centre):
    h = rb.CUBE / 2
    return box(np.array(centre) - h, np.array(centre) + h)


class Simulation:
    def __init__(self):
        self.q = np.array(rb.HOME, dtype=float)                  # current joint values
        self.cubes = [np.array(c) for c in rb.CUBES]            # current cube positions
        self.queue = []          # frames still to be played
        self.last_run = []       # frames of the last run (for the joint graphs)
        self.trail = []          # recent end-effector positions and their motion type
        self.motion = "MoveJ"    # motion type of the current frame
        self.updating_sliders = False
        self.last_time = time.time()

        self.fig = plt.figure("PDE4431 CW2 - Shelf loading robot", figsize=(14, 8))
        self.ax = self.fig.add_axes([0.0, 0.05, 0.62, 0.9], projection="3d")
        self.draw_scene()
        self.make_controls()
        self.redraw()

        # FuncAnimation calls self.step about 30 times a second
        self.anim = FuncAnimation(self.fig, self.step, interval=33, cache_frame_data=False)

    # ------------------------------------------------------------------ scene
    def draw_scene(self):
        ax = self.ax
        ax.set_xlim(-0.6, 1.1); ax.set_ylim(-0.85, 0.85); ax.set_zlim(0, 1.3)
        ax.set_box_aspect((1.7, 1.7, 1.3))
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
        ax.view_init(elev=22, azim=-125)
        ax.computed_zorder = False           # keep the robot drawn on top

        # bookcase: two sides, a back, three levels and a top
        f, d, w = rb.SHELF_FRONT, rb.SHELF_DEPTH, rb.SHELF_WIDTH / 2
        t = 0.025                                                 # board thickness
        parts = [
            box((f, w - t, 0), (f + d, w, rb.SHELF_TOP)),          # left side
            box((f, -w, 0), (f + d, -w + t, rb.SHELF_TOP)),        # right side
            box((f + d - t, -w, 0), (f + d, w, rb.SHELF_TOP)),     # back
            box((f, -w, rb.SHELF_TOP - t), (f + d, w, rb.SHELF_TOP)),  # top
        ]
        parts += [box((f, -w, lv - t), (f + d, w, lv)) for lv in rb.LEVELS]
        for faces in parts:
            ax.add_collection3d(Poly3DCollection(faces, facecolor="#c9a77c", edgecolor="#7a5c3a",
                                                 linewidths=0.3, alpha=0.9, zorder=1))
        for k, (sx, sy, lv, _, _) in enumerate(rb.SLOTS):
            ax.text(sx - 0.05, sy, lv + 0.12, f"slot {k + 1}", fontsize=8, ha="center", zorder=5)

        # cubes
        self.cube_art = []
        for k, c in enumerate(self.cubes):
            art = Poly3DCollection(cube_faces(c), facecolor=CUBE_COLOURS[k], edgecolor="k",
                                   linewidths=0.4, zorder=2)
            ax.add_collection3d(art)
            self.cube_art.append(art)

        # robot as a stick diagram: blue links, orange telescope part,
        # circles for the revolute joints and a square for the prismatic joint
        self.links = ax.plot([], [], [], color="#2457d6", lw=4, zorder=6)[0]
        self.telescope = ax.plot([], [], [], color="#f08a24", lw=4, zorder=6)[0]
        self.rev_joints = ax.plot([], [], [], "o", color="white", mec="k", mew=2, ms=10, zorder=7)[0]
        self.pris_joint = ax.plot([], [], [], "s", color="white", mec="#f08a24", mew=2, ms=9, zorder=7)[0]
        self.tip = ax.plot([], [], [], "o", color="k", ms=5, zorder=8)[0]
        # end-effector path, drawn in two colours: joint motions and linear motions
        self.path_j = ax.plot([], [], [], color="#8a8f98", lw=1.2, ls="--", zorder=4)[0]
        self.path_l = ax.plot([], [], [], color="#1f9d55", lw=2, zorder=4)[0]
        self.workspace = None

    # ------------------------------------------------------------------ controls
    def make_controls(self):
        fig = self.fig
        fig.text(0.64, 0.95, "Shelf loading robot  (R-R-R-P)", fontsize=14, weight="bold")

        def button(rect, text, action):
            b = Button(fig.add_axes(rect), text)
            b.on_clicked(action)
            return b

        self.buttons = [
            button([0.64, 0.88, 0.1, 0.045], "Pick 1", lambda e: self.start_task([0])),
            button([0.75, 0.88, 0.1, 0.045], "Pick 2", lambda e: self.start_task([1])),
            button([0.86, 0.88, 0.1, 0.045], "Pick 3", lambda e: self.start_task([2])),
            button([0.64, 0.825, 0.1, 0.045], "Run all", lambda e: self.start_task([0, 1, 2])),
            button([0.75, 0.825, 0.1, 0.045], "Reset", self.reset),
            button([0.86, 0.825, 0.1, 0.045], "Joint graphs", self.joint_graphs),
            button([0.64, 0.77, 0.1, 0.045], "Workspace", self.toggle_workspace),
        ]

        # one slider per joint (forward kinematics)
        names = ["θ1 base (°)", "θ2 shoulder (°)", "θ3 elbow (°)", "d4 telescope (m)"]
        self.sliders = []
        for i, name in enumerate(names):
            lo, hi = rb.LIMITS[i]
            if i < 3:
                lo, hi, start = lo / rb.DEG, hi / rb.DEG, self.q[i] / rb.DEG
            else:
                start = self.q[i]
            s = Slider(fig.add_axes([0.72, 0.71 - 0.04 * i, 0.22, 0.025]), name, lo, hi, valinit=start,
                       color="#f08a24" if i == 3 else "#2457d6")
            s.on_changed(lambda value, i=i: self.slider_moved(i, value))
            self.sliders.append(s)

        # end-effector target (inverse kinematics) - reach it with MoveJ or MoveL
        self.target_box = TextBox(fig.add_axes([0.72, 0.52, 0.12, 0.035]), "x, y, z  ", initial="0.5, 0.3, 0.6")
        button([0.85, 0.52, 0.055, 0.035], "MoveJ", lambda e: self.go_to_target("MoveJ"))
        button([0.91, 0.52, 0.055, 0.035], "MoveL", lambda e: self.go_to_target("MoveL"))
        fig.text(0.02, 0.03, "path:  - - -  MoveJ (joint motion)      ——  MoveL (linear motion)", fontsize=9)

        self.message = fig.text(0.64, 0.475, "", fontsize=9.5, color="#1f6f3f")

        # live D-H table
        table_ax = fig.add_axes([0.64, 0.2, 0.34, 0.22]); table_ax.axis("off")
        table_ax.set_title("D-H parameters  (blue = joint variable)", fontsize=10, loc="left")
        self.table = table_ax.table(cellText=[["", "", "", "", ""]] * 4,
                                    colLabels=["Joint", "a (m)", "α (°)", "d (m)", "θ (°)"],
                                    loc="upper center", cellLoc="center")
        self.table.auto_set_font_size(False); self.table.set_fontsize(10); self.table.scale(1, 1.4)

        self.info = fig.text(0.64, 0.04, "", fontsize=9.5, family="monospace")

    # ------------------------------------------------------------------ drawing
    def redraw(self):
        pts = rb.stick_points(self.q)          # base, shoulder, elbow, slide start, tip
        self.links.set_data_3d(pts[:4, 0], pts[:4, 1], pts[:4, 2])
        self.telescope.set_data_3d(pts[3:, 0], pts[3:, 1], pts[3:, 2])
        self.rev_joints.set_data_3d(pts[:3, 0], pts[:3, 1], pts[:3, 2])
        self.pris_joint.set_data_3d(pts[3:4, 0], pts[3:4, 1], pts[3:4, 2])
        self.tip.set_data_3d(pts[4:, 0], pts[4:, 1], pts[4:, 2])

        # remember where the end effector went and with which kind of motion
        self.trail = (self.trail + [(pts[4], self.motion)])[-400:]
        for line, kind in ((self.path_j, "MoveJ"), (self.path_l, "MoveL")):
            xs, ys, zs = [], [], []
            for p, m in self.trail:
                if m == kind:
                    xs.append(p[0]); ys.append(p[1]); zs.append(p[2])
                else:                                # gap in the line between segments
                    xs.append(np.nan); ys.append(np.nan); zs.append(np.nan)
            line.set_data_3d(np.array(xs), np.array(ys), np.array(zs))

        for art, c in zip(self.cube_art, self.cubes):
            art.set_verts(cube_faces(c))

        # D-H table: joint 4 is prismatic, so its theta is fixed and d is the variable
        for row, (a, alpha, d, theta) in enumerate(rb.dh_table(self.q), start=1):
            theta_text = f"{theta / rb.DEG:.1f}" if row < 4 else "0 (fixed)"
            cells = [f"{row} ({'P' if row == 4 else 'R'})", f"{a:.2f}", f"{alpha / rb.DEG:.0f}", f"{d:.3f}", theta_text]
            for col, text in enumerate(cells):
                cell = self.table[row, col]
                cell.get_text().set_text(text)
                variable = (col == 4 and row < 4) or (col == 3 and row == 4)
                cell.get_text().set_color("#2457d6" if variable else "black")
                cell.get_text().set_weight("bold" if variable else "normal")

        x, y, z = pts[4]
        self.info.set_text(f"end effector:  x = {x:.3f}   y = {y:.3f}   z = {z:.3f} m\n"
                           f"forearm angle: {(self.q[1] + self.q[2]) / rb.DEG:.1f}°\n"
                           f"manipulability: {rb.manipulability(self.q):.3f}")

        # keep the sliders showing the current joint values
        self.updating_sliders = True
        for i, s in enumerate(self.sliders):
            s.set_val(self.q[i] / rb.DEG if i < 3 else self.q[i])
        self.updating_sliders = False

    def say(self, text, good=True):
        self.message.set_text(text)
        self.message.set_color("#1f6f3f" if good else "#c0392b")

    # ------------------------------------------------------------------ animation
    def step(self, _frame):
        """Called by FuncAnimation.  Plays the queued frames in real time."""
        now = time.time()
        if self.queue:
            # skip frames if drawing is slow, so the motion keeps real speed
            n = max(1, int((now - self.last_time) / rb.DT))
            frame = None
            for _ in range(min(n, len(self.queue))):
                frame = self.queue.pop(0)
            self.q = frame["q"]
            self.cubes = frame["cubes"]
            self.motion = frame["motion"]
            self.say(frame["step"])
            self.redraw()
            if not self.queue:
                self.say("Done.")
        self.last_time = now

    def start_task(self, cube_numbers):
        if self.queue:
            return                                   # already moving
        frames, q, cubes = [], self.q, self.cubes
        for i in cube_numbers:
            sx, sy, lv = rb.SLOTS[i][:3]
            if np.allclose(cubes[i], [sx, sy, lv + rb.CUBE / 2]):
                continue                             # already on its shelf
            new = rb.plan_pick_and_place(i, q, cubes)
            frames += new
            q, cubes = new[-1]["q"], new[-1]["cubes"]
        if not frames:
            self.say("Those cubes are already on their shelves - press Reset.", False)
            return
        frames += rb.plan_home(q, cubes)
        self.queue = frames
        self.last_run = list(frames)
        self.trail = []

    def reset(self, _event=None):
        self.queue = []
        self.q = np.array(rb.HOME, dtype=float)
        self.cubes = [np.array(c) for c in rb.CUBES]
        self.trail = []
        self.say("Reset.")
        self.redraw()

    # ------------------------------------------------------------------ manual control
    def slider_moved(self, i, value):
        if self.updating_sliders or self.queue:
            return
        self.q = self.q.copy()
        self.q[i] = value * rb.DEG if i < 3 else value
        self.say(f"Joint {i + 1} moved - forward kinematics")
        self.redraw()

    def go_to_target(self, motion):
        """Move the end effector to the typed point.
        MoveJ: solve IK once for the target, then interpolate the joints.
        MoveL: go there in a straight line, solving IK at every step."""
        if self.queue:
            return
        try:
            x, y, z = [float(v) for v in self.target_box.text.split(",")]
        except ValueError:
            self.say("Type the target as   x, y, z   in metres", False)
            return

        if motion == "MoveJ":
            q = rb.inverse_kinematics_any(x, y, z, self.q)
            if q is None:
                self.say(f"({x}, {y}, {z}) is out of reach", False)
                return
            path = rb.move_j(self.q, q, 2.0)
        else:
            try:
                path = rb.move_l_free(self.q, [x, y, z], 2.5)
            except ValueError:
                self.say(f"No straight line from here to ({x}, {y}, {z}) - try MoveJ", False)
                return
            q = path[-1]

        error = np.linalg.norm(rb.end_effector(q) - [x, y, z]) * 1000    # check IK with FK
        text = f"{motion}  to ({x}, {y}, {z})  -  IK checked with FK, error {error:.4f} mm"
        self.queue = [{"q": qq, "cubes": self.cubes, "motion": motion, "step": text} for qq in path]
        self.last_run = list(self.queue)

    # ------------------------------------------------------------------ extras
    def toggle_workspace(self, _event=None):
        if self.workspace is None:
            p = rb.workspace_points()
            self.workspace = self.ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=5, c="#7b5fd6",
                                             alpha=0.35, zorder=0)
            self.say("Workspace: every dot is a point the end effector can reach")
        else:
            self.workspace.set_visible(not self.workspace.get_visible())

    def joint_graphs(self, _event=None):
        if not self.last_run:
            self.say("Run a pick first, then open the joint graphs.", False)
            return
        q = np.array([f["q"] for f in self.last_run])
        t = np.arange(len(q)) * rb.DT
        fig, axes = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
        fig.suptitle("Joint values during the last run")
        labels = ["θ1 base (°)", "θ2 shoulder (°)", "θ3 elbow (°)", "d4 telescope (m)"]
        linear = [f["motion"] == "MoveL" for f in self.last_run]
        for i, axis in enumerate(axes):
            values = q[:, i] / rb.DEG if i < 3 else q[:, i]
            axis.plot(t, values, color="#f08a24" if i == 3 else "#2457d6")
            # green bands = MoveL (linear) parts, the rest is MoveJ
            axis.fill_between(t, 0, 1, where=linear, color="#1f9d55", alpha=0.12,
                              transform=axis.get_xaxis_transform(), lw=0)
            axis.set_ylabel(labels[i])
            axis.grid(alpha=0.3)
        axes[0].set_title("green bands = MoveL (linear), white = MoveJ (joint)", fontsize=9)
        axes[-1].set_xlabel("time (s)")
        fig.tight_layout()
        fig.show()
        return fig


if __name__ == "__main__":
    sim = Simulation()
    plt.show()
