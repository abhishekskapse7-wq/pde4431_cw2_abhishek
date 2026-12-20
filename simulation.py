"""
simulation.py  -  Manipulator Kinematics: R-R-R-P shelf loading robot

Run it with:   python simulation.py

The window has a 3D stick diagram of the robot on the left and four sections
on the right:
  Simulation              Pick 1 / 2 / 3, Run All, Pause / Resume, Reset
  Forward Kinematics      one slider per joint, tool position from the D-H matrices
  Inverse Kinematics      type X, Y, Z and press Move to Target (or Enter)
  Standard DH Parameters  the live D-H table
Below the 3D view: Workspace and Coordinate Frames check boxes, Joint Graphs.
"""

import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.widgets import Button, CheckButtons, Slider, TextBox
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import robot as rb

CUBE_COLOURS = ["#e4572e", "#29a19c", "#f3a712"]
BLUE, ORANGE, GREEN, RED = "#2457d6", "#f08a24", "#1f7a3f", "#c0392b"
PANEL_X = 0.645            # left edge of the right-hand panel (figure fraction)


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
        self.cycle = None        # which pick-and-place cycle is playing
        self.paused = False
        self.target = None       # point typed into the Inverse Kinematics boxes
        self.updating_sliders = False
        self.play_time = 0.0     # how far into the queued motion we are (s)
        self.last_time = time.time()
        self.last_key = None
        self.background = None   # saved picture of everything that doesn't move

        self.fig = plt.figure("Manipulator Kinematics", figsize=(14, 8.2), facecolor="white")
        # remember the last key pressed (connected before the text boxes, so it
        # runs first) - used to tell an Enter key press from a click elsewhere
        self.fig.canvas.mpl_connect("key_press_event", self.remember_key)
        self.ax = self.fig.add_axes([0.0, 0.12, 0.62, 0.87], projection="3d")
        self.draw_scene()
        self.make_controls()

        # Blitting (keeps the animation smooth): the parts that move are marked
        # "animated", so a normal redraw leaves them out. That redraw is saved as a
        # background picture, and each frame we only paste the background back and
        # draw the moving parts on top - much faster than redrawing the whole window.
        self.moving = [self.links, self.telescope, self.rev_joints, self.pris_joint, self.tip,
                       self.path_j, self.path_l, self.target_mark, self.frame_lines[0],
                       self.frame_lines[1], self.frame_lines[2], self.status, self.tool_text,
                       self.error_text] + self.frame_labels + self.variable_text + self.cube_art
        for s in self.sliders:                     # the sliders' moving parts too
            self.moving += [s.poly, s._handle, s.valtext]
        for artist in self.moving:
            artist.set_animated(True)
        self.fig.canvas.mpl_connect("draw_event", self.on_full_draw)
        self.redraw()

        # a timer calls self.step about 60 times a second
        self.timer = self.fig.canvas.new_timer(interval=16)
        self.timer.add_callback(self.step)
        self.timer.start()

    # ------------------------------------------------------------------ scene
    def draw_scene(self):
        ax = self.ax
        ax.set_xlim(-0.6, 1.1); ax.set_ylim(-0.85, 0.85); ax.set_zlim(0, 1.3)
        ax.set_box_aspect((1.7, 1.7, 1.3), zoom=1.05)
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
        self.links = ax.plot([], [], [], color=BLUE, lw=4, zorder=6)[0]
        self.telescope = ax.plot([], [], [], color=ORANGE, lw=4, zorder=6)[0]
        self.rev_joints = ax.plot([], [], [], "o", color="white", mec="k", mew=2, ms=10, zorder=7)[0]
        self.pris_joint = ax.plot([], [], [], "s", color="white", mec=ORANGE, mew=2, ms=9, zorder=7)[0]
        self.tip = ax.plot([], [], [], "o", color="k", ms=5, zorder=8)[0]
        # end-effector path: thin grey dashed = MoveJ, thin green = MoveL
        self.path_j = ax.plot([], [], [], color="#8a8f98", lw=1, ls="--", zorder=4)[0]
        self.path_l = ax.plot([], [], [], color="#1f9d55", lw=1.3, zorder=4)[0]
        # target marker for Inverse Kinematics
        self.target_mark = ax.plot([], [], [], "x", color=RED, ms=9, mew=2, zorder=9)[0]
        # D-H coordinate frames: one line object per axis colour (x red, y green, z blue)
        self.frame_lines = [ax.plot([], [], [], color=c, lw=1.4, zorder=8)[0] for c in ("r", "g", "b")]
        self.frame_labels = [ax.text(0, 0, 0, "", fontsize=7.5, zorder=9) for _ in range(4)]
        self.workspace_lines = []

    # ------------------------------------------------------------------ controls
    def make_controls(self):
        fig = self.fig
        x0 = PANEL_X

        def heading(y, text):
            fig.text(x0, y, text, fontsize=11.5, weight="bold")

        def button(rect, text, action):
            b = Button(fig.add_axes(rect), text, color="#e6e6e6", hovercolor="#d0d0d0")
            b.on_clicked(action)
            return b

        fig.text(x0, 0.958, "Manipulator Kinematics", fontsize=16, weight="bold")
        fig.text(x0, 0.93, "R-R-R-P | Shelf Loading Robot", fontsize=10.5)

        # --- Simulation ------------------------------------------------------
        heading(0.885, "Simulation")
        w, gap = 0.105, 0.012
        self.buttons = [
            button([x0, 0.835, w, 0.04], "Pick 1", lambda e: self.start_task([0])),
            button([x0 + w + gap, 0.835, w, 0.04], "Pick 2", lambda e: self.start_task([1])),
            button([x0 + 2 * (w + gap), 0.835, w, 0.04], "Pick 3", lambda e: self.start_task([2])),
            button([x0, 0.788, w, 0.04], "Run All", lambda e: self.start_task([0, 1, 2])),
            button([x0 + w + gap, 0.788, w, 0.04], "Pause", self.pause),
            button([x0 + 2 * (w + gap), 0.788, w, 0.04], "Reset", self.reset),
        ]
        self.pause_button = self.buttons[4]
        self.status = fig.text(x0, 0.758, "Ready", fontsize=10, color=GREEN)

        # --- Forward Kinematics ------------------------------------------------
        heading(0.712, "Forward Kinematics")
        names = ["θ₁  Base", "θ₂  Shoulder", "θ₃  Elbow", "q₄  Extension"]
        self.sliders = []
        for i, name in enumerate(names):
            lo, hi = rb.LIMITS[i]
            if i < 3:                                  # revolute: degrees
                lo, hi, start, fmt = lo / rb.DEG, hi / rb.DEG, self.q[i] / rb.DEG, "%.1f°"
            else:                                      # prismatic: metres
                start, fmt = self.q[i], "%.3f m"
            s = Slider(fig.add_axes([x0 + 0.075, 0.672 - 0.035 * i, 0.19, 0.022]), name, lo, hi,
                       valinit=start, valfmt=fmt, initcolor="none",
                       color=ORANGE if i == 3 else BLUE)
            s.label.set_fontsize(9.5)
            s.valtext.set_fontsize(9.5)
            s.on_changed(lambda value, i=i: self.slider_moved(i, value))
            self.sliders.append(s)
        self.tool_text = fig.text(x0, 0.527, "", fontsize=10, family="monospace")

        # --- Inverse Kinematics ------------------------------------------------
        heading(0.482, "Inverse Kinematics")
        self.target_boxes = []
        for k, axis in enumerate("XYZ"):
            tb = TextBox(fig.add_axes([x0 + 0.02 + 0.112 * k, 0.437, 0.075, 0.032]), axis + " ",
                         initial=["0.5", "0.3", "0.6"][k])
            tb.on_submit(self.enter_pressed)
            self.target_boxes.append(tb)
        self.buttons.append(button([x0, 0.387, 0.15, 0.04], "Move to Target", self.go_to_target))
        self.error_text = fig.text(x0 + 0.165, 0.4, "Error: -", fontsize=10)

        # --- Standard DH Parameters -------------------------------------------
        heading(0.335, "Standard DH Parameters")
        table_ax = fig.add_axes([x0, 0.09, 0.33, 0.235]); table_ax.axis("off")
        self.table = table_ax.table(cellText=[[""] * 5] * 4,
                                    colLabels=["Joint", "θ (°)", "d (m)", "a (m)", "α (°)"],
                                    loc="upper center", cellLoc="center")
        self.table.auto_set_font_size(False); self.table.set_fontsize(10); self.table.scale(1, 1.55)
        for col in range(5):
            self.table[0, col].get_text().set_weight("bold")
        fig.text(x0, 0.075, "Standard DH:  Aᵢ = RotZ(θᵢ) · TransZ(dᵢ) · TransX(aᵢ) · RotX(αᵢ)      "
                 "blue = joint variable", fontsize=8.5)

        # The constant entries are written once. The 4 joint variables (θ1-θ3 and
        # d4 = 0.28 + q4) are separate labels placed over their cells, so only those
        # numbers are redrawn while the robot moves.
        self.variable_cells = [(1, 1), (2, 1), (3, 1), (4, 2)]          # (row, column)
        for row, (a, alpha, d, theta) in enumerate(rb.dh_table(self.q), start=1):
            cells = [f"{row} ({'P' if row == 4 else 'R'})", f"{theta / rb.DEG:.1f}", f"{d:.3f}",
                     f"{a:.3f}", f"{alpha / rb.DEG:.1f}"]
            for col, text in enumerate(cells):
                self.table[row, col].get_text().set_text("" if (row, col) in self.variable_cells else text)
        self.variable_text = [table_ax.text(0, 0, "", ha="center", va="center", fontsize=10, weight="bold",
                                            color=BLUE, transform=table_ax.transAxes)
                              for _ in self.variable_cells]

        # --- below the 3D view --------------------------------------------------
        self.checks = CheckButtons(fig.add_axes([0.03, 0.02, 0.17, 0.075], frame_on=False),
                                   ["Workspace", "Coordinate Frames"], [False, False])
        self.checks.on_clicked(self.view_option)
        self.buttons.append(button([0.22, 0.04, 0.1, 0.04], "Joint Graphs", self.joint_graphs))
        fig.legend(handles=[Line2D([], [], color="#8a8f98", lw=1, ls="--", label="MoveJ (joint motion)"),
                            Line2D([], [], color="#1f9d55", lw=1.3, label="MoveL (linear motion)")],
                   loc="lower left", bbox_to_anchor=(0.34, 0.025), frameon=False, fontsize=9)

    # ------------------------------------------------------------------ drawing
    def redraw(self):
        pts = rb.stick_points(self.q)          # base, shoulder, elbow, slide start, tip
        self.links.set_data_3d(pts[:4, 0], pts[:4, 1], pts[:4, 2])
        self.telescope.set_data_3d(pts[3:, 0], pts[3:, 1], pts[3:, 2])
        self.rev_joints.set_data_3d(pts[:3, 0], pts[:3, 1], pts[:3, 2])
        self.pris_joint.set_data_3d(pts[3:4, 0], pts[3:4, 1], pts[3:4, 2])
        self.tip.set_data_3d(pts[4:, 0], pts[4:, 1], pts[4:, 2])

        # remember where the end effector went and with which kind of motion
        if self.motion in ("MoveJ", "MoveL"):
            self.trail = (self.trail + [(pts[4], self.motion)])[-900:]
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

        frames = rb.forward_kinematics(self.q)
        if self.checks.get_status()[1]:
            self.draw_frames(frames)

        # D-H table joint variables: theta for joints 1-3, d4 = 0.28 + q4 for joint 4
        table = rb.dh_table(self.q)
        for label, (row, col) in zip(self.variable_text, self.variable_cells):
            a, alpha, d, theta = table[row - 1]
            label.set_text(f"{theta / rb.DEG:.1f}" if col == 1 else f"{d:.3f}")

        # tool position = last column of the final transformation matrix 0T4
        x, y, z = frames[-1][:3, 3]
        self.tool_text.set_text(f"Tool (m)    X: {x:6.3f}    Y: {y:6.3f}    Z: {z:6.3f}")

        self.sync_sliders()
        self.show()

    def draw_frames(self, frames):
        """Draw the coordinate axes of every D-H frame using its rotation matrix.
        Frames 2 and 3 share the same origin (a3 = d3 = 0), so they get one label."""
        length = 0.08
        xs, ys, zs = [[], [], []], [[], [], []], [[], [], []]
        for T in frames:
            origin, R = T[:3, 3], T[:3, :3]
            for k in range(3):                       # column k of R is the frame's x, y or z axis
                axis = R[:, k]
                end = origin + length * axis
                side = R[:, (k + 1) % 3]
                # shaft plus a small arrow head
                head1 = end - 0.025 * axis + 0.012 * side
                head2 = end - 0.025 * axis - 0.012 * side
                for p in (origin, end, head1, end, head2, [np.nan] * 3):
                    xs[k].append(p[0]); ys[k].append(p[1]); zs[k].append(p[2])
        for k in range(3):
            self.frame_lines[k].set_data_3d(np.array(xs[k]), np.array(ys[k]), np.array(zs[k]))
        names = [("0", frames[0]), ("1", frames[1]), ("2,3", frames[2]), ("4", frames[4])]
        for label, (name, T) in zip(self.frame_labels, names):
            p = T[:3, 3]
            label.set_position_3d((p[0] - 0.03, p[1], p[2] + 0.03))
            label.set_text("{" + name + "}")

    def hide_frames(self):
        for line in self.frame_lines:
            line.set_data_3d([], [], [])
        for label in self.frame_labels:
            label.set_text("")

    def sync_sliders(self):
        """Make the sliders show the current joint values (without triggering
        their callbacks or a full redraw, so the animation stays fast)."""
        self.updating_sliders = True
        for i, s in enumerate(self.sliders):
            s.drawon = False
            s.set_val(self.q[i] / rb.DEG if i < 3 else self.q[i])
            s.drawon = True
        self.updating_sliders = False

    def on_full_draw(self, _event):
        """After a normal (full) redraw: save it as the background and put the
        moving parts on top."""
        # put the 4 variable labels exactly over their table cells
        for label, (row, col) in zip(self.variable_text, self.variable_cells):
            cell = self.table[row, col]
            label.set_position((cell.get_x() + cell.get_width() / 2, cell.get_y() + cell.get_height() / 2))
        self.background = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self.draw_moving_parts()

    def draw_moving_parts(self):
        for artist in self.moving:
            if hasattr(artist, "do_3d_projection"):      # 3D shapes must be projected first
                artist.do_3d_projection()
            self.fig.draw_artist(artist)

    def show(self):
        """Update the screen: fast blit if we have a background, otherwise a full redraw."""
        canvas = self.fig.canvas
        if self.background is None or not getattr(canvas, "supports_blit", False):
            canvas.draw_idle()
            return
        canvas.restore_region(self.background)
        self.draw_moving_parts()
        canvas.blit(self.fig.bbox)
        canvas.flush_events()

    def say(self, text, colour=GREEN):
        self.status.set_text(text)
        self.status.set_color(colour)

    # ------------------------------------------------------------------ animation
    def step(self):
        """Called by the timer.  Plays the queued motion in real time.
        The planned frames are 1/30 s apart; between two of them the joint values
        are blended, so the motion stays smooth whatever the screen refresh rate."""
        now = time.time()
        if self.queue and not self.paused:
            self.play_time += now - self.last_time
            position = self.play_time / rb.DT          # e.g. 41.6 = 60% of the way from frame 41 to 42
            k = int(position)
            if k >= len(self.queue) - 1:               # reached the end
                self.finish_motion(self.queue[-1])
            else:
                a, b = self.queue[k], self.queue[k + 1]
                if a.get("cycle") != self.cycle:       # a new pick-and-place starts:
                    self.cycle = a.get("cycle")        # clear the old path so they don't overlap
                    if self.cycle is not None:
                        self.trail = []
                t = position - k
                self.q = (1 - t) * np.array(a["q"]) + t * np.array(b["q"])
                self.cubes = [(1 - t) * np.array(ca) + t * np.array(cb) for ca, cb in zip(a["cubes"], b["cubes"])]
                self.motion = a["motion"]
                self.say(a["status"])
                self.redraw()
        self.last_time = now

    def finish_motion(self, frame):
        self.q, self.cubes, self.motion = np.array(frame["q"]), frame["cubes"], frame["motion"]
        self.queue = []
        if self.target is not None:                    # it was a Move to Target
            # calculate the difference between the target and the actual position
            actual = rb.forward_kinematics(self.q)[-1][:3, 3]
            error = np.sqrt(np.sum((np.array(self.target) - actual) ** 2)) * 1000     # m -> mm
            self.error_text.set_text(f"Error: {error:.3f} mm")
            self.error_text.set_color("black")
            self.say("Target reached")
        else:
            self.say("Task completed")
        self.redraw()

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
            self.say("Cube already placed - press Reset", RED)
            self.show()
            return
        frames += rb.plan_home(q, cubes)
        self.target = None                           # a new sequence clears the IK target
        self.target_mark.set_data_3d([], [], [])
        self.error_text.set_text("Error: -")
        self.error_text.set_color("black")
        self.start_motion(frames)

    def start_motion(self, frames):
        self.play_time = 0.0
        self.paused = False
        self.pause_button.label.set_text("Pause")
        self.queue = frames
        self.last_run = list(frames)
        self.last_time = time.time()
        self.fig.canvas.draw_idle()

    def pause(self, _event=None):
        if not self.queue:
            return
        self.paused = not self.paused
        self.pause_button.label.set_text("Resume" if self.paused else "Pause")
        self.say("Paused" if self.paused else self.queue[min(int(self.play_time / rb.DT), len(self.queue) - 1)]["status"])
        self.fig.canvas.draw_idle()                  # the button label is part of the background

    def reset(self, _event=None):
        self.queue = []
        self.paused = False
        self.pause_button.label.set_text("Pause")
        self.q = np.array(rb.HOME, dtype=float)
        self.cubes = [np.array(c) for c in rb.CUBES]
        self.trail = []
        self.cycle = None
        self.motion = "MoveJ"
        self.target = None
        self.target_mark.set_data_3d([], [], [])
        self.error_text.set_text("Error: -")
        self.error_text.set_color("black")
        self.say("Reset")
        self.redraw()
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------ forward kinematics
    def slider_moved(self, i, value):
        if self.updating_sliders or self.queue:
            return
        self.q = self.q.copy()
        value = value * rb.DEG if i < 3 else value
        # check whether the joint value is within its limits (clip it if not)
        self.q[i] = np.clip(value, *rb.LIMITS[i])
        self.motion = "manual"                       # manual moves don't add to the path
        self.say("Forward kinematics")
        self.redraw()

    # ------------------------------------------------------------------ inverse kinematics
    def remember_key(self, event):
        self.last_key = event.key

    def enter_pressed(self, _text):
        # on_submit also fires when the user clicks out of a box, so only move on Enter
        if self.last_key == "enter":
            self.go_to_target()

    def go_to_target(self, _event=None):
        """Move to Target: IK for the typed point, then a smooth joint-space move."""
        if self.queue:
            return
        # read and check the typed coordinates
        try:
            x, y, z = [float(tb.text) for tb in self.target_boxes]
        except ValueError:
            self.error_text.set_text("Enter X, Y and Z in metres")
            self.error_text.set_color(RED)
            self.show()
            return

        # calculate the required joint angles using inverse kinematics
        # (the solution closest to the current configuration, within the joint limits)
        q = rb.inverse_kinematics_any(x, y, z, self.q)
        if q is None or not rb.within_limits(q):
            self.error_text.set_text("No valid IK solution found")
            self.error_text.set_color(RED)
            self.show()
            return

        self.target = (x, y, z)
        self.target_mark.set_data_3d([x], [y], [z])
        self.error_text.set_text("Error: -")
        self.error_text.set_color("black")
        path = rb.move_j(self.q, q)                  # joint-space interpolation
        self.trail = []
        self.cycle = None
        self.start_motion([{"q": qq, "cubes": self.cubes, "motion": "MoveJ", "cycle": None,
                            "status": "Moving to target"} for qq in path])

    # ------------------------------------------------------------------ view options
    def view_option(self, label):
        workspace_on, frames_on = self.checks.get_status()
        if label == "Workspace":
            if workspace_on and not self.workspace_lines:
                self.build_workspace()
            for line in self.workspace_lines:
                line.set_visible(workspace_on)
        if label == "Coordinate Frames" and not frames_on:
            self.hide_frames()
        self.redraw()
        self.fig.canvas.draw_idle()                  # the workspace is part of the background

    def build_workspace(self):
        """Wireframe of the workspace boundary.  The boundary curves come from
        robot.workspace_boundary() (sampled in the arm's vertical plane); turning
        them about the base axis over the base joint range gives the 3D surface."""
        curves = rb.workspace_boundary()
        lo, hi = rb.LIMITS[0]
        style = dict(color="#7fa7d9", lw=0.5, alpha=0.6, zorder=0)
        for curve in curves:
            r, z = curve[:, 0], curve[:, 1]
            # meridians: the boundary curve drawn at several base angles
            for a in np.linspace(lo, hi, 13):
                self.workspace_lines.append(self.ax.plot(r * np.cos(a), r * np.sin(a), z, **style)[0])
            # parallels: circles through some of the boundary points
            ring = np.linspace(lo, hi, 60)
            for k in range(0, len(r), max(1, len(r) // 10)):
                self.workspace_lines.append(
                    self.ax.plot(r[k] * np.cos(ring), r[k] * np.sin(ring), np.full_like(ring, z[k]), **style)[0])

    # ------------------------------------------------------------------ joint graphs
    def joint_graphs(self, _event=None):
        if not self.last_run:
            self.say("Run a pick first", RED)
            self.show()
            return
        q = np.array([f["q"] for f in self.last_run])
        t = np.arange(len(q)) * rb.DT
        fig, axes = plt.subplots(4, 1, figsize=(8, 8), sharex=True, num="Joint Graphs")
        fig.suptitle("Joint values during the last motion")
        labels = ["θ₁ base (°)", "θ₂ shoulder (°)", "θ₃ elbow (°)", "q₄ extension (m)"]
        linear = [f["motion"] == "MoveL" for f in self.last_run]
        for i, axis in enumerate(axes):
            values = q[:, i] / rb.DEG if i < 3 else q[:, i]
            axis.plot(t, values, color=ORANGE if i == 3 else BLUE)
            # light green bands = MoveL (linear) parts, the rest is MoveJ
            axis.fill_between(t, 0, 1, where=linear, color="#1f9d55", alpha=0.12,
                              transform=axis.get_xaxis_transform(), lw=0)
            axis.set_ylabel(labels[i])
            axis.grid(alpha=0.3)
        axes[0].set_title("green bands = MoveL (linear motion), white = MoveJ (joint motion)", fontsize=9)
        axes[-1].set_xlabel("time (s)")
        fig.tight_layout()
        fig.show()
        return fig


if __name__ == "__main__":
    sim = Simulation()          # keep a reference so the widgets aren't garbage collected
    plt.show()
