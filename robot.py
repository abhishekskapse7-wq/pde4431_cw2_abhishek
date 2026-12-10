"""
PDE4431 CW2 - Shelf Loader: kinematics engine for a 4-joint R-R-R-P manipulator.

This single Python file does ALL of the robotics:
    * standard Denavit-Hartenberg forward kinematics
    * inverse kinematics (closed form)
    * pick-and-place trajectory planning (quintic profiles + straight lines)
    * collision checking: arm vs bookcase, floor, cubes and itself, using a
      geometric model that matches the 3D drawing
It is pure Python (no numpy); sim.py draws the robot with matplotlib using the
results computed here.

Mechanical layout (like an industrial arm, base bolted to the floor)
--------------------------------------------------------------------
J1  base yaw        - the turret turns on a fixed pedestal
J2  shoulder pitch  - 0.65 m above the floor
J3  elbow pitch
J4  telescopic forearm (PRISMATIC) - a three-stage telescope: an outer sleeve on
    the elbow and three nested tubes, the last one carrying the gripper.  Each
    tube extends a third of the stroke, so the retracted forearm is short and
    nothing ever sticks out behind the elbow.

Standard D-H  (T = Rz(theta) Tz(d) Tx(a) Rx(alpha))
 i  joint            type  theta        d            a      alpha   range
 1  base yaw          R    th1          0.65         0      90      -170..170 deg
 2  shoulder pitch    R    th2          0            0.40   0       -45..110 deg
 3  elbow pitch       R    th3 + 90     0            0      90      -150..150 deg
 4  telescopic arm    P    0            0.32 + d4    0      0       d4 = 0..0.375 m
(The +90 deg offset and alpha3 = 90 deg point z3 along the forearm, so the
 prismatic joint slides the gripper straight along the forearm.)
"""
from __future__ import annotations

import math

DEG = math.pi / 180.0

# ------------------------------------------------------------------ robot geometry
H = 0.65             # m  shoulder height (d1)
L1 = 0.40            # m  upper arm (a2)
D4 = 0.32            # m  elbow -> tool point with the telescope fully retracted
STROKE = 0.375       # m  telescope stroke (three stages of 0.125 m)
BASE_R, BASE_TOP = 0.17, 0.17   # m  short fixed floor base with the turntable on top
COLUMN_R = 0.09      # m  slim rotating column from the turntable up to the shoulder housing
PEDESTAL_TOP = 0.43  # m  top of the slim column (the shoulder housing starts here)
HOUSING = (0.13, 0.43, 0.74)   # m  shoulder housing on the turret: radius, bottom, top  # m  top of the turret (shoulder housing sits above it)
CUBE = 0.06          # m  cube edge

JOINTS = [
    # name,              type, theta,     d,   a,   alpha,     min,        max
    ("Base yaw",          "R", 0.0,       H,   0.0, 90 * DEG,  -170 * DEG, 170 * DEG),
    ("Shoulder pitch",    "R", 0.0,       0.0, L1,  0.0,       -45 * DEG,  110 * DEG),
    ("Elbow pitch",       "R", 90 * DEG,  0.0, 0.0, 90 * DEG,  -150 * DEG, 150 * DEG),
    ("Telescopic forearm", "P", 0.0,      D4,  0.0, 0.0,       0.0,        STROKE),
]
N = len(JOINTS)
QMIN = [j[6] for j in JOINTS]
QMAX = [j[7] for j in JOINTS]
HOME = [90 * DEG, 50 * DEG, -120 * DEG, 0.0]
VMAX = [60 * DEG, 50 * DEG, 70 * DEG, 0.25]        # joint speed limits

# collision model (sizes match the 3D drawing)
R_UPPER = 0.055      # m  upper arm
SLEEVE = (0.03, D4 - 0.08, 0.05)   # outer sleeve: from, to (m from the elbow), radius
R_ROD = 0.03         # m  innermost telescope tube
GRIP_BACK = 0.08     # m  palm starts this far behind the tool point
SAFETY = 0.02        # m  minimum clearance for the arm
GRIP_SAFETY = 0.005  # m  minimum clearance for the gripper and carried cube

# ------------------------------------------------------------------ scene
SHELF_FRONT, SHELF_BACK = 0.76, 1.06
SHELF_HALF_W = 0.46
PANEL = 0.025
BOARD_TOPS = [0.20, 0.45, 0.70]
TOP_CAP = 1.00
SLOTS = [
    (0.86, 0.24, BOARD_TOPS[0]),       # slot 1: low level, left
    (0.86, 0.00, BOARD_TOPS[1]),       # slot 2: middle level, centre
    (0.86, -0.24, BOARD_TOPS[2]),      # slot 3: top level, right
]
CUBE_R = 0.39
CUBES_START = [(CUBE_R * math.cos(a * DEG), CUBE_R * math.sin(a * DEG), CUBE / 2)
               for a in (125, 165, -150)]
CUBE_COLOURS = ["#e4572e", "#29a19c", "#f3a712"]
PRE_R = 0.68         # m  tool point radius in front of a slot (gripper + cube outside the bookcase)
RISE = 0.05          # m  gripper rises this far above the cube centre after releasing it


def shelf_boxes():
    f, b, w, t = SHELF_FRONT, SHELF_BACK, SHELF_HALF_W, PANEL
    boxes = [
        ("left side panel", (f, w - t, 0.0), (b, w, TOP_CAP)),
        ("right side panel", (f, -w, 0.0), (b, -w + t, TOP_CAP)),
        ("back panel", (b - t, -w, 0.0), (b, w, TOP_CAP)),
        ("plinth", (f, -w, 0.0), (b, w, 0.06)),
        ("top", (f, -w, TOP_CAP - t), (b, w, TOP_CAP)),
    ]
    for k, top in enumerate(BOARD_TOPS):
        boxes.append((f"level {k + 1} board", (f, -w, top - t), (b, w, top)))
    return boxes


BOXES = shelf_boxes()


# ------------------------------------------------------------------ vector helpers
def add(a, b): return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
def sub(a, b): return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
def mul(a, s): return [a[0] * s, a[1] * s, a[2] * s]
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def norm(a): return math.sqrt(dot(a, a))
def unit(a):
    n = norm(a)
    return mul(a, 1 / n) if n > 1e-12 else [0.0, 0.0, 0.0]
def cross(a, b): return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def dh(theta, d, a, alpha):
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return [[ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0]]


# ------------------------------------------------------------------ forward kinematics
def link_params(i, qi):
    _, kind, theta, d, a, alpha, _, _ = JOINTS[i]
    if kind == "R":
        return qi + theta, d, a, alpha
    return theta, qi + d, a, alpha


def fk_all(q):
    """[T0, T1, T2, T3, T4] in the world frame (T3 and T4 share the elbow origin
    and the forearm direction; T4 is the tool point)."""
    T = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    frames = [T]
    for i in range(N):
        T = matmul(T, dh(*link_params(i, q[i])))
        frames.append(T)
    return frames


def _o(T): return [T[0][3], T[1][3], T[2][3]]


def tip(q): return _o(fk_all(q)[-1])


def skeleton(q):
    """Key points: floor, shoulder, elbow, tool point."""
    fr = fk_all(q)
    return [[0.0, 0.0, 0.0], _o(fr[1]), _o(fr[2]), _o(fr[4])]


def within_limits(q, tol=1e-9):
    return all(QMIN[i] - tol <= q[i] <= QMAX[i] + tol for i in range(N))


def approach_angle(q):
    """Forearm angle from horizontal (deg); -90 = gripper pointing at the floor."""
    return (q[1] + q[2]) / DEG


# ------------------------------------------------------------------ Jacobian
def jacobian(q):
    """Linear-velocity Jacobian Jv (3 x 4): column i is how fast the end
    effector moves for a unit speed of joint i.
        revolute joint i:   z(i-1) x (p_end - p(i-1))
        prismatic joint i:  z(i-1)
    where z(i-1) and p(i-1) are the axis and origin of frame i-1."""
    fr = fk_all(q)
    pe = _o(fr[-1])
    cols = []
    for i, j in enumerate(JOINTS):
        z = [fr[i][0][2], fr[i][1][2], fr[i][2][2]]
        cols.append(cross(z, sub(pe, _o(fr[i]))) if j[1] == "R" else z)
    return [[cols[c][r] for c in range(N)] for r in range(3)]


def manipulability(q):
    """Yoshikawa manipulability w = sqrt(det(Jv Jv^T)).  It is 0 at a
    singularity (the end effector cannot move in some direction) and grows
    the more freely the arm can move."""
    J = jacobian(q)
    M = [[sum(J[r][k] * J[c][k] for k in range(N)) for c in range(3)] for r in range(3)]
    det = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
           - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
           + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
    return math.sqrt(max(det, 0.0))


# ------------------------------------------------------------------ inverse kinematics
def ik_approach(x, y, z, phi_deg, prefer_d=None):
    """Closed-form IK with the forearm at angle phi to the horizontal.
    With phi fixed, the elbow lies on the line back from the target, and it must
    also lie on the circle of radius L1 around the shoulder: a quadratic in the
    forearm length d.  Returns the solution nearest prefer_d (or the shorter one)."""
    phi = phi_deg * DEG
    th1 = math.atan2(y, x)
    wr, wz = math.hypot(x, y), z - H             # target relative to the shoulder
    ur, uz = math.cos(phi), math.sin(phi)
    b = wr * ur + wz * uz
    disc = b * b - (wr * wr + wz * wz - L1 * L1)
    if disc < 0:
        return None
    sols = []
    for d in (b - math.sqrt(disc), b + math.sqrt(disc)):
        er, ez = wr - d * ur, wz - d * uz
        th2 = math.atan2(ez, er)
        q = [th1, th2, phi - th2, d - D4]
        q[2] = (q[2] + math.pi) % (2 * math.pi) - math.pi
        if within_limits(q):
            sols.append(q)
    if not sols:
        return None
    ref = D4 if prefer_d is None else prefer_d
    return min(sols, key=lambda s: abs(s[3] + D4 - ref))


def _planar(r, dz, L2, elbow_up):
    D = (r * r + dz * dz - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if abs(D) > 1:
        return None
    a = -math.acos(D) if elbow_up else math.acos(D)          # forearm relative to upper arm
    th2 = math.atan2(dz, r) - math.atan2(L2 * math.sin(a), L1 + L2 * math.cos(a))
    return th2, a


def ik_position(x, y, z, q_now=None, carrying=False, cubes=None, exclude=()):
    """Position-only IK for dragging the gripper.  4 joints for 3 coordinates:
    the telescope keeps its length if possible; otherwise the nearest length that
    gives a SAFE (collision-free) pose is used."""
    q_now = q_now or HOME
    th1 = math.atan2(y, x)
    if not (QMIN[0] <= th1 <= QMAX[0]):
        return None, "outside the base rotation range"
    r, dz = math.hypot(x, y), z - H
    steps = 140
    cand = [q_now[3]] + sorted((STROKE * k / steps for k in range(steps + 1)),
                               key=lambda d: abs(d - q_now[3]))
    reason = "out of reach"
    for d4 in cand:
        sols = [s for s in (_planar(r, dz, D4 + d4, True), _planar(r, dz, D4 + d4, False)) if s]
        sols.sort(key=lambda s: abs(s[0] - q_now[1]) + abs(s[1] - q_now[2]))
        for s in sols:
            q = [th1, s[0], s[1], d4]
            if not within_limits(q):
                continue
            rep = check(q, carrying, cubes, exclude)
            if rep["safe"]:
                return q, ""
            reason = "blocked: would hit the " + rep["worst"]
    return None, reason


# ------------------------------------------------------------------ collision geometry
def _box_dist(p, lo, hi):
    dx = max(lo[0] - p[0], 0.0, p[0] - hi[0])
    dy = max(lo[1] - p[1], 0.0, p[1] - hi[1])
    dz = max(lo[2] - p[2], 0.0, p[2] - hi[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _seg_pts(a, b, n):
    return [add(a, mul(sub(b, a), k / n)) for k in range(n + 1)]


def _pt_seg(p, a, b):
    ab = sub(b, a)
    t = max(0.0, min(1.0, dot(sub(p, a), ab) / max(dot(ab, ab), 1e-12)))
    return norm(sub(p, add(a, mul(ab, t))))


STAGES = 3           # three-stage telescope (outer sleeve + 3 sliding tubes)
STAGE_R = [0.042, 0.036, 0.03]   # m  tube radii, largest first
INSET, OVERLAP = 0.015, 0.04     # m  tube shoulder inset, minimum overlap between tubes


def telescope(q):
    """Extents of the sleeve and the sliding tubes, in metres from the elbow along
    the forearm.  Every tube slides out by 1/STAGES of the extension, so the
    retracted telescope is short and nothing sticks out behind the elbow."""
    e = q[3]
    s0, s1, rs = SLEEVE
    out = [(s0, s1, rs)]
    for j in range(1, STAGES + 1):
        out.append((s0 + INSET * j + e * j / STAGES, s1 + e * j / STAGES, STAGE_R[j - 1]))
    return out


def robot_parts(q):
    fr = fk_all(q)
    sh, el, tp = _o(fr[1]), _o(fr[2]), _o(fr[4])
    fwd = [fr[4][0][2], fr[4][1][2], fr[4][2][2]]            # z4 = forearm direction
    hinge = [math.sin(q[0]), -math.cos(q[0]), 0.0]           # z1 = joint 2/3 axis
    up = cross(fwd, hinge)
    grip = []
    # palm: 8 to 3 cm behind the tool point, 12 cm wide, 5 cm tall
    # fingers: 3 cm behind to 2 cm past the tool point, at +-6 cm, 3 cm tall
    # (the space between the open fingers is empty, so only the finger plates count)
    for a0, a1, ws, h in ((-0.08, -0.03, (-0.06, 0.0, 0.06), 0.025),
                          (-0.03, 0.02, (-0.06, -0.05, 0.05, 0.06), 0.015)):
        for a in (a0, (a0 + a1) / 2, a1):
            for sw in ws:
                for sh_ in (-h, h):
                    grip.append(add(add(add(tp, mul(fwd, a)), mul(hinge, sw)), mul(up, sh_)))
    caps = [("upper arm", sh, el, R_UPPER)]
    names = ["forearm sleeve"] + [f"telescope stage {j}" for j in range(1, STAGES + 1)]
    for name, (s0, s1, rad) in zip(names, telescope(q)):
        caps.append((name, add(el, mul(fwd, s0)), add(el, mul(fwd, s1)), rad))
    return {"shoulder": sh, "elbow": el, "tip": tp, "fwd": fwd, "hinge": hinge,
            "grip": grip, "caps": caps}


def _base(p):
    """Distance from p to the robot's own base: floor base + slim column."""
    return min(_cyl(p, BASE_R, 0.0, BASE_TOP), _cyl(p, COLUMN_R, BASE_TOP, PEDESTAL_TOP))


def _cyl(p, rad, z0, z1):
    dr = max(math.hypot(p[0], p[1]) - rad, 0.0)
    dz = max(z0 - p[2], 0.0, p[2] - z1)
    return math.hypot(dr, dz)


def check(q, carrying=False, cubes=None, exclude=()):
    """Clearances of every relevant pair.  'safe' is True when the arm keeps
    SAFETY from everything and the gripper / carried cube keep GRIP_SAFETY.
    cubes: cube centres to treat as obstacles; exclude: their indices to skip
    (the cube being picked or carried)."""
    P = robot_parts(q)
    out = []
    h = CUBE / 2
    obstacles = list(BOXES)
    for k, c in enumerate(cubes or []):
        if k not in exclude:
            obstacles.append((f"cube {k + 1}", [c[0] - h, c[1] - h, c[2] - h], [c[0] + h, c[1] + h, c[2] + h]))

    for name, a, b, rad in P["caps"]:
        pts = _seg_pts(a, b, 12)
        for on, lo, hi in obstacles:
            out.append((min(_box_dist(p, lo, hi) for p in pts) - rad, SAFETY, f"{on} ({name})"))
        out.append((min(p[2] for p in pts) - rad, SAFETY, f"floor ({name})"))
    for on, lo, hi in obstacles:
        out.append((min(_box_dist(p, lo, hi) for p in P["grip"]), GRIP_SAFETY, f"{on} (end effector)"))
    out.append((min(p[2] for p in P["grip"]), 0.0, "floor (end effector)"))
    tp = P["tip"]
    if carrying:                       # carried cube: may rest on a surface, never sink into one
        for on, lo, hi in obstacles:
            d = _box_dist(tp, [lo[0] - h, lo[1] - h, lo[2] - h], [hi[0] + h, hi[1] + h, hi[2] + h])
            out.append((d, 0.0, f"{on} (carried cube)"))

    # self-collision: everything beyond the shoulder vs the pedestal/turret,
    # and the forearm/gripper folding back onto the upper arm
    for name, a, b, rad in P["caps"][1:]:
        pts = _seg_pts(a, b, 12)
        out.append((min(_base(p) for p in pts) - rad, SAFETY, f"base ({name})"))
    out.append((min(_base(p) for p in P["grip"]), SAFETY, "base (end effector)"))
    hr, h0, h1 = HOUSING
    for name, a, b, rad in P["caps"][1:]:
        pts = _seg_pts(a, b, 12)
        out.append((min(_cyl(p, hr, h0, h1) for p in pts) - rad, SAFETY, f"shoulder housing ({name})"))
    out.append((min(_cyl(p, hr, h0, h1) for p in P["grip"]), SAFETY, "shoulder housing (end effector)"))
    out.append((min(_base(p) for p in _seg_pts(P["shoulder"], P["elbow"], 8)[2:])
                - R_UPPER, SAFETY, "base (upper arm)"))
    sh, el = P["shoulder"], P["elbow"]
    upper_far = add(sh, mul(sub(el, sh), 0.7))
    out.append((min(_pt_seg(p, sh, upper_far) for p in P["grip"]) - R_UPPER, SAFETY, "upper arm (end effector)"))
    rod = P["caps"][-1]
    out.append((min(_pt_seg(p, sh, upper_far) for p in _seg_pts(rod[1], rod[2], 8)) - R_UPPER - R_ROD,
                SAFETY, "upper arm (telescope rod)"))

    worst = min(out, key=lambda c: c[0] - c[1])
    gap_arm = min(c[0] for c in out if c[1] == SAFETY)
    return {"safe": all(c[0] >= c[1] - 1e-9 for c in out),
            "worst": worst[2], "margin": worst[0] - worst[1], "gap": gap_arm}


# ------------------------------------------------------------------ trajectories
DT = 1 / 30


def quintic(t, T):
    s = min(max(t / T, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def joint_move(q0, q1, speed=1.0):
    T = max(0.6, max(1.875 * abs(q1[i] - q0[i]) / VMAX[i] for i in range(N))) / speed
    n = max(2, int(round(T / DT)))
    return [[q0[i] + quintic(k * DT, T) * (q1[i] - q0[i]) for i in range(N)]
            for k in range(1, n + 1)]


def line_move(q_start, p1, phi, speed=1.0, v=0.12):
    """Straight-line tool motion at a fixed approach angle (closed-form IK at
    every sample, staying on the same solution branch)."""
    p0 = tip(q_start)
    L = norm(sub(p1, p0))
    T = max(0.6, 1.875 * L / v) / speed
    n = max(2, int(round(T / DT)))
    out, q = [], q_start
    for k in range(1, n + 1):
        p = add(p0, mul(sub(p1, p0), quintic(k * DT, T)))
        q = ik_approach(*p, phi, prefer_d=q[3] + D4)
        if q is None:
            raise ValueError(f"straight-line move leaves the workspace at {[round(c, 3) for c in p]}")
        out.append(q)
    return out


def telescope_move(q_start, d_end, speed=1.0, v=0.12):
    """Move ONLY the prismatic joint: the gripper slides along the forearm."""
    T = max(0.6, 1.875 * abs(d_end - q_start[3]) / v) / speed
    n = max(2, int(round(T / DT)))
    return [q_start[:3] + [q_start[3] + quintic(k * DT, T) * (d_end - q_start[3])] for k in range(1, n + 1)]


def _line_qs(p0, p1, phd, prefer_d, n=8):
    """IK along a straight line at a fixed approach angle (None if it breaks)."""
    out, d = [], prefer_d
    for k in range(n + 1):
        p = add(p0, mul(sub(p1, p0), k / n))
        q = ik_approach(*p, phd, prefer_d=d)
        if q is None or (out and abs(q[3] - out[-1][3]) > 0.08):
            return None
        out.append(q)
        d = q[3] + D4
    return out


def shelf_pose(i, cubes=None):
    """Choose the approach angle for slot i: the gripper enters along a straight
    horizontal line, lowers the cube, rises and leaves the same way.  Every
    candidate angle (and both IK branches) is checked for collisions along the
    whole path; the one with the largest clearance wins.
    Returns (phi_deg, q_outside, q_inside) or None."""
    sx, sy, sz = SLOTS[i]
    ang = math.atan2(sy, sx)
    hover = [sx, sy, sz + CUBE / 2 + 0.015]
    pre = [PRE_R * math.cos(ang), PRE_R * math.sin(ang), hover[2]]
    rise = [sx, sy, sz + CUBE / 2 + RISE]
    rise_out = [pre[0], pre[1], rise[2]]
    others = [c for k, c in enumerate(cubes or []) if k != i]
    best = None
    for phd in range(-60, 21, 2):
        for pd in (D4, D4 + STROKE):
            q_out = ik_approach(*pre, phd, prefer_d=pd)
            if q_out is None:
                continue
            ins = _line_qs(pre, hover, phd, q_out[3] + D4)
            if ins is None:
                continue
            down = _line_qs(hover, [sx, sy, sz + CUBE / 2], phd, ins[-1][3] + D4, 2)
            up = _line_qs([sx, sy, sz + CUBE / 2], rise, phd, ins[-1][3] + D4, 2)
            if down is None or up is None:
                continue
            outl = _line_qs(rise, rise_out, phd, up[-1][3] + D4)
            if outl is None:
                continue
            m = min([check(q, True, others)["margin"] for q in ins + down] +
                    [check(q, False, others)["margin"] for q in up + outl])
            if m >= 0 and (best is None or m > best[0]):
                best = (m, phd, q_out, ins[-1])
    return None if best is None else best[1:]


class Planner:
    def __init__(self, q0, cubes, speed=1.0):
        self.q = list(q0)
        self.cubes = [list(c) for c in cubes]
        self.speed = speed
        self.frames, self.steps, self.problems = [], [], []

    def _emit(self, qs, label, carry=None, grip=False, touching=None):
        t0 = len(self.frames) * DT
        for q in qs:
            if carry is not None:
                self.cubes[carry] = tip(q)
            skip = {k for k in (carry, touching) if k is not None}
            rep = check(q, carry is not None, self.cubes, skip)
            if not rep["safe"] and not self.problems:
                self.problems.append(f"{label}: {rep['worst']} ({rep['margin'] * 1000:.0f} mm)")
            self.frames.append({
                "q": [round(v, 6) for v in q],
                "cubes": [[round(v, 5) for v in c] for c in self.cubes],
                "phase": label, "grip": grip, "carry": -1 if carry is None else carry,
                "touch": -1 if touching is None else touching,
                "gap": round(rep["gap"], 4),
            })
        self.steps.append({"label": label, "t0": round(t0, 2), "t1": round(len(self.frames) * DT, 2)})
        if qs:
            self.q = list(qs[-1])

    def joint_to(self, q1, label, carry=None, grip=False):
        if q1 is None:
            raise ValueError(f"{label}: target out of reach")
        self._emit(joint_move(self.q, q1, self.speed), label, carry, grip)

    def turn_base(self, angle, label, carry=None, grip=False):
        q = list(self.q)
        q[0] = angle
        self.joint_to(q, label, carry, grip)

    def telescope_to(self, d, label, carry=None, grip=False, touching=None, v=0.12):
        self._emit(telescope_move(self.q, d, self.speed, v), label, carry, grip, touching)

    def line_to(self, p, phi, label, carry=None, grip=False, v=0.05, touching=None):
        self._emit(line_move(self.q, p, phi, self.speed, v), label, carry, grip, touching)

    def hold(self, label, grip, carry=None, touching=None, n=10):
        self._emit([self.q] * n, label, carry, grip, touching)

    def pick_and_place(self, i):
        n = i + 1
        cx, cy, cz = self.cubes[i]
        sx, sy, sz = SLOTS[i]
        sp = shelf_pose(i, self.cubes)
        if sp is None:
            raise ValueError(f"no safe way into slot {n}")
        phd, q_out, q_in = sp
        cube_ang = math.atan2(cy, cx)
        slot_ang = math.atan2(sy, sx)

        # 1. pick: gripper pointing down above the cube; the telescope alone
        #    lowers the gripper onto the cube and lifts it again
        q_grasp = ik_approach(cx, cy, cz, -90, prefer_d=D4 + STROKE)
        if q_grasp is None:
            raise ValueError(f"cube {n} is out of reach")
        q_above = q_grasp[:3] + [q_grasp[3] - 0.15]
        self.turn_base(cube_ang, f"Pick {n}: turn to cube {n}")
        self.joint_to(q_above, f"Pick {n}: move above cube {n}")
        self.telescope_to(q_grasp[3], f"Pick {n}: extend telescope down to the cube (prismatic only)",
                          touching=i, v=0.08)
        self.hold(f"Pick {n}: close gripper", True, touching=i)
        self.telescope_to(q_above[3], f"Pick {n}: retract telescope to lift (prismatic only)", i, True, v=0.08)

        # 2. transfer: shape the arm for the level in free space behind the robot,
        #    then turn ONLY the base towards the bookcase
        self.joint_to([cube_ang] + q_out[1:], f"Place {n}: set arm angle for level {n}", i, True)
        self.turn_base(slot_ang, f"Place {n}: turn to face slot {n}", i, True)

        # 3. place: straight in at a constant gripper angle, lower, release,
        #    rise and straight back out
        ang = slot_ang
        pre = [PRE_R * math.cos(ang), PRE_R * math.sin(ang)]
        self.line_to([sx, sy, sz + CUBE / 2 + 0.015], phd, f"Place {n}: slide into level {n}", i, True, v=0.10)
        self.line_to([sx, sy, sz + CUBE / 2], phd, f"Place {n}: lower cube onto the shelf", i, True)
        self.hold(f"Place {n}: open gripper", False, touching=i)
        self.line_to([sx, sy, sz + CUBE / 2 + RISE], phd, f"Place {n}: lift gripper clear of the cube", touching=i)
        self.line_to([pre[0], pre[1], sz + CUBE / 2 + RISE], phd, f"Place {n}: withdraw from the bookcase", v=0.10)

    def home(self, carry=None):
        grip = carry is not None
        self.turn_base(HOME[0], "Return home: turn base away from the bookcase", carry, grip)
        self.joint_to(HOME, "Return home: fold the arm", carry, grip)


# ------------------------------------------------------------------ helpers for the simulator
def plan_task(indices, q0, cubes, speed=1.0):
    """Plan pick-and-place for the given cube indices, then return home.
    Returns (frames, error).  error is None when the whole motion is safe."""
    p = Planner(q0, cubes, speed)
    try:
        for i in indices:
            p.pick_and_place(int(i))
        p.home()
    except (ValueError, TypeError) as exc:
        return [], str(exc)
    if p.problems:
        return [], "the planned motion is not collision-free - " + p.problems[0]
    return p.frames, None


def plan_home(q0, cubes, carry=-1):
    """Safe animated return to the home pose."""
    p = Planner(q0, cubes)
    p.home(None if carry < 0 else carry)
    if p.problems:
        return [], "cannot go home safely from here - " + p.problems[0]
    return p.frames, None


def dh_rows(q):
    """Current D-H parameters, one row per axis: (axis, a, alpha_deg, d, theta_deg)."""
    rows = []
    for i, j in enumerate(JOINTS):
        th, d, a, al = link_params(i, q[i])
        rows.append((f"{i + 1} ({j[1]})", a, al / DEG, d, th / DEG))
    return rows


def nearest_cube(q, cubes, reach=0.035):
    t = tip(q)
    best, k = reach, -1
    for i, c in enumerate(cubes):
        d = norm(sub(t, c))
        if d < best:
            best, k = d, i
    return k


def workspace_profile(nz=36, step_deg=2.0, d_steps=6):
    """Outer boundary of the reachable workspace in the arm's vertical plane.
    The arm plane is swept through all shoulder angles, elbow angles and
    telescope lengths (planar FK); for each height band the largest reach
    from the base axis is kept.  Turning this profile about the base axis gives
    the 'dome' that simulation packages show.
    Returns a list of (radius, height) points from the floor to the top."""
    zmax = H + L1 + D4 + STROKE
    best = [0.0] * nz
    th2 = QMIN[1]
    while th2 <= QMAX[1] + 1e-9:
        er, ez = L1 * math.cos(th2), H + L1 * math.sin(th2)
        th3 = QMIN[2]
        while th3 <= QMAX[2] + 1e-9:
            phi = th2 + th3
            for k in range(d_steps + 1):
                d = D4 + STROKE * k / d_steps
                r, z = er + d * math.cos(phi), ez + d * math.sin(phi)
                if 0 <= z <= zmax:
                    b = min(nz - 1, int(z / zmax * nz))
                    best[b] = max(best[b], abs(r))
            th3 += step_deg * DEG
        th2 += step_deg * DEG
    return [(best[b], (b + 0.5) / nz * zmax) for b in range(nz) if best[b] > 0]


if __name__ == "__main__":
    print("home safe:", check(HOME, False, CUBES_START)["safe"])
    for i in range(3):
        print("slot", i + 1, "approach:", shelf_pose(i, CUBES_START))
    frames, err = plan_task([0, 1, 2], HOME, CUBES_START)
    if err:
        print("plan failed:", err)
    else:
        print("plan ok: %.1f s, minimum arm clearance %.0f mm"
              % (len(frames) * DT, min(f["gap"] for f in frames) * 1000))
