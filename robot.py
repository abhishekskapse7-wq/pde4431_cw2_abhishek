"""
robot.py  -  kinematics for my PDE4431 CW2 robot arm

The robot has 4 joints:
    joint 1  base rotation      (revolute)
    joint 2  shoulder           (revolute)
    joint 3  elbow              (revolute)
    joint 4  telescopic forearm (prismatic - it slides in and out)

Everything here is worked out from the D-H table:
    forward kinematics  -> where the end effector is for given joint values
    inverse kinematics  -> which joint values put the end effector at a point
    path planning       -> joint (MoveJ) and linear (MoveL) motions for each pick-and-place
"""

import numpy as np

DEG = np.pi / 180          # degrees -> radians

# ---------------------------------------------------------------------------
# Robot dimensions (metres)
# ---------------------------------------------------------------------------
BASE_HEIGHT = 0.45         # floor up to the shoulder joint (d1)
UPPER_ARM = 0.45           # shoulder -> elbow (a2)
FOREARM_MIN = 0.28         # elbow -> end effector with the telescope pulled in
STROKE = 0.375             # how far the telescope can slide out

# Joint limits: angles in radians, the prismatic joint in metres
LIMITS = [
    (-170 * DEG, 170 * DEG),   # joint 1  base
    (-45 * DEG, 110 * DEG),    # joint 2  shoulder
    (-60 * DEG, 180 * DEG),    # joint 3  elbow (90 deg = arm straight)
    (0.0, STROKE),             # joint 4  telescope extension d4
]

# Start / finish pose: arm folded up and turned to the side
HOME = [90 * DEG, 50 * DEG, -30 * DEG, 0.0]


# ---------------------------------------------------------------------------
# D-H parameters
# ---------------------------------------------------------------------------
def dh_table(q):
    """Return the D-H table for joint values q = [th1, th2, th3, d4].

    Each row is (a, alpha, d, theta) using the standard D-H convention.
    Every row has exactly one joint variable and no offsets:
      row 1: base joint      theta1 varies; alpha = 90 deg turns the next axes horizontal
      row 2: shoulder        theta2 varies; a = upper arm length
      row 3: elbow           theta3 varies; alpha = 90 deg makes z3 point along the
                             forearm (theta3 = 90 deg means the arm is straight)
      row 4: telescope       d4 varies (prismatic joint); theta is fixed at 0
    """
    th1, th2, th3, d4 = q
    return [
        # a          alpha      d                   theta
        (0.0,        90 * DEG,  BASE_HEIGHT,        th1),
        (UPPER_ARM,  0.0,       0.0,                th2),
        (0.0,        90 * DEG,  0.0,                th3),
        (0.0,        0.0,       FOREARM_MIN + d4,   0.0),
    ]


def dh_matrix(a, alpha, d, theta):
    """Homogeneous transform for one D-H row:  Rz(theta) Tz(d) Tx(a) Rx(alpha)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0,   sa,       ca,      d],
        [0,   0,        0,       1],
    ])


# ---------------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------------
def forward_kinematics(q):
    """Multiply the D-H matrices one by one.
    Returns the list of frames [T0, T1, T2, T3, T4] (T4 = end effector)."""
    T = np.eye(4)
    frames = [T]
    for row in dh_table(q):
        T = T @ dh_matrix(*row)
        frames.append(T)
    return frames


def end_effector(q):
    """x, y, z of the end effector (last column of T4)."""
    return forward_kinematics(q)[-1][:3, 3]


def stick_points(q):
    """Points for drawing the stick diagram:
    base on the floor, shoulder, elbow, start of the sliding part, end effector."""
    frames = forward_kinematics(q)
    shoulder = frames[1][:3, 3]
    elbow = frames[2][:3, 3]
    tip = frames[4][:3, 3]
    forearm_dir = frames[4][:3, 2]                   # z4 points along the forearm
    slide_start = elbow + FOREARM_MIN * forearm_dir  # telescope starts sliding here
    return np.array([[0, 0, 0], shoulder, elbow, slide_start, tip])


def within_limits(q):
    return all(lo - 1e-9 <= v <= hi + 1e-9 for v, (lo, hi) in zip(q, LIMITS))


# ---------------------------------------------------------------------------
# Inverse kinematics
# ---------------------------------------------------------------------------
def inverse_kinematics(x, y, z, approach_deg, elbow="up"):
    """Joint values that put the end effector at (x, y, z) with the forearm
    pointing at a chosen angle from horizontal (-90 = straight down).

    How it works:
      1. the base angle points the arm at the target:  th1 = atan2(y, x)
      2. looking at the arm from the side (r = horizontal distance, h = height),
         the elbow is somewhere on the line back from the target along the
         forearm direction, at distance L from the target
      3. the elbow is also exactly UPPER_ARM away from the shoulder
      4. putting 2 and 3 together gives a quadratic for the forearm length L
      5. then th2 comes from the elbow position, and from the D-H frames the
         forearm angle is th2 + th3 - 90 deg, so th3 = approach - th2 + 90 deg.
         The telescope extension is d4 = L - FOREARM_MIN.

    elbow="up" keeps the elbow bent upwards (th3 < 90 deg), "down" the other way.
    Returns None if the point can't be reached.
    """
    phi = approach_deg * DEG
    th1 = np.arctan2(y, x)

    r = np.hypot(x, y)            # horizontal distance from the base axis
    h = z - BASE_HEIGHT           # height above the shoulder
    ur, uh = np.cos(phi), np.sin(phi)

    # |(r, h) - L*(ur, uh)| = UPPER_ARM   ->   L^2 - 2bL + c = 0
    b = r * ur + h * uh
    c = r * r + h * h - UPPER_ARM ** 2
    disc = b * b - c
    if disc < 0:
        return None

    answers = []
    for L in (b - np.sqrt(disc), b + np.sqrt(disc)):
        elbow_r, elbow_h = r - L * ur, h - L * uh
        th2 = np.arctan2(elbow_h, elbow_r)
        th3 = phi - th2 + 90 * DEG
        th3 = (th3 + np.pi) % (2 * np.pi) - np.pi      # keep it between -180 and 180
        q = [th1, th2, th3, L - FOREARM_MIN]
        if within_limits(q):
            answers.append(q)

    if elbow == "up":
        answers = [q for q in answers if q[2] <= 90 * DEG]
    else:
        answers = [q for q in answers if q[2] > 90 * DEG]
    if not answers:
        return None
    return min(answers, key=lambda q: q[3])           # shortest telescope that works


def inverse_kinematics_any(x, y, z, q_now):
    """Used when the user types a target: try a range of approach angles and
    keep the solution that is closest to where the robot already is."""
    best = None
    for approach in range(-90, 61, 2):
        for elbow in ("up", "down"):
            q = inverse_kinematics(x, y, z, approach, elbow)
            if q is not None:
                move = np.sum(np.abs(np.array(q) - np.array(q_now)))
                if best is None or move < best[0]:
                    best = (move, q)
    return None if best is None else best[1]


# ---------------------------------------------------------------------------
# The scene: three cubes on the floor and a bookcase with three levels
# ---------------------------------------------------------------------------
CUBE = 0.06                                   # cube size

# cube centres on the floor, behind the robot
CUBES = [(0.39 * np.cos(a * DEG), 0.39 * np.sin(a * DEG), CUBE / 2) for a in (125, 165, -150)]

# bookcase: front face at x = 0.76, 0.30 deep, 0.92 wide, three levels
SHELF_FRONT, SHELF_DEPTH, SHELF_WIDTH = 0.76, 0.30, 0.92
LEVELS = [0.20, 0.45, 0.70]                    # height of each level's top surface
SHELF_TOP = 1.00

# one slot per cube: (x, y, level height, approach angle, elbow)
# The approach angles were picked so the arm slides into each level without
# touching the board above or below it, while the elbow stays bent upwards
# the whole time (like a normal industrial arm - it never flips or goes straight).
SLOTS = [
    (0.86,  0.24, LEVELS[0], -38, "up"),       # slot 1: low level, left
    (0.86,  0.00, LEVELS[1], -24, "up"),       # slot 2: middle level, centre
    (0.86, -0.24, LEVELS[2], -4,  "up"),       # slot 3: top level, right
]
READY_RADIUS = 0.68    # waiting point in front of a slot, outside the bookcase


# ---------------------------------------------------------------------------
# Path planning
# ---------------------------------------------------------------------------
DT = 1 / 30            # one animation frame (s)


def quintic(s):
    """Smooth 0 -> 1 curve.  Speed and acceleration are zero at both ends, so
    every move starts and stops gently instead of jerking."""
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


# Two kinds of motion, the same as on an industrial robot:
#   MoveJ (joint motion)  - every joint goes from its start to its end value
#                           together. Quick and simple, but the end effector
#                           follows a curve. Used for the big moves in open space.
#   MoveL (linear motion) - the end effector goes in a straight line. Inverse
#                           kinematics is solved at every step. Used close to the
#                           cubes and the shelves, where the path really matters.

def move_j(q_start, q_end, seconds):
    """MoveJ: interpolate the joint values from q_start to q_end."""
    q_start, q_end = np.array(q_start), np.array(q_end)
    steps = max(2, int(seconds / DT))
    return [q_start + quintic(k / steps) * (q_end - q_start) for k in range(1, steps + 1)]


def move_l(q_start, target, approach_deg, elbow, seconds):
    """MoveL: the end effector travels in a straight line to target, keeping
    the same approach angle."""
    start = end_effector(q_start)
    target = np.array(target)
    steps = max(2, int(seconds / DT))
    path = []
    for k in range(1, steps + 1):
        point = start + quintic(k / steps) * (target - start)
        q = inverse_kinematics(*point, approach_deg, elbow)
        if q is None:
            raise ValueError(f"the straight line leaves the workspace at {np.round(point, 3)}")
        path.append(np.array(q))
    return path


def move_l_free(q_start, target, seconds):
    """MoveL for a typed target: the end effector still goes in a straight line,
    but the forearm angle may change along the way.  At each step we take the
    IK answer closest to the previous one, so the arm moves smoothly."""
    start = end_effector(q_start)
    target = np.array(target)
    steps = max(2, int(seconds / DT))
    path, q_prev = [], np.array(q_start, dtype=float)
    for k in range(1, steps + 1):
        point = start + quintic(k / steps) * (target - start)
        q = inverse_kinematics_any(*point, q_prev)
        if q is None or np.max(np.abs(np.array(q) - q_prev)) > 15 * DEG:
            raise ValueError(f"the straight line can't be followed at {np.round(point, 3)}")
        q_prev = np.array(q)
        path.append(q_prev)
    return path


def plan_pick_and_place(i, q_now, cubes):
    """Every frame of one pick-and-place: cube i goes from the floor to slot i.

    Each frame is a dict with the joint values, all cube positions, which cube
    is being carried, the motion type (MoveJ / MoveL) and a short description.
    """
    cubes = [np.array(c, dtype=float) for c in cubes]
    frames = []
    q = np.array(q_now, dtype=float)

    def add(motion, path, text, carrying=None):
        nonlocal q
        for qq in path:
            if carrying is not None:
                cubes[carrying] = end_effector(qq)       # cube moves with the end effector
            frames.append({"q": qq, "cubes": [c.copy() for c in cubes], "carrying": carrying,
                           "motion": motion, "step": f"{motion}  {text}"})
        q = path[-1]

    def wait(text):
        add("Wait", [q] * 10, text)

    cx, cy, cz = cubes[i]
    sx, sy, level, approach, elbow = SLOTS[i]
    n = i + 1

    # --- 1. pick the cube up from the floor -------------------------------
    grab = inverse_kinematics(cx, cy, cz, -90)          # forearm pointing straight down
    above = grab.copy()
    above[3] -= 0.15                                     # 15 cm above the cube

    turn = q.copy(); turn[0] = grab[0]
    add("MoveJ", move_j(q, turn, 1.5), f"Pick {n}: turn the base towards cube {n}")
    add("MoveJ", move_j(q, above, 2.0), f"Pick {n}: go to the point above the cube")
    # straight down onto the cube - with the forearm vertical this is done by the
    # telescope alone (joint 4), the other joints stay still
    add("MoveL", move_l(q, [cx, cy, cz], -90, "up", 1.5), f"Pick {n}: straight down to the cube")
    wait(f"Pick {n}: grab the cube")
    add("MoveL", move_l(q, [cx, cy, cz + 0.15], -90, "up", 1.5), f"Pick {n}: straight up, lifting the cube", i)

    # --- 2. carry it round to the bookcase --------------------------------
    # set the arm's shape while still facing away from the bookcase,
    # then turn only the base so nothing swings into the shelves
    angle = np.arctan2(sy, sx)
    hover = level + CUBE / 2 + 0.015                     # carried just above the board
    ready = [READY_RADIUS * np.cos(angle), READY_RADIUS * np.sin(angle), hover]
    q_ready = inverse_kinematics(*ready, approach, elbow)
    shaped = np.array(q_ready); shaped[0] = q[0]
    add("MoveJ", move_j(q, shaped, 2.5), f"Place {n}: set the arm for level {n}", i)
    add("MoveJ", move_j(q, q_ready, 2.5), f"Place {n}: turn to face slot {n}", i)

    # --- 3. put it on the shelf -------------------------------------------
    add("MoveL", move_l(q, [sx, sy, hover], approach, elbow, 2.5), f"Place {n}: slide into level {n}", i)
    add("MoveL", move_l(q, [sx, sy, level + CUBE / 2], approach, elbow, 1.0), f"Place {n}: lower the cube onto the shelf", i)
    wait(f"Place {n}: let go")
    up = level + CUBE / 2 + 0.05                         # 5 cm above the cube before backing out
    add("MoveL", move_l(q, [sx, sy, up], approach, elbow, 1.0), f"Place {n}: lift off the cube")
    add("MoveL", move_l(q, [ready[0], ready[1], up], approach, elbow, 2.5), f"Place {n}: back out of the bookcase")
    return frames


def plan_home(q_now, cubes):
    """MoveJ back home: turn the base first, then fold the arm."""
    q = np.array(q_now, dtype=float)
    turn = q.copy(); turn[0] = HOME[0]
    path = move_j(q, turn, 2.0) + move_j(turn, HOME, 2.0)
    return [{"q": qq, "cubes": [np.array(c) for c in cubes], "carrying": None,
             "motion": "MoveJ", "step": "MoveJ  going home"} for qq in path]


# ---------------------------------------------------------------------------
# Extra: workspace and Jacobian
# ---------------------------------------------------------------------------
def workspace_points(n=3000):
    """Random joint values inside the limits -> points the end effector can reach."""
    rng = np.random.default_rng(1)
    points = []
    for _ in range(n):
        q = [rng.uniform(lo, hi) for lo, hi in LIMITS]
        p = end_effector(q)
        if p[2] >= 0:                     # ignore points under the floor
            points.append(p)
    return np.array(points)


def jacobian(q):
    """3 x 4 Jacobian: how fast the end effector moves for each joint.
    revolute joint:  z(i-1) x (p_end - p(i-1))      prismatic joint:  z(i-1)"""
    frames = forward_kinematics(q)
    p_end = frames[-1][:3, 3]
    J = np.zeros((3, 4))
    for i in range(4):
        z = frames[i][:3, 2]
        p = frames[i][:3, 3]
        J[:, i] = np.cross(z, p_end - p) if i < 3 else z
    return J


def manipulability(q):
    """How freely the arm can move (0 means it is stuck in a singular pose)."""
    J = jacobian(q)
    return np.sqrt(max(np.linalg.det(J @ J.T), 0.0))
