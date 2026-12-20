"""Quick checks for robot.py.  Run with:  pytest"""
import numpy as np

import robot as rb


def test_four_joints_one_prismatic():
    table = rb.dh_table(rb.HOME)
    assert len(table) == 4
    # joint 4 is prismatic: theta stays 0, d changes with the joint value
    assert rb.dh_table([0, 0, 0, 0.1])[3][3] == 0
    assert np.isclose(rb.dh_table([0, 0, 0, 0.2])[3][2] - rb.dh_table([0, 0, 0, 0.1])[3][2], 0.1)


def test_standard_dh_one_variable_per_row_no_offsets():
    q1, q2 = [0.1, 0.2, 0.3, 0.05], [0.4, 0.6, 0.8, 0.25]
    for i, (r1, r2) in enumerate(zip(rb.dh_table(q1), rb.dh_table(q2))):
        changed = [k for k in range(4) if not np.isclose(r1[k], r2[k])]
        assert changed == ([3] if i < 3 else [2])          # theta for revolute, d for prismatic
        if i < 3:
            assert np.isclose(r1[3], q1[i])                 # theta is the joint value itself


def test_forward_kinematics_by_hand():
    # theta3 = 90 deg: arm stretched out straight along x
    assert np.allclose(rb.end_effector([0, 0, np.pi / 2, 0.1]), [rb.UPPER_ARM + rb.FOREARM_MIN + 0.1, 0, rb.BASE_HEIGHT])
    # theta3 = 0: forearm pointing straight down
    assert np.allclose(rb.end_effector([0, 0, 0, 0]), [rb.UPPER_ARM, 0, rb.BASE_HEIGHT - rb.FOREARM_MIN])


def test_inverse_kinematics_round_trip():
    for x, y, z in [(0.5, 0.3, 0.6), (-0.3, 0.2, 0.4), (0.39, 0.0, 0.03)]:
        q = rb.inverse_kinematics_any(x, y, z, rb.HOME)
        assert q is not None
        assert np.allclose(rb.end_effector(q), [x, y, z], atol=1e-9)


def test_out_of_reach():
    assert rb.inverse_kinematics_any(3.0, 0, 0.5, rb.HOME) is None


def test_every_cube_ends_on_its_shelf():
    q, cubes = rb.HOME, rb.CUBES
    for i in range(3):
        frames = rb.plan_pick_and_place(i, q, cubes)
        assert all(rb.within_limits(f["q"]) for f in frames)
        q, cubes = frames[-1]["q"], frames[-1]["cubes"]
    for (sx, sy, level, _, _), cube in zip(rb.SLOTS, cubes):
        assert np.allclose(cube, [sx, sy, level + rb.CUBE / 2], atol=1e-6)


def test_jacobian_against_small_steps():
    q = np.array([0.3, 0.5, -1.0, 0.2])
    J = rb.jacobian(q)
    for i in range(4):
        dq = np.zeros(4); dq[i] = 1e-6
        numeric = (rb.end_effector(q + dq) - rb.end_effector(q - dq)) / 2e-6
        assert np.allclose(numeric, J[:, i], atol=1e-5)


def test_move_l_is_a_straight_line_and_move_j_is_not():
    # the move into slot 2 of the bookcase
    sx, sy, level, angle, elbow = rb.SLOTS[1]
    hover = level + rb.CUBE / 2 + 0.015
    q0 = rb.inverse_kinematics(rb.READY_RADIUS, 0.0, hover, angle, elbow)
    target = np.array([sx, sy, hover])
    start = rb.end_effector(q0)
    # MoveL: every point lies on the line from start to target
    for q in rb.move_l(q0, target, angle, elbow, 1.0):
        p = rb.end_effector(q)
        off_line = np.linalg.norm(np.cross(p - start, target - start)) / np.linalg.norm(target - start)
        assert off_line < 1e-9
    # MoveJ to the same end pose: the end effector leaves the straight line
    q1 = rb.inverse_kinematics(*target, angle, elbow)
    worst = max(np.linalg.norm(np.cross(rb.end_effector(q) - start, target - start)) / np.linalg.norm(target - start)
                for q in rb.move_j(q0, q1, 1.0))
    assert worst > 1e-3


def test_pick_keeps_the_telescope_short_and_bends_the_arm():
    for i in range(3):
        frames = rb.plan_pick_and_place(i, rb.HOME, rb.CUBES)
        down = np.array([f["q"] for f in frames if "straight down to the cube" in f["step"]])
        assert np.allclose(down[:, 3], rb.PICK_TELESCOPE)   # telescope stays short and still
        assert np.ptp(down[:, 1]) > 0.1                      # the shoulder does the moving
        tips = np.array([rb.end_effector(q) for q in down])
        assert np.allclose(tips[:, :2], tips[0, :2], atol=1e-6)   # straight down
        assert np.allclose(tips[-1], rb.CUBES[i])                 # ends on the cube
        # at the cube the elbow is clearly bent (forearm about 90 deg to the upper arm)
        assert abs(down[-1, 2]) < 20 * rb.DEG
