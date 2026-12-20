"""Quick checks for robot.py.  Run with:  pytest"""
import numpy as np

import robot as rb


def test_four_joints_one_prismatic():
    table = rb.dh_table(rb.HOME)
    assert len(table) == 4
    # joint 4 is prismatic: theta stays 0, d changes with the joint value
    assert rb.dh_table([0, 0, 0, 0.1])[3][3] == 0
    assert np.isclose(rb.dh_table([0, 0, 0, 0.2])[3][2] - rb.dh_table([0, 0, 0, 0.1])[3][2], 0.1)


def test_forward_kinematics_by_hand():
    # arm stretched out straight along x
    assert np.allclose(rb.end_effector([0, 0, 0, 0.1]), [rb.UPPER_ARM + rb.FOREARM_MIN + 0.1, 0, rb.BASE_HEIGHT])
    # forearm pointing straight down
    assert np.allclose(rb.end_effector([0, 0, -np.pi / 2, 0]), [rb.UPPER_ARM, 0, rb.BASE_HEIGHT - rb.FOREARM_MIN])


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
