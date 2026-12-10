import math

import pytest

import robot as R


def test_design_meets_brief():
    # 4 joints, one of them prismatic (the telescopic forearm)
    assert R.N == 4
    assert [j[1] for j in R.JOINTS] == ["R", "R", "R", "P"]


def test_fk_by_hand():
    # arm straight out along +x
    assert R.tip([0.0, 0.0, 0.0, 0.1]) == pytest.approx([R.L1 + R.D4 + 0.1, 0.0, R.H], abs=1e-12)
    # base turned 90 degrees: same arm along +y
    assert R.tip([math.pi / 2, 0.0, 0.0, 0.1]) == pytest.approx([0.0, R.L1 + R.D4 + 0.1, R.H], abs=1e-12)
    # forearm pointing straight down
    assert R.tip([0.0, 0.0, -math.pi / 2, 0.0]) == pytest.approx([R.L1, 0.0, R.H - R.D4], abs=1e-12)


def test_prismatic_joint_slides_gripper_along_the_forearm():
    q = [0.3, 0.4, -0.9, 0.1]
    a, b = R.tip(q), R.tip(q[:3] + [0.2])
    T = R.fk_all(q)[-1]
    fwd = [T[0][2], T[1][2], T[2][2]]
    assert [b[i] - a[i] for i in range(3)] == pytest.approx([0.1 * f for f in fwd], abs=1e-12)


def test_telescope_tubes_always_overlap():
    for e in (0.0, R.STROKE / 2, R.STROKE):
        tubes = R.telescope([0, 0, 0, e])
        for outer, inner in zip(tubes, tubes[1:]):
            assert inner[0] <= outer[1] - R.OVERLAP + 1e-9      # never pulls out of the previous tube
            assert inner[0] >= 0                               # nothing behind the elbow


@pytest.mark.parametrize("k", range(3))
def test_every_slot_and_cube_reachable_safely(k):
    assert R.shelf_pose(k, R.CUBES_START) is not None
    c = R.CUBES_START[k]
    q = R.ik_approach(*c, -90, prefer_d=R.D4 + R.STROKE)
    assert q is not None and R.tip(q) == pytest.approx(list(c), abs=1e-9)
    assert R.check(q, False, R.CUBES_START, {k})["safe"]


def test_floor_pick_uses_only_the_prismatic_joint():
    c = R.CUBES_START[0]
    q = R.ik_approach(*c, -90, prefer_d=R.D4 + R.STROKE)
    above = R.tip(q[:3] + [q[3] - 0.15])          # retract the telescope only
    assert above == pytest.approx([c[0], c[1], c[2] + 0.15], abs=1e-9)


def test_position_ik_round_trip():
    for target in ([0.4, 0.2, 0.5], [-0.3, 0.4, 0.9], [-0.5, -0.1, 0.6]):
        q, why = R.ik_position(*target, R.HOME)
        assert q is not None, why
        assert R.tip(q) == pytest.approx(target, abs=1e-9)


def test_unreachable_point_is_rejected():
    q, why = R.ik_position(2.0, 0.0, 0.5, R.HOME)
    assert q is None and why


def test_home_pose_is_safe():
    assert R.check(R.HOME, False, R.CUBES_START)["safe"]


def test_full_task_valid_in_every_order():
    import itertools
    for order in itertools.permutations(range(3)):
        q, cubes = list(R.HOME), [list(c) for c in R.CUBES_START]
        for i in order:
            frames, err = R.plan_task([i], q, cubes)
            assert err is None, (order, err)
            for f in frames:
                assert R.within_limits(f["q"])
                held = {k for k in (f["carry"], f["touch"]) if k >= 0}
                assert R.check(f["q"], f["carry"] >= 0, f["cubes"], held)["safe"]
            q, cubes = frames[-1]["q"], frames[-1]["cubes"]
        for k in range(3):
            sx, sy, sz = R.SLOTS[k]
            assert cubes[k] == pytest.approx([sx, sy, sz + R.CUBE / 2], abs=1e-6)


def test_dh_table_matches_forward_kinematics():
    q = [0.2, 0.5, -1.0, 0.15]
    T = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for _, a, alpha, d, theta in R.dh_rows(q):
        T = R.matmul(T, R.dh(theta * R.DEG, d, a, alpha * R.DEG))
    assert [T[0][3], T[1][3], T[2][3]] == pytest.approx(R.tip(q), abs=1e-12)


def test_jacobian_matches_finite_differences():
    q, e = [0.3, 0.5, -1.0, 0.2], 1e-6
    J = R.jacobian(q)
    for i in range(R.N):
        hi = [q[k] + (e if k == i else 0) for k in range(R.N)]
        lo = [q[k] - (e if k == i else 0) for k in range(R.N)]
        a, b = R.tip(hi), R.tip(lo)
        assert [(a[r] - b[r]) / (2 * e) for r in range(3)] == pytest.approx([J[r][i] for r in range(3)], abs=1e-6)


def test_singularity_when_end_effector_is_on_the_base_axis():
    # forearm folded so the end effector sits on the z axis: turning the base cannot move it
    q, _ = R.ik_position(0.0, 0.0, 1.2, R.HOME)
    assert q is not None
    assert R.manipulability(q) < 1e-6
    assert R.manipulability(R.HOME) > 0.05


def test_every_target_lies_inside_the_workspace_dome():
    prof = R.workspace_profile()
    zs = [z for _, z in prof]
    band = (zs[1] - zs[0]) if len(zs) > 1 else 0.05
    targets = list(R.CUBES_START) + [(s[0], s[1], s[2] + R.CUBE / 2) for s in R.SLOTS]
    for x, y, z in targets:
        r = math.hypot(x, y)
        reach = max(rr for rr, zz in prof if abs(zz - z) <= band)
        assert r <= reach
