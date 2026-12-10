import json
import math

import pytest

import robot as R


def test_design_meets_brief():
    # exactly 4 joints, one of them prismatic
    assert R.N == 4
    assert [j[1] for j in R.JOINTS] == ["R", "R", "R", "P"]


def test_fk_by_hand():
    # arm straight out along +x: tip at (L1+L2, 0, base + lift)
    p = R.tip([0.0, 0.0, 0.0, 0.1])
    assert p == pytest.approx([R.L1 + R.D4 + 0.1, 0.0, R.H], abs=1e-12)
    # base turned 90 deg: same arm along +y
    p = R.tip([math.pi / 2, 0.0, 0.0, 0.1])
    assert p == pytest.approx([0.0, R.L1 + R.D4 + 0.1, R.H], abs=1e-12)
    # forearm pointing straight down
    p = R.tip([0.0, 0.0, -math.pi / 2, 0.0])
    assert p == pytest.approx([R.L1, 0.0, R.H - R.D4], abs=1e-12)


def test_prismatic_joint_slides_gripper_along_the_forearm():
    q = [0.3, 0.4, -0.9, 0.1]
    a, b = R.tip(q), R.tip(q[:3] + [0.2])
    T = R.fk_all(q)[-1]
    fwd = [T[0][2], T[1][2], T[2][2]]
    assert [b[i] - a[i] for i in range(3)] == pytest.approx([0.1 * f for f in fwd], abs=1e-12)


@pytest.mark.parametrize("k", range(3))
def test_every_slot_and_cube_reachable_safely(k):
    assert R.place_pose(k, R.CUBES_START) is not None
    c = R.CUBES_START[k]
    q = R.ik_approach(*c, -90, prefer_d=R.D4 + R.STROKE)
    assert q is not None and R.tip(q) == pytest.approx(list(c), abs=1e-9)
    assert R.check(q, False, R.CUBES_START, {k})["safe"]


def test_position_ik_round_trip():
    for target in ([0.4, 0.2, 0.5], [-0.3, 0.4, 0.9], [-0.5, -0.1, 0.6]):
        res = json.loads(R.api_ik(*target, json.dumps(R.HOME)))
        assert res["ok"]
        assert R.tip(res["q"]) == pytest.approx(target, abs=1e-9)


def test_unreachable_point_is_rejected():
    assert json.loads(R.api_ik(2.0, 0, 0.5, json.dumps(R.HOME)))["ok"] is False


def test_floor_pick_uses_only_the_prismatic_joint():
    c = R.CUBES_START[0]
    q = R.ik_approach(*c, -90, prefer_d=R.D4 + R.STROKE)
    above = R.tip(q[:3] + [q[3] - R.HOVER])       # retract the telescope only
    assert above == pytest.approx([c[0], c[1], c[2] + R.HOVER], abs=1e-9)


def test_telescope_tubes_always_overlap():
    for e in (0.0, R.STROKE / 2, R.STROKE):
        tubes = R.telescope([0, 0, 0, e])
        for outer, inner in zip(tubes, tubes[1:]):
            assert inner[0] <= outer[1] - R.OVERLAP + 1e-9      # never pulls out of the previous tube
            assert inner[0] >= 0                               # nothing behind the elbow


def test_home_pose_is_safe():
    assert R.check(R.HOME, False, R.CUBES_START)["safe"]


def test_dragging_never_returns_a_colliding_pose():
    for target in ([0.55, 0.0, 0.42], [0.05, 0.0, 0.5], [0.55, 0.28, 0.21], [0.5, 0.5, 0.2]):
        res = json.loads(R.api_ik(*target, json.dumps(R.HOME)))
        if res["ok"]:
            assert R.check(res["q"])["safe"]


def test_elbow_never_straightens_during_the_task():
    plan = json.loads(R.api_plan("[0,1,2]", json.dumps(R.HOME), json.dumps(R.CUBES_START)))
    assert all(R.elbow_bent(f["q"]) for f in plan["frames"])


def test_full_task_valid():
    plan = json.loads(R.api_plan("[0,1,2]", json.dumps(R.HOME), json.dumps(R.CUBES_START)))
    assert plan["ok"]                       # the planner refuses any motion that touches anything
    assert plan["min_gap"] >= R.SAFETY
    for f in plan["frames"]:
        assert R.within_limits(f["q"])
        held = {k for k in (f["carry"], f["touch"]) if k >= 0}
        assert R.check(f["q"], f["carry"] >= 0, f["cubes"], held)["safe"]
    final = plan["frames"][-1]["cubes"]
    for k in range(3):
        sx, sy, sz = R.SLOTS[k]
        assert final[k] == pytest.approx([sx, sy, sz + R.CUBE / 2], abs=1e-6)
