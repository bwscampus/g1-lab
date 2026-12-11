import itertools
import json
import math

import pytest

from g1.cli import run
from g1.core import limits
from g1.core.action import Obs, Segment
from g1.core.config import BASE_VEL_MAX, STAND_Q
from g1.tools import (TOOLS, Chain, Tool, function_schemas, limit, load_module, menu, num, parameters,
                      parse_chain, parse_tool, prefixed, unregister, validate_args)
from g1.tools.arms import WAIST_YAW
from g1.tools.control import Handback, Takeover
from tests.doubles import sim_env

WP = [{"joints": {"left_shoulder_roll": 1.2, "left_elbow": 0.3}, "seconds": 1.5},
      {"joints": {"right_shoulder_roll": -1.2, "left_shoulder_roll": 0.2, "left_elbow": 1.28}, "seconds": 1.5}]
EXTREMES = {                       # (extreme args, cheap args for the pairwise test)
    "move": ([{"dx_m": -3.0, "dy_m": 1.5, "dyaw_deg": -180.0}, {"dx_m": 3.0, "dy_m": -1.5, "dyaw_deg": 180.0}, {}],
             {"dx_m": 0.1, "dyaw_deg": 5.0}),
    "arm_path": ([{"waypoints": WP}, {"waypoints": [{"joints": {"waist_yaw": 0.785}}]}],
                 {"waypoints": [{"joints": {"waist_yaw": -0.3}, "seconds": 1.0}]}),
    "walk_forward": ([{"distance_m": 0.1}, {"distance_m": 3.0}], {"distance_m": 0.1}),
    "turn": ([{"angle_deg": -180.0}, {"angle_deg": 180.0}, {"angle_deg": 0.0}, {"angle_deg": 3.0}],
             {"angle_deg": 5.0}),
    "look": ([{"yaw_deg": -45.0}, {"yaw_deg": 45.0, "seconds": 0.5}, {"yaw_deg": 145.0, "seconds": 3.0}, {"yaw_deg": -145.0, "seconds": 3.0}], {"yaw_deg": 45.0}),
    "point": ([{"down_deg": 0.0, "rise_s": 0.8, "hold_s": 0.5}, {"down_deg": 60.0}], {"hold_s": 0.5, "rise_s": 1.0}),
    "hold": ([{"seconds": 0.1}, {"seconds": 30.0}], {"seconds": 0.5}),
    "play_routine": ([{"routine": "g1-tpose"}, {"routine": "g1-sixseven"}], {"routine": "g1-tpose"}),
}


def bookended(*tools, ramp=1.0):
    """The tools with short bookends, as one program."""
    parts = [Takeover(ramp_s=ramp), *tools, Handback(ramp_s=ramp)]
    segs, joints = [], set()
    for part in parts:
        joints.update(part.joints)
        segs.extend(prefixed(part))
    return Tool.of(segs, joints=sorted(joints), allows_start=True)


def play(program, q=STAND_Q):
    program.reset(Obs(q))
    out, n = [], 0
    while (a := program.step(n * 0.02, Obs(q))) is not None:
        out.append(a); n += 1
    return out


# --------------------------------------------------------------------------
# Every tool runs, every pair chains
# --------------------------------------------------------------------------

def test_every_tool_passes_the_run_checks():
    for name, (extremes, _) in EXTREMES.items():
        for args in extremes:
            env = sim_env()
            assert run(bookended(TOOLS[name](**args)), env) is True, (name, args)
            assert env.violations == [], (name, args, env.violations)


def test_every_tool_pair_is_continuous():
    parts = [(n, cheap) for n, (_, cheap) in EXTREMES.items()]
    for (a, aa), (b, ba) in itertools.permutations(parts, 2):
        env = sim_env()
        assert run(bookended(TOOLS[a](**aa), TOOLS[b](**ba)), env) is True, (a, b)
        assert not [v for v in env.violations if v.kind == "velocity"], (a, b, env.violations)


def test_walk_and_turn_drive_the_base():
    env = sim_env()
    assert run(bookended(TOOLS["walk_forward"](distance_m=0.4)), env) is True
    assert env.base_path == pytest.approx(0.4, abs=1e-6) and env.base_peak[0] <= BASE_VEL_MAX[0]
    env = sim_env()
    assert run(bookended(TOOLS["turn"](angle_deg=-30)), env) is True
    assert env.monitor.base_pose()[2] == pytest.approx(math.radians(-30), abs=1e-6)     # commanded, exactly
    assert env.base_pose()[2] == pytest.approx(math.radians(-30), abs=math.radians(10))  # the twin's truth
    env = sim_env()
    seg = Segment({}, 0.4, base=(1.0, 0.0, 0.0))
    assert run(Tool.of([seg], joints=[WAIST_YAW]), env) is False
    assert {v.kind for v in env.violations} == {"base_vx"}


def test_nothing_resets_the_pose_but_the_tool_itself():
    """No move to neutral at the start or the end, and walking keeps whatever the arms are doing."""
    assert Takeover().duration == limits.get("bookend_ramp_s") and Takeover().segments()[0].goal == "start"
    assert Handback().duration == limits.get("bookend_ramp_s") and Handback().segments()[0].goal == {}
    assert [s.label for s in Takeover().segments()] == ["taking control"]
    yaws = [a.q[WAIST_YAW] for a in play(bookended(TOOLS["look"](yaw_deg=40), TOOLS["walk_forward"](distance_m=0.1)))]
    assert max(yaws) == pytest.approx(math.radians(40), abs=1e-6)
    assert yaws[-1] == pytest.approx(math.radians(40), abs=1e-6)          # the walk did not recentre it
    env = sim_env()
    raised = TOOLS["arm_path"](waypoints=[{"joints": {"left_elbow": -0.4}, "seconds": 1.0}])
    assert run(bookended(raised, TOOLS["move"](dx_m=0.3, dyaw_deg=20), TOOLS["hold"](seconds=0.3)), env) is True
    assert env.violations == [] and env.cmd_min[18] == pytest.approx(-0.4, abs=1e-6)
    cmds = [a for a in play(bookended(raised, TOOLS["move"](dx_m=0.3)))]
    assert cmds[-1].q[18] == pytest.approx(-0.4, abs=1e-6) and cmds[-1].weight == pytest.approx(0.0, abs=1e-3)   # released there
    for name in ("move", "walk_forward", "turn"):
        assert all(s.goal == {} for s in TOOLS[name](**EXTREMES[name][1]).segments())


def test_move_ends_exactly_where_asked():
    for args, end in [({"dx_m": 1.0, "dy_m": 0.3, "dyaw_deg": -45.0}, (1.0, 0.3, -45.0)),
                      ({"dx_m": -0.5}, (-0.5, 0.0, 0.0)), ({"dyaw_deg": 90.0}, (0.0, 0.0, 90.0)), ({}, (0.0, 0.0, 0.0))]:
        env = sim_env()
        assert run(bookended(TOOLS["move"](**args)), env) is True and env.violations == [], args
        x, y, yaw = env.monitor.base_pose()
        assert (x, y, math.degrees(yaw)) == pytest.approx(end, abs=1e-6)                  # commanded, exactly
        x, y, yaw = env.base_pose()                                                     # walked: the twin's truth
        assert (x, y) == pytest.approx(end[:2], abs=0.15) and math.degrees(yaw) == pytest.approx(end[2], abs=10), args
    segs = TOOLS["move"](dx_m=1.0, dy_m=0.3, dyaw_deg=-45.0).segments()
    assert len(segs) == 2 and segs[0].base[2] == 0.0 and segs[1].base[:2] == (0.0, 0.0)   # translate, then turn
    assert validate_args(TOOLS["move"], {"dx_m": 9})[0]["dx_m"] == 3.0


def test_point_moves_only_the_right_arm_and_keeps_it_up_until_lower_arm():
    from g1.core.poses import STAND
    from g1.tools.arms import R_ARM, raises_arm
    p = TOOLS["point"](down_deg=0.0)
    segs = p.segments()
    assert all(set(s.goal) == set(R_ARM) for s in segs)
    assert segs[0].goal[R_ARM[0]] < -1.57 and segs[0].goal[R_ARM[3]] == pytest.approx(1.57)   # level, aimed above the sag
    assert TOOLS["point"](down_deg=60.0).segments()[0].goal[R_ARM[0]] > segs[0].goal[R_ARM[0]]   # steeper aims lower
    assert segs[-1].goal == segs[0].goal                         # it ends pointing: the next image shows the arm
    lower = TOOLS["lower_arm"]()
    assert lower.segments()[-1].goal == {j: STAND[j] for j in R_ARM}
    assert (raises_arm(p), raises_arm(lower), raises_arm(TOOLS["look"](yaw_deg=10)), raises_arm(TOOLS["play_routine"](routine="g1-tpose"))) == \
        (True, False, None, False)
    # a chain that ends pointing lowers the arm before it hands back
    from g1.tools import parse_chain
    chain = parse_chain("point:20")
    labels = [seg.label for seg in chain.segments()]
    assert labels.index("lower_arm: arm down") < labels.index("handback: releasing control")
    assert [s.label for s in parse_chain("point:20,lower_arm:1").segments()].count("lower_arm: arm down") == 1
    actions = play(bookended(TOOLS["look"](yaw_deg=30), p))
    assert actions[-1].q[WAIST_YAW] == pytest.approx(math.radians(30), abs=1e-6)              # the waist stays


def test_sit_calls_setfsmid_3_once_and_the_twin_sits_on_the_chair_behind(capsys):
    s = TOOLS["sit"]()
    cmds = [a.command for a in play(s)]
    assert cmds.count(("Sit", {})) == 1 and cmds[0] is None and play(s)[-1].weight == pytest.approx(1.0, abs=0.01)
    env = sim_env(mode="standing", scene="room", sim_objects=[("chair", -0.37, 0.0, None)])   # seat edge 0.1 m behind
    assert run(bookended(s), env) is True and env.violations == []
    assert "seated on chair1" in env.twin.summary() and env.seated              # the twin plays no stand-up
    fsms = [c["parameter"] for c in env.twin.services.log if c["api"] == 7101]
    assert fsms[-2:] == ['{"data": 3}', '{"data": 801}']                         # sat, then the teardown's stand-up
    assert "still seated" in capsys.readouterr().out


def test_arm_path_waypoints_in_order_and_rejections():
    env = sim_env()
    tool = TOOLS["arm_path"](waypoints=WP)
    assert run(bookended(tool), env) is True and env.violations == []
    assert env.cmd_max[16] == pytest.approx(1.2, abs=1e-6) and env.cmd_min[23] == pytest.approx(-1.2, abs=1e-6)
    left = [a.q[16] for a in play(tool)]
    assert max(left[:75]) == pytest.approx(1.2, abs=1e-3) and left[-1] == pytest.approx(0.2, abs=1e-3)   # in order
    for bad in [{"waypoints": []}, {"waypoints": [{"joints": {}}]}, {"waypoints": [{"joints": {"nope": 0.1}}]},
                {"waypoints": [{"joints": {"left_elbow": 3.0}}]}, {"waypoints": [{"joints": {"waist_yaw": "x"}}]},
                {"waypoints": [{"joints": {"waist_yaw": 0.1}, "seconds": 0.1}]}, {"waypoints": "up"}]:
        with pytest.raises(ValueError):
            TOOLS["arm_path"](**bad)
    schema = parameters(TOOLS["arm_path"], menu(True))
    joints = schema["properties"]["waypoints"]["items"]["properties"]["joints"]
    assert joints["properties"]["left_elbow"] == {"type": "number", "minimum": -1.047, "maximum": 2.094}
    assert joints["additionalProperties"] is False and len(joints["properties"]) == 17


class DampGesture(TOOLS["wave_hand"]):
    name = "damp"
    command = "Damp"


class NoLoco(TOOLS["wave_hand"]):
    name = "noloco"
    needs_loco = False


def test_gestures_emit_one_onboard_call_and_the_twin_waves(capsys):
    w = TOOLS["wave_hand"](turn_flag=True, seconds=2.0)
    cmds = [a.command for a in play(w)]
    assert cmds.count(("WaveHand", {"turn_flag": True})) == 1 and cmds[0] is None       # once, after the handover
    env = sim_env()
    assert run(bookended(w), env) is True and env.base_ticks == 0
    tasks = [c for c in env.twin.services.log if c["api"] == 7106]
    assert [(c["service"], c["parameter"], c["code"]) for c in tasks] == [("sport", '{"data": 1}', 0)]   # SetArmTask, as the SDK sends it
    assert env.q_min[23] < -0.8                                  # the onboard wave raised the right arm
    assert not any(t.needs_loco for t in menu(True)) and [t.name for t in menu(True, True) if t.needs_loco] == ["wave_hand", "shake_hand", "sit"]
    with pytest.raises(ValueError, match="allowed onboard method"):
        DampGesture.check_definition()
    with pytest.raises(ValueError, match="needs_loco"):
        NoLoco.check_definition()
    assert [t["function"]["name"] for t in function_schemas(menu(True))] == ["move", "arm_path", "look", "point_to", "point", "lower_arm", "hold", "check",
                                                                           "locate_point", "say", "play_routine", "done", "give_up"]
    assert [t["function"]["name"] for t in function_schemas(menu(True, True))][9:11] == ["wave_hand", "shake_hand"]


# --------------------------------------------------------------------------
# Arguments, the menu, the CLI forms
# --------------------------------------------------------------------------

def test_validate_args():
    turn = TOOLS["turn"]
    assert validate_args(turn, {"angle_deg": "30"}) == ({"angle_deg": 30.0, "note": ""}, [])
    args, notes = validate_args(turn, {"angle_deg": 500})
    assert args == {"angle_deg": 180.0, "note": ""} and notes
    with pytest.raises(ValueError):
        validate_args(turn, {"angle": 30})
    with pytest.raises(ValueError):
        validate_args(turn, {})
    with pytest.raises(ValueError):
        validate_args(turn, {"angle_deg": "left"})
    assert validate_args(TOOLS["done"], {"summary": "s", "hindsight": None})[0] == {"summary": "s", "hindsight": ""}
    hold_default = TOOLS["hold"].schema()["properties"]["seconds"]["default"]
    assert validate_args(TOOLS["hold"], {}) == ({"seconds": hold_default, "note": ""}, [])         # defaults fill in
    assert validate_args(TOOLS["turn"], {"angle_deg": 1})[0]["note"] == ""      # a note is the model's duty, not code's
    with pytest.raises(ValueError):
        validate_args(TOOLS["check"], {"tool": "turn", "arguments": 3, "note": "n"})


def test_menu_and_parse():
    assert [t.name for t in menu(False)] == ["arm_path", "look", "point_to", "point", "lower_arm", "hold", "check", "locate_point", "say",
                                             "play_routine", "done", "give_up"]
    assert [t.name for t in menu(True)] == ["move", "arm_path", "look", "point_to", "point", "lower_arm", "hold", "check", "locate_point", "say",
                                            "play_routine", "done", "give_up"]
    assert [t.name for t in menu(True, True)] == ["move", "arm_path", "look", "point_to", "point", "lower_arm", "hold", "check", "locate_point", "wave_hand",
                                                 "shake_hand", "sit", "say", "play_routine", "done", "give_up"]
    assert "sit" not in [t.name for t in menu(False, True)]                    # never on the gantry
    assert {n for n in TOOLS if not TOOLS[n].visible} == {"walk_forward", "turn", "routine", "takeover", "handback"}
    m = parse_tool("move:1:0.3:-45")
    assert m.args == {"dx_m": 1.0, "dy_m": 0.3, "dyaw_deg": -45.0, "note": ""}
    a = parse_tool('arm_path:waypoints=[{"joints":{"left_elbow":-0.4},"seconds":1.5}]')
    assert a.waypoints == [{"joints": {"left_elbow": -0.4}, "seconds": 1.5}] and a.duration == 1.5
    with pytest.raises(ValueError):
        parse_tool("arm_path:waypoints=notjson")
    tool = parse_tool("turn:45")
    assert tool.name == "turn" and tool.args == {"angle_deg": 45.0, "note": ""}
    assert parse_tool("look:yaw_deg=-20").args == {"yaw_deg": -20.0, "seconds": 1.5, "note": ""}
    hold_default = TOOLS["hold"].schema()["properties"]["seconds"]["default"]
    assert parse_tool("hold").args == {"seconds": hold_default, "note": ""}              # defaults fill in
    assert parse_tool("look:10:2").args == {"yaw_deg": 10.0, "seconds": 2.0, "note": ""}  # positional, in params order
    assert parse_tool("play_routine:g1-tpose").args == {"routine": "g1-tpose", "note": ""}
    with pytest.raises(KeyError):
        parse_tool("fly:1")
    with pytest.raises(ValueError):
        parse_tool("look:1:2:3")


def test_chain_seeds_each_tool_from_the_last_command():
    c = parse_chain("walk_forward:0.5,turn:45,play_routine:g1-tpose")
    assert isinstance(c, Chain) and c.name == "walk_forward+turn+play_routine"
    assert [t.name for t in c.tools] == ["walk_forward", "turn", "play_routine"]          # routines chain too
    env = sim_env()