"""The G1's standard safeguards (g1/skills/safeguards.py): safety.md confirmed, the twin first, gantry
before standing, the session's first motion confirmed, and every skill's commands without network."""
import json

import pytest

from g1.cli import run
from g1.skills import safeguards
from g1.skills.skill import load_skill
from g1.tools import TOOLS
from tests.agent.test_agent import Scripted, check
from tests.skills.conftest import write_skill
from tests.skills.test_runner import agent_for, obs_of


def hello(tmp_path, **files):
    return load_skill(write_skill(tmp_path, "g1-hello", files={"g1.json": json.dumps({"walks": False}), **files}))


def test_a_version_is_its_files_not_its_passes(tmp_path):
    sk = hello(tmp_path)
    v = safeguards.version(sk)
    safeguards.record_pass(sk, "twin", "gantry", tmp_path / "runs" / "r1", "run")
    (sk.dir / "results.jsonl").write_text("{}\n")
    assert safeguards.version(sk) == v
    (sk.dir / "SKILL.md").write_text((sk.dir / "SKILL.md").read_text() + "\nmore\n")
    assert safeguards.version(sk) != v


def test_the_robot_waits_for_safety_md_the_twin_and_the_gantry(tmp_path):
    sk = load_skill(write_skill(tmp_path / "a", "g1-hello"))
    (sk.dir / "safety.md").unlink()
    sk = load_skill(sk.dir)
    assert "no safety.md" in safeguards.robot_refusal(sk, "gantry")

    sk = hello(tmp_path / "b")
    assert "not passed on the twin in gantry mode" in safeguards.robot_refusal(sk, "gantry")
    safeguards.record_pass(sk, "twin", "gantry", "r1", "run")
    assert safeguards.robot_refusal(sk, "gantry") is None
    assert "not passed on the twin in standing mode" in safeguards.robot_refusal(sk, "standing")
    safeguards.record_pass(sk, "twin", "standing", "r2", "run")
    assert "run it hanging first" in safeguards.robot_refusal(sk, "standing")
    safeguards.record_pass(sk, "robot", "gantry", "r3", "human")
    assert safeguards.robot_refusal(sk, "standing") is None
    assert [p["where"] for p in json.loads((sk.dir / safeguards.PASSES).read_text())] == ["twin", "twin", "robot"]

    (sk.dir / "SKILL.md").write_text((sk.dir / "SKILL.md").read_text() + "\nchanged\n")
    assert "at this version" in safeguards.robot_refusal(sk, "gantry")             # a change needs a new pass


def test_a_standing_only_skill_needs_no_gantry_run(tmp_path):
    sk = hello(tmp_path, **{"g1.json": json.dumps({"modes": ["standing"]})})
    safeguards.record_pass(sk, "twin", "standing", "r1", "run")
    assert safeguards.robot_refusal(sk, "standing") is None


HEALTHY = {"fell": False, "violations": 0, "joint_check": "pass"}


@pytest.mark.parametrize("summary, scored, run_ok, expected", [
    ({"outcome": "success", "outcome_source": "twin", "health": HEALTHY}, True, True, True),
    ({"outcome": "success", "outcome_source": "twin", "health": HEALTHY}, True, False, False),
    ({"outcome": "success", "outcome_source": "twin", "health": {"fell": False, "violations": 1, "joint_check": "fail"}}, True, True, False),
    ({"outcome": "success", "outcome_source": "twin", "health": {"fell": None, "violations": 0, "joint_check": "pass"}}, True, True, False),
    ({"outcome": "success", "outcome_source": "model", "health": HEALTHY}, True, True, False),
    ({"outcome": "failed", "outcome_source": "twin", "health": HEALTHY}, True, True, False),
    ({"model_outcome": "success", "health": HEALTHY}, False, True, True),
    ({"model_outcome": "success", "health": HEALTHY}, False, False, False),
    ({"model_outcome": "success", "health": {"fell": None, "violations": 0, "joint_check": "pass"}}, False, True, False),
    ({"model_outcome": "success", "health": {"fell": False, "violations": None, "joint_check": "pass"}}, False, True, False),
    ({"model_outcome": "success", "health": {"fell": False, "violations": 0, "joint_check": "warn"}}, False, True, False),
    ({"model_outcome": "success", "health": {"fell": True, "violations": 0, "joint_check": "pass"}}, False, True, False),
    ({"model_outcome": "success", "health": {"fell": False, "violations": 2, "joint_check": "fail"}}, False, True, False),
    ({"model_outcome": "give_up", "health": HEALTHY}, False, True, False),
    ({"outcome": "interrupted", "model_outcome": "success", "health": HEALTHY}, False, True, False),
])
def test_what_counts_as_a_twin_pass(summary, scored, run_ok, expected):
    assert safeguards.twin_pass(summary, scored, ok=run_ok) is expected


def test_record_pass_refuses_when_skill_changed_mid_run(tmp_path):
    sk = hello(tmp_path)
    before = safeguards.version(sk)
    (sk.dir / "SKILL.md").write_text((sk.dir / "SKILL.md").read_text() + "\nedited mid-run\n")
    assert safeguards.record_pass(load_skill(sk.dir), "twin", "gantry", "r1", "run", expected_version=before) is None
    assert safeguards.passes(load_skill(sk.dir)) == []


def test_the_confirm_shows_the_safety_boundary():
    text = safeguards.confirm_text("g1-hello", "# safety\n\nOnly the waist moves.\n", "gantry", sim=False)
    assert "Only the waist moves." in text and text.endswith("read its safety boundary above.")
    assert "on the robot (gantry mode)" in text
    assert "(this skill has no safety.md)" in safeguards.confirm_text("x", None, "standing", sim=True)


def test_what_moves():
    def tool(name, **args):
        return TOOLS[name](note="", **args)
    assert safeguards.moves(tool("look", yaw_deg=10))
    assert safeguards.moves(tool("wave_hand"))
    assert not safeguards.moves(tool("say", text="hi"))
    assert not safeguards.moves(tool("hold", seconds=1))


def test_the_first_motion_is_asked_once():
    asked = []
    fm = safeguards.FirstMotion(lambda q: asked.append(q) or len(asked) > 1)
    assert fm("g1 tool look --yaw_deg 10") is False and fm("g1 tool look --yaw_deg 10") is True
    assert fm("g1 tool point") is True and len(asked) == 2 and "First motion of this session" in asked[0]


def test_a_first_motion_refused_moves_nothing(tmp_path):
    sk = hello(tmp_path, **{"safety.md": "# safety\n"})
    asked = []
    fm = safeguards.FirstMotion(lambda q: asked.append(q) or len(asked) > 1)
    plan = [("run", {"command": "g1 tool say --text hi"}),
            ("run", {"command": "g1 tool look --yaw_deg 20 --seconds 1"}),
            ("run", {"command": "g1 tool look --yaw_deg 20 --seconds 1"}),
            ("run", {"command": "g1 tool look --yaw_deg -20 --seconds 1"}),
            ("done", {"summary": "looked", "hindsight": ""})]
    agent, dec, rec = agent_for(sk, plan, tmp_path, first_motion=fm)
    assert run(agent, check(Scripted(), mode="gantry"), max_time=300) is True
    agent.close()
    o = obs_of(dec)
    assert o[1]["previous_result"]["tool"] == "say"                                  # speech is not a motion
    assert "not_approved" in o[2]["previous_result"]["error"] and o[2]["state"]["waist_yaw_deg"] == pytest.approx(0, abs=0.5)
    assert o[3]["previous_result"]["tool"] == "look" and o[3]["state"]["waist_yaw_deg"] == pytest.approx(20, abs=0.5)
    assert o[4]["state"]["waist_yaw_deg"] == pytest.approx(-20, abs=0.5) and len(asked) == 2
    assert agent.result == "completed"


def test_run_once_refuses_the_robot_until_the_twin_passed(tmp_path, monkeypatch):
    from g1.cli import run_once
    from g1.skills.runner import skill_spec
    sk = hello(tmp_path)
    with pytest.raises(SystemExit, match="not passed on the twin in gantry mode"):
        run_once(skill_spec(sk), sim=False, mode="gantry")
