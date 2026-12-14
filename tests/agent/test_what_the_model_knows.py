"""The model knows only what the robot knows: its tools, the camera, the task's objective
and rules, its own joints and commands, and its own earlier turns. Never the room's layout
or the twin's truth, which would be false on the robot (and GPT-Policy gives none either)."""
import json
import re

import pytest

from g1.agent.agent import Agent
from g1.agent.decider import build_context
from g1.skills.runner import skill_spec
from g1.skills.skill import find, load_skill, skill_names
from g1.cli import run
from g1.core import limits
from g1.envs import scene
from g1.tools import menu
from tests.agent.test_agent import Sequence
from tests.doubles import sim_env

ROOT = limits.ROOT
WORDS = ("wall", "doorway", r"(?<!joint )table", "room position", "room's origin", "hidden obstacle", "simulator",
         "base_pose_env", "base_measured", "base_error")
# the room's own numbers (the ones no tool range or joint limit shares): where the table and door are
ROOM_NUMBERS = sorted({f"{v:g}" for v in (scene.TABLE[0], scene.TABLE_TOP_Z, scene.DOOR_Y[1], scene.ROOM_H)})
STATE = {"joint_pos", "joint_vel", "joint_torque", "waist_yaw_deg", "base_pose_cmd"}
# A task's text (instruction and rules) states a goal and how to behave, never where anything is:
# a distance or side from the robot or its start, the start itself, or what stands next to what.
FURNITURE = r"(?:table|desk|wall|door|doorway|window|sofa|couch|shelf|counter|chair|bed)s?"
PLACEMENT = (r"\d+(?:\.\d+)?\s*(?:m|cm|metres?|meters?)\s+(?:straight\s+)?(?:ahead|behind|in front|to the|left|right|forward)",
             r"(?:ahead of|behind|in front of|(?:to the )?(?:left|right) of) (?:you|the robot|the start)\b",
             r"\bthe start\b|\bstarting (?:point|position)\b|\bwhere you start",
             r"\b(?:at|on|by|beside|near|next to|under|against|behind) (?:the|a) " + FURNITURE,
             r"\b(?:to|on) (?:your|the) (?:left|right)\b",
             r"\b(?:one|two|three|four|\d+) " + FURNITURE + r"\b",
             r"\b(?:straight|directly) ahead\b")


def instruction_tasks():
    return [n for n in skill_names() if not (ROOT / "skills" / n / "routine.json").is_file()]


def leaks(text: str, numbers=()) -> list[str]:
    low = text.lower()
    found = [w for w in WORDS if re.search(w, low)]
    found += [n for n in numbers if re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", text)]
    return found


def placements(text: str) -> list[str]:
    return [m.group(0) for p in PLACEMENT for m in re.finditer(p, text.lower())]


def test_the_placement_check_tells_where_from_how():
    for bad in ("a chair stands about 1.5 m straight ahead of you, facing you",
                "The chair to sit in is the one straight ahead of the start, not the two at the table to the right.",
                "the laptop is on the table", "a mug 2 m to the left", "the door is behind you",
                "Walls stand 2 m behind it", "the chair on your right"):
        assert placements(bad), bad
    for good in ("find a free-standing chair, walk to it and sit down in it",
                 "Never touch furniture; stop about 0.8 m from it.",
                 "Things on furniture can be above the top of the image from more than about 1.5 m away: walk closer to inspect.",
                 "point at it with your right arm", "look back over a shoulder (look 145 or -145)",
                 "find the laptop by turning your waist, without walking"):
        assert not placements(good), good


@pytest.mark.parametrize("name", instruction_tasks())
def test_the_task_says_a_goal_and_rules_never_where_things_are(name):
    sk = load_skill(find(name))
    task = skill_spec(sk)
    for text in [task["instruction"], sk.safety or ""]:
        assert not placements(text), (name, text)


@pytest.mark.parametrize("name", instruction_tasks())
def test_the_prompt_tells_no_world_facts(name):
    sk = load_skill(find(name))
    task = skill_spec(sk)
    ctx = build_context(menu(True, True), can_walk=True, max_decisions=task["max_decisions"],
                        safety_notes=[sk.safety or ""])
    assert not leaks(ctx.instructions + task["instruction"], ROOM_NUMBERS), name


@pytest.mark.parametrize("name", [n for n in instruction_tasks() if skill_spec(load_skill(find(n)))["success"]])
def test_the_success_criteria_never_reach_the_model(name, tmp_path, monkeypatch):
    # the twin scores them from its truth; the prompt holds the instruction and rules only
    from g1.skills import runner as runner_module
    task = skill_spec(load_skill(find(name)))
    agent = runner_module.build_skill_agent(task, env_name="sim", can_walk=True, has_loco=True,
                                            runs=tmp_path, decider=Sequence([]))
    agent.recorder.close("interrupted")       # its writer thread would keep pytest alive
    text = agent.context.instructions + json.dumps(agent.context.record())
    for key, value in task["success"].items():
        assert key not in text, (name, key)
    assert "success criteria" not in text.lower()


@pytest.mark.skipif(bool(scene.missing()), reason="room assets not fetched (g1 twin fetch)")
def test_the_observations_carry_only_what_the_robot_measures():
    task = skill_spec(load_skill(find("g1-point-at-the-laptop")))  # the twin starts beside the table, a laptop in the room
    env = sim_env(scene=task["scene"], sim_objects=[scene.parse_object(o) for o in task["objects"]],
                  sim_start=task["start"], camera="on")
    dec = Sequence([("look", {"yaw_deg": -30.0}), ("locate_point", {"x_px": 10, "y_px": 10}),
                    ("done", {"summary": "s", "hindsight": "h"})])
    agent = Agent(task["instruction"], dec, menu(False), safety_notes=task["safety_notes"], max_decisions=5)
    assert run(agent, env, max_time=120) is True
    sent = [json.loads(t.observation) for t in dec.turns]
    assert len(sent) == 3
    for o in sent:
        assert set(o["state"]) == STATE
        assert not leaks(json.dumps(o)), o
    located = sent[2]["previous_result"]["result"]
    assert located["tool"] == "locate_point" and located["image_size"] == [o["images"][0]["width"], o["images"][0]["height"]]
    assert located["look_yaw_deg"] > -30                    # top-left of the image: left of where it looks


def test_the_model_hears_a_voice_only_once_it_is_spoken_and_never_the_script():
    # task.json voices are the twin's scripted person: the model gets each line through the
    # microphone when it is said, never the script, its times or the scoring of the requests
    from tests.agent.test_agent import check, observations
    voices = [{"at_s": 6, "text": "Point at the mug."}, {"at_s": 500, "text": "Point at the zebra."}]
    dec = Sequence([("listen", {"seconds": 30}), ("done", {"summary": "s", "hindsight": ""})])
    agent = Agent("do as you are asked", dec, menu(False, True, hears=True), max_decisions=3)
    assert run(agent, check(mode="gantry", hears=True, voices=voices), max_time=60) is True
    agent.close()
    sent = agent.context.instructions + "".join(t.observation for t in dec.turns)
    assert "Point at the mug." not in dec.turns[0].observation and "Point at the mug." in dec.turns[1].observation
    for secret in ("zebra", "at_s", "voices", "requests", "point_at\"", "within_deg"):
        assert secret not in sent, secret


def test_the_whole_request_carries_no_host_truth_even_with_demos(tmp_path, monkeypatch):
    """Every request as sent (system prompt, history, observations, demos): no host measurement and
    no twin truth anywhere. A demo may repeat the model's own words about what it saw (furniture
    included); everything else follows the word rules above."""
    from tests.agent.test_demos import as_twin_success, recorded_run
    from g1.agent.demos import promote
    task, first, _, _ = recorded_run(tmp_path, monkeypatch)
    promote(as_twin_success(first))
    _, _, client, decider = recorded_run(tmp_path, monkeypatch, task=task)
    host = ("base_measured", "base_error", "base_pose_env", "simulator", "within_deg", "criteria", "evaluation")
    demo_ids = {id(b) for b in decider._demo_blocks}
    for msgs in client.sent:
        everything = json.dumps(msgs)
        assert not [w for w in host if w in everything]
        outside = [m if not isinstance(m.get("content"), list) else
                   {**m, "content": [b for b in m["content"] if id(b) not in demo_ids
                                     and b not in decider._demo_blocks]} for m in msgs]
        assert not leaks(json.dumps(outside)), leaks(json.dumps(outside))
