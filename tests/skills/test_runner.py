"""The skill runner: the runner's tools on the agent's executor, g1 tool lines run as the agent runs
any tool, a skill's scripts in its venv inside the sandbox, the run recorded with its work/ folder."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from g1.agent.decider import Decider, ProtocolError
from g1.agent.episode import EpisodeWriter, load_episode
from g1.cli import run
from g1.core.config import joint_index
from g1.skills import commands, gtool, sandbox
from g1.skills.runner import SkillAgent, runner_menu, skill_instructions, skill_spec
from g1.skills.skill import load_skill
from g1.tools import menu
from tests.agent.test_agent import Scripted, check
from tests.doubles import select
from tests.skills.conftest import write_skill

BOXED = sandbox.available() is not None

HELLO = """\
import sys
from pathlib import Path
w, h = 4, 2
Path("out.ppm").write_bytes(b"P6 %d %d 255\\n" % (w, h) + bytes([200, 10, 10]) * (w * h))
print("hello from", sys.prefix.endswith(".venv"), "args", sys.argv[1:])
"""
NET = """\
import socket
try:
    socket.create_connection(("1.1.1.1", 80), timeout=2)
    print("network: yes")
except OSError as e:
    print("network: no")
for p in ("/tmp/g1-skill-escape", "out.txt"):
    try:
        open(p, "w").write("x")
        print("wrote", p)
    except OSError:
        print("could not write", p)
try:
    open(__import__("os").environ["G1_SKILL_DIR"] + "/SKILL.md", "a").write("x")
    print("wrote the skill")
except OSError:
    print("could not write the skill")
"""


@pytest.fixture
def skill(tmp_path):
    d = write_skill(tmp_path / "skills", "g1-hello", description="Say hello and look around. Use to test the runner.",
                    body="# Hello\n\nLook left with `g1 tool look --yaw_deg 20`, then run `scripts/hello.py`.\n",
                    files={"scripts/hello.py": HELLO, "scripts/net.py": NET, "scripts/spin.sh": "sleep 60\n",
                           "notes/long.txt": "".join(f"line {i}\n" for i in range(1, 3001)),
                           "safety.md": "# g1-hello safety\n\nOnly the waist moves.\n",
                           "g1.json": json.dumps({"objective": "say hello and look left", "max_decisions": 12,
                                                  "walks": False})})
    return load_skill(d)


class Plan(Decider):
    model = "plan"

    def __init__(self, plan):
        super().__init__(threaded=False)
        self.plan, self.turns = list(plan), []

    def decide(self, turn):
        self.turns.append(turn)
        name, args = self.plan[min(len(self.turns) - 1, len(self.plan) - 1)]
        if name == "raw":
            raise ProtocolError("invalid selection: " + args, raw=args)
        args = dict(args)
        if name not in ("done", "give_up"):
            args.setdefault("note", "scripted")
        return select(self, turn, name, args)


def agent_for(skill, plan, tmp_path, *, confirm=None, **kw):
    spec = skill_spec(skill)
    dec = Plan(plan)
    rec = EpisodeWriter(tmp_path / "runs", env="sim", instruction=spec["instruction"], model=dec.model, config={},
                        task=skill.name, mode="gantry", max_decisions=spec["max_decisions"], threaded=False)
    a = SkillAgent(skill, spec, dec, menu(False, False, turns_waist=spec["turns_waist"]), work=rec.dir / "work",
                   confirm=confirm, can_walk=False, **kw)
    a.recorder = rec
    (rec.dir / "work").mkdir()
    return a, dec, rec


def obs_of(dec):
    return [json.loads(t.observation) for t in dec.turns]


# -- the command policy ------------------------------------------------------------------------------

def test_what_run_may_start(skill, tmp_path):
    py = tmp_path / "py"
    c = lambda line: commands.classify(line, skill, py)
    assert c("g1 tool look --yaw_deg 20") == commands.G1Tool(["look", "--yaw_deg", "20"])
    assert c("scripts/hello.py a 'b c'").argv == [str(py), str((skill.dir / "scripts/hello.py").resolve()), "a", "b c"]
    assert c("python scripts/hello.py").argv[0] == str(py)
    assert c("bash scripts/spin.sh").argv[:2] == ["bash", str((skill.dir / "scripts/spin.sh").resolve())]
    assert c("scripts/spin.sh").argv[0] == "bash"
    for line, why in [("cat /etc/passwd", "is not g1 tool or a file of this skill"),
                      ("g1 run tpose", "only g1 tool"),
                      ("scripts/hello.py | tee x", "no shell"),
                      ("scripts/hello.py > x", "no shell"),
                      ("echo $HOME", "no shell"),
                      ("python -c 'print(1)'", "only a file or a module"),
                      ("python ../../etc/passwd", "only a file or a module"),
                      ("../g1-hello/../../x", "is not g1 tool"),
                      ("SKILL.md", "not executable"),
                      ("'unclosed", "cannot read")]:
        r = c(line)
        assert isinstance(r, commands.Refused) and why in r.reason, (line, r)


def test_g1_tool_lines():
    m = menu(True, True)
    tools = gtool.offered(m)
    assert "done" not in tools and "look" in tools
    t = gtool.build(["look", "--yaw-deg", "30", "--seconds=2"], tools, m, note="n")
    assert (t.name, t.yaw_deg, t.seconds, t.note) == ("look", 30.0, 2.0, "n")
    t = gtool.build(["look", "--yaw_deg", "999"], tools, m)
    assert t.yaw_deg == 145.0 and t.notes                                    # clamped, as a model's call is
    assert gtool.build(["arm_path", "--waypoints", '[{"joints": {"waist_yaw": 0.2}}]'], tools, m).waypoints
    with pytest.raises(gtool.ToolLineError, match="no g1 tool 'fly'"):
        gtool.build(["fly"], tools, m)
    with pytest.raises(gtool.ToolLineError, match="g1 tool look --yaw_deg"):
        gtool.build(["look", "--help"], tools, m)
    assert "g1 tool point_to --x_px" in gtool.reference(tools, m)


# -- the sandbox ------------------------------------------------------------------------------------

def test_the_sandbox_commands(tmp_path):
    w = tmp_path / "work"
    w.mkdir()
    argv = sandbox.wrap(["x"], work=w, kind="bwrap", hide=[tmp_path / "work"])
    assert argv[:5] == ["bwrap", "--ro-bind", "/", "/", "--dev"] and "--unshare-net" in argv and argv[-2:] == ["--", "x"]
    assert ["--bind", str(w.resolve()), str(w.resolve())] == argv[argv.index("--bind"):argv.index("--bind") + 3]
    secret = tmp_path / ".env"
    secret.write_text("k=v")
    mac = sandbox.wrap(["x"], work=w, kind="seatbelt", hide=[secret, w])
    assert mac[:2] == [sandbox.SEATBELT, "-p"] and "(deny network*)" in mac[2] and f'(subpath "{w.resolve()}")' in mac[2]
    assert f'(deny file-read* (literal "{secret.resolve()}"))' in mac[2]
    assert f'(deny file-read* (subpath "{w.resolve()}"))' in mac[2] and mac[3:] == ["x"]
    with pytest.raises(sandbox.SandboxUnavailable, match="install bubblewrap"):
        sandbox.wrap(["x"], work=w, kind="", policy="required")
    assert sandbox.wrap(["x"], work=w, kind="", policy="off") == ["x"]


@pytest.mark.skipif(not BOXED, reason="no bubblewrap or sandbox-exec on this machine")
def test_inside_the_sandbox_no_network_and_writes_only_to_work(skill, tmp_path):
    from g1.skills import venv
    w = tmp_path / "work"
    w.mkdir()
    secret = tmp_path / "secret.env"
    secret.write_text("KEY=1\n")
    argv = sandbox.wrap(["python3", str(skill.dir / "scripts/net.py")], work=w, hide=[secret])
    r = venv.run(skill, argv, cwd=w, timeout=30)
    assert r.stdout.split("\n")[:4] == ["network: no", "could not write /tmp/g1-skill-escape", "wrote out.txt",
                                        "could not write the skill"], r
    assert (w / "out.txt").read_text() == "x" and not Path("/tmp/g1-skill-escape").exists()
    r = venv.run(skill, sandbox.wrap(["cat", str(secret)], work=w, hide=[secret]), cwd=w, timeout=10)
    assert r.stdout == ""


# -- the runner on the twin ---------------------------------------------------------------------------

def test_the_prompt_has_the_skill_its_safety_and_the_robot_s_tools(skill):
    m = menu(False, False)
    text = skill_instructions(skill, m, can_walk=False, max_decisions=12, sees=True)
    assert "<SKILL.md>\n# Hello" in text and "Only the waist moves." in text
    assert "g1 tool look --yaw_deg" in text and "g1 tool move" not in text            # it does not walk
    assert "- scripts/hello.py" in text and "- SKILL.md" in text and "the head camera's newest image" in text
    assert "Budget: 12 decisions" in text


def test_a_skill_runs_on_the_twin(skill, tmp_path):
    if not BOXED:
        pytest.skip("its script needs the sandbox")
    plan = [("read_file", {"path": "SKILL.md"}),
            ("run", {"command": "g1 tool look --yaw_deg 20 --seconds 1"}),
            ("run", {"command": "scripts/hello.py one"}),
            ("view_image", {"path": "work/out.ppm"}),
            ("run", {"command": "cat /etc/passwd"}),
            ("run", {"command": "g1 tool look --yaw_deg 500"}),
            ("ask", {"question": "Shall I wave?"}),
            ("run", {"command": "g1 tool help"}),
            ("done", {"summary": "said hello", "hindsight": ""})]
    asked = []
    agent, dec, rec = agent_for(skill, plan, tmp_path, confirm=lambda q: asked.append(q) or False)
    env = check(Scripted(), mode="gantry")
    assert run(agent, env, max_time=300) is True
    agent.close()
    o = obs_of(dec)
    assert o[0]["instruction"] == "say hello and look left" and o[0]["images"][0]["name"] == "head"
    read = o[1]["previous_result"]["result"]
    assert read["text"].startswith("---\nname: g1-hello") and read["more"] is False
    look = o[2]["previous_result"]
    assert look["tool"] == "look" and look["result"]["status"] == "completed"
    assert o[2]["state"]["waist_yaw_deg"] == pytest.approx(20, abs=0.1)
    hello = o[3]["previous_result"]["result"]
    assert hello["exit_code"] == 0 and hello["stdout"] == "hello from True args ['one']\n" and hello["files"] == ["work/out.ppm"]
    assert [i["name"] for i in o[4]["images"]] == ["head", "work/out.ppm"]            # view_image: the next observation
    assert np.array_equal(dec.turns[4].images["work/out.ppm"][0, 0], [200, 10, 10])
    assert "command_refused" in o[5]["previous_result"]["error"]
    clamped = o[6]["previous_result"]
    assert clamped["tool"] == "look" and o[6]["state"]["waist_yaw_deg"] == pytest.approx(145, abs=0.1)
    assert o[7]["previous_result"]["result"]["answer"] == "no" and asked == ["Shall I wave?"]
    assert "g1 tool point " in o[8]["previous_result"]["result"]["help"]
    assert agent.result == "completed"
    summary, steps = load_episode(agent.recorder.dir, images=False)
    assert summary["tools_used"] == ["read_file", "look", "run", "view_image", "run", "look", "ask", "run", "done"]
    assert steps[2]["result"]["stdout"].startswith("hello") and (agent.recorder.dir / "work" / "out.ppm").is_file()
    assert steps[1]["response"]["g1_tool"] == {"name": "look", "arguments": {"yaw_deg": 20.0, "seconds": 1.0}}
    assert steps[1]["action"]["dry_run"]["status"] == "ok" and steps[4]["result"]["status"] == "rejected"
    assert env.violations == []


def test_a_command_that_runs_too_long_is_ended_and_the_robot_held(skill, tmp_path, monkeypatch):
    if not BOXED:
        pytest.skip("its script needs the sandbox")
    from g1.skills import runner
    monkeypatch.setattr(runner, "COMMAND_TIMEOUT", 1.0)
    agent, dec, rec = agent_for(skill, [("run", {"command": "scripts/spin.sh"}),
                                        ("give_up", {"reason": "it hung", "hindsight": ""})], tmp_path)
    env = check(Scripted(), mode="gantry")
    assert run(agent, env, max_time=120) is True
    agent.close()
    r = obs_of(dec)[1]["previous_result"]["result"]
    assert r["status"] == "timeout" and "process group" in r["error"] and agent.result == "give_up"


def test_a_waist_locked_skill_cannot_look(skill, tmp_path):
    cfg = json.loads((skill.dir / "g1.json").read_text())
    (skill.dir / "g1.json").write_text(json.dumps({**cfg, "turns_waist": False}))
    skill = load_skill(skill.dir)
    agent, dec, rec = agent_for(skill, [("run", {"command": "g1 tool look --yaw_deg 20"}),
                                        ("done", {"summary": "s", "hindsight": ""})], tmp_path)
    assert run(agent, check(Scripted(), mode="gantry"), max_time=120) is True
    agent.close()
    assert "no g1 tool 'look'" in obs_of(dec)[1]["previous_result"]["error"]



def test_a_nested_routine_skill_keeps_its_robot_safeguards(skill, tmp_path):
    from g1.cli import routine_refusal
    assert "has not passed on the twin" in routine_refusal("g1-tpose", "gantry")
    agent, dec, rec = agent_for(skill, [("run", {"command": "g1 tool play_routine --routine g1-tpose"}),
                                        ("done", {"summary": "s", "hindsight": ""})], tmp_path)
    agent.routine_gate = lambda name: routine_refusal(name, "gantry")
    assert run(agent, check(Scripted(), mode="gantry"), max_time=120) is True
    agent.close()
    err = obs_of(dec)[1]["previous_result"]["error"]
    assert err.startswith("tool_rejected: g1-tpose has not passed on the twin in gantry mode")


def test_a_skill_that_does_not_see_takes_no_frames(skill, tmp_path):
    cfg = json.loads((skill.dir / "g1.json").read_text())
    (skill.dir / "g1.json").write_text(json.dumps({**cfg, "camera": False}))
    skill = load_skill(skill.dir)
    agent, dec, rec = agent_for(skill, [("read_file", {"path": "notes/long.txt", "start_line": 2990}),
                                        ("read_file", {"path": "../../etc/passwd"}),
                                        ("done", {"summary": "s", "hindsight": ""})], tmp_path)
    assert not agent.uses_camera
    assert run(agent, check(Scripted(), mode="gantry"), max_time=120) is True
    agent.close()
    o = obs_of(dec)
    assert o[0]["images"] == [] and o[1]["previous_result"]["result"]["text"].startswith("line 2990\n")
    assert "outside the skill's folder" in o[2]["previous_result"]["error"]


def test_a_refused_skill_is_not_run(tmp_path):
    from g1.skills.runner import build_skill_agent
    d = write_skill(tmp_path, "g1d-pick", description="Pick a cup.")
    with pytest.raises(ValueError, match="no hands"):
        build_skill_agent(skill_spec(load_skill(d)), env_name="sim", can_walk=False, has_loco=False, runs=tmp_path)


def test_run_once_runs_a_skill_and_records_it_under_the_skill(skill, monkeypatch):
    """What g1 start's /skill does on the twin: cli.run_once with the skill's spec."""
    from g1.agent import decider as decider_module
    from g1.cli import run_once
    from tests.doubles import sim_env
    plan = Plan([("run", {"command": "g1 tool look --yaw_deg 10 --seconds 1"}),
                 ("done", {"summary": "looked", "hindsight": ""})])
    monkeypatch.setattr(decider_module.VLMDecider, "from_env", classmethod(lambda cls, **kw: plan))
    spec = skill_spec(skill)
    code, folder = run_once(spec, sim=True, mode="gantry", env=sim_env(mode="gantry", camera="on"))
    assert code == 0 and folder.parent == skill.dir / "runs" and (folder / "work").is_dir()
    config = json.loads((folder / "config.json").read_text())
    assert config["skill"]["name"] == "g1-hello" and "<SKILL.md>" in config["system_prompt"]
    assert [t["function"]["name"] for t in config["tools"]] == ["read_file", "run", "view_image", "ask", "say",
                                                                "done", "give_up"]
    row = json.loads((skill.dir / "results.jsonl").read_text().splitlines()[-1])
    assert row["model_outcome"] == "success" and row["decisions"] == 2


def test_host_only_files_are_hidden_from_listing_read_file_and_scripts(skill, tmp_path):
    from g1.skills.runner import listing
    (skill.dir / "twin.json").write_text(json.dumps({"scene": "room", "objects": ["mug@1,1"]}))
    (skill.dir / "results.jsonl").write_text('{"outcome":"success"}\n')
    (skill.dir / "runs" / "old").mkdir(parents=True)
    (skill.dir / "runs" / "old" / "secret.txt").write_text("prior run")
    assert "twin.json" not in listing(skill) and "results.jsonl" not in listing(skill)
    agent, dec, rec = agent_for(skill, [], tmp_path)
    for bad in ("twin.json", "results.jsonl", "runs/old/secret.txt"):
        with pytest.raises(ValueError, match="host-only"):
            agent._resolve(bad)
    if BOXED:
        work = skill.dir / "runs" / "current" / "work"
        work.mkdir(parents=True)
        (work / "ok.txt").write_text("yes")
        from g1.skills.runner import HOST_ONLY
        hide = (*sandbox.SECRET_FILES, *(skill.dir / n for n in HOST_ONLY))
        code = ("import pathlib, sys; d=pathlib.Path(sys.argv[1]); "
                "print((d/'runs'/'old'/'secret.txt').exists(), pathlib.Path('ok.txt').read_text()); "
                "print('twin:', (d/'twin.json').read_text())")
        argv = sandbox.wrap(["python3", "-c", code, str(skill.dir)], work=work, hide=hide)
        import subprocess
        r = subprocess.run(argv, capture_output=True, text=True)
        assert "False yes" in r.stdout and "mug@1,1" not in r.stdout


def test_attached_images_are_archived_immutably_per_step(skill, tmp_path):
    from g1.core import images as img_io
    from g1.agent.decider import AgentTurn, VLMDecider
    agent, dec, rec = agent_for(skill, [], tmp_path)
    first = np.full((4, 4, 3), [200, 10, 10], dtype=np.uint8)
    second = np.full((4, 4, 3), [10, 200, 10], dtype=np.uint8)
    img_io.write_png(agent.work / "out.png", first)
    agent._view_image("work/out.png")
    next_id = 1
    fname = f"step_{next_id:04d}_attach_1.png"
    turn = AgentTurn("{}", {"work/out.png": first}, request_id=next_id, image_files={"work/out.png": fname})
    vlm = VLMDecider(client=None)
    vlm.start(agent.context)
    msg, _ = vlm._user_message(turn)
    stripped = vlm.as_recorded([msg])
    assert any(b.get("image") == fname for b in stripped[0]["content"])
    rec.step({"step": next_id}, attachments={fname: first})
    img_io.write_png(agent.work / "out.png", second)
    assert np.array_equal(img_io.read_rgb(rec.dir / fname)[0, 0], [200, 10, 10])


def test_stopping_during_venv_install_prevents_script_launch(skill, tmp_path, monkeypatch):
    import threading
    from g1.skills import commands, venv
    agent, dec, rec = agent_for(skill, [], tmp_path)
    entered, release = threading.Event(), threading.Event()
    launched = []

    def slow_ensure(sk, **kw):
        entered.set()
        release.wait(timeout=5.0)
        return venv.python(sk)

    monkeypatch.setattr(venv, "ensure_venv", slow_ensure)
    monkeypatch.setattr(venv, "run", lambda *a, **k: launched.append(a))
    cmd = commands.Script([str(venv.python(skill)), str(skill.dir / "scripts/hello.py")])
    t = threading.Thread(target=agent._execute, args=(cmd, cmd.argv, "scripts/hello.py"))
    t.start()
    assert entered.wait(timeout=2.0)
    agent._stopped.set()
    release.set()
    t.join(timeout=5.0)
    assert not launched


def test_stopping_a_skill_clears_a_pending_console_confirmation(skill, tmp_path):
    import threading
    from g1.console import Console
    from tests.test_session import make
    s, _, _ = make()
    console = Console(s, out=lambda *a: None)
    agent, dec, rec = agent_for(skill, [], tmp_path, confirm=console.confirm)
    ans = []
    t = threading.Thread(target=lambda: ans.append(agent._ask("Proceed?")))
    t.start()
    for _ in range(100):
        if console.asking:
            break
        import time
        time.sleep(0.01)
    assert console.asking
    agent._env_step = 0
    agent.on_interrupt("ctrl_c")
    t.join(timeout=2.0)
    assert not console.asking and ans and ans[0]["answer"] == "no"


def test_g1_tool_cli_reference_and_check_mode(capsys):
    from g1.cli import main
    assert main(["tool", "help"]) == 0
    out = capsys.readouterr().out
    assert "g1 tool look" in out and "g1 tool see" in out and "g1 tool status" in out
    assert main(["tool", "look", "--yaw_deg", "500"]) == 0
    assert "ok: g1 tool look --yaw_deg 145.0" in capsys.readouterr().out
    assert main(["tool", "no_such_tool"]) == 2
    assert "no g1 tool 'no_such_tool'" in capsys.readouterr().out


def test_g1_tool_see_and_status_in_runner(skill, tmp_path):
    from g1.core.action import Obs
    from g1.camera import Frame
    agent, dec, rec = agent_for(skill, [], tmp_path)
    agent._env_step = 2
    agent._arm_up = False
    status = agent._status(Obs(q=np.zeros(29), qd=np.zeros(29), tau=np.zeros(29)))
    assert status["status"] == "completed" and status["walks"] is False and status["decisions_left"] == 10
    img = np.full((6, 8, 3), [10, 20, 30], dtype=np.uint8)
    obs = Obs(q=np.zeros(29), qd=np.zeros(29), tau=np.zeros(29), frame=Frame(img, seq=1, stamp=0.0))
    seen = agent._see(obs)
    assert seen["file"] == "work/see-1.png" and (agent.work / "see-1.png").is_file()
    assert "work/see-1.png" in agent._attached
