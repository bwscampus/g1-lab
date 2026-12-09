"""The g1 command, and: an interrupted run returns the robot to a safe state, and nothing can cut that short."""
import json
import os
import signal

import numpy as np
import pytest

from g1.agent.agent import Agent
from g1.agent.decider import Decider
from g1.agent.episode import EpisodeWriter
from g1.cli import RAMP, RELEASED, TO_STAND, main, run
from g1.core.action import Runnable
from g1.core.config import CONTROL_DT, STAND_Q, UPPER_BODY
from g1.tools import TOOLS, Chain
from g1.tools.routines import RoutineTool
from tests.agent.test_agent import Scripted, Sequence
from tests.doubles import scripted_sim, sim_env

JOINTS = sorted(UPPER_BODY)


class Interrupting(Runnable):
    """Wraps a program and raises ``exc`` once ``t`` reaches ``at``."""

    def __init__(self, inner, at, exc=KeyboardInterrupt):
        self.inner, self.at, self.exc = inner, at, exc
        self.joints = inner.joints
        self.name = "interrupting"
        self.n_before = 0

    def reset(self, obs):
        self.inner.reset(obs)

    def step(self, t, obs):
        if t >= self.at - 1e-9:
            raise self.exc("test")
        self.n_before += 1
        return self.inner.step(t, obs)


def env_with(program, **kw):
    env = scripted_sim(Scripted())
    ok = run(program, env, **kw)
    return env, ok


def returned(env, n_before):
    """The actions the safe return sent, and checks every return must pass."""
    after = env.actions[n_before:]
    assert len(after) == round((TO_STAND + RAMP + RELEASED) / CONTROL_DT)
    assert all(a.base is None and a.command is None for a in after)
    qs = np.array([a.q[JOINTS] for a in after])
    assert np.allclose(qs[-1], STAND_Q[JOINTS], atol=1e-9)
    assert after[-1].weight == pytest.approx(0.0, abs=1e-9)
    # no jump at the seam and no jump inside: a continuous 50 Hz command stream
    before = env.actions[n_before - 1].q[JOINTS]
    steps = np.abs(np.diff(np.vstack([before, qs]), axis=0)) / CONTROL_DT
    assert steps.max() < 4.0
    assert env.violations == []
    return after


def test_ctrl_c_returns_to_stand_and_hands_back():
    pol = Interrupting(Chain(RoutineTool(routine="tpose")), at=3.5)              # mid-raise, weight 1
    env, ok = env_with(pol)
    assert ok is False
    after = returned(env, pol.n_before)
    assert after[0].weight == pytest.approx(1.0) and after[len(after) // 2].weight == pytest.approx(1.0)
    assert env.actions[pol.n_before - 1].q[16] > 0.5                                # it was on its way up
    t_stand = round(TO_STAND / CONTROL_DT)
    assert np.allclose(after[t_stand - 1].q[JOINTS], STAND_Q[JOINTS], atol=1e-3)    # at stand after TO_STAND (eased)


def test_interrupt_mid_takeover_never_raises_the_weight():
    pol = Interrupting(Chain(TOOLS["hold"](seconds=1.0)), at=1.0)                 # takeover ramp: weight 0.5
    env, ok = env_with(pol)
    w0 = env.actions[pol.n_before - 1].weight
    assert 0.3 < w0 < 0.7 and ok is False
    after = returned(env, pol.n_before)
    assert max(a.weight for a in after) <= w0 + 1e-9


def test_sigint_during_the_return_is_ignored(capsys):
    pol = Interrupting(Chain(RoutineTool(routine="tpose")), at=3.5)
    env = scripted_sim(Scripted())
    fired = []
    original = env.step

    def step(action):
        if len(env.actions) == pol.n_before + 10 and not fired:          # inside the return
            fired.append(True)
            os.kill(os.getpid(), signal.SIGINT)
        return original(action)

    env.step = step
    assert run(pol, env) is False and fired
    returned(env, pol.n_before)                                            # the stream ran to the end
    assert "interrupt ignored" in capsys.readouterr().out


def test_errors_and_max_time_also_return():
    pol = Interrupting(Chain(TOOLS["hold"](seconds=3.0)), at=3.5, exc=RuntimeError)
    env = scripted_sim(Scripted())
    with pytest.raises(RuntimeError, match="test"):
        run(pol, env)
    returned(env, pol.n_before)
    pol = Chain(TOOLS["hold"](seconds=30.0))
    env = scripted_sim(Scripted())
    assert run(pol, env, max_time=6.0) is False
    n = round(6.0 / CONTROL_DT) + 1
    returned(env, n)


def test_agent_records_the_interruption(tmp_path):
    class Boom(Decider):
        model = "boom"

        def __init__(self):
            super().__init__(threaded=False)

        def decide(self, turn):
            raise KeyboardInterrupt("test")

    dec = Boom()
    rec = EpisodeWriter(tmp_path, env="sim", instruction="g", model="boom", config={}, task="t", mode="standing",
                        threaded=False)
    agent = Agent("g", dec, [TOOLS["hold"], TOOLS["done"]], recorder=rec, verdict=lambda: None)
    env = scripted_sim(Scripted())
    assert run(agent, env) is False
    agent.close()
    assert rec.dir.name.endswith("_interrupted")
    import json
    summary = json.loads((rec.dir / "summary.json").read_text())
    assert summary["end_reason"] == "interrupted" and summary["outcome"] == "interrupted"
    assert summary["interrupt"]["trigger"] == "ctrl_c" and summary["interrupt"]["safe_return"] == "completed"
    assert env.actions[-1].weight == pytest.approx(0.0) and env.violations == []


# -- the command --------------------------------------------------------------------------

def task_dir(tmp_path, name="t", **spec):
    d = tmp_path / "tasks" / name
    d.mkdir(parents=True)
    (d / "task.json").write_text(json.dumps({"modes": ["gantry", "standing"], **spec}))
    return d


def routine_spec(tmp_path, name="r", **tracks):
    """A routine folder and its run spec (what g1 run plays for a routine)."""
    from g1.routines import run_spec
    d = tmp_path / "routines" / name
    d.mkdir(parents=True)
    (d / "routine.json").write_text(json.dumps({"modes": ["standing"] if "base" in tracks else ["gantry", "standing"],
                                                "tracks": tracks or {"upper_body": {"keyframes": [
                                                    {"t": 0.3, "joints": {"waist_yaw": 0.0}}]}}}))
    return run_spec(d)


def test_g1_has_its_commands_and_run_three_flags(capsys):
    out = (main([]), capsys.readouterr().out)
    assert out[0] == 0 and "g1 run NAME --sim" in out[1] and "g1 start --mode" in out[1]
    from g1.cli import COMMANDS
    assert sorted(COMMANDS) == ["bench", "lidar", "limits", "moves", "run", "start", "status", "trace", "twin"]
    with pytest.raises(SystemExit):
        main(["fly"])
    assert "unknown command" in capsys.readouterr().err
    for gone in ("task", "tools", "camera", "decide", "episode", "demo", "scene", "new"):
        with pytest.raises(SystemExit):
            main([gone])
    with pytest.raises(SystemExit):
        main(["run", "tpose", "--help"])
    text = capsys.readouterr().out
    assert all(f in text for f in ("--sim", "--mode", "--view")) and "--viewer" not in text and "--walk" not in text
    assert "--tools" not in text and "--headless" not in text


def test_every_command_is_in_the_help_and_answers_its_own(capsys):
    from g1.cli import COMMANDS
    main(["--help"])
    text = capsys.readouterr().out
    for name, command in COMMANDS.items():
        assert all(line in text for line in command.usage) and command.help in text
        try:
            code = main([name, "--help"])
        except SystemExit as gone:
            code = gone.code
        assert code == 0 and f"g1 {name}" in capsys.readouterr().out


def test_the_robot_needs_a_mode_and_view_is_the_robots_camera(capsys):
    with pytest.raises(SystemExit, match="needs --mode"):
        main(["run", "tpose"])                                        # before anything touches the network
    with pytest.raises(SystemExit):
        main(["run", "tpose", "--sim", "--view"])
    assert "--sim already shows the twin" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["run", "no_such_task", "--sim"])
    assert "tasks: " in capsys.readouterr().err


def test_g1_run_refuses_a_task_with_the_way_to_run_it(tmp_path, capsys):
    from g1.core import limits
    from g1.session import task_menu
    folder = tmp_path / "t"
    folder.mkdir()
    (folder / "task.json").write_text(json.dumps({"instruction": "wave", "modes": ["standing"]}))
    offered = sorted(task_menu())[0]
    kept_out = next(n for n in sorted(p.name for p in (limits.ROOT / "tasks").iterdir()) if n not in task_menu()
                    and (limits.ROOT / "tasks" / n / "task.json").is_file())
    for name, session in ((offered, True), (kept_out, False), (str(folder), False)):
        for flags in ((), ("--sim",), ("--mode", "standing")):
            with pytest.raises(SystemExit) as refused:
                main(["run", name, *flags])                           # before anything touches the network
            err = capsys.readouterr().err
            assert refused.value.code == 2 and "is a task" in err
            if session:
                assert "g1 start's /task" in err and f"/task {offered}" in err
            else:
                assert "/task" not in err and "bench suite on the twin" in err


def test_a_routine_runs_records_and_traces(tmp_path, capsys):
    from g1.cli import run_task
    task = routine_spec(tmp_path)
    assert run_task(task, sim=True, mode=None, env=sim_env()) == 0
    (run_dir,) = (task["dir"] / "runs").iterdir()
    assert {p.name for p in run_dir.iterdir()} == {"summary.json", "config.json", "trace.npz"}   # all a routine run saves
    summary = json.loads((run_dir / "summary.json").read_text())
    assert (run_dir / "trace.npz").stat().st_size > 0 and summary["outcome"] == "success" and summary["env"] == "sim"
    assert summary["end_reason"] == "completed" and summary["mode"] == "standing" and summary["run"] == run_dir.name
    assert summary["health"]["joint_check"] == "pass" and summary["health"]["violations"] == 0
    config = json.loads((run_dir / "config.json").read_text())
    assert config["task"]["routine"] == "r" and config["mode"] == "standing" and config["code"]["snapshot"]
    assert config["limits"]["control_dt_s"] == CONTROL_DT and config["versions"]["python"]
    row = json.loads((task["dir"] / "results.jsonl").read_text())
    assert row["run"] == run_dir.name and row["outcome_source"] == "checks" and row["joint_check"] == "pass"
    assert "result: success" in capsys.readouterr().out


def test_a_run_on_a_running_twin_starts_none_and_uses_its_link(tmp_path, monkeypatch):
    """g1 start --sim: the session's twin serves every run; run_once starts no twin of its own."""
    import g1.cli as cli
    import g1.twin.main

    def no_twin(*a, **k):
        raise AssertionError("run_once started a twin")
    monkeypatch.setattr(g1.twin.main, "TwinProcess", no_twin)
    seen = {}

    def run(program, env, max_time):
        seen.update(iface=env.args.iface, domain=env.args.domain, sim=env.args.sim)
        return True
    monkeypatch.setattr(cli, "run", run)
    twin = type("Twin", (), {"iface": "lo0", "domain": 142})()
    code, folder = cli.run_once(routine_spec(tmp_path), sim=True, mode="standing", twin=twin)
    assert code == 0 and seen == {"iface": "lo0", "domain": 142, "sim": True}
    assert json.loads((folder / "summary.json").read_text())["env"] == "sim"


def test_gantry_never_walks(tmp_path, capsys):
    from g1.cli import run_task
    task = routine_spec(tmp_path, base=[{"t0": 0.0, "t1": 1.5, "vx": 0.2}])
    with pytest.raises(SystemExit, match="standing mode only, not gantry"):     # its modes say so: refused before the env
        run_task(task, sim=True, mode="gantry", env=sim_env(mode="gantry"))
    assert not (task["dir"] / "runs").exists() or not any((task["dir"] / "runs").iterdir())
    assert sim_env(mode="gantry").can_walk is False and sim_env().can_walk is True


def test_an_instruction_task_runs_the_agent(tmp_path, monkeypatch, capsys):
    from g1.agent import agent as agent_module
    from g1.agent.task import load_task
    from g1.cli import run_task
    from tests.agent.test_agent import Sequence
    monkeypatch.setattr(agent_module, "ask_save", lambda: pytest.fail("a sim run asks nothing"))
    monkeypatch.setattr(agent_module, "ask_verdict", lambda: pytest.fail("a sim run asks nothing"))
    dec = Sequence([("done", {"summary": "s", "hindsight": "h"})])
    monkeypatch.setattr(agent_module.VLMDecider, "from_env", classmethod(lambda cls, *a, **k: dec))
    task = load_task(task_dir(tmp_path, instruction="find it", safety_notes=["a wall behind"]))
    env = scripted_sim(Scripted())
    env.name = "robot"                       # --sim runs RobotEnv itself: the label must come from the flag
    assert run_task(task, sim=True, mode=None, env=env) == 0
    (run_dir,) = (task["dir"] / "runs").iterdir()
    assert "_sim_" in run_dir.name and run_dir.name.endswith("_unreviewed")
    files = {p.name for p in run_dir.iterdir() if not p.name.startswith("step_")}
    assert files == {"summary.json", "config.json", "trace.npz"}, files
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["env"] == "sim" and summary["end_reason"] == "done" and summary["health"]["joint_check"] == "pass"
    config = json.loads((run_dir / "config.json").read_text())
    assert config["env"] == "sim" and config["task"]["safety_notes"] == ["a wall behind"]
    assert config["system_prompt"] == dec.context.instructions and config["menu"] == [t.name for t in dec.context.menu]
    assert config["tools"] == dec.context.tools and "output_schema" not in config and "a wall behind" in config["system_prompt"]
    import numpy as np
    trace = np.load(run_dir / "trace.npz")                          # a step's ticks are rows of the trace
    step = json.loads((run_dir / "step_0001.json").read_text())
    assert step["tick_end"] < len(trace["t"]) and np.allclose(trace["q"][step["tick_start"]][:12],
                                                               json.loads(step["query"][-1]["content"])["state"]["joint_pos"][:12], atol=1e-3)
    row = json.loads((task["dir"] / "results.jsonl").read_text())
    assert row["run"] == run_dir.name and row["env"] == "sim" and row["end_reason"] == "done"
    assert "a wall behind" in dec.context.instructions


def test_agent_records_sdk_calls_and_verbose_health(tmp_path, capsys):
    """Every SDK call an env makes lands in the record: in the step it happened in, or (bring-up)
    in summary.json; -v prints the health line."""
    import json
    from g1.tools import TOOLS, menu
    dec = Sequence([("hold", {"seconds": 0.3}), ("done", {"summary": "s", "hindsight": "h"})])
    rec = EpisodeWriter(tmp_path, env="sim", instruction="g", model="sequence", config={}, task="t", mode="standing",
                        threaded=False)
    agent = Agent("g", dec, menu(True), recorder=rec, verdict=lambda: None)
    env = scripted_sim(Scripted())
    env.verbose = True
    original = env.step

    def step(action):                                                   # an env that talks to an SDK
        if agent._state == "act" and not any(e["name"] == "StopMove" for e in env.sdk_log):
            env.sdk_log.append({"at_s": 0.0, "client": "LocoClient", "name": "StopMove", "args": [], "kwargs": {},
                                "code": 3104, "elapsed_s": 0.5})
        return original(action)
    env.step = step
    assert run(agent, env, max_time=60) is True
    agent.close()
    summary = json.loads((rec.dir / "summary.json").read_text())
    bring_up = summary["sdk_outside_steps"]
    assert [(c["client"], c["name"]) for c in bring_up[:2]] == [("AudioClient", "GetVolume"), ("LocoClient", "GetFsmId")]
    calls = [c for s in agent.steps for c in s["sdk_calls"]]          # after the bring-up: the injected failure
    assert len(calls) == 1 and calls[0]["name"] == "StopMove" and calls[0]["code"] == 3104
    out = capsys.readouterr().out
    assert "t=   1.0  lowstate " in out and "ticks 50 " in out      # the robot's health line, on the twin's clock


def test_view_serves_the_head_camera_while_the_run_lasts(capsys):
    import urllib.request
    from g1.tools.control import Hold
    seen = {}

    class Peek(Chain):
        def step(self, t, obs):
            if "url" not in seen and t > 0.5:
                url = next(l.split("view: ")[1] for l in capsys.readouterr().out.splitlines() if l.startswith("view: "))
                seen["url"] = url
                seen["frame"] = urllib.request.urlopen(url + "frame", timeout=2).read()[:2]
            return super().step(t, obs)
    env = sim_env(view=True)
    assert run(Peek(Hold(seconds=1.0), pause=0.0), env) is True       # a chain alone opens no camera; --view does
    assert seen["frame"] == b"\xff\xd8"                                 # a JPEG, served mid-run
    import urllib.error
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(seen["url"], timeout=1)                   # gone once the run ended


def test_a_robot_run_asks_to_save_then_for_the_verdict(tmp_path, monkeypatch, capsys):
    from g1.agent import agent as agent_module
    from g1.cli import run_task
    task = routine_spec(tmp_path, "hold")
    asked = []
    monkeypatch.setattr(agent_module, "ask_save", lambda: asked.append("save") or False)
    monkeypatch.setattr(agent_module, "ask_verdict", lambda: asked.append("verdict") or "success")
    # the in-process twin stands in for the robot: sim=False is the robot's path after the run
    assert run_task(task, sim=False, mode="standing", env=sim_env(mode="standing")) == 0
    assert asked == ["save"] and not any((task["dir"] / "runs").iterdir())    # not saved: gone, never asked the verdict
    assert not (task["dir"] / "results.jsonl").exists() and "run not saved" in capsys.readouterr().out
    monkeypatch.setattr(agent_module, "ask_save", lambda: asked.append("save") or True)
    monkeypatch.setattr(agent_module, "ask_verdict", lambda: asked.append("verdict") or "failed")
    assert run_task(task, sim=False, mode="standing", env=sim_env(mode="standing")) == 0
    (run_dir,) = (task["dir"] / "runs").iterdir()
    assert asked[1:] == ["save", "verdict"] and run_dir.name.endswith("_robot_hold_failed")
    status = json.loads((run_dir / "summary.json").read_text())
    assert status["outcome"] == "failed" and status["outcome_source"] == "human"     # the human, not the checks
    assert status["run"] == run_dir.name
    assert json.loads((task["dir"] / "results.jsonl").read_text())["outcome_source"] == "human"


def test_label_run_marks_an_agent_record(tmp_path):
    from g1.agent.task import label_run
    run = tmp_path / "20261019-120000_robot_find-it_unreviewed"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"outcome": "unreviewed", "outcome_source": "unreviewed"}))
    out = label_run(run, "success")
    assert out.name == "20261019-120000_robot_find-it_success" and not run.exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["outcome"] == "success" and summary["outcome_source"] == "human" and summary["run"] == out.name


def test_g1_limits_prints_every_limit_as_one_table(capsys):
    from g1.core import limits
    assert main(["limits"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in limits.NAMES) and f"{len(limits.NAMES)} limits" in out
    assert main(["limits", "guess"]) == 0
    out = capsys.readouterr().out
    assert "with source 'guess'" in out and "control_dt_s" not in out            # control_dt_s is a robot fact
    assert main(["limits", "vibes"]) == 2


def test_a_task_that_never_walks_gets_no_base_tools_even_standing(tmp_path, monkeypatch):
    from g1.agent.task import load_task
    from g1.cli import build_program
    built = {}
    monkeypatch.setattr("g1.agent.agent.build_agent", lambda task, **kw: built.update(kw) or "agent")
    env = sim_env()                                               # standing: the env could walk
    assert env.can_walk
    for walks, expect in ((False, False), (True, True)):
        task = load_task(task_dir(tmp_path, f"t{walks}", instruction="point at it", walks=walks))
        build_program(task, env, tmp_path / "runs", "sim")
        assert built["can_walk"] is expect
    from g1.tools import menu
    assert not any(t.needs_base for t in menu(False)) and {"look", "point_to", "lower_arm"} <= {t.name for t in menu(False)}
    from g1.core import limits
    assert load_task(limits.ROOT / "tasks" / "point_at")["walks"] is False


def test_a_task_that_locks_the_waist_offers_no_waist_tools_and_its_run_locks_it(tmp_path, monkeypatch):
    from g1.agent.task import load_task
    from g1.cli import build_program, run_settings
    from g1.tools import menu
    built = {}
    monkeypatch.setattr("g1.agent.agent.build_agent", lambda task, **kw: built.update(kw) or "agent")
    locked = {t.name for t in menu(turns_waist=False)}
    assert not {"look", "point_to", "arm_path"} & locked and {"point", "lower_arm", "locate_point"} <= locked
    from g1.core import limits
    task = load_task(limits.ROOT / "tasks" / "point_at")             # the waist turns but never tilts
    assert task["turns_waist"] is True and task["tilts_waist"] is False
    assert run_settings(task).waist_locked is False and run_settings(task).waist_tilt_locked is True
    assert run_settings(load_task(task_dir(tmp_path, "free", instruction="x"))).waist_locked is False
