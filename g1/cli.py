"""``g1``: the robot, a session at a time or a run at a time.

``g1 run`` NAME is a routine skill (skills/NAME/routine.json: a fixed motion, no model) or its path; a skill
the model works through runs from g1 start's /skill. ``--mode standing`` lets the base walk; ``gantry`` never does.
Every other number and default is in configs/limits.json, configs/model.json (which
model, how it is asked) or the skill's g1.json and twin.json; .env holds only what is private to this machine
(the token, the robot's address and key). ``G1_VERBOSE=1`` prints every SDK call and a health line a second.
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from g1.core import limits
from g1.core.action import Action, Obs, Runnable, Segment
from g1.envs import Env, EnvAbort
from g1.envs.base import shield_sigint
from g1.tools import Tool
from g1.vlm import load_dotenv

ROOT = limits.ROOT


# --------------------------------------------------------------------------
# The loop, and the safe return
# --------------------------------------------------------------------------

TO_STAND = limits.get("return_to_stand_s")      # the safe return's move to STAND
RAMP = limits.get("return_ramp_s")              # then the weight fades to 0 (the onboard controller takes the arms)
RELEASED = limits.get("return_released_s")      # held at exactly weight 0 before the env is left


def safe_return(env: Env, last: Action, obs: Obs) -> str:
    """Bring the robot to a safe state after an interrupted run, at 50 Hz with
    no gap: from the last *commanded* pose (never the measured one) to STAND
    over TO_STAND, then the arm_sdk weight from where it was to 0 over RAMP,
    base stopped from the first tick. Ctrl-C is ignored until it is done."""
    from g1.core.config import STAND_Q
    joints = list(last.joints)
    stand = {j: float(STAND_Q[j]) for j in joints}
    w0 = float(last.weight)
    segs = [Segment(stand, TO_STAND, weight=lambda a, w=w0: w, label="returning to stand"),
            Segment(stand, RAMP, weight=lambda a, w=w0: w * (1.0 - a), label="handing back"),
            Segment(stand, RELEASED, weight=lambda a: 0.0, label="released")]
    ret = Tool.of(segs, joints=joints, name="safe-return")
    ret.reset(Obs(last.q))
    with shield_sigint("interrupt ignored: returning to a safe state, wait for the hand-over"):
        n = 0
        while (a := ret.step(n * ret.dt, obs)) is not None:
            obs = env.observe(env.step(a))
            n += 1
    return "completed"


def _return_to_safety(program: Runnable, env: Env, last: Optional[Action], obs: Obs, reason: str,
                      detail: str = "") -> None:
    if last is None:
        return                                  # nothing was commanded yet
    program.on_interrupt(reason, detail)
    print(f"returning to a safe state ({TO_STAND:.0f} s to stand, {RAMP:.0f} s hand-over)...")
    try:
        outcome = safe_return(env, last, obs)
    except Exception as e:                      # never mask the original failure
        print(f"safe return failed: {e}")
        outcome = "failed"
    program.on_returned(outcome)


def run(program: Runnable, env: Env, max_time: float = limits.get("max_time_s")) -> bool:
    """The one loop every env shares:

        with env: obs = env.observe(env.reset()); program.reset(obs)
                  loop: action = program.step(t, obs); obs = env.observe(env.step(action))
        env.report()

    The camera opens only when the program reads it (``Runnable.uses_camera``).
    """
    duration = getattr(program, "duration", None)
    if duration is not None and duration > max_time:
        print(f"warning: {program.name} lasts {duration:.1f}s but max_time_s is {max_time:.0f}s; "
              f"it will be cut short")
    camera = getattr(env.args, "camera", "auto")
    view = getattr(env.args, "view", False)
    env.use_camera = (program.uses_camera or view) if camera == "auto" else camera == "on"
    viewer = None
    try:
        with env:
            obs = env.observe(env.reset())
            if view:
                viewer = _start_view(env, program)
            if hasattr(program, "attach"):
                program.attach(env)
            program.reset(obs)
            n = 0
            last: Optional[Action] = None
            try:
                while True:
                    t = n * program.dt
                    if t > max_time:
                        print(f"aborted: the program exceeded max_time_s {max_time}s")
                        _return_to_safety(program, env, last, obs, "max_time")
                        return False
                    action = program.step(t, obs)
                    if action is None:
                        break
                    last = action
                    obs = env.observe(env.step(action))
                    n += 1
            except EnvAbort as e:
                print(f"\n{env.name}: {e}")
            except KeyboardInterrupt:
                print("\ninterrupted")
                _return_to_safety(program, env, last, obs, "ctrl_c")
                return False
            except Exception as e:
                print(f"\nerror: {e}")
                _return_to_safety(program, env, last, obs, "error", repr(e))
                raise
            finally:
                if viewer is not None:
                    viewer.stop()
    finally:
        program.close()
    return env.report()


VIEW_PORT = limits.get("view_port")


def _start_view(env: Env, program: Runnable):
    """``--view``: the head camera at http://127.0.0.1:VIEW_PORT (or a free port when that is taken)."""
    from g1.camera import Viewer
    source = env.source()
    if source is None:
        raise SystemExit("--view needs the head camera, but none opened")
    for port in (VIEW_PORT, 0):
        viewer = Viewer(source, port, title=f"{program.name} @ {env.name}")
        try:
            viewer.start()
            break
        except OSError:
            continue
    print(f"view: {viewer.url}")
    return viewer


# --------------------------------------------------------------------------
# g1 run ROUTINE (and g1 start's runs)
# --------------------------------------------------------------------------

def run_settings(task: Optional[dict] = None, *, sim: bool = False, mode: Optional[str] = None,
                 view: bool = False, **overrides) -> argparse.Namespace:
    """Everything an env reads, from the task, configs/limits.json and the environment.
    The CLI decides only sim or robot, the mode, and the live view; ``overrides`` are for tests and for
    callers that hold the link (g1 start shares its clients, and with --sim the twin's iface and domain)."""
    from g1.envs.scene import parse_object
    task = task or {}
    s = argparse.Namespace(
        sim=sim, mode=mode, view=view,
        iface=os.environ.get("UNITREE_IFACE"), domain=None,
        camera_ip=os.environ.get("UNITREE_ROBOT_IP"), camera_timeout=limits.get("camera_timeout_s"),
        camera_source="auto", camera="auto", trace=None, microphone=None, camera_shared=None, speaker=True,
        loco_shared=None, audio_shared=None,
        verbose=os.environ.get("G1_VERBOSE", "") not in ("", "0"),
        scene=task.get("scene") or "none", sim_objects=[parse_object(o) for o in task.get("objects") or []],
        camera_size=task.get("camera_size"), sim_start=task.get("start"), success=task.get("success"),
        waist_locked=task.get("turns_waist", True) is False, waist_tilt_locked=task.get("tilts_waist", True) is False,
        hears=bool(task.get("hears")), voices=task.get("voices") or [],
        # the in-process twin (tests): headless, its own pacing and checks
        headless=True, realtime=None, hold_end=limits.get("sim_viewer_hold_s"), camera_dir=None,
        camera_fps=limits.get("twin_camera_fps"),
        camera_every=max(1, round(1.0 / (limits.get("twin_camera_fps") * limits.get("control_dt_s")))),
        sim_obstacle=None, twin_fsm=None, margin=limits.get("joint_margin_rad"),
        max_vel=limits.get("command_vel_max"), max_violations=int(limits.get("max_violations")),
    )
    for k, v in overrides.items():
        if not hasattr(s, k):
            raise TypeError(f"run_settings has no setting {k!r}")
        setattr(s, k, v)
    return s


def build_program(task: dict, env, runs: Path, env_name: str, mode: Optional[str] = None,
                  config: Optional[dict] = None, confirm=None, first_motion=None) -> Runnable:
    """The task's agent, a skill's runner (``skills.runner.skill_spec``), or a routine's program (a
    routine run spec, ``routines.run_spec``); ``env_name`` labels its records, ``config`` is the run's
    setup for config.json, ``confirm`` answers a skill's yes/no questions (None: nobody to ask),
    ``first_motion`` approves the first motion of a robot session (``skills.safeguards.FirstMotion``)."""
    if task.get("kind") == "skill":
        from g1.skills.runner import build_skill_agent
        return build_skill_agent(task, env_name=env_name, can_walk=env.can_walk and task.get("walks", True),
                                 has_loco=env.has_loco, runs=runs, mode=mode, config=config, confirm=confirm,
                                 first_motion=first_motion)
    if task.get("routine"):
        from g1.tools.routines import routine_program
        return routine_program(task.get("routine_dir") or task["routine"])
    from g1.agent.agent import build_agent
    can_walk = env.can_walk and task.get("walks", True)      # "walks": false keeps the base still in any mode
    return build_agent(task, env_name=env_name, can_walk=can_walk, has_loco=env.has_loco, runs=runs,
                       mode=mode, config=config)


def routine_refusal(name: str, mode: str) -> Optional[str]:
    """Why a routine skill a running skill or task plays (``play_routine``) may not play on the robot yet:
    its own safeguards, as ``g1 run`` and ``/routine`` apply them."""
    from g1.routines import find
    from g1.skills import safeguards
    from g1.skills.skill import load_skill
    try:
        return safeguards.robot_refusal(load_skill(find(name)), mode)
    except Exception as e:
        return f"routine {name}: {e}"


def run_task(task: dict, *, sim: bool, mode: Optional[str], view: bool = False, env: Optional[Env] = None) -> int:
    """One run of a task, recorded. ``env`` (tests) is an in-process twin used instead of
    starting one over DDS."""
    return run_once(task, sim=sim, mode=mode, view=view, env=env)[0]


def run_once(task: dict, *, sim: bool, mode: Optional[str], view: bool = False, env: Optional[Env] = None,
             headless: bool = False, program: Optional[Runnable] = None, ask: bool = True,
             settings: Optional[dict] = None, twin=None, confirm=None,
             first_motion=None) -> tuple[int, Optional[Path]]:
    """``run_task``, also returning the run's folder (None if it was not kept). ``headless``:
    the twin without its window (g1t bench). ``program``: play this instead of the task's own (a
    test's chain; ``task`` then only names and places the records). ``ask``: after a robot run,
    ask whether to keep it and the verdict (talk runs keep it unreviewed). ``settings``: extra env
    settings (talk shares its microphone). ``twin``: a twin already running (g1 start --sim's, with
    ``iface`` and ``domain``) to run on instead of starting one; the run begins on it (RobotEnv.reset).
    ``confirm``: answers a skill's yes/no questions (g1 start's y/N); ``first_motion``: a robot session's
    first motion waits for it. A skill runs on the robot only once its safeguards allow it
    (``skills.safeguards.robot_refusal``), and a twin run of it that passes is recorded as its twin pass."""
    from datetime import datetime
    from g1.agent.task import (code_snapshot, label_run, record_result, run_config, run_dir, update_summary,
                               write_config, write_status)
    from g1.envs import RobotEnv
    if not sim and mode is None:
        raise SystemExit("the robot needs --mode gantry (hanging: Damp, stand, run, Damp; no walking) or "
                         "--mode standing (standing on its own: walks; never damps); or add --sim")
    mode = mode or "standing"
    from g1.agent.task import mode_refusal
    if (why := mode_refusal(task, mode)) is not None:
        raise SystemExit(f"{why} (its modes: g1.json or routine.json)")
    skill_version = None
    if is_skill(task):
        from g1.skills import safeguards
        from g1.skills.skill import SkillError, load_skill
        try:
            sk = load_skill(task["dir"])
        except SkillError as e:
            raise SystemExit(str(e)) from None
        skill_version = safeguards.version(sk)
        if not sim and (why := safeguards.robot_refusal(sk, mode)) is not None:
            raise SystemExit(why)
    env_name = "sim" if sim else "robot"          # --sim runs RobotEnv itself: the label comes from the flag
    in_process = env is not None
    if env is None:
        env = RobotEnv(run_settings(task, sim=sim, mode=mode, view=view, **(settings or {})))
    settings = env.args
    runs = task["dir"] / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    started = datetime.now().isoformat(timespec="seconds")
    config = run_config(task, env_name=env_name, mode=mode, settings=settings, code=code_snapshot())
    if program is None:
        try:
            program = build_program(task, env, runs, env_name, mode, config, confirm=confirm,
                                    first_motion=first_motion)
        except (KeyError, ValueError, RuntimeError) as e:
            raise SystemExit(f"{task['dir']}: {e}") from None
    if not sim and hasattr(program, "routine_gate"):
        program.routine_gate = lambda name: routine_refusal(name, mode)
    segments = getattr(program, "segments", None)
    if segments is not None and any(s.base for s in segments()) and not env.can_walk:
        raise SystemExit(f"{task['name']} drives the base, and --mode gantry never walks (use --mode standing)")
    recorder = getattr(program, "recorder", None)
    folder = Path(recorder.dir) if recorder is not None else run_dir(task, env_name)
    if recorder is None:
        write_config(folder, config)
    settings.trace = str(folder / "trace.npz")
    print(f"== {task['name']} ({'instruction' if task['instruction'] else 'routine' if task.get('routine') else 'program'}) @ "
          f"{'the twin' if sim else 'the robot'}, mode {mode} ==")
    if sim and not in_process:
        from contextlib import nullcontext
        from g1.twin.main import TwinProcess
        # the MuJoCo window always; G1_TWIN_HEADLESS=1 is for tests only
        window = not headless and os.environ.get("G1_TWIN_HEADLESS", "") in ("", "0")
        with (nullcontext(twin) if twin is not None
              else TwinProcess(task, mode=mode, viewer=window, camera=program.uses_camera)) as twin:
            settings.iface, settings.domain = twin.iface, twin.domain
            ok = run(program, env, max_time=task["max_time_s"])
    else:
        ok = run(program, env, max_time=task["max_time_s"])
    if recorder is not None:                     # the agent's close renamed its directory: the recorder knows where
        folder = Path(recorder.dir)
    else:
        stopped = getattr(program, "interrupted", None)
        write_status(folder, ok, task=task, env_name=env_name, mode=mode, started=started,
                     end_reason={"ctrl_c": "interrupted"}.get(stopped, stopped) if stopped
                     else "completed" if ok else "checks_failed")
    truth = getattr(env, "twin_truth", None)
    if sim and truth and (folder / "trace.npz").exists():
        from g1.envs.trace import fill_base_true
        fill_base_true(folder / "trace.npz", truth)
    health = env.health if isinstance(env.health, dict) else {}   # report() did not run on an early exit
    update_summary(folder, health=health or None)
    if sim and task.get("success"):
        folder = twin_verdict(folder, health)
    if sim and is_skill(task):
        twin_pass(task, folder, mode, ok=ok, expected_version=skill_version)
    if not sim and ask:                          # the robot: keep it? then the human's verdict
        from g1.agent import agent as prompts
        if not prompts.ask_save():
            shutil.rmtree(folder, ignore_errors=True)
            print("run not saved")
            return (0 if ok else 1), None
        human = prompts.ask_verdict()
        if human is not None:
            folder = label_run(folder, human)
    row = record_result(task, folder)
    if row is not None:
        shown = folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder
        print(f"result: {row['outcome']} ({row['outcome_source']}) -> {shown}")
    return (0 if ok else 1), folder


def is_skill(task: dict) -> bool:
    """A run of a skill (one the model works through, or a routine skill): its safeguards apply."""
    return task.get("kind") == "skill" or (Path(task["dir"]) / "SKILL.md").is_file()


def twin_pass(task: dict, folder: Path, mode: str, *, ok: bool = True,
              expected_version: Optional[str] = None) -> None:
    """A skill's twin run that passed is recorded as its twin pass (skills/<name>/passes.json)."""
    import json
    from g1.skills import safeguards
    from g1.skills.skill import load_skill
    try:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    scored = bool(task.get("success"))
    if safeguards.twin_pass(summary, scored, ok=ok, fixed=bool(task.get("routine"))):
        entry = safeguards.record_pass(load_skill(task["dir"]), "twin", mode, folder,
                                       "twin" if scored else "run", expected_version=expected_version)
        if entry is None:
            print(f"twin pass not recorded for {task['name']}: skill files changed during the run")
        else:
            print(f"twin pass recorded for {task['name']} in {mode} mode: skills/{task['name']}/{safeguards.PASSES} "
                  "(commit it: the robot runs a skill only after its twin pass)")


def twin_verdict(folder: Path, health: dict) -> Path:
    """A sim run of a task with ``success``: labelled from the twin's evaluation, not the model's
    word. A run the runtime already failed or that was interrupted keeps its outcome; ``false_done``
    is the model saying done when the twin says it was not."""
    import json
    from g1.agent.task import label_run, update_summary
    evaluation = ((health or {}).get("twin") or {}).get("evaluation")
    try:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return folder
    if evaluation is None:
        print("twin: no evaluation (the success criteria were not scored)")
        return folder
    passed = bool(evaluation["passed"])
    update_summary(folder, false_done=summary.get("model_outcome") == "success" and not passed)
    if summary.get("outcome") in ("failed", "interrupted"):
        return folder
    print(f"twin verdict: {'success' if passed else 'failed'}"
          + ("" if passed else f" ({', '.join(evaluation['failed'])})"))
    return label_run(folder, "success" if passed else "failed", source="twin")


def run_main(argv: list[str]) -> int:
    from g1 import routines
    from g1.skills import skill as skills
    p = argparse.ArgumentParser(prog="g1 run", description="play a routine on the robot, or on the twin with --sim")
    p.add_argument("routine", help="a routine skill (skills/g1-tpose: one with a routine.json) or its path; "
                                   "other skills run from g1 start's /skill")
    p.add_argument("--sim", action="store_true", help="run on the twin instead of the robot, in the MuJoCo window")
    p.add_argument("--mode", choices=("standing", "gantry"), default=None,
                   help="standing: on its own feet, may walk (default with --sim). gantry: hanging; "
                        "Damp, stand, run, Damp; never walks. Required on the robot")
    p.add_argument("--view", action="store_true",
                   help=f"the robot: show its head camera live in a browser (http://127.0.0.1:{VIEW_PORT}). "
                        "--sim always shows the MuJoCo window")
    args = p.parse_args(argv)
    if args.view and args.sim:
        p.error("--view is the robot's camera; --sim already shows the twin in the MuJoCo window")
    try:
        routines.find(args.routine)
    except routines.RoutineError as missing:
        try:
            skills.find(args.routine)
        except skills.SkillError:
            p.error(str(missing))
        p.error(f"{args.routine!r} is a skill the model works through, not a routine: {SKILL_HINT}, "
                f"then /skill {args.routine}")
    try:
        spec = routines.run_spec(args.routine)
    except routines.RoutineError as bad:
        p.error(str(bad))
    return run_task(spec, sim=args.sim, mode=args.mode, view=args.view)


SKILL_HINT = "skills run from g1 start's /skill (g1 start --mode standing|gantry [--sim])"


# --------------------------------------------------------------------------
# g1
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Command:
    """One ``g1`` command: its usage lines, one line of help, and its entry point (``module:function``,
    imported only when the command runs, so ``g1 --help`` loads none of them)."""
    usage: tuple[str, ...]
    help: str
    entry: str

    def __call__(self, argv: list[str]) -> int:
        module, function = self.entry.split(":")
        return getattr(importlib.import_module(module), function)(argv)


COMMANDS = {
    "start": Command(("g1 start --mode standing|gantry [--sim]",),
                     "the robot in one interactive session: it listens, you type (plain text is chat; /help), it "
                     "answers or runs a built-in, routine or skill; Esc stops, Ctrl-C twice exits; --sim: on the twin",
                     "g1.console:start_main"),
    "run": Command(("g1 run NAME --mode standing|gantry [--view]", "g1 run NAME --sim [--mode gantry]"),
                   "one routine on the robot (--view: its camera in a browser), or on the twin with --sim; "
                   "other skills run from g1 start's /skill",
                   "g1.cli:run_main"),
    "tool": Command(("g1 tool help | NAME --help | NAME --ARGUMENT VALUE ...",),
                    "the robot's tools as a skill calls them: the reference, or a line checked without moving "
                    "(a line moves the robot only inside a skill run, where it is dry-run first)",
                    "g1.skills.gtool:main"),
    "skill": Command(("g1 skill list | import SOURCE | check NAME",),
                     "the skills in skills/ (Unitree RobotSkills' structure): list them, import one from a folder or "
                     "a git URL (pinned to its commit), check one (valid, its venv, its offline tests)",
                     "g1.skills.cli:main"),
    "twin": Command(("g1 twin fetch | status",), "the twin's model, walker and room assets", "g1.twin.main:main"),
}


def usage() -> str:
    lines = []
    for c in COMMANDS.values():
        lines += [f"  {line}" for line in c.usage] + [f"      {c.help}"]
    return "commands:\n" + "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv()              # before anything reads $UNITREE_IFACE, $HF_TOKEN, ...
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="g1", description=__doc__, epilog=usage(),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=list(COMMANDS), nargs="?")
    p.add_argument("args", nargs=argparse.REMAINDER)
    if not argv or argv[0] in ("-h", "--help"):
        p.print_help()
        return 0
    if argv[0] not in COMMANDS:
        p.error(f"unknown command {argv[0]!r}; choose from {', '.join(COMMANDS)}")
    return COMMANDS[argv[0]](argv[1:])

if __name__ == "__main__":
    sys.exit(main())
