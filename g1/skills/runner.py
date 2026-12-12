"""The skill runner: g1-lab's own harness, which hands a skill's SKILL.md and the G1's safeguards to
whichever model configs/model.json names (docs/skill-runner.md compares it with Codex CLI, opencode,
mini-SWE-agent and smolagents).

A skill runs as the agent's decision step (g1/agent/agent.py): the robot is taken over, every turn
is one observation (the measured state, the head camera's newest image when the skill sees, what
was heard, and what the last call did) and one tool call, until done, give_up or the budget. Only
the menu differs. The model's tools are the runner's:

    read_file    a file of the skill (paths relative to its folder) or of this run's work/ folder
    run          one command line (g1/skills/commands.py): ``g1 tool NAME --arg value`` runs one of the
                 robot's tools exactly as the agent runs it (planned, dry-run, executed, settled,
                 reported); the skill's own scripts run in its venv, in the sandbox (sandbox.py), in
                 their own process group, for at most skill_command_timeout_s, writing only to work/
    view_image   an image file, shown with the next observation
    say          speak (the robot's say tool)
    ask          a yes/no question to the person at the keyboard
    done         the goal is met; give_up: it cannot be, safely

While a command runs or a question waits, the robot holds the last commanded pose; Esc or Ctrl-C ends
the command's whole process group and runs the safe return (``cli.safe_return``). The record is the
agent's (summary.json, config.json, step files, trace.npz) plus ``work/``: what the skill's commands
wrote.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from g1.agent.agent import Agent
from g1.agent.decider import AgentContext, Decider, Decision, conventions
from g1.core import images, limits
from g1.core.action import Action, Obs
from g1.skills import commands, gtool, safeguards, sandbox, venv
from g1.skills.skill import Skill, load_skill
from g1.skills.skill import _files as skill_files
from g1.tools import TOOLS, Tool, function_schemas, menu
from g1.tools.base import integer, limit, text

COMMAND_TIMEOUT = limits.get("skill_command_timeout_s")
OUTPUT_CHARS = int(limits.get("skill_output_max_chars"))
RECORD_CHARS = int(limits.get("skill_record_max_chars"))
READ_CHARS = int(limits.get("skill_read_max_chars"))
LISTING_MAX = int(limits.get("skill_listing_max_files"))
IMAGE_MAX_PX = int(limits.get("skill_image_max_px"))
WORK = "work"


class ReadFile(Tool):
    name = "read_file"
    kind = "query"
    order = 10
    prompt = ("Read a text file: one of the skill's (its path relative to the skill's folder, as SKILL.md names it) "
              "or one a command wrote (work/NAME). Returns up to {limit:skill_read_max_chars} characters from "
              "start_line; read on from where it stopped.")
    params = {"path": text("the file, relative to the skill's folder (work/... for this run's files)"),
              "start_line": integer(1, limit("skill_file_max_lines"), 1, "the first line to read, from 1")}


class Run(Tool):
    name = "run"
    kind = "query"
    order = 11
    prompt = ("Run one command line, never a shell (no pipes, redirects, ;, && or $VARIABLES). `g1 tool NAME "
              "--argument value ...` runs one of the robot's tools (the only way to move it; `g1 tool help` lists "
              "them); the skill's own scripts run in its environment, in a sandbox with no network, writing only "
              "to work/, for at most {limit:skill_command_timeout_s} seconds. Anything else is refused.")
    params = {"command": text("the command line, e.g. g1 tool look --yaw_deg 30, or scripts/plan.py --out plan.json")}


class ViewImage(Tool):
    name = "view_image"
    kind = "query"
    order = 12
    prompt = ("Look at an image file (a skill's file or one a command wrote, work/NAME): it comes with the next "
              "observation, after the head camera's image.")
    params = {"path": text("the image file, relative to the skill's folder (work/... for this run's files)")}


class Ask(Tool):
    name = "ask"
    kind = "query"
    order = 13
    prompt = ("Ask the person at the keyboard a yes/no question (to confirm a step the skill says needs a person, "
              "or something only they know). The robot holds still until they answer; no answer counts as no.")
    params = {"question": text("one short yes/no question")}


RUNNER_TOOLS = (ReadFile, Run, ViewImage, Ask)
for _t in RUNNER_TOOLS:
    _t.check_definition(__name__)


def runner_menu() -> list[type[Tool]]:
    return [*RUNNER_TOOLS, TOOLS["say"], TOOLS["done"], TOOLS["give_up"]]


HOST_ONLY = ("twin.json", "results.jsonl", "passes.json", "runs", "demos")
MODEL_BLOCKED = (*HOST_ONLY, ".venv", ".git")


def listing(skill: Skill) -> list[str]:
    """The skill's files (host-only files, its venv, runs and caches left out), for the prompt."""
    files = sorted(p.relative_to(skill.dir).as_posix() for p in skill_files(skill.dir)
                   if p.relative_to(skill.dir).parts[0] not in MODEL_BLOCKED)
    return files[:LISTING_MAX] + ([f"... and {len(files) - LISTING_MAX} more"] if len(files) > LISTING_MAX else [])


def skill_instructions(skill: Skill, robot_menu: Sequence[type[Tool]], *, can_walk: bool, max_decisions: int,
                       sees: bool) -> str:
    """The system prompt: the robot, how the runner works, the safety boundary, the robot's tools as
    ``g1 tool`` lines, the skill's SKILL.md and its files. Nothing about the world."""
    camera = "the head camera's newest image, " if sees else ""
    safety = (skill.safety or "").strip()
    files = "\n".join(f"- {f}" for f in listing(skill))
    return f"""You run a skill on a Unitree G1 humanoid robot (29 joints, no hands) through g1-lab's skill runner, one tool call per turn.

{conventions(robot_menu, can_walk=can_walk)}
How the runner works:
- Every turn brings one observation: instruction (what you are asked to do), state (measured joints, the commanded waist yaw and base pose), {camera}extra (decisions_left) and, after the first turn, previous_result: what your last call did, or why it was refused (a refused call ran nothing).
- Your tools: read_file, run, view_image, say, ask, done, give_up. Call exactly one per turn.
- run takes one command line and no shell runs it: no pipes, redirects, ;, && or $VARIABLES.
  - `g1 tool NAME --argument value ...` runs one of the robot's tools listed below, and is the only way to move the robot. The host plans it from its arguments, checks it against the joint limits from the commanded pose without moving (a violation is motion_not_executed: nothing moved), runs it to its end and waits for the joints to settle; previous_result.execution_feedback reports what happened. Your call's note goes with it.
  - The skill's own files run in its own Python environment (scripts/NAME, python FILE, python -m MODULE, bash FILE), in a sandbox: no network, writing only to their working directory work/, for at most {COMMAND_TIMEOUT:.0f} s. previous_result has the exit code, the end of stdout and stderr, and the files they wrote. They never move the robot except through g1 tool.
  - Anything else is refused.
- Every call needs a note: 1-2 short sentences with the current evidence and the purpose of the call.
- Budget: {max_decisions} decisions; a refused call costs one. Call done when the current observation establishes the skill's goal (with a summary), give_up when it cannot be reached safely (with what you tried).

Safety boundary of this skill (safety.md):
{safety or "(none given: keep to the robot's tools and the skill's own instructions)"}

The robot's tools (run them as `g1 tool NAME --argument value`; an argument in [brackets] has a default):
{gtool.reference(gtool.offered(robot_menu), robot_menu)}

The skill, {skill.name}: its SKILL.md follows. Paths in it are relative to the skill's folder.
<SKILL.md>
{skill.body.strip()}
</SKILL.md>

Its files:
{files}"""


def fill_objective(objective: str, slots: dict, given: Optional[dict]) -> tuple[str, dict]:
    from g1.agent.task import fill_instruction
    return fill_instruction(objective, slots, given)


def skill_spec(skill: Skill, request: str = "", fill: Optional[dict] = None) -> dict:
    """What ``cli.run_once`` needs to run a skill, like a task's: its name and folder, the modes, the
    budget, the twin's room and scoring (twin.json), and the instruction every observation carries."""
    cfg, twin = skill.config, skill.twin
    slots = dict(cfg.get("fill") or {})
    success = twin.get("success")
    objective = cfg.get("objective", "")
    filled: dict = {}
    if objective and slots:
        objective, filled = fill_objective(objective, slots, fill or ({next(iter(slots)): request} if request else None))
        if any(v.lower() != slots[k]["default"].lower() for k, v in filled.items()):
            success = None
        request = ""
    instruction = (f"{objective} The person asked: {request}" if objective and request
                   else objective or request or skill.description)
    size = twin.get("camera_size")
    return {"kind": "skill", "name": skill.name, "dir": skill.dir, "instruction": instruction,
            "request": request, "filled": filled, "modes": list(skill.modes),
            "max_decisions": int(cfg.get("max_decisions", _default("max_decisions"))),
            "max_time_s": float(cfg.get("max_time_s", _default("max_time_s"))),
            "walks": cfg.get("walks", True), "turns_waist": cfg.get("turns_waist", True),
            "tilts_waist": cfg.get("tilts_waist", True), "hears": bool(cfg.get("hears", False)),
            "camera": skill.sees, "safety_notes": [],
            "scene": twin.get("scene", "none"), "objects": list(twin.get("objects") or []),
            "start": twin.get("start"), "success": success, "voices": list(twin.get("voices") or []),
            "camera_size": tuple(int(v) for v in size.split("x")) if size else None}


def _default(key: str):
    from g1.agent.task import SCHEMA
    return SCHEMA["properties"][key]["default"]


class _Job:
    """Work the loop waits for without stopping the ticks: a command, a question."""

    def __init__(self, name: str, work: Callable[[], dict]) -> None:
        self.name = name
        self.result: Optional[dict] = None
        self.done = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(work,), name=f"skill-{name}", daemon=True)
        self._thread.start()

    def _run(self, work: Callable[[], dict]) -> None:
        try:
            self.result = work()
        except Exception as e:                      # becomes the call's result, never the run's crash
            self.result = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        finally:
            self.done.set()


def _tail(s: str, n: int) -> str:
    return s if len(s) <= n else "…" + s[-n:]


class SkillAgent(Agent):
    """The agent with the runner's tools; ``g1 tool`` lines run the robot's tools through the agent's
    own executor (``Agent._start``: the same checks, dry-run, settle and feedback as a task's)."""

    def __init__(self, skill: Skill, spec: dict, decider: Decider, robot_menu: Sequence[type[Tool]], *,
                 work: Path, confirm: Optional[Callable[[str], bool]] = None, can_walk: bool = True,
                 has_loco: bool = False, first_motion: Optional[Callable[[str], bool]] = None, **kw) -> None:
        tools = runner_menu()
        super().__init__(spec["instruction"], decider, tools, max_decisions=spec["max_decisions"],
                         can_walk=can_walk, has_loco=has_loco, turns_waist=spec["turns_waist"],
                         name=skill.name, **kw)
        self.skill = skill
        self.spec = spec
        self.work = Path(work)
        self.confirm = confirm
        self.first_motion = first_motion        # the robot: the session's first motion waits for a y/N
        self._waiting: Optional[tuple] = None   # a motion held for that y/N
        self.robot_menu = list(robot_menu)
        self.g1_tools = gtool.offered(self.robot_menu)
        self.hears = any(t.needs_hearing for t in self.robot_menu)
        self.sees = bool(spec["camera"])
        self.uses_camera = self.sees
        self.context = AgentContext(skill_instructions(skill, self.robot_menu, can_walk=can_walk,
                                                       max_decisions=self.max_decisions, sees=self.sees),
                                    function_schemas(tools), tuple(tools))
        self._job: Optional[_Job] = None
        self._proc = None
        self._proc_lock = threading.Lock()
        self._stopped = threading.Event()
        self._attached: dict = {}

    # -- the loop: two more holds, and no camera for a skill that does not see -------------------------
    def step(self, t: float, obs: Obs) -> Optional[Action]:
        if self._state == "job":
            self._t = t
            self._record_sdk()
            if not self._job.done.is_set():
                return self._hold()
            return self._job_done(t, obs)
        if self._state == "snapshot" and not self.sees:
            self._t = t
            self._observe(t, obs, None)
            self._enter("think", t)
            return self._hold()
        return super().step(t, obs)

    def on_interrupt(self, reason: str, detail: str = "") -> None:
        self._end_process()
        super().on_interrupt(reason, detail)

    def close(self) -> None:
        self._end_process()
        super().close()

    def _register_proc(self, proc) -> None:
        with self._proc_lock:
            if self._stopped.is_set():
                venv.kill_group(proc)
                return
            self._proc = proc

    def _end_process(self) -> None:
        self._stopped.set()
        cancel = getattr(self.confirm, "cancel", None) or getattr(
            getattr(self.confirm, "__self__", None), "cancel_confirm", None
        )
        if cancel is not None:
            cancel()
        with self._proc_lock:
            proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            venv.kill_group(proc)
        if self._job is not None:
            self._job._thread.join(timeout=venv.KILL_GRACE + 1.0)

    def _attachments(self) -> dict:
        out, self._attached = self._attached, {}
        return out

    # -- the runner's tools -----------------------------------------------------------------------
    def _choose(self, t: float, obs: Obs, d: Decision) -> Action:
        a = d.arguments
        if d.name == "run":
            return self._run_line(t, obs, d, a["command"])
        if d.name == "read_file":
            return self._answer(t, obs, d, lambda: self._read(a["path"], int(a.get("start_line", 1))))
        if d.name == "view_image":
            return self._answer(t, obs, d, lambda: self._view_image(a["path"]))
        if d.name == "ask":
            return self._background(t, d, lambda: self._ask(a["question"]))
        return super()._choose(t, obs, d)

    def _answer(self, t: float, obs: Obs, d: Decision, work: Callable[[], dict]) -> Action:
        try:
            result = work()
        except ValueError as e:
            return self._reject(t, obs, d.name, f"tool_rejected: {e}", raw=d.raw, arguments=d.arguments)
        self._previous = {"tool": d.name, "result": result}
        self._finish(t, result)
        self._decision_used(d.name)
        return self._spent(t, obs)

    def _background(self, t: float, d: Decision, work: Callable[[], dict]) -> Action:
        self._job = _Job(d.name, work)
        self._enter("job", t)
        return self._hold()

    def _job_done(self, t: float, obs: Obs) -> Action:
        job, self._job = self._job, None
        result = dict(job.result or {})
        if self._waiting is not None:
            d, tool = self._waiting
            self._waiting = None
            if result.get("approved"):
                return self._start(t, obs, d, tool)
            return self._reject(t, obs, "run", "not_approved: the person at the keyboard did not approve the first "
                                "motion of this session; nothing moved", raw=d.raw, arguments=d.arguments)
        model = result.pop("_model", None)
        self._finish(t, result)
        self._previous = {"tool": job.name, "result": model if model is not None else result}
        self._decision_used(job.name)
        return self._spent(t, obs)

    def _resolve(self, path: str) -> Path:
        """A path the model names: inside the skill's folder, or inside this run's work/ folder."""
        rel = Path(path)
        if rel.is_absolute():
            raise ValueError(f"{path}: give a path relative to the skill's folder (work/... for this run's files)")
        in_work = rel.parts[:1] == (WORK,)
        if in_work:
            base, rel = self.work.resolve(), Path(*rel.parts[1:]) if len(rel.parts) > 1 else Path(".")
        else:
            base = self.skill.dir.resolve()
        p = (base / rel).resolve()
        if not p.is_relative_to(base):
            raise ValueError(f"{path}: outside the skill's folder and work/")
        if not in_work:
            head = p.relative_to(base).parts[:1]
            if head and head[0] in MODEL_BLOCKED:
                raise ValueError(f"{path}: host-only file (not readable by the model)")
        if not p.is_file():
            raise ValueError(f"{path}: no such file")
        return p

    def _read(self, path: str, start_line: int) -> dict:
        p = self._resolve(path)
        data = p.read_bytes()
        if b"\0" in data[:8192]:
            raise ValueError(f"{path} is not text (view_image shows an image)")
        lines = data.decode("utf-8", errors="replace").splitlines(keepends=True)
        out, n, i = [], 0, start_line - 1
        while i < len(lines) and n + len(lines[i]) <= READ_CHARS:
            out.append(lines[i])
            n += len(lines[i])
            i += 1
        if not out and i < len(lines):
            out, i = [lines[i][:READ_CHARS]], i + 1
        return {"status": "completed", "path": path, "start_line": start_line, "end_line": i,
                "total_lines": len(lines), "more": i < len(lines), "text": "".join(out)}

    def _view_image(self, path: str) -> dict:
        p = self._resolve(path)
        try:
            image = images.read_rgb(p)
        except Exception as e:
            raise ValueError(f"{path} is not an image Pillow can read ({e})") from None
        h, w = image.shape[:2]
        if max(h, w) > IMAGE_MAX_PX:
            raise ValueError(f"{path} is {w}x{h}, larger than {IMAGE_MAX_PX} px")
        self._attached[path] = image
        return {"status": "completed", "path": path, "width": int(w), "height": int(h),
                "shown": "with the next observation"}

    def _see(self, obs: Obs) -> dict:
        if not self.sees:
            raise ValueError("g1 tool see: this skill does not see (g1.json camera false)")
        if obs.frame is None:
            raise ValueError("g1 tool see: no camera frame yet")
        self._seen = getattr(self, "_seen", 0) + 1
        rel = f"{WORK}/see-{self._seen}.png"
        self.work.mkdir(parents=True, exist_ok=True)
        images.write_png(self.work / f"see-{self._seen}.png", obs.frame.image)
        h, w = obs.frame.image.shape[:2]
        self._attached[rel] = obs.frame.image
        return {"status": "completed", "file": rel, "width": int(w), "height": int(h),
                "shown": "with the next observation"}

    def _status(self, obs: Obs) -> dict:
        log = getattr(getattr(self, "_env", None), "sdk_log", None) or []
        failed = [c for c in log if c.get("code") not in (0, None)]
        return {"status": "completed", "walks": self.can_walk, "turns_waist": bool(self.spec["turns_waist"]),
                "tilts_waist": bool(self.spec["tilts_waist"]), "right_arm_up": bool(self._arm_up),
                "decisions_left": self.max_decisions - self._env_step, "failed_robot_calls": len(failed)}

    def _ask(self, question: str) -> dict:
        if self.confirm is None:
            return {"status": "completed", "question": question, "answer": None,
                    "error": "nobody at the keyboard to ask: counts as no"}
        answer = bool(self.confirm(question))
        return {"status": "completed", "question": question, "answer": "yes" if answer else "no"}

    # -- run ------------------------------------------------------------------------------------
    def _run_line(self, t: float, obs: Obs, d: Decision, line: str) -> Action:
        cmd = commands.classify(line, self.skill, venv.python(self.skill))
        if isinstance(cmd, commands.Refused):
            return self._reject(t, obs, "run", f"command_refused: {cmd.reason}", raw=d.raw, arguments=d.arguments)
        if isinstance(cmd, commands.G1Tool):
            return self._g1_tool(t, obs, d, cmd.argv)
        hide = (*sandbox.SECRET_FILES, *(self.skill.dir / n for n in HOST_ONLY))
        try:
            argv = sandbox.wrap(cmd.argv, work=self.work, hide=hide)
        except sandbox.SandboxUnavailable as e:
            return self._reject(t, obs, "run", f"command_refused: {e}", raw=d.raw, arguments=d.arguments)
        return self._background(t, d, lambda: self._execute(cmd, argv, line))

    def _g1_tool(self, t: float, obs: Obs, d: Decision, argv: list[str]) -> Action:
        if argv and argv[0] in gtool.RUNNER_LINES and not gtool.help_requested(argv):
            if len(argv) > 1:
                return self._reject(t, obs, "run", f"tool_rejected: g1 tool {argv[0]} takes no arguments",
                                    raw=d.raw, arguments=d.arguments)
            line = self._see if argv[0] == "see" else self._status
            return self._answer(t, obs, d, lambda: line(obs))
        if gtool.help_requested(argv):
            try:
                gtool.parse(argv, self.g1_tools, self.robot_menu)
                text_ = ""
            except gtool.ToolLineError as e:
                text_ = str(e)
            return self._answer(t, obs, d, lambda: {"status": "completed", "help": text_})
        try:
            tool = gtool.build(argv, self.g1_tools, self.robot_menu, note=d.note)
            if hasattr(tool, "bind"):                   # aimed from this turn's image (point_to)
                tool.bind(self._view)
        except (gtool.ToolLineError, KeyError, ValueError) as e:
            return self._reject(t, obs, "run", f"tool_rejected: {e}", raw=d.raw, arguments=d.arguments)
        chosen = dataclasses.replace(d, name=tool.name, arguments={**tool.args, "note": d.note},
                                     notes=[*d.notes, *getattr(tool, "notes", [])])
        self._rec["response"]["g1_tool"] = {"name": tool.name,
                                            "arguments": {k: v for k, v in tool.args.items() if k != "note"}}
        if self.first_motion is not None and safeguards.moves(tool):
            line = "g1 tool " + " ".join(argv)
            self._waiting = (chosen, tool)
            return self._background(t, d, lambda: {"approved": bool(self.first_motion(line))})
        return self._start(t, obs, chosen, tool)

    def _execute(self, cmd: commands.Script, argv: list[str], line: str) -> dict:
        if self._stopped.is_set():
            return {"status": "interrupted", "command": line, "error": "skill stopped before command started"}
        self.work.mkdir(parents=True, exist_ok=True)
        before = {p: p.stat().st_mtime_ns for p in self.work.rglob("*") if p.is_file()}
        if cmd.argv[0] == str(venv.python(self.skill)):
            venv.ensure_venv(self.skill, out=lambda m: print(f"[{self.skill.name}] {m}"),
                             started=self._register_proc)
            with self._proc_lock:
                self._proc = None
        if self._stopped.is_set():
            return {"status": "interrupted", "command": line, "error": "skill stopped before command started"}
        env = venv.skill_env(self.skill, extra={**cmd.env, **sandbox.env(self.work), "PYTHONDONTWRITEBYTECODE": "1",
                                                "HOME": str(self.work), "G1_RUN_DIR": str(self.work)})
        t0 = time.monotonic()
        done = venv.run(self.skill, argv, cwd=self.work, timeout=COMMAND_TIMEOUT, env=env,
                        started=self._register_proc)
        with self._proc_lock:
            self._proc = None
        files = sorted(p.relative_to(self.work).as_posix() for p in self.work.rglob("*")
                       if p.is_file() and before.get(p) != p.stat().st_mtime_ns and ".tmp" not in p.relative_to(self.work).parts)
        status = "timeout" if done.timed_out else "completed"
        common = {"status": status, "command": line, "exit_code": done.returncode,
                  "seconds": round(time.monotonic() - t0, 3), "files": [f"{WORK}/{f}" for f in files]}
        if done.timed_out:
            common["error"] = f"ended after {COMMAND_TIMEOUT:.0f} s (skill_command_timeout_s), its process group with it"
        return {**common, "stdout": _tail(done.stdout, RECORD_CHARS), "stderr": _tail(done.stderr, RECORD_CHARS),
                "_model": {**common, "stdout": _tail(done.stdout, OUTPUT_CHARS), "stderr": _tail(done.stderr, OUTPUT_CHARS)}}


def build_skill_agent(spec: dict, *, env_name: str, can_walk: bool, has_loco: bool, runs: Path | str,
                      mode: Optional[str] = None, config: Optional[dict] = None,
                      confirm: Optional[Callable[[str], bool]] = None, decider: Optional[Decider] = None,
                      first_motion: Optional[Callable[[str], bool]] = None) -> SkillAgent:
    """The runner for one skill run (``skill_spec``): the model of configs/model.json (or ``decider``),
    the robot's tools this env and the skill allow, recorded under ``runs`` with its work/ folder."""
    from g1.agent.demos import load_demos
    from g1.agent.episode import EpisodeWriter
    from g1.agent.decider import VLMDecider
    from g1.vlm import AGENT_SETTINGS
    skill = load_skill(spec["dir"])
    why = skill.refusal()
    if why:
        raise ValueError(why)
    if decider is None:
        demos = load_demos(spec, env_name, AGENT_SETTINGS["demos_max"])
        decider = VLMDecider.from_env(demos=demos)
    robot_menu = menu(can_walk, has_loco, hears=spec["hears"], turns_waist=spec["turns_waist"])
    agent = SkillAgent(skill, spec, decider, robot_menu, work=Path("."), confirm=confirm, can_walk=can_walk,
                       has_loco=has_loco, first_motion=first_motion, step_timeout=AGENT_SETTINGS["step_timeout_s"])
    record = {**(config or {}), "model": decider.settings(), **agent.context.record(), "demos": decider.demos_record(),
              "skill": {"name": skill.name, "version": safeguards.version(skill), "source": skill.source}}
    agent.recorder = EpisodeWriter(runs, env=env_name, instruction=spec["instruction"], model=decider.model,
                                   config=record, task=skill.name, mode=mode, max_decisions=spec["max_decisions"])
    agent.work = agent.recorder.dir / WORK
    agent.work.mkdir()
    print(f"recording to {agent.recorder.dir}")
    return agent
