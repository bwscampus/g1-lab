"""A task: a folder with what to do and its context, no code. It is what g1 start's ``/task`` runs.

    tasks/<name>/
        task.json       an instruction (the model decides, one tool at a time),
                        the scene, safety notes, the budget
        demos/          successful past runs promoted as in-context examples (g1/agent/demos.py)
        runs/           every run of this task (git-ignored): summary.json, config.json,
                        step files, trace.npz (g1/agent/episode.py)
        results.jsonl   one line per run: outcome, end reason, decisions, tokens, health

    {"instruction": "find the mug and stop in front of it", "scene": "room", "objects": ["mug@1.5,1.2"]}

A fixed motion with no model is a routine (routines/, g1/routines.py), not a task.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from jsonschema import Draft202012Validator, ValidationError

from g1.core import limits
from g1.vlm import AGENT_SETTINGS

ROOT = limits.ROOT
MODES = ("standing", "gantry")
# Which --mode a task (or routine) runs in. gantry: we never command the legs or the base (the arms
# through arm_sdk, Unitree's controller holding the legs in FSM 200); standing: we do, through
# LocoClient (walks, sit, stored moves). Anything that needs the legs lists only standing.
MODES_SCHEMA = {"type": "array", "minItems": 1, "uniqueItems": True, "items": {"enum": list(MODES)}, "default": None,
                "description": "the modes it runs in: [\"standing\"] when it walks or sits, else [\"gantry\", \"standing\"]"}


def mode_refusal(task: dict, mode: str) -> Optional[str]:
    """Why ``task`` (a task or a routine's run spec) may not run in ``mode`` (None: it may)."""
    modes = task.get("modes") or MODES
    if mode in modes:
        return None
    return f"{task['name']} runs in {' and '.join(modes)} mode only, not {mode}"


SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["instruction", "modes"],
    "properties": {
        "instruction": {"type": "string", "minLength": 1, "description": "what the model is asked to do"},
        "modes": MODES_SCHEMA,
        "scene": {"type": "string", "enum": ["none", "room"], "default": "none", "description": "the sim scene"},
        "objects": {"type": "array", "items": {"type": "string"}, "default": [],
                    "description": "sim objects to place, name@x,y[,z] (needs scene room)"},
        "start": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "default": None,
                  "description": "sim only: where the twin starts, [x, y, yaw_deg] in the room "
                                 "(default the origin facing +x); the robot starts wherever it stands"},
        "safety_notes": {"type": "array", "items": {"type": "string", "minLength": 1}, "default": [],
                         "description": "persistent physical facts the camera cannot see, added to the prompt"},
        "max_decisions": {"type": "integer", "minimum": 1, "default": AGENT_SETTINGS["max_decisions"],
                          "description": "this task's decision budget (default: agent.max_decisions in configs/model.json)"},
        "max_time_s": {"type": "number", "minimum": 1, "default": limits.get("max_time_s")},
        "camera_size": {"type": "string", "pattern": "^[0-9]+x[0-9]+$", "default": None,
                        "description": "the sim head camera, HxW (default: twin_camera_height_px x twin_camera_width_px in "
                                       "configs/limits.json; the robot streams 720x1280)"},
        "success": {"type": ["object", "null"], "default": None, "additionalProperties": False,
                    "description": "sim only: what counts as done, scored by the twin from its truth (g1/twin/core.py "
                                   "Evaluator); a run of the task with --sim is labelled from it. The model never sees it",
                    "properties": {"point_at": {"type": "string", "minLength": 1},
                                   "requests": {"type": "array", "minItems": 1, "items": {
                                       "type": "object", "additionalProperties": False, "required": ["voice", "point_at"],
                                       "properties": {"voice": {"type": "integer", "minimum": 0},
                                                      "point_at": {"type": ["string", "null"], "minLength": 1}}},
                                       "description": "one per spoken request: the voice (its index in voices) and "
                                                      "the object to point at before the next voice (null: not there)"},
                                   "within_deg": {"type": "number", "exclusiveMinimum": 0},
                                   "for_s": {"type": "number", "minimum": 0},
                                   "feet_drift_max_m": {"type": "number", "minimum": 0},
                                   "feet_yaw_drift_max_deg": {"type": "number", "minimum": 0},
                                   "no_contact": {"type": "array", "items": {"type": "string", "minLength": 1}}},
                    "dependentRequired": {"point_at": ["within_deg", "for_s"], "requests": ["within_deg", "for_s"]}},
        "hears": {"type": "boolean", "default": False,
                  "description": "the run listens: the robot's speech recognition (rt/audio_msg) reaches the model as "
                                 "heard, and the listen tool is offered. On the robot, voice interaction must be on in "
                                 "the Unitree app"},
        "voices": {"type": "array", "default": [], "items": {
                       "type": "object", "additionalProperties": False, "required": ["at_s", "text"],
                       "properties": {"at_s": {"type": "number", "minimum": 0},
                                      "text": {"type": "string", "minLength": 1},
                                      "language": {"type": "string", "minLength": 1}}},
                   "description": "sim only: a person speaking to the twin, at_s after the program takes over, heard "
                                  "as the robot's speech recognition would publish it. The model hears it; it never "
                                  "sees the script"},
        "fill": {"type": "object", "default": {}, "additionalProperties": {
                     "type": "object", "additionalProperties": False, "required": ["note", "default"],
                     "properties": {"note": {"type": "string", "minLength": 1}, "default": {"type": "string", "minLength": 1}}},
                 "propertyNames": {"pattern": "^[a-z_]+$"},
                 "description": "slots the instruction names as {name}, filled when the task is started (g1 start: "
                                "\"point at the water bottle\" fills object); each with a note for whoever fills it "
                                "and the default used when none is given (the twin's success is scored on the default)"},
        "walks": {"type": "boolean", "default": True,
                  "description": "false: the base is never driven in this task, in any mode (no move, walk_forward, "
                                 "turn or sit; the legs only balance under Unitree's controller): look and point only"},
        "turns_waist": {"type": "boolean", "default": True,
                        "description": "false: the waist is locked straight and stiff for the whole run (every arm_sdk "
                                       "message holds it at 0, waist_lock_kp/kd); no look, point_to or arm_path: it sees "
                                       "and points only straight ahead (point). The torso cannot tip the robot over"},
        "tilts_waist": {"type": "boolean", "default": True,
                        "description": "false: the waist's roll and pitch are held at 0 and stiff for the whole run (every "
                                       "arm_sdk message, waist_lock_kp/kd): tilting the torso side to side or forward "
                                       "tipped the robot. Yaw still turns (look, point_to), at the same stiff gains"},
        "session": {"type": "boolean", "default": True,
                    "description": "offered in g1 start (false: only in a g1t bench suite, e.g. not yet tried on the robot)"},
        "notes": {"type": "string", "default": "", "description": "for people; the model never sees it"},
    },
}

_SLOT = re.compile(r"\{([a-z_]+)\}")


def clean_fill(value: Any) -> str:
    """A slot's value as a person or the model gave it: one line, no braces, at most task_fill_max_chars."""
    text = " ".join(str(value or "").replace("{", " ").replace("}", " ").split())
    return text[:int(limits.get("task_fill_max_chars"))].strip()


def fill_instruction(template: str, slots: dict, given: Optional[dict] = None) -> tuple[str, dict]:
    """``template`` with each ``{slot}`` replaced by its cleaned value from ``given``, else its default."""
    values = {k: clean_fill((given or {}).get(k)) or spec["default"] for k, spec in slots.items()}
    return _SLOT.sub(lambda m: values.get(m.group(1), m.group(0)), template), values


def find(name_or_dir: str | Path) -> Path:
    """``tasks/find_the_mug``, a path, or just ``find_the_mug``."""
    p = Path(name_or_dir)
    if (p / "task.json").is_file():
        return p
    if (ROOT / "tasks" / p / "task.json").is_file():
        return ROOT / "tasks" / p
    raise ValueError(f"no task {str(name_or_dir)!r}; tasks: {', '.join(task_names())}")


def task_names() -> list[str]:
    return sorted(d.name for d in (ROOT / "tasks").iterdir() if (d / "task.json").is_file())


def load_task(directory: Path | str, fill: Optional[dict] = None) -> dict:
    """``task.json`` validated and defaulted, its instruction's slots filled from ``fill`` (else their
    defaults); ``task["template"]`` keeps the instruction as written."""
    d = Path(directory)
    path = d / "task.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"not a task folder (no task.json): {d}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: {e.msg} (line {e.lineno})") from None
    try:
        Draft202012Validator(SCHEMA).validate(data)
    except ValidationError as e:
        where = ".".join(str(p) for p in e.absolute_path) or "task.json"
        message = e.message
        if e.validator == "additionalProperties" and "'tools'" in e.message:
            message = "a task is an instruction; a fixed motion is a routine (routines/<name>/routine.json)"
        raise ValueError(f"{path}: {where}: {message}") from None
    task: dict[str, Any] = {k: spec.get("default") for k, spec in SCHEMA["properties"].items()}
    task.update(data)
    if task["objects"] and task["scene"] != "room":
        raise ValueError(f"{path}: objects need \"scene\": \"room\"")
    if task["voices"] and not task["hears"]:
        raise ValueError(f"{path}: voices need \"hears\": true (the model would not hear them)")
    for i, r in enumerate((task["success"] or {}).get("requests") or []):
        if r["voice"] >= len(task["voices"]):
            raise ValueError(f"{path}: success.requests[{i}]: voice {r['voice']}, but there are "
                             f"{len(task['voices'])} voices")
    named = set(_SLOT.findall(task["instruction"]))
    if named - set(task["fill"]) or set(task["fill"]) - named:
        raise ValueError(f"{path}: fill: the instruction's slots ({', '.join(sorted(named)) or 'none'}) and fill's "
                         f"({', '.join(sorted(task['fill'])) or 'none'}) must be the same")
    task["template"] = task["instruction"]
    if task["fill"]:
        task["instruction"], task["filled"] = fill_instruction(task["instruction"], task["fill"], fill)
        if any(v.lower() != task["fill"][k]["default"].lower() for k, v in task["filled"].items()):
            task["success"] = None          # the twin's criteria name the defaults' objects: not this run's
    task["dir"] = d
    task["name"] = d.name
    if task["camera_size"]:
        task["camera_size"] = tuple(int(v) for v in task["camera_size"].split("x"))
    return task


def fixed_label(task: dict) -> str:
    """What a run with no model played: its routine, or the program a test passed in."""
    return task.get("routine") or task.get("program") or "program"


def run_dir(task: dict, env_name: str) -> Path:
    """A fresh directory for a run without the agent's recorder (a routine, a test's program)."""
    from g1.agent.episode import fresh_dir, slug
    return fresh_dir(task["dir"] / "runs", f"{datetime.now():%Y%m%d-%H%M%S}", f"{env_name}_{slug(fixed_label(task))}")


def code_snapshot(root: Path = ROOT) -> dict:
    """The code this run is made of, restorable: ``git checkout <snapshot>``. A clean tree is
    HEAD; otherwise the working tree (tracked edits and new files, never git-ignored ones:
    runs, assets, .env) becomes a commit on HEAD kept by ``refs/g1-runs/<sha>``, built on a
    temporary index so the branch, the real index and the files are untouched. The refs stay
    local unless pushed (``git push origin 'refs/g1-runs/*'``)."""
    import os
    import subprocess
    import tempfile

    def git(*args: str, env: Optional[dict] = None) -> str:
        return subprocess.run(["git", *args], cwd=root, env=env, capture_output=True, text=True,
                              check=True, timeout=30).stdout.strip()
    try:
        head = git("rev-parse", "HEAD")
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
            git("read-tree", "HEAD", env=env)
            git("add", "-A", env=env)
            tree = git("write-tree", env=env)
        if tree == git("rev-parse", "HEAD^{tree}"):
            return {"head": head, "snapshot": head, "ref": None}
        sha = git("commit-tree", tree, "-p", head, "-m", "g1 run: the working tree this run used")
        ref = f"refs/g1-runs/{sha}"
        git("update-ref", ref, sha)
        return {"head": head, "snapshot": sha, "ref": ref}
    except (OSError, subprocess.SubprocessError) as e:
        detail = getattr(e, "stderr", "") or str(e)
        return {"head": None, "snapshot": None, "ref": None, "error": detail.strip()[:300]}


def versions() -> dict:
    import platform
    from importlib import metadata
    out = {"python": platform.python_version()}
    for name in ("numpy", "mujoco", "onnxruntime", "unitree_sdk2py", "jsonschema", "av"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def run_config(task: dict, *, env_name: str, mode: str, settings: Any, code: dict) -> dict:
    """config.json: how this run was set up. The task as loaded, the env and mode, the camera
    settings, every limit, the code snapshot, the versions. Never a .env value (secrets, the
    robot's address, the interface). The agent adds the model, the tools and the prompt."""
    t = {k: (list(v) if isinstance(v, tuple) else v) for k, v in task.items() if k != "dir"}
    t["dir"] = str(task["dir"].relative_to(ROOT)) if task["dir"].is_relative_to(ROOT) else str(task["dir"])
    return {"task": t, "env": env_name, "mode": mode,
            "camera": {"use": getattr(settings, "camera", None), "source": getattr(settings, "camera_source", None),
                       "view": getattr(settings, "view", False)},
            "limits": {name: spec["value"] for name, spec in limits.LIMITS.items()},
            "model_config": model_config(),
            "code": code, "versions": versions()}


def model_config() -> dict:
    """configs/model.json as this run used it, without its notes."""
    from g1 import vlm
    return {k: v for k, v in vlm.MODEL.items() if k != "notes"}


def write_config(run: Path, config: dict) -> None:
    from g1.agent.episode import save_json
    save_json(run / "config.json", config)


def write_status(run: Path, ok: bool, *, task: dict, env_name: str, mode: Optional[str], started: str,
                 end_reason: str) -> None:
    """A routine run's summary.json: its checks are the outcome (the agent's recorder writes its own)."""
    from g1.agent.episode import new_summary, save_json
    path = run / "summary.json"
    if path.exists():
        return
    s = new_summary(run.name, task=task["name"], instruction=fixed_label(task), env=env_name, mode=mode, model=None)
    ended = datetime.now()
    s.update(started=started, ended=ended.isoformat(timespec="seconds"),
             duration_s=round((ended - datetime.fromisoformat(started)).total_seconds(), 3),
             outcome="success" if ok else "failed", outcome_source="checks", end_reason=end_reason,
             decisions=None, usage=None)
    save_json(path, s)


def update_summary(folder: Path, **values) -> None:
    from g1.agent.episode import save_json
    path = folder / "summary.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(values)
        save_json(path, data)


OUTCOMES = ("success", "failed", "unreviewed", "give_up", "interrupted")


def label_run(run: Path, outcome: str, source: str = "human") -> Path:
    """The verdict on a finished run (a human's, or the twin's from the task's ``success``):
    written into summary.json and the directory renamed ``<name>_<outcome>``."""
    stem, _, last = run.name.rpartition("_")
    base = stem if last in OUTCOMES else run.name
    dest = run.with_name(f"{base}_{outcome}")
    run.rename(dest)
    update_summary(dest, run=dest.name, outcome=outcome, outcome_source=source)
    return dest


def run_metrics(run: Path, s: dict) -> dict:
    """What a run amounts to, task and execution apart: the twin's verdict and measurements,
    a false "done", and the infrastructure (provider failures, late ticks) that is not the task's."""
    health = s.get("health") or {}
    evaluation = (health.get("twin") or {}).get("evaluation") or {}
    tokens = (s.get("usage") or {}).get("tokens") or {}
    measured = evaluation.get("measured") or {}
    unsettled = 0
    think_s: list[float] = []              # each model call's wall time, request to its tool call
    reasoning: list[int] = []              # and the reasoning tokens it spent
    for step in sorted(run.glob("step_*.json")):
        try:
            data = json.loads(step.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        settle = ((data.get("result") or {}).get("execution_feedback") or {}).get("settle") or {}
        unsettled += settle.get("settled") is False
        response = data.get("response") or {}
        if isinstance(response.get("request_elapsed_s"), (int, float)):
            think_s.append(round(float(response["request_elapsed_s"]), 3))
            r = ((response.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
            reasoning.append(r if isinstance(r, int) else 0)
    return {"twin_passed": evaluation.get("passed"), "twin_failed": evaluation.get("failed"),
            "false_done": s.get("false_done"),
            "pointing_within_s": measured.get("pointing_within_s"),
            "pointing_error_min_deg": measured.get("pointing_error_min_deg"),
            "feet_drift_max_m": measured.get("feet_drift_max_m"),
            "feet_yaw_drift_max_deg": measured.get("feet_yaw_drift_max_deg"),
            "contacts": sorted(measured.get("contacts") or {}), "unsettled": unsettled,
            "model_calls": (s.get("usage") or {}).get("calls"),
            "failed_calls": (s.get("usage") or {}).get("failed_calls"),
            # for the cost: input (prompt, images included; cached part apart) and output (reasoning included)
            "input_tokens": tokens.get("prompt_tokens"), "cached_input_tokens": tokens.get("cached_tokens"),
            "output_tokens": tokens.get("completion_tokens"), "reasoning_tokens": tokens.get("reasoning_tokens"),
            "cost_usd": (s.get("usage") or {}).get("cost_usd"),
            "think_s": think_s, "reasoning_tokens_per_call": reasoning,
            "timing": health.get("timing"), "overrun_fraction": health.get("overrun_fraction"),
            "max_tick_gap_s": health.get("max_tick_gap_s"), "load_avg": health.get("load_avg")}


def record_result(task: dict, run: Path) -> Optional[dict]:
    """Append what a finished run amounts to, from its summary.json: one row per run, the
    fields to compare runs on."""
    try:
        s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    health = s.get("health") or {}
    row = {"run": run.name, "env": s.get("env"), "mode": s.get("mode"), "model": s.get("model"),
           "outcome": s.get("outcome"), "outcome_source": s.get("outcome_source"),
           "model_outcome": s.get("model_outcome"), "end_reason": s.get("end_reason"),
           "decisions": (s.get("decisions") or {}).get("used"), "tokens": (s.get("usage") or {}).get("tokens"),
           "duration_s": s.get("duration_s"), "ended": s.get("ended"),
           "joint_check": health.get("joint_check"), "violations": health.get("violations"),
           "overruns": health.get("overruns"), "fell": health.get("fell"), **run_metrics(run, s)}
    with (task["dir"] / "results.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row
