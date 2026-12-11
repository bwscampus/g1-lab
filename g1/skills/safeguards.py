"""The G1's standard safeguards, the same for every skill (ours and imported ones):

1. **Its safety boundary, read and confirmed.** g1 start shows a skill's safety.md and asks y/N before
   it runs (``confirm_text``); on the robot a skill without safety.md is refused.
2. **The twin first.** On the robot a skill runs only after it has passed on the twin in the same mode
   at its current version (``robot_refusal``). A pass is a twin run the twin scored a success (twin.json
   ``success``) or, without criteria, one the model finished (done) with no fall and no limit
   violation. Passes are written to ``skills/<name>/passes.json`` (commit it: it is how the robot,
   which runs on another computer, knows), each with the skill's version (``version``: a digest of its
   files), so any change to the skill needs a new pass.
3. **Gantry first.** A skill that runs in gantry mode runs standing on the robot only after a robot
   run in gantry the person at the keyboard judged right (asked after the run).
4. **The first motion of each session, confirmed.** On the robot the first command that moves anything
   in a g1 start session waits for a y/N (``FirstMotion``); later ones in the session do not.
5. **Esc and Ctrl-C** end a running command's whole process group, then the safe return runs to
   completion (``SkillAgent.on_interrupt``, ``cli.safe_return``), as for any run.
6. **Every skill moves only through ``g1 tool``**: a skill's commands have no network (the sandbox), so
   none drives the robot itself. An imported skill whose scripts talk to the robot over DDS cannot run
   that part here (the runner would have to stand aside from arm_sdk for it: not built).

The dry-run, the limits and the modes hold inside every run as they always have: a ``g1 tool`` line is
the robot's tool, run by the agent's executor.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from g1.skills.skill import Skill, files_sha256

PASSES = "passes.json"
NOT_VERSIONED = (PASSES, "results.jsonl")


def version(skill: Skill) -> str:
    """A digest of the skill's files: what a pass is for (its runs, passes and results left out)."""
    return files_sha256(skill.dir, exclude=NOT_VERSIONED)


def passes(skill: Skill) -> list[dict]:
    p = skill.dir / PASSES
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []


def passed(skill: Skill, where: str, mode: str) -> Optional[dict]:
    """The pass of this version, in ``where`` (twin | robot) and ``mode``, if there is one."""
    v = version(skill)
    return next((x for x in reversed(passes(skill))
                 if x.get("where") == where and x.get("mode") == mode and x.get("version") == v), None)


def record_pass(skill: Skill, where: str, mode: str, run: Path | str, judged_by: str,
                *, expected_version: Optional[str] = None) -> Optional[dict]:
    """Record a pass for ``skill`` at its current version. When ``expected_version`` is given (captured
    before the run started), refuse to certify if the skill's files changed during the run (returns None)."""
    v = version(skill)
    if expected_version is not None and v != expected_version:
        return None
    entry = {"where": where, "mode": mode, "version": v, "run": Path(run).name,
             "judged_by": judged_by, "at": datetime.now().isoformat(timespec="seconds")}
    (skill.dir / PASSES).write_text(json.dumps([*passes(skill), entry], indent=2) + "\n", encoding="utf-8")
    return entry


def twin_pass(summary: dict, scored: bool, *, ok: bool = True, fixed: bool = False) -> bool:
    """A twin run that counts: runtime succeeded (``ok``), explicit healthy safety checks (fell is False,
    zero violations, joint_check is 'pass' — unknown safety results fail closed), and either the twin's
    success when scored, or (``fixed``: a routine, no model) the run's own success, else the model's done."""
    if not ok or summary.get("outcome") in ("failed", "interrupted"):
        return False
    health = summary.get("health") or {}
    if health.get("fell") is not False or health.get("violations") != 0 or health.get("joint_check") != "pass":
        return False
    if scored:
        return summary.get("outcome") == "success" and summary.get("outcome_source") == "twin"
    return summary.get("outcome") == "success" if fixed else summary.get("model_outcome") == "success"


def robot_refusal(skill: Skill, mode: str) -> Optional[str]:
    """Why ``skill`` may not run on the robot in ``mode`` yet (None: it may)."""
    if skill.safety is None:
        return f"{skill.name} has no safety.md: a skill states its safety boundary before it runs on the robot"
    if passed(skill, "twin", mode) is None:
        return (f"{skill.name} has not passed on the twin in {mode} mode at this version: run it in "
                f"g1 start --mode {mode} --sim first (the pass goes to skills/{skill.name}/{PASSES}: commit it)")
    if mode == "standing" and "gantry" in skill.modes and passed(skill, "robot", "gantry") is None:
        return (f"{skill.name} has not run on the robot in gantry mode at this version: run it hanging first "
                f"(g1 start --mode gantry), then standing")
    return None


def confirm_text(name: str, safety: Optional[str], mode: str, sim: bool) -> str:
    """What g1 start shows before a skill runs: its safety boundary (safety.md), then the question."""
    where = "on the twin" if sim else "on the robot"
    return (f"--- {name}: safety.md ---\n{(safety or '(this skill has no safety.md)').strip()}\n---\n"
            f"Run {name} {where} ({mode} mode)? It takes over the arms; read its safety boundary above.")


def moves(tool) -> bool:
    """A tool that moves something (a joint, the base, a gesture or posture): not say, hold or listen."""
    for seg in tool.segments():
        if seg.base is not None or (isinstance(seg.goal, dict) and seg.goal) or seg.goal == "start":
            return True
        if seg.command is not None and seg.command[0] != "TtsMaker":
            return True
    return False


class FirstMotion:
    """The first motion of a session waits for a y/N; once approved, the session's later ones do not."""

    def __init__(self, confirm: Callable[[str], bool]) -> None:
        self.confirm = confirm
        self.approved = False
        self._lock = threading.Lock()

    def __call__(self, what: str) -> bool:
        with self._lock:
            if self.approved:
                return True
        ok = bool(self.confirm(f"First motion of this session: {what}. Clear area, spotter and remote ready?"))
        with self._lock:
            self.approved = self.approved or ok
        return ok
