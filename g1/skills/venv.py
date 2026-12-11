"""Each skill's own Python, and the one way g1-lab runs anything of a skill's.

A skill's dependencies go in its own venv, ``skills/<name>/.venv``, built from its requirements.txt
with uv (``python -m venv`` and pip when uv is missing) and rebuilt when the requirements change. What
the skill ships (its scripts, its tests) runs with that venv's Python in its own process and its own
process group, never imported into g1-lab's process: a skill may use OpenCV, which g1-lab's own
process must never import (its ffmpeg collides with PyAV's). g1-lab's secrets (the model keys, the
robot's key) are not passed to it.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from g1.core import limits
from g1.skills.skill import Skill

STAMP = ".g1-requirements"
REQUIREMENTS = "requirements.txt"
SECRETS = ("OPENROUTER_API_KEY", "HF_TOKEN", "OPENAI_API_KEY", "VLM_BASE_URL", "UNITREE_AES_128_KEY")
INSTALL_TIMEOUT = limits.get("skill_install_timeout_s")
KILL_GRACE = limits.get("skill_kill_grace_s")


class VenvError(RuntimeError):
    """The skill's venv could not be built."""


def venv_dir(skill: Skill) -> Path:
    return skill.dir / ".venv"


def python(skill: Skill) -> Path:
    return venv_dir(skill) / "bin" / "python"


def _stamp(skill: Skill, extra: Sequence[str]) -> str:
    req = skill.dir / REQUIREMENTS
    h = hashlib.sha256(f"{sys.version_info[:3]}\0{' '.join(sorted(extra))}\0".encode())
    if req.is_file():
        h.update(req.read_bytes())
    return h.hexdigest()


def ensure_venv(skill: Skill, extra: Sequence[str] = (), *, out: Callable[[str], None] = print,
                timeout: float = INSTALL_TIMEOUT,
                started: Optional[Callable[[subprocess.Popen], None]] = None) -> Path:
    """The skill's venv Python, built or rebuilt first when its requirements (or ``extra``) changed."""
    d = venv_dir(skill)
    stamp = _stamp(skill, extra)
    if python(skill).exists() and (d / STAMP).is_file() and (d / STAMP).read_text().strip() == stamp:
        return python(skill)
    req = skill.dir / REQUIREMENTS
    packages = (["-r", str(req)] if req.is_file() and req.read_text().strip() else []) + list(extra)
    uv = shutil.which("uv")
    out(f"{skill.name}: building its venv ({'uv' if uv else 'python -m venv'}) in {d}")
    if uv:
        steps = [[uv, "venv", "--quiet", "--clear", "--python", sys.executable, str(d)]]
        if packages:
            steps.append([uv, "pip", "install", "--quiet", "--python", str(d / "bin" / "python"), *packages])
    else:
        if d.exists():
            shutil.rmtree(d)
        steps = [[sys.executable, "-m", "venv", str(d)]]
        if packages:
            steps.append([str(d / "bin" / "python"), "-m", "pip", "install", "--quiet", *packages])
    env = clean_env()                       # its build hooks run without g1-lab's secrets too
    for argv in steps:
        if started is None:
            try:
                r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=skill.dir, env=env)
            except subprocess.TimeoutExpired:
                raise VenvError(f"{skill.name}: {' '.join(argv[:3])} took longer than {timeout:.0f} s") from None
            if r.returncode != 0:
                raise VenvError(f"{skill.name}: {' '.join(argv[:3])} failed: {(r.stderr or r.stdout).strip()[-2000:]}")
        else:
            r = run(skill, argv, cwd=skill.dir, timeout=timeout, env=env, started=started)
            if r.timed_out:
                raise VenvError(f"{skill.name}: {' '.join(argv[:3])} took longer than {timeout:.0f} s")
            if r.returncode != 0:
                raise VenvError(f"{skill.name}: {' '.join(argv[:3])} failed: {(r.stderr or r.stdout).strip()[-2000:]}")
    (d / STAMP).write_text(stamp + "\n")
    return python(skill)


def clean_env() -> dict:
    """This process's environment without g1-lab's secrets or Python settings."""
    return {k: v for k, v in os.environ.items()
            if k not in SECRETS and not k.startswith("PYTHON") and k not in ("VIRTUAL_ENV", "CONDA_PREFIX")}


def skill_env(skill: Skill, extra: Optional[dict] = None, path: Sequence[Path] = ()) -> dict:
    """The environment a skill's process gets: its venv first on PATH, then ``path``, its scripts/;
    none of g1-lab's secrets or Python settings."""
    env = clean_env()
    bins = [venv_dir(skill) / "bin", *path, skill.dir / "scripts"]
    env["PATH"] = os.pathsep.join([*(str(b) for b in bins), env.get("PATH", os.defpath)])
    env["VIRTUAL_ENV"] = str(venv_dir(skill))
    env["PYTHONNOUSERSITE"] = "1"
    env["G1_SKILL_DIR"] = str(skill.dir)
    env.update(extra or {})
    return env


@dataclass
class Finished:
    argv: list[str]
    returncode: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool = False


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def kill_group(proc: subprocess.Popen, grace: float = KILL_GRACE) -> None:
    """End a process and everything it started: SIGTERM to its group, then SIGKILL to whatever of the
    group is left after ``grace``, even when the leader has already exited. The process was started in
    its own session (``start_new_session``), so its group id is its pid."""
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and _group_alive(pgid):
        proc.poll()
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    if _group_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass


def run(skill: Skill, argv: Sequence[str], *, cwd: Path, timeout: float, env: Optional[dict] = None,
        started: Optional[Callable[[subprocess.Popen], None]] = None) -> Finished:
    """``argv`` in the skill's own process group with its environment; on a timeout or Ctrl-C the
    whole group is ended before this returns (or re-raises). ``started`` gets the process (to end it
    from elsewhere: ``kill_group``)."""
    proc = subprocess.Popen(list(argv), cwd=cwd, env=env if env is not None else skill_env(skill),
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, errors="replace", start_new_session=True)
    if started is not None:
        started(proc)
    try:
        out, err = proc.communicate(timeout=timeout)
        return Finished(list(argv), proc.returncode, out, err)
    except subprocess.TimeoutExpired:
        kill_group(proc)
        try:
            out, err = proc.communicate(timeout=KILL_GRACE)
        except subprocess.TimeoutExpired:      # a pipe still held open: give up on the rest of its output
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    pipe.close()
            out, err = "", ""
        return Finished(list(argv), proc.returncode, out, err, timed_out=True)
    except BaseException:
        kill_group(proc)
        raise
