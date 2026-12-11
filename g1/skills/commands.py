"""What the model's ``run`` may start, after opencode's permission rules (an action, a resource, an
effect of allow, ask or deny) with a closed default: anything not allowed is refused, with the reason
as the result, and nothing runs.

    g1 tool NAME ...              allow: the robot's tools, run by the host in g1-lab (gtool.py)
    scripts/NAME ..., NAME.py     allow: a file inside the skill's folder, run in its venv, in the sandbox
    python FILE|-m MODULE ...     allow: the same, the module a package inside the skill's folder
    bash|sh FILE ...              allow: the same
    anything else                 deny

A line is split like a shell's words (quotes work) but no shell runs it: pipes, redirects, ``;``,
``&&`` and ``$VAR`` are refused, not interpreted. The skill's own files are its tools; the runner never
runs a program from anywhere else, and never one the skill does not ship.
"""
from __future__ import annotations

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

from g1.skills.skill import Skill

SHELL = ("|", "||", "&", "&&", ";", ">", ">>", "<", "<<", "2>", "2>&1", "&>")
PYTHONS = ("python", "python3")
SHELLS = ("bash", "sh")


@dataclass(frozen=True)
class G1Tool:
    argv: list[str]                        # after "g1 tool"


@dataclass(frozen=True)
class Script:
    argv: list[str]                        # ready to run: the venv's python, bash or the file itself first
    env: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Refused:
    reason: str


Command = Union[G1Tool, Script, Refused]


def _inside(skill: Skill, rel: str) -> Path | None:
    """``rel`` as a file inside the skill's folder (symlinks resolved), or None."""
    base = skill.dir.resolve()
    p = (base / rel).resolve()
    return p if p.is_file() and p.is_relative_to(base) else None


def _module(skill: Skill, name: str) -> bool:
    rel = name.replace(".", "/")
    return _inside(skill, rel + ".py") is not None or _inside(skill, rel + "/__init__.py") is not None \
        or _inside(skill, rel + "/__main__.py") is not None


def classify(line: str, skill: Skill, python: Path | str) -> Command:
    try:
        argv = shlex.split(line)
    except ValueError as e:
        return Refused(f"cannot read the command line: {e}")
    if not argv:
        return Refused("an empty command")
    if any(a in SHELL for a in argv) or any(a.startswith("$") for a in argv):
        return Refused("one command, no shell: pipes, redirects, ;, && and $VARIABLES are not run "
                       "(write the output to a file in the working directory instead)")
    head, rest = argv[0], argv[1:]
    if head == "g1":
        if rest[:1] == ["tool"]:
            return G1Tool(rest[1:])
        return Refused("only g1 tool ... may be run from a skill (g1 tool help lists the robot's tools)")
    py = str(python)
    if head in PYTHONS:
        if rest[:1] == ["-m"] and len(rest) > 1:
            if _module(skill, rest[1]):
                return Script([py, "-m", *rest[1:]], {"PYTHONPATH": str(skill.dir)})
            return Refused(f"{rest[1]!r} is not a module inside the skill's folder")
        if rest and (f := _inside(skill, rest[0])) is not None:
            return Script([py, str(f), *rest[1:]], {"PYTHONPATH": str(skill.dir)})
        return Refused("python runs only a file or a module inside the skill's folder")
    if head in SHELLS:
        if rest and (f := _inside(skill, rest[0])) is not None:
            return Script(["bash", str(f), *rest[1:]])
        return Refused(f"{head} runs only a script inside the skill's folder")
    f = _inside(skill, head)
    if f is None:
        return Refused(f"{head!r} is not g1 tool or a file of this skill (its scripts are listed in the prompt)")
    if f.suffix == ".py":
        return Script([py, str(f), *rest], {"PYTHONPATH": str(skill.dir)})
    if f.suffix == ".sh":
        return Script(["bash", str(f), *rest])
    if os.access(f, os.X_OK):
        return Script([str(f), *rest])
    return Refused(f"{head} is not executable (run it with python or bash)")
