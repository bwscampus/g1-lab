"""A skill: a folder that teaches the robot one task, in Unitree RobotSkills' structure (the Agent Skills
standard, agentskills.io), as of unitreerobotics/unitree_robotskills@f9f7c09 (``UNITREE_COMMIT``,
docs/skill-conventions.md there):

    skills/<robot>-<task>/
        SKILL.md          YAML frontmatter, then the instructions the model follows. The frontmatter has a
                          name (lowercase letters, digits and single hyphens, the folder's name) and a
                          description (what it does and when to use it, at most 1024 characters); the only
                          optional fields are license, compatibility, metadata and allowed-tools
        README.md         for people: installation, calibration, use, known limits
        safety.md         this skill's own safety boundary
        requirements.txt  its own dependencies, in its own venv (skills/<name>/.venv, g1/skills/venv.py)
        scripts/ src/     its tools; they run in that venv, in their own process, never in g1-lab's
        tests/            offline checks: no hardware, no network
        g1.json           what g1-lab needs that the standard has no field for: the robot it was written
                          for, the body it needs, the modes it runs in, how the runner runs it (its objective,
                          budget, what it may move, whether it sees and hears) and where an imported skill came from
        twin.json         the twin's room for it and how a run there is scored (never sent to the model)

Skills never depend on each other. Only SKILL.md, its frontmatter and valid shell syntax are required
(Unitree's three requirements); README.md and safety.md are warned about when missing.

The robot is the name's first word: ``g1`` is this one, the 29-DoF G1 with no hands; ``g1d`` is the G1-D
(Dex1 grippers and wrist cameras). A skill whose body this G1 lacks loads, and is refused with the reason
(``Skill.refusal``).
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from jsonschema import Draft202012Validator

from g1.agent.task import SCHEMA as TASK_SCHEMA
from g1.core import limits

try:
    import yaml
except ModuleNotFoundError as e:
    if e.name != "yaml":
        raise
    yaml = None

ROOT = limits.ROOT
DIR = ROOT / "skills"
UNITREE_REPO = "https://github.com/unitreerobotics/unitree_robotskills"
UNITREE_COMMIT = "f9f7c09f9ac6c0c86e651726d0b29f49669f9561"

NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
NAME_MAX = 64
DESCRIPTION_MAX = 1024
COMPATIBILITY_MAX = 500
REQUIRED = ("name", "description")
OPTIONAL = ("license", "compatibility", "metadata", "allowed-tools")
BODY_LINES_MAX = 500

THIS_ROBOT = "g1"
BODY = frozenset({"arms", "waist", "legs", "head_camera", "microphone", "speaker", "lidar"})
PARTS = {"grippers": "grippers", "hands": "hands", "wrist_cameras": "wrist cameras", "depth_camera": "a depth camera",
         **{p: p.replace("_", " ") for p in BODY}}
ROBOTS = {
    "g1": ("the Unitree G1 (29-DoF, no hands)", ()),
    "g1d": ("the Unitree G1-D (Dex1 grippers, wrist cameras)", ("grippers", "wrist_cameras")),
    "r1d": ("the Unitree R1-D", None),
    "r17a": ("the Unitree R1-7a arm", None),
}
MODES = ("standing", "gantry")
NOT_HASHED = frozenset({".git", ".venv", "runs", "__pycache__", ".pytest_cache", ".DS_Store"})

_TASK = TASK_SCHEMA["properties"]
TWIN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {k: _TASK[k] for k in ("scene", "objects", "start", "camera_size", "success", "voices", "notes")},
}
CONFIG_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "robot": {"type": "string", "pattern": r"^[a-z0-9]+$",
                  "description": "the robot it was written for: the name's first word (g1 is this one)"},
        "needs": {"type": "array", "uniqueItems": True, "items": {"enum": sorted(PARTS)},
                  "description": "the body it needs: a part this G1 lacks (grippers, hands, wrist cameras) refuses it"},
        "modes": {"type": "array", "minItems": 1, "uniqueItems": True, "items": {"enum": list(MODES)},
                  "description": "the modes it runs in: [\"standing\"] when it walks or sits; an imported skill starts "
                                 "as [\"gantry\"] until a person widens it"},
        "objective": {"type": "string", "minLength": 1,
                      "description": "the goal in one line, sent with every observation (a {slot} is filled from fill); "
                                     "without it the person's request (or the description) is"},
        "fill": _TASK["fill"],
        "max_decisions": _TASK["max_decisions"],
        "max_time_s": _TASK["max_time_s"],
        "walks": _TASK["walks"],
        "turns_waist": _TASK["turns_waist"],
        "tilts_waist": _TASK["tilts_waist"],
        "hears": _TASK["hears"],
        "camera": {"type": "boolean", "description": "every observation carries a fresh head-camera image (default: "
                                                     "yes for this robot's skills, no for imported ones)"},
        "session": _TASK["session"],
        "notes": _TASK["notes"],
        "source": {"type": "object", "additionalProperties": False, "required": ["url", "commit", "path", "imported"],
                   "properties": {"url": {"type": "string"}, "commit": {"type": ["string", "null"]},
                                  "path": {"type": "string"}, "imported": {"type": "string"},
                                  "dirty": {"type": "boolean"}, "files_sha256": {"type": "string"}},
                   "description": "an imported skill: where it came from, pinned to a commit"},
    },
}


class SkillError(ValueError):
    """A folder that is not a valid skill; ``errors`` lists every reason."""

    def __init__(self, where: Path | str, errors: list[str]) -> None:
        super().__init__(f"{where}: " + "; ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class Skill:
    name: str
    dir: Path
    description: str
    frontmatter: dict
    body: str
    config: dict = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    @property
    def robot(self) -> str:
        return self.config.get("robot") or robot_of(self.name)

    @property
    def needs(self) -> tuple[str, ...]:
        if "needs" in self.config:
            return tuple(self.config["needs"])
        return tuple((ROBOTS.get(self.robot) or ("", ()))[1] or ())

    @property
    def source(self) -> Optional[dict]:
        return self.config.get("source")

    @property
    def imported(self) -> bool:
        return self.source is not None

    @property
    def modes(self) -> tuple[str, ...]:
        """Where g1.json says; without it, an imported skill is gantry only (it never commands the legs)."""
        if self.config.get("modes"):
            return tuple(self.config["modes"])
        return ("gantry",) if self.imported or self.robot != THIS_ROBOT else MODES

    @property
    def sees(self) -> bool:
        """Every observation carries the head camera's image."""
        return bool(self.config.get("camera", self.robot == THIS_ROBOT and not self.imported))

    @property
    def twin(self) -> dict:
        """twin.json: the twin's room and how a run there is scored (never sent to the model)."""
        p = self.dir / "twin.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    @property
    def safety(self) -> Optional[str]:
        p = self.dir / "safety.md"
        return p.read_text(encoding="utf-8") if p.is_file() else None

    def refusal(self) -> Optional[str]:
        """Why this G1 cannot run it, as far as its body goes (None: it can)."""
        known = ROBOTS.get(self.robot)
        if known is None or known[1] is None:
            return f"{self.name} is written for {known[0] if known else 'a robot called ' + repr(self.robot)}, not this G1"
        missing = [n for n in self.needs if n not in BODY]
        if not missing:
            return None
        lacks = "; this G1 has no hands" if {"grippers", "hands"} & set(missing) else ", which this G1 lacks"
        return f"{self.name} needs {_and(PARTS[n] for n in missing)}{lacks}"


def _and(words: Iterable[str]) -> str:
    w = list(words)
    return w[0] if len(w) == 1 else ", ".join(w[:-1]) + " and " + w[-1]


def robot_of(name: str) -> str:
    return name.split("-", 1)[0]


def split_frontmatter(text: str) -> tuple[Optional[str], str]:
    """SKILL.md's YAML frontmatter (between the first two ``---`` lines) and the body after it."""
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return None, text
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            return "".join(lines[1:i]), "".join(lines[i + 1:])
    return None, text


def check_frontmatter(meta: Any, folder: Optional[str]) -> list[str]:
    """The Agent Skills frontmatter rules, as Unitree's conventions state them."""
    if not isinstance(meta, dict):
        return ["the frontmatter is not a YAML mapping"]
    errors = [f"frontmatter lacks {k!r}" for k in REQUIRED if k not in meta]
    errors += [f"frontmatter field {k!r} is not one of name, description, {', '.join(OPTIONAL)}"
               for k in meta if k not in REQUIRED + OPTIONAL]
    name = meta.get("name")
    if "name" in meta:
        if not isinstance(name, str) or not NAME.fullmatch(name) or len(name) > NAME_MAX:
            errors.append(f"name {name!r} must be lowercase letters, digits and single hyphens, "
                          f"at most {NAME_MAX} characters")
        elif folder is not None and name != folder:
            errors.append(f"name {name!r} is not the folder's name {folder!r}")
    desc = meta.get("description")
    if "description" in meta and (not isinstance(desc, str) or not desc.strip() or len(desc) > DESCRIPTION_MAX):
        errors.append(f"description must be text of 1 to {DESCRIPTION_MAX} characters")
    comp = meta.get("compatibility")
    if "compatibility" in meta and (not isinstance(comp, str) or not comp.strip() or len(comp) > COMPATIBILITY_MAX):
        errors.append(f"compatibility must be text of 1 to {COMPATIBILITY_MAX} characters")
    for k in ("license", "allowed-tools"):
        if k in meta and not isinstance(meta[k], str):
            errors.append(f"{k} must be text")
    if "metadata" in meta and not isinstance(meta["metadata"], dict):
        errors.append("metadata must be a mapping")
    return errors


def _files(folder: Path) -> Iterable[Path]:
    for p in folder.iterdir():
        if p.name in NOT_HASHED or p.is_symlink():
            continue
        if p.is_dir():
            yield from _files(p)
        elif p.is_file() and p.suffix != ".pyc":
            yield p


def shell_scripts(folder: Path) -> list[Path]:
    """The files bash runs: *.sh, and any file whose first line is a sh or bash shebang."""
    out = []
    for p in sorted(_files(folder)):
        if p.suffix == ".sh":
            out.append(p)
            continue
        try:
            with p.open("rb") as f:
                first = f.readline(200)
        except OSError:
            continue
        if first.startswith(b"#!") and re.search(rb"\b(ba)?sh\b", first):
            out.append(p)
    return out


def check_shell(folder: Path) -> list[str]:
    errors = []
    for p in shell_scripts(folder):
        r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
        if r.returncode != 0:
            msg = (r.stderr.strip().splitlines() or ["syntax error"])[-1]
            errors.append(f"{p.relative_to(folder)}: {msg}")
    return errors


def files_sha256(folder: Path | str, *, exclude: Iterable[str] = ()) -> str:
    """One digest over a skill's files (paths and contents), its venv, runs and caches left out."""
    folder = Path(folder)
    skip = set(exclude)
    h = hashlib.sha256()
    for p in sorted(_files(folder), key=lambda q: q.relative_to(folder).as_posix()):
        rel = p.relative_to(folder).as_posix()
        if rel not in skip:
            h.update(rel.encode() + b"\0" + hashlib.sha256(p.read_bytes()).hexdigest().encode() + b"\n")
    return h.hexdigest()


def validation_unavailable() -> Optional[str]:
    """Why skills cannot be validated in this installation (None: they can)."""
    if yaml is None:
        return ("skills and routines need PyYAML to validate SKILL.md; run "
                f"{shlex.quote(sys.executable)} -m pip install PyYAML and restart g1")
    return None


def validate(folder: Path | str, *, repository_root: bool = False) -> tuple[list[str], list[str], Optional[dict], str, dict]:
    """Every error and warning in a skill folder, with its frontmatter, body and g1.json."""
    if why := validation_unavailable():
        return [why], [], None, "", {}
    folder = Path(folder)
    if not folder.is_dir():
        return [f"no folder {folder}"], [], None, "", {}
    errors: list[str] = []
    warnings: list[str] = []
    meta: Any = None
    body = ""
    config: Any = {}
    md = folder / "SKILL.md"
    if not md.is_file():
        errors.append("no SKILL.md")
    else:
        head, body = split_frontmatter(md.read_text(encoding="utf-8"))
        if head is None:
            errors.append("SKILL.md does not start with YAML frontmatter between --- lines")
        else:
            try:
                meta = yaml.safe_load(head)
            except yaml.YAMLError as e:
                errors.append(f"the frontmatter is not valid YAML: {str(e).splitlines()[0]}")
            else:
                errors += check_frontmatter(meta, None if repository_root else folder.name)
                if isinstance(meta, dict) and isinstance(meta.get("metadata"), dict):
                    odd = [str(k) for k, v in meta["metadata"].items() if not isinstance(v, str)]
                    if odd:
                        warnings.append(f"metadata values should be text: {', '.join(odd)}")
        if body.count("\n") > BODY_LINES_MAX:
            warnings.append(f"SKILL.md is longer than {BODY_LINES_MAX} lines: move reference material to other files")
    errors += check_shell(folder)
    cfg = folder / "g1.json"
    if cfg.is_file():
        try:
            config = json.loads(cfg.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            errors.append(f"g1.json: {e}")
            config = {}
        else:
            for e in sorted(Draft202012Validator(CONFIG_SCHEMA).iter_errors(config), key=lambda e: list(e.path)):
                errors.append(f"g1.json {'/'.join(map(str, e.path)) or '(top)'}: {e.message}")
    twin = folder / "twin.json"
    if twin.is_file():
        try:
            data = json.loads(twin.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            errors.append(f"twin.json: {e}")
        else:
            for e in sorted(Draft202012Validator(TWIN_SCHEMA).iter_errors(data), key=lambda e: list(e.path)):
                errors.append(f"twin.json {'/'.join(map(str, e.path)) or '(top)'}: {e.message}")
    routine = folder / "routine.json"
    if routine.is_file():
        from g1 import routines
        try:
            r = routines.load_routine(folder)
        except routines.RoutineError as e:
            errors.append(f"routine.json: {e}")
        else:
            if isinstance(config, dict) and sorted(config.get("modes") or []) != sorted(r.modes):
                errors.append(f"g1.json modes {config.get('modes')} and routine.json modes {list(r.modes)} differ")
    for doc in ("README.md", "safety.md"):
        if not (folder / doc).is_file():
            warnings.append(f"no {doc}")
    return (errors, warnings, meta if isinstance(meta, dict) else None, body,
            config if isinstance(config, dict) else {})


def load_skill(folder: Path | str) -> Skill:
    folder = Path(folder).resolve()
    errors, warnings, meta, body, config = validate(folder)
    if errors:
        raise SkillError(folder, errors)
    assert meta is not None
    return Skill(name=meta["name"], dir=folder, description=meta["description"].strip(), frontmatter=meta,
                 body=body, config=config, warnings=tuple(warnings))


def skill_names(root: Optional[Path] = None) -> list[str]:
    root = Path(root) if root is not None else DIR
    if not root.is_dir():
        return []
    return sorted(d.name for d in root.iterdir() if d.is_dir() and (d / "SKILL.md").is_file())


def find(name: str, root: Optional[Path] = None) -> Path:
    """A skill by name (a folder under skills/) or by its path."""
    root = Path(root) if root is not None else DIR
    for cand in (root / name, Path(name)):
        if cand.is_dir() and (cand / "SKILL.md").is_file():
            return cand
    known = skill_names(root)
    raise SkillError(name, [f"no skill {name!r}" + (f"; skills: {', '.join(known)}" if known else "")])
