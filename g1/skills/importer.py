"""``g1 skill import SOURCE``: a skill from someone else's repository into skills/, pinned.

SOURCE is a skill folder on this machine, a GitHub URL of one
(``https://github.com/unitreerobotics/unitree_robotskills/tree/<ref>/skills/g1d-draw``), or any git URL
with the skill's folder after ``#`` (``https://example.org/skills.git#skills/g1-wave``). The commit is
resolved and recorded: the skill's files are copied (not a submodule) into ``skills/<name>/`` with a
g1.json whose ``source`` holds the URL, the commit, the folder and a digest of the files as imported.
The skill is validated first (Unitree's conventions, ``skill.validate``); an invalid one is not
imported. One that needs a body this G1 lacks (grippers, wrist cameras) is imported and refused when
it is run, with the reason.

Importing again from the same repository updates the skill (its runs and venv are kept); a skill
of the same name from anywhere else is refused.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Optional

from g1.core import limits
from g1.skills.skill import DIR, ROBOTS, Skill, SkillError, files_sha256, load_skill, robot_of, validate

FETCH_TIMEOUT = limits.get("skill_fetch_timeout_s")
GITHUB = re.compile(r"^https://github\.com/(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+?)(?:\.git)?"
                    r"(?:/(?:tree|blob)/(?P<ref>[^/]+)(?:/(?P<path>.*?))?)?/?$")
KEPT = ("runs", ".venv")
COPY_IGNORE = shutil.ignore_patterns(".git", ".venv", "runs", "__pycache__", ".pytest_cache", "*.pyc")


@dataclass(frozen=True)
class Source:
    url: str                  # the repository (a git URL) or the folder
    ref: Optional[str]        # a branch, tag or commit; None: the default branch
    path: str                 # the skill's folder inside the repository ("" for its root)
    local: bool = False

    def pinned(self, commit: Optional[str]) -> str:
        """Where the skill is, at ``commit``: a GitHub tree URL when it is on GitHub."""
        m = GITHUB.match(self.url)
        if m and commit:
            return f"https://github.com/{m['owner']}/{m['repo']}/tree/{commit}" + (f"/{self.path}" if self.path else "")
        return self.url + (f"#{self.path}" if self.path and not self.local else "")


def parse_source(source: str) -> Source:
    s = source.strip()
    m = GITHUB.match(s.split("#", 1)[0])
    if m:
        path = (m["path"] or "").strip("/")
        if "#" in s:
            path = s.split("#", 1)[1].strip("/")
        return Source(f"https://github.com/{m['owner']}/{m['repo']}", m["ref"], path)
    if re.match(r"^(https?|ssh|git|file)://|^[\w.-]+@[\w.-]+:", s):
        url, _, path = s.partition("#")
        return Source(url, None, path.strip("/"))
    p = Path(s).expanduser()
    if not p.exists():
        raise SkillError(s, ["not a folder on this machine, a GitHub URL or a git URL"])
    return Source(str(p.resolve()), None, "", local=True)


def _git(*args: str, cwd: Optional[Path] = None, timeout: float = FETCH_TIMEOUT) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise SkillError(" ".join(args[:2]), [f"git {' '.join(args)}: {r.stderr.strip() or r.stdout.strip()}"])
    return r.stdout.strip()


def fetch(src: Source, into: Path) -> tuple[Path, Optional[str], bool]:
    """The skill's folder on this machine, the commit it is at, and whether it differs from it."""
    if src.local:
        folder = Path(src.url)
        try:
            top = Path(_git("rev-parse", "--show-toplevel", cwd=folder))
        except (SkillError, FileNotFoundError):
            return folder, None, False
        return folder, _git("rev-parse", "HEAD", cwd=top), bool(_git("status", "--porcelain", "--", ".", cwd=folder))
    # the clone's folder is the repository's name: a skill at its root keeps its folder name
    name = src.url.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1].removesuffix(".git")
    repo = into / (name if re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", name) else "repo")
    _git("clone", "--quiet", "--filter=blob:none", "--no-checkout", src.url, str(repo))
    if src.path:
        _git("sparse-checkout", "set", "--no-cone", f"/{src.path}/", cwd=repo)
    _git("checkout", "--quiet", src.ref or "HEAD", cwd=repo)
    return repo / src.path, _git("rev-parse", "HEAD", cwd=repo), False


def _skills_in(folder: Path) -> list[str]:
    found = sorted({p.parent.relative_to(folder).as_posix() for p in folder.glob("*/SKILL.md")}
                   | {p.parent.relative_to(folder).as_posix() for p in folder.glob("skills/*/SKILL.md")})
    return found


def import_skill(source: str, *, root: Path = DIR, out: Callable[[str], None] = print) -> Skill:
    """Validate, copy and pin one skill; returns it as loaded from skills/."""
    src = parse_source(source)
    with tempfile.TemporaryDirectory(prefix="g1-skill-") as tmp:
        folder, commit, dirty = fetch(src, Path(tmp))
        if not (folder / "SKILL.md").is_file():
            inside = _skills_in(folder) if folder.is_dir() else []
            if inside:
                hint = (f"{src.url}/tree/{commit or 'main'}/{inside[0]}" if GITHUB.match(src.url) and not src.local
                        else f"{src.url}#{inside[0]}" if not src.local else str(folder / inside[0]))
                raise SkillError(source, [f"this holds {len(inside)} skills ({', '.join(Path(i).name for i in inside)}): "
                                          f"import one, e.g. {hint}"])
            raise SkillError(source, ["no SKILL.md there"])
        errors, warnings, meta, _, config = validate(folder)
        if errors:
            raise SkillError(source, errors)
        assert meta is not None
        name = meta["name"]
        dest = root / name
        if dest.resolve() == folder.resolve():
            raise SkillError(source, [f"{name} is already g1-lab's skill at {dest}"])
        before = _previous_source(dest)
        if dest.exists() and (before is None or _repo(before) != _repo_of(src)):
            where = f"imported from {before['url']}" if before else "g1-lab's own"
            raise SkillError(source, [f"skills/{name} exists ({where}): remove it first to import this one"])
        config = dict(config)
        config.setdefault("robot", robot_of(name))
        if "needs" not in config:
            config["needs"] = list((ROBOTS.get(config["robot"]) or ("", ()))[1] or ())
        config.setdefault("modes", ["gantry"])
        config["source"] = {"url": src.pinned(commit), "commit": commit, "path": src.path,
                            "imported": date.today().isoformat(), "files_sha256": files_sha256(folder, exclude=("g1.json",))}
        if dirty:
            config["source"]["dirty"] = True
        staged = Path(tmp) / "staged" / name
        shutil.copytree(folder, staged, ignore=COPY_IGNORE)
        (staged / "g1.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if dest.exists():
            for keep in KEPT:
                if (dest / keep).exists():
                    shutil.move(str(dest / keep), str(staged / keep))
            shutil.rmtree(dest)
        root.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged), str(dest))
    skill = load_skill(dest)
    pin = (commit or "no commit")[:12] + (" (with uncommitted changes)" if dirty else "")
    out(f"{'updated' if before else 'imported'} {name} from {skill.source['url']} @ {pin} -> skills/{name}")
    for w in warnings:
        out(f"  warning: {w}")
    return skill


def _previous_source(dest: Path) -> Optional[dict]:
    try:
        return json.loads((dest / "g1.json").read_text(encoding="utf-8")).get("source")
    except (OSError, json.JSONDecodeError):
        return None


def _repo(source: dict) -> str:
    url = source["url"]
    m = GITHUB.match(url.split("#", 1)[0])
    return f"https://github.com/{m['owner']}/{m['repo']}".lower() if m else url.split("#", 1)[0]


def _repo_of(src: Source) -> str:
    return src.url.lower() if GITHUB.match(src.url) else src.url
