"""The box a skill's command runs in, after Codex CLI's sandbox: an OS-enforced boundary around each
spawned command, so the model can run a skill's scripts without a person approving each one.

* bubblewrap (``bwrap``) on Linux, the robot's Jetson included (``sudo apt install bubblewrap``);
  Seatbelt (``sandbox-exec``) on macOS, built in.
* It reads the filesystem, except g1-lab's .env (the model and robot keys).
* It writes only the run's ``work/`` folder (its working directory; TMPDIR is ``work/.tmp``).
* It has no network: the model API is called by g1-lab, never by a skill's command. A skill that
  must talk to the robot itself declares ``"network": "robot"`` in its g1.json.
* Linux: its own PID namespace, ended with its parent.

``skill_sandbox`` (configs/limits.json) is ``required``: with neither box available a skill's
command is refused, with the hint. ``off`` runs commands unboxed (development only).
"""
from __future__ import annotations

import platform
import shutil
from pathlib import Path
from typing import Optional, Sequence

from g1.core import limits

ROOT = limits.ROOT
SECRET_FILES = (ROOT / ".env",)
SEATBELT = "/usr/bin/sandbox-exec"


class SandboxUnavailable(RuntimeError):
    """No sandbox on this machine, and configs/limits.json requires one."""


def available() -> Optional[str]:
    """``bwrap``, ``seatbelt`` or None."""
    system = platform.system()
    if system == "Linux" and shutil.which("bwrap"):
        return "bwrap"
    if system == "Darwin" and Path(SEATBELT).exists():
        return "seatbelt"
    return None


def seatbelt_profile(work: Path, network: bool, hide: Sequence[Path]) -> str:
    """macOS: allow by default, then deny writes outside ``work``, every network connection but a local
    socket, and reading ``hide``."""
    def q(p) -> str:
        return '"' + str(p).replace("\\", "\\\\").replace('"', '\\"') + '"'
    lines = ["(version 1)", "(allow default)",
             "(deny file-write*)",
             f"(allow file-write* (subpath {q(Path(work).resolve())}) (literal \"/dev/null\") (literal \"/dev/zero\") "
             "(regex #\"^/dev/tty\") (regex #\"^/dev/fd/\"))"]
    if not network:
        lines += ["(deny network*)", "(allow network* (remote unix-socket))"]
    for p in hide:
        kind = "subpath" if Path(p).is_dir() else "literal"
        lines.append(f"(deny file-read* ({kind} {q(Path(p).resolve())}))")
    lines.append(f"(allow file-read* (subpath {q(Path(work).resolve())}))")
    return "\n".join(lines)


def wrap(argv: Sequence[str], *, work: Path, network: bool = False, hide: Sequence[Path] = SECRET_FILES,
         kind: Optional[str] = None, policy: Optional[str] = None) -> list[str]:
    """``argv`` inside the sandbox, run from ``work`` (give it TMPDIR=work/.tmp: ``env``)."""
    kind = kind if kind is not None else available()
    policy = policy if policy is not None else limits.get("skill_sandbox")
    work = Path(work).resolve()
    hidden = [Path(p).resolve() for p in hide if Path(p).exists()]
    if kind == "bwrap":
        box = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
        for p in hidden:
            box += ["--tmpfs", str(p)] if p.is_dir() else ["--ro-bind", "/dev/null", str(p)]
        box += ["--bind", str(work), str(work), "--chdir", str(work), "--unshare-pid", "--die-with-parent"]
        if not network:
            box.append("--unshare-net")
        return [*box, "--", *argv]
    if kind == "seatbelt":
        return [SEATBELT, "-p", seatbelt_profile(work, network, hidden), *argv]
    if policy == "off":
        return list(argv)
    raise SandboxUnavailable("a skill's commands run in a sandbox and this machine has none: install bubblewrap "
                             "(Linux: sudo apt install bubblewrap) or use macOS (sandbox-exec)")


def env(work: Path) -> dict:
    """The variables a boxed command needs: its temporary files in ``work``."""
    tmp = Path(work) / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    return {"TMPDIR": str(tmp), "TMP": str(tmp), "TEMP": str(tmp)}
