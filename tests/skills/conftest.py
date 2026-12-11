import subprocess
import textwrap
from pathlib import Path

import pytest


def write_skill(root: Path, name: str, *, description: str = "Wave at people. Use when someone says hello.",
                body: str = "# Wave\n\nRun `scripts/wave.sh`.\n", extra: str = "", files: dict | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n{extra}---\n\n{body}")
    for rel, text in {"README.md": "# readme\n", "safety.md": "# safety\n", **(files or {})}.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))
    return d


def git(*args, cwd):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A git repository holding two skills under skills/, one commit."""
    r = tmp_path / "upstream"
    write_skill(r / "skills", "g1-wave", files={"scripts/wave.sh": "#!/usr/bin/env bash\necho wave\n"})
    write_skill(r / "skills", "g1d-pick", description="Pick a cup with the Dex1 gripper.")
    git("init", "-q", "-b", "main", cwd=r)
    git("add", ".", cwd=r)
    git("commit", "-q", "-m", "skills", cwd=r)
    return r
