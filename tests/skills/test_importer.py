"""g1 skill import: from a folder or a git URL, validated, copied and pinned to its commit."""
import json
import subprocess

import pytest

from g1.skills.importer import import_skill, parse_source
from g1.skills.skill import SkillError, load_skill
from tests.skills.conftest import git, write_skill


def head(repo):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()


def test_github_urls_and_git_urls_parse():
    s = parse_source("https://github.com/unitreerobotics/unitree_robotskills/tree/f9f7c09/skills/g1d-draw")
    assert (s.url, s.ref, s.path) == ("https://github.com/unitreerobotics/unitree_robotskills", "f9f7c09", "skills/g1d-draw")
    assert s.pinned("abc") == "https://github.com/unitreerobotics/unitree_robotskills/tree/abc/skills/g1d-draw"
    s = parse_source("https://github.com/o/r.git#skills/x")
    assert (s.url, s.ref, s.path) == ("https://github.com/o/r", None, "skills/x")
    s = parse_source("https://example.org/skills.git#skills/g1-wave")
    assert (s.url, s.ref, s.path) == ("https://example.org/skills.git", None, "skills/g1-wave")
    s = parse_source("git@github.com:o/r.git#a")
    assert (s.url, s.path) == ("git@github.com:o/r.git", "a")
    with pytest.raises(SkillError, match="not a folder on this machine"):
        parse_source("/no/such/folder")


def test_import_from_a_git_url_pins_the_commit(repo, tmp_path):
    root = tmp_path / "skills"
    out = []
    s = import_skill(f"file://{repo}#skills/g1-wave", root=root, out=out.append)
    assert s.dir == root / "g1-wave" and s.refusal() is None
    src = json.loads((root / "g1-wave" / "g1.json").read_text())["source"]
    assert src["commit"] == head(repo) and src["path"] == "skills/g1-wave" and len(src["files_sha256"]) == 64
    assert (root / "g1-wave" / "scripts" / "wave.sh").is_file() and not (root / "g1-wave" / ".git").exists()
    assert s.modes == ("gantry",)
    assert out[0].startswith(f"imported g1-wave from file://{repo}#skills/g1-wave @ {head(repo)[:12]}")


def test_a_repository_of_several_skills_asks_for_one(repo, tmp_path):
    with pytest.raises(SkillError, match=r"this holds 2 skills \(g1-wave, g1d-pick\): import one"):
        import_skill(f"file://{repo}", root=tmp_path / "skills")


def test_import_from_a_folder_records_its_commit_and_changes(repo, tmp_path):
    root = tmp_path / "skills"
    s = import_skill(str(repo / "skills" / "g1d-pick"), root=root, out=lambda m: None)
    assert s.source["commit"] == head(repo) and "dirty" not in s.source
    assert s.refusal() == "g1d-pick needs grippers and wrist cameras; this G1 has no hands"
    (repo / "skills" / "g1d-pick" / "README.md").write_text("edited\n")
    s = import_skill(str(repo / "skills" / "g1d-pick"), root=root, out=lambda m: None)
    assert s.source["dirty"] is True


def test_reimport_updates_and_keeps_runs_but_another_source_is_refused(repo, tmp_path):
    root = tmp_path / "skills"
    url = f"file://{repo}#skills/g1-wave"
    import_skill(url, root=root, out=lambda m: None)
    (root / "g1-wave" / "runs" / "r1").mkdir(parents=True)
    (repo / "skills" / "g1-wave" / "SKILL.md").write_text("---\nname: g1-wave\ndescription: Wave twice.\n---\n")
    git("commit", "-qam", "twice", cwd=repo)
    out = []
    s = import_skill(url, root=root, out=out.append)
    assert s.description == "Wave twice." and s.source["commit"] == head(repo)
    assert (root / "g1-wave" / "runs" / "r1").is_dir() and out[0].startswith("updated g1-wave")
    other = write_skill(tmp_path / "elsewhere", "g1-wave")
    with pytest.raises(SkillError, match="skills/g1-wave exists \\(imported from file://"):
        import_skill(str(other), root=root)


def test_an_invalid_skill_is_not_imported(tmp_path):
    d = write_skill(tmp_path / "src", "g1-bad", files={"scripts/x.sh": "if then fi\n"})
    with pytest.raises(SkillError, match="scripts/x.sh"):
        import_skill(str(d), root=tmp_path / "skills")
    assert not (tmp_path / "skills" / "g1-bad").exists()


def test_g1_lab_s_own_skill_is_not_overwritten(tmp_path):
    root = tmp_path / "skills"
    write_skill(root, "g1-wave")
    other = write_skill(tmp_path / "elsewhere", "g1-wave")
    with pytest.raises(SkillError, match="skills/g1-wave exists \\(g1-lab's own\\)"):
        import_skill(str(other), root=root)
    with pytest.raises(SkillError, match="already g1-lab's skill"):
        import_skill(str(root / "g1-wave"), root=root)


def test_its_own_g1_json_is_kept_and_completed(tmp_path):
    d = write_skill(tmp_path / "src", "g1-walk", files={"g1.json": '{"modes": ["standing"]}'})
    s = import_skill(str(d), root=tmp_path / "skills", out=lambda m: None)
    cfg = json.loads((s.dir / "g1.json").read_text())
    assert cfg["modes"] == ["standing"] and cfg["robot"] == "g1" and cfg["needs"] == []
    assert load_skill(s.dir).modes == ("standing",)


def test_remote_repository_with_skill_at_root(tmp_path):
    repo = write_skill(tmp_path, "g1-wave")
    repo = repo.rename(repo.with_name("wave-library"))
    git("init", "-q", cwd=repo)
    git("add", ".", cwd=repo)
    git("commit", "-qm", "wave", cwd=repo)
    assert import_skill(repo.as_uri(), root=tmp_path / "installed").name == "g1-wave"
