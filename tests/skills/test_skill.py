"""The skill format: Unitree RobotSkills' conventions (the Agent Skills standard) as g1-lab checks them,
and what this G1 refuses."""
import json

import pytest

from g1.skills.skill import (DESCRIPTION_MAX, UNITREE_COMMIT, SkillError, files_sha256, find, load_skill,
                             skill_names, split_frontmatter, validate)
from tests.skills.conftest import write_skill


def test_a_minimal_skill_loads(tmp_path):
    d = write_skill(tmp_path, "g1-wave")
    s = load_skill(d)
    assert (s.name, s.description, s.robot, s.needs, s.refusal()) == \
        ("g1-wave", "Wave at people. Use when someone says hello.", "g1", (), None)
    assert s.body.startswith("\n# Wave") and s.warnings == ()
    assert s.modes == ("standing", "gantry") and not s.imported


def test_frontmatter_rules(tmp_path):
    def errors(name="g1-wave", folder=None, **fields):
        meta = {"name": name, "description": "d", **fields}
        d = tmp_path / (folder or name)
        d.mkdir(exist_ok=True)
        lines = "".join(f"{k}: {json.dumps(v)}\n" for k, v in meta.items() if v is not None)
        (d / "SKILL.md").write_text(f"---\n{lines}---\nbody\n")
        return validate(d)[0]

    assert errors() == []
    assert errors(license="Apache-2.0", compatibility="Python 3.12", metadata={"version": "1.0"},
                  **{"allowed-tools": "Bash(g1:*)"}) == []
    assert errors(name="G1-Wave", folder="x1") == ["name 'G1-Wave' must be lowercase letters, digits and single "
                                                   "hyphens, at most 64 characters"]
    assert errors(name="g1--wave", folder="x2")[0].startswith("name 'g1--wave' must")
    assert errors(name="g1-wave", folder="g1-other") == ["name 'g1-wave' is not the folder's name 'g1-other'"]
    assert errors(version="1") == ["frontmatter field 'version' is not one of name, description, license, "
                                   "compatibility, metadata, allowed-tools"]
    assert errors(description="x" * (DESCRIPTION_MAX + 1)) == ["description must be text of 1 to 1024 characters"]
    assert errors(compatibility="") == ["compatibility must be text of 1 to 500 characters"]
    assert errors(metadata="v1") == ["metadata must be a mapping"]


def test_no_skill_md_or_no_frontmatter(tmp_path):
    (tmp_path / "a").mkdir()
    assert validate(tmp_path / "a")[0] == ["no SKILL.md"]
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "SKILL.md").write_text("# no frontmatter\n")
    assert validate(tmp_path / "b")[0] == ["SKILL.md does not start with YAML frontmatter between --- lines"]
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "SKILL.md").write_text("---\nname: c\ndescription: [unclosed\n---\n")
    assert validate(tmp_path / "c")[0][0].startswith("the frontmatter is not valid YAML")
    with pytest.raises(SkillError, match="no SKILL.md"):
        load_skill(tmp_path / "a")


def test_shell_scripts_must_parse(tmp_path):
    d = write_skill(tmp_path, "g1-wave", files={"scripts/ok.sh": "echo ok\n", "scripts/bad.sh": "if then fi\n",
                                                 "scripts/run": "#!/bin/bash\nfor x in; do\n",
                                                 "scripts/tool.py": "#!/usr/bin/env python3\nif then\n"})
    errors = validate(d)[0]
    assert [e.split(":")[0] for e in errors] == ["scripts/bad.sh", "scripts/run"]


def test_readme_and_safety_are_warned_about(tmp_path):
    d = write_skill(tmp_path, "g1-wave")
    (d / "safety.md").unlink()
    assert validate(d)[1] == ["no safety.md"]


def test_g1_json_is_checked(tmp_path):
    d = write_skill(tmp_path, "g1-wave", files={"g1.json": '{"modes": ["hanging"], "needs": ["tail"], "x": 1}'})
    errors = validate(d)[0]
    assert errors == ["g1.json (top): Additional properties are not allowed ('x' was unexpected)",
                      "g1.json modes/0: 'hanging' is not one of ['standing', 'gantry']",
                      "g1.json needs/0: 'tail' is not one of ['arms', 'depth_camera', 'grippers', 'hands', 'head_camera', "
                      "'legs', 'lidar', 'microphone', 'speaker', 'waist', 'wrist_cameras']"]


@pytest.mark.parametrize("name, config, why", [
    ("g1-wave", {}, None),
    ("g1d-draw", {}, "g1d-draw needs grippers and wrist cameras; this G1 has no hands"),
    ("g1d-look", {"needs": []}, None),
    ("g1-scan", {"needs": ["depth_camera"]}, "g1-scan needs a depth camera, which this G1 lacks"),
    ("r1d-chess", {}, "r1d-chess is written for the Unitree R1-D, not this G1"),
    ("go2-fetch", {}, "go2-fetch is written for a robot called 'go2', not this G1"),
])
def test_what_this_g1_refuses(tmp_path, name, config, why):
    d = write_skill(tmp_path, name, files={"g1.json": json.dumps(config)} if config else None)
    assert load_skill(d).refusal() == why


def test_imported_skills_are_gantry_only_until_widened(tmp_path):
    src = {"url": "u", "commit": "c", "path": "p", "imported": "2026-12-11"}
    d = write_skill(tmp_path, "g1-wave", files={"g1.json": json.dumps({"source": src})})
    assert load_skill(d).modes == ("gantry",)
    (d / "g1.json").write_text(json.dumps({"source": src, "modes": ["gantry", "standing"]}))
    assert load_skill(d).modes == ("gantry", "standing")


def test_the_digest_covers_files_not_venv_or_runs(tmp_path):
    d = write_skill(tmp_path, "g1-wave")
    before = files_sha256(d)
    (d / ".venv").mkdir()
    (d / ".venv" / "x").write_text("x")
    (d / "runs" / "r1").mkdir(parents=True)
    assert files_sha256(d) == before
    (d / "README.md").write_text("changed\n")
    assert files_sha256(d) != before
    assert files_sha256(d, exclude=("README.md",)) == files_sha256(d, exclude=("README.md",))


def test_find_and_names(tmp_path):
    write_skill(tmp_path, "g1-wave")
    write_skill(tmp_path, "g1-bow")
    (tmp_path / "not-a-skill").mkdir()
    assert skill_names(tmp_path) == ["g1-bow", "g1-wave"]
    assert find("g1-wave", tmp_path) == tmp_path / "g1-wave"
    with pytest.raises(SkillError, match="no skill 'nope'; skills: g1-bow, g1-wave"):
        find("nope", tmp_path)


def test_frontmatter_split():
    assert split_frontmatter("---\nname: a\n---\nbody\n") == ("name: a\n", "body\n")
    assert split_frontmatter("no\n") == (None, "no\n")


def test_every_skill_in_the_repo_is_valid():
    from g1.skills.skill import DIR
    for name in skill_names(DIR):
        errors, warnings, *_ = validate(DIR / name)
        assert errors == [], name


def test_the_unitree_format_is_pinned():
    assert len(UNITREE_COMMIT) == 40
