"""A skill's own venv and process: built from its requirements, run in its own process group, without
g1-lab's secrets, ended whole on a timeout."""
import os
import sys
import time

import pytest

from g1.skills import venv
from g1.skills.cli import main as skill_main
from g1.skills.skill import load_skill
from tests.skills.conftest import write_skill


@pytest.fixture
def skill(tmp_path):
    return load_skill(write_skill(tmp_path, "g1-wave", files={"requirements.txt": "# nothing to install\n"}))


def test_the_venv_is_built_once_and_rebuilt_when_requirements_change(skill):
    py = venv.ensure_venv(skill, out=lambda m: None)
    assert py == skill.dir / ".venv" / "bin" / "python" and py.exists()
    built = (skill.dir / ".venv" / venv.STAMP).stat().st_mtime_ns
    said = []
    venv.ensure_venv(skill, out=said.append)
    assert said == [] and (skill.dir / ".venv" / venv.STAMP).stat().st_mtime_ns == built
    (skill.dir / "requirements.txt").write_text("# still nothing\n\n")
    venv.ensure_venv(skill, out=said.append)
    assert said and said[0].startswith("g1-wave: building its venv")


def test_a_skill_runs_in_its_own_python_and_process_group(skill, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret")
    monkeypatch.setenv("SOMETHING", "kept")
    py = venv.ensure_venv(skill, out=lambda m: None)
    code = ("import os, sys; print(sys.prefix); print(os.getpgid(0) == os.getpid()); "
            "print(os.environ.get('OPENROUTER_API_KEY')); print(os.environ['SOMETHING']); print(os.environ['G1_SKILL_DIR'])")
    r = venv.run(skill, [str(py), "-c", code], cwd=skill.dir, timeout=30)
    prefix, leader, key, kept, where = r.stdout.split()
    assert prefix == str(skill.dir / ".venv") != sys.prefix
    assert (leader, key, kept, where) == ("True", "None", "kept", str(skill.dir))


def test_a_timeout_ends_the_whole_group(skill, tmp_path):
    pidfile = tmp_path / "child.pid"
    script = f"sleep 30 & echo $! > {pidfile}; wait"
    t0 = time.monotonic()
    r = venv.run(skill, ["bash", "-c", script], cwd=skill.dir, timeout=1.0)
    assert r.timed_out and time.monotonic() - t0 < 10
    child = int(pidfile.read_text())
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the background child outlived its group")


def test_check_runs_the_offline_tests_in_the_venv(tmp_path, monkeypatch, capsys):
    from g1.skills import cli, skill as skill_mod
    write_skill(tmp_path, "g1-wave", files={"tests/test_ok.py": "def test_ok():\n    assert 1\n"})
    write_skill(tmp_path, "g1-fail", files={"tests/test_bad.py": "def test_bad():\n    assert 0\n"})
    monkeypatch.setattr(skill_mod, "DIR", tmp_path)
    monkeypatch.setattr(cli, "DIR", tmp_path)
    if not (os.environ.get("UV_OFFLINE") or venv.shutil.which("uv")):
        pytest.skip("installing pytest into a skill's venv needs uv or pip with the network")
    assert skill_main(["check", "g1-wave"]) == 0
    assert "1 passed" in capsys.readouterr().out
    assert skill_main(["check", "g1-fail"]) == 1


def test_relative_skill_install_has_absolute_paths_and_clean_environment(skill, monkeypatch):
    monkeypatch.chdir(skill.dir.parent)
    relative = load_skill(skill.dir.name)
    assert relative.dir == skill.dir
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    actual_run = venv.subprocess.run
    def checked_run(*args, **kwargs):
        assert "OPENAI_API_KEY" not in kwargs["env"]
        return actual_run(*args, **kwargs)
    monkeypatch.setattr(venv.subprocess, "run", checked_run)
    assert venv.ensure_venv(relative).is_file()
