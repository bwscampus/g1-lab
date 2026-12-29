"""An existing editable install after a pull, before its dependencies have been updated."""
import shlex
import subprocess
import sys
import textwrap

import pytest

from g1.core.limits import ROOT


def test_console_starts_without_pyyaml_and_only_offers_non_skill_actions():
    script = """
        import sys
        sys.modules["yaml"] = None
        from contextlib import ExitStack
        from unittest.mock import Mock, patch
        from g1.console import open_session

        moves = Mock()
        moves.inventory.return_value = {"mimic": {516: {"name": "bow", "duration": 4.9}}}
        with ExitStack() as stack:
            stack.enter_context(patch("g1.envs.moves.connect", return_value=(moves, Mock())))
            stack.enter_context(patch("g1.microphone.subscribe", return_value=None))
            stack.enter_context(patch("g1.vlm.VLMClient.from_env", return_value=Mock(model="stub")))
            session, _, _ = open_session("standing", sim=False, stack=stack, iface="stub",
                                         knowledge=Mock(ensure=lambda: []))
            assert not session.routines and not session.skill_info
            offered = {t["function"]["name"] for t in session.model_tools()}
            assert {"say", "move"} <= offered and not {"play_routine", "run_skill"} & offered
            assert "PyYAML" in session.why_not("routine", "g1-tpose")
            assert "PyYAML" in session.why_not("skill", "g1-point-at")
    """
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count(f"{shlex.quote(sys.executable)} -m pip install PyYAML") == 1


def test_no_skill_validation_or_run_without_pyyaml(monkeypatch, capsys):
    from g1.cli import run_main
    from g1.skills import cli, skill

    monkeypatch.setattr(skill, "yaml", None)
    monkeypatch.setattr("g1.envs.RobotEnv", lambda *a: pytest.fail("must not connect"))
    with pytest.raises(skill.SkillError, match="need PyYAML"):
        skill.load_skill(skill.find("g1-point-at"))
    with pytest.raises(SystemExit, match="need PyYAML"):
        run_main(["g1-tpose", "--mode", "gantry"])
    for args in (["list"], ["check", "g1-point-at"], ["import", "skills/g1-point-at"]):
        assert cli.main(args) == 1
        assert "need PyYAML" in capsys.readouterr().err
