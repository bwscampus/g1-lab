"""``g1 start --sim`` end to end: the session opened as start_main opens it, against the twin in its own
process over DDS, a person typing (tests/twin/start_sim_driver.py). The same session code the robot
gets: the bring-up, /fsm, a stored move, a routine scored by the twin, /say, /status, /exit, the twin
stopped. Real time and needs unitree_sdk2py: run with ``pytest -m dds``."""
import os
import subprocess
import sys

import pytest

from g1.core import limits
from tests.twin.test_dds import twins_left

pytestmark = pytest.mark.dds

KEYS = ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "HF_TOKEN", "VLM_BASE_URL", "G1_VERBOSE", "UNITREE_IFACE", "UNITREE_DOMAIN")


def start(tmp_path, mode, *lines, timeout=300):
    pytest.importorskip("unitree_sdk2py")
    r = subprocess.run([sys.executable, "-m", "tests.twin.start_sim_driver", mode, str(tmp_path), *lines],
                       cwd=limits.ROOT, capture_output=True, text=True, timeout=timeout,
                       env={**{k: v for k, v in os.environ.items() if k not in KEYS}, "G1_TWIN_HEADLESS": "1"})
    return r.stdout + r.stderr, r.returncode


def in_order(out, *parts):
    at = 0
    for p in parts:
        i = out.find(p, at)
        assert i >= 0, f"{p!r} missing after position {at}:\n{out}"
        at = i + len(p)


def test_the_session_runs_on_the_twin_standing(tmp_path):
    out, code = start(tmp_path, "standing", "/fsm", "/move twin wave", "/routine g1-tpose", "/say hello", "/status", "/exit")
    assert code == 0, out
    in_order(out, "twin: serving", "standing mode on the twin (DDS domain", "2 built-in moves",
             "FSM 4 (locked stand) -> 802",
             ">>> /fsm", "> 802",
             ">>> /move twin wave", "FSM 550", "done; FSM 802",
             ">>> /routine g1-tpose", "== g1-tpose (routine) @ the twin, mode standing ==", "twin: pelvis z =",
             "result: success",
             ">>> /say hello", "twin: says 'hello'",
             ">>> /status", "verdict:  link ok, FSM",
             "left in FSM", "twin: stopped")
    assert "FELL" not in out and not twins_left()


def test_the_session_runs_on_the_twin_in_the_gantry(tmp_path):
    out, code = start(tmp_path, "gantry", "/move twin wave", "/routine g1-tpose", "/exit")
    assert code == 0, out
    in_order(out, "twin: serving", "gantry rope", "FSM 1 (damp) -> 4 (locked stand) -> 200",
             ">>> /move twin wave", "refused:",
             ">>> /routine g1-tpose", "@ the twin, mode gantry", "result: success",
             "left in FSM 200", "twin: stopped")
    assert not twins_left()
