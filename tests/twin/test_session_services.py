"""The twin answers what g1 start asks of the robot (g1 start --sim): the FSMs it switches between,
stand-in stored moves (550<id>, ending in 802) and an empty arm-action list, through the same
Moves and Session code the robot gets."""
import pytest

from g1.envs.moves import Moves, inventory, resolve
from g1.microphone import Microphone
from g1.session import ScriptedUI, Session, talk_menu
from g1.twin.core import Twin
from g1.twin.loopback import LoopbackLink
from g1.twin.onboard import MIMIC
from g1.twin.services import NOT_IMPLEMENTED


def moves_on(fsm):
    twin = Twin(fsm=fsm)
    link = LoopbackLink(twin)
    loco, arm = link.loco(), link.arm_action()
    m = Moves(link.mimic(loco), arm, sleep=link.sleep, now=link.now, confirm=lambda q: True)
    return twin, link, m


def upright(twin):
    return twin.onboard.fallen_at is None and twin.pelvis_z > 0.7


def test_the_twin_lists_its_stand_in_moves_and_no_arm_actions():
    _, _, m = moves_on(802)
    inv = m.inventory()
    assert inv["codes"] == {"mimic": 0, "arm": 0} and inv["arm"] == [] and inv["custom"] == []
    assert {i: v["name"] for i, v in inv["mimic"].items()} == {i: name for i, (name, _) in MIMIC.items()}
    assert set(talk_menu(inv)) == set(MIMIC)                         # 5xx: g1 start offers them
    assert talk_menu(inv)[590]["name"] == "twin wave"


def test_a_stored_move_plays_in_550_and_ends_in_802(capsys):
    twin, _, m = moves_on(501)
    inv = m.inventory()
    assert m.play([resolve("twin_wave", inv)]) == 0
    assert twin.onboard.fsm == 802 and upright(twin)
    out = capsys.readouterr().out
    assert "FSM 550" in out and "done; FSM 802" in out


def test_the_session_plays_a_move_on_the_twin_and_returns_to_the_callers_fsm():
    twin, link, m = moves_on(200)
    menu = talk_menu(m.inventory())
    s = Session(Microphone(link.now), link.audio(), m, None, menu, mode="standing", routines={}, skills={},
                runner=lambda *a, **k: {"ok": True}, ui=ScriptedUI(), sleep=link.sleep, now=link.now)
    s._refresh_fsm()
    s.run_skill("move", "590")
    assert twin.onboard.fsm == 200 and s.fsm == 200 and upright(twin)
    assert [e["args"][0] for e in m.log if e["name"] == "SetFsmId"] == [550590, 200]


@pytest.mark.parametrize("fsm", [501, 801, 802])
def test_the_standing_fsms_hold_it_up(fsm):
    twin, link, m = moves_on(200)
    m._enter(fsm)
    link.sleep(3.0)
    assert twin.onboard.fsm == fsm and upright(twin)


def test_what_the_twin_cannot_play_is_refused():
    twin, link, m = moves_on(1)
    loco = link.loco()
    assert loco.SetFsmId(550590) == NOT_IMPLEMENTED                  # a stored move only from standing
    twin2, link2, _ = moves_on(200)
    assert link2.loco().SetFsmId(550123) == NOT_IMPLEMENTED          # not one of the twin's
    assert link2.loco().SetFsmId(3) == 0
    link2.sleep(1.0)
    assert twin2.onboard.fsm == 3 and link2.loco().SetFsmId(801) == NOT_IMPLEMENTED   # no stand-up from a chair
    code, _ = link2.arm_action().ExecuteAction(18)
    assert code == NOT_IMPLEMENTED
