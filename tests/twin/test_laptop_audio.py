"""g1 start --sim's live voice: the twin plays PlayStream on this computer's speaker and sends its mic
as the robot's mic multicast, on loopback only, muted while the voice plays (no echo cancelling)."""
import socket

import pytest

from g1.core.config import MIC_PACKET
from g1.twin.audio import MicSender, Speaker
from g1.twin.services import PLAY_STREAM, Services


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_the_speaker_plays_what_is_streamed_and_stops_on_playstop():
    clock = Clock()
    sp = Speaker(clock)
    services = Services(onboard=None, clock=clock)
    services.speaker = sp
    assert services.play_stream(b"\x01\x02" * 100) == 0
    assert sp.quiet_for() == 0.0 and sp.pull(150) == b"\x01\x02" * 75
    assert services.call("voice", 1004, '{"app_name": "g1_voice"}') == (0, "")
    assert sp.pull(4) == b"\0" * 4                                  # cut off: silence
    assert services.log[0]["api"] == PLAY_STREAM and services.log[0]["parameter"] == "<200 bytes>"


def test_playstream_without_a_speaker_is_dropped_and_said_once(capsys):
    services = Services(onboard=None, clock=lambda: 0.0)
    assert services.play_stream(b"\0" * 10) == 0 and services.play_stream(b"\0" * 10) == 0
    assert capsys.readouterr().out.count("no speaker") == 1


def test_the_mic_is_sent_in_robot_packets_and_muted_while_the_voice_plays():
    clock = Clock()
    sp = Speaker(clock)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    mic = MicSender(sp, group="127.0.0.1", port=rx.getsockname()[1], echo_s=0.5)
    try:
        clock.t = 10.0
        mic.send(b"\x07" * (MIC_PACKET + 100))                       # one whole packet; the rest waits
        assert rx.recv(65536) == b"\x07" * MIC_PACKET and mic.sent == 1
        sp.play(b"\x01" * 3200)                                       # the voice talks: 0.1 s of it
        mic.send(b"\x07" * MIC_PACKET)
        assert rx.recv(65536) == b"\0" * MIC_PACKET and mic.muted == 1
        sp.pull(3200)                                                 # played out at t = 10.0 (ends 10.1)
        clock.t = 10.3                                                # within the echo guard
        mic.send(b"\x07" * MIC_PACKET)
        assert rx.recv(65536) == b"\0" * MIC_PACKET
        clock.t = 10.7                                                # past it: heard again
        mic.send(b"\x07" * MIC_PACKET)
        assert rx.recv(65536)[:4] == b"\x07" * 4 and mic.muted == 2
    finally:
        mic.close()
        rx.close()


def test_the_voice_hears_the_twin_on_loopback():
    """The voice process's MicSocket, joined on lo0/lo, receives what the twin multicasts."""
    import sys
    from g1.voice.child import MicSocket
    try:
        rx = MicSocket("lo0" if sys.platform == "darwin" else "lo", timeout=1.0)
    except OSError as e:
        pytest.skip(f"no multicast on loopback here ({e})")
    mic = MicSender(None)
    try:
        mic.send(b"\x05" * MIC_PACKET)
        got = rx.read()
        if got is None and sys.platform != "darwin":
            pytest.skip("lo carries no multicast here (macOS's lo0 does)")
        assert got == b"\x05" * MIC_PACKET
    finally:
        mic.close()
        rx.close()
