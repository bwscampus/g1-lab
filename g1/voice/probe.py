"""The robot's audio, checked from its Jetson before the live voice is trusted (docs/running-on-the-robot.md).

    python -m g1.voice.probe IFACE record [SECONDS] [OUT.wav]   # the mic multicast to a wav, with level stats
    python -m g1.voice.probe IFACE echo                         # a tone through PlayStream in the player's pieces,
                                                                # the mic's level meanwhile, then PlayStop at 1 s
Voice interaction must be on in the Unitree app. Listen during ``echo``: the first tone should be smooth (no gaps
between pieces) and the second should stop at about 1 s. ``echo`` plays sound on the robot.
"""
from __future__ import annotations

import sys
import threading
import time
import wave

import numpy as np

from g1.core.sounds import dbfs
from g1.voice.child import APP_NAME, MicSocket, Player, _speaker


def record(iface: str, seconds: float, path: str) -> None:
    mic = MicSocket(iface)
    pieces, sizes, levels = [], set(), []
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        p = mic.read()
        if p:
            pieces.append(p)
            sizes.add(len(p))
            levels.append(dbfs(p))
    mic.close()
    pcm = b"".join(pieces)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm)
    got = len(pcm) / 32000
    print(f"{len(pieces)} packets, sizes {sorted(sizes)}, {got:.1f} s of audio in {seconds:g} s "
          f"({'about right for 16 kHz mono s16le' if abs(got - seconds) < 2 else 'NOT 16 kHz mono s16le?'})")
    if levels:
        print(f"level dBFS: min {min(levels):.0f}, median {np.median(levels):.0f}, max {max(levels):.0f}; "
              f"all zeros: {not any(pcm)} -> {path}")
    else:
        print("no packets: is voice interaction on in the app, and IFACE the robot's network (eth0 on the Jetson)?")


def tone(seconds: float, hz: float = 440) -> bytes:
    return (np.sin(2 * np.pi * hz * np.arange(int(seconds * 16000)) / 16000) * 6000).astype("<i2").tobytes()


def echo(iface: str) -> None:
    from g1.envs.link import dds_domain
    audio = _speaker(iface, dds_domain(iface))
    codes: list = []
    player = Player(lambda sid, pcm: codes.append(audio.PlayStream(APP_NAME, sid, pcm)) or 0,
                    lambda: audio.PlayStop(APP_NAME))
    mic = MicSocket(iface)
    quiet = [dbfs(p) for p in (mic.read() for _ in range(12)) if p]
    print(f"the room, robot quiet: median {np.median(quiet):.0f} dBFS" if quiet else "no mic packets")
    during, stop = [], threading.Event()

    def listen() -> None:
        while not stop.is_set():
            p = mic.read()
            if p:
                during.append(dbfs(p))
    threading.Thread(target=listen, daemon=True).start()
    player.begin()
    player.feed(tone(4.0))
    player.end()
    t0 = time.monotonic()
    while player.playing:
        player.pump()
        time.sleep(0.02)
    print(f"a 4 s tone in {player.counts['pieces']} pieces, played for {time.monotonic() - t0:.1f} s; "
          f"PlayStream returned {sorted({str(c) for c in codes})}")
    if during:
        print(f"our echo in the mic while it played: median {np.median(during):.0f} dBFS, max {max(during):.0f} "
              "(voice_gate_db must keep it out: now -30 dBFS)")
    player.begin()
    player.feed(tone(4.0, 660))
    player.end()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.0:
        player.pump()
        time.sleep(0.02)
    t1 = time.monotonic()
    played = player.stop()
    print(f"PlayStop after 1 s: {played} ms played by our count; the call took {1000 * (time.monotonic() - t1):.0f} ms "
          "(did the sound stop at once?)")
    stop.set()
    mic.close()


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] not in ("record", "echo"):
        print(__doc__)
        return 2
    if argv[1] == "record":
        record(argv[0], float(argv[2]) if len(argv) > 2 else 30.0, argv[3] if len(argv) > 3 else "mic.wav")
    else:
        echo(argv[0])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
