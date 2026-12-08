"""The twin's ears and mouth for g1 start --sim's live voice: this computer's speaker and microphone in
place of the robot's.

  speaker  AudioClient.PlayStream (voice 1003; the robot's raw 16 kHz mono s16le, config.SPEAKER_*) is
           played on this computer's speaker; PlayStop (1004) cuts it off
  mic      this computer's microphone, sent as the robot's head unit sends its own: UDP multicast to
           config.MIC_GROUP:MIC_PORT in MIC_PACKET-byte packets, but only on the loopback interface
           (127.0.0.1, TTL 1: it never leaves this machine). The robot's mic is after its echo
           cancelling and a laptop's is not, so while the speaker plays (and ``mic_echo_guard_s``
           after) the twin sends silence: the voice never hears itself, and cannot be talked over

``twin.main serve --laptop-audio`` starts it (sounddevice, in the [sim] extra). Without a sound device
it says so once and the voice plays to nobody; nothing else changes.
"""
from __future__ import annotations

import socket
import threading
import time
from typing import Callable, Optional

from g1.core import limits
from g1.core.config import MIC_GROUP, MIC_PACKET, MIC_PORT, SPEAKER_RATE_HZ, SPEAKER_SAMPLE_BYTES


class Speaker:
    """PCM in (``play``), out through ``write(frames) -> bytes`` pulls (the sound device's callback);
    ``quiet_for()`` is how long nothing has played (the mic's echo guard)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self._lock = threading.Lock()
        self._buf = bytearray()
        self._quiet_at = -1e9
        self.played = 0                         # bytes handed to the device

    def play(self, pcm: bytes) -> None:
        with self._lock:
            self._buf += pcm

    def stop(self) -> None:
        with self._lock:
            self._buf.clear()
            self._quiet_at = self.clock()

    def pull(self, n: int) -> bytes:
        """The next ``n`` bytes for the device, padded with silence."""
        with self._lock:
            out = bytes(self._buf[:n])
            del self._buf[:n]
            if out:
                self.played += len(out)
                self._quiet_at = self.clock() + len(out) / (SPEAKER_RATE_HZ * SPEAKER_SAMPLE_BYTES)
        return out + b"\0" * (n - len(out))

    def quiet_for(self) -> float:
        with self._lock:
            if self._buf:
                return 0.0
            return max(0.0, self.clock() - self._quiet_at)


class MicSender:
    """Packets of the robot's mic stream onto the loopback multicast. ``send(pcm)`` sends silence
    instead while ``speaker`` has played within ``echo_s``."""

    def __init__(self, speaker: Optional[Speaker] = None, *, group: str = MIC_GROUP, port: int = MIC_PORT,
                 echo_s: float = limits.get("mic_echo_guard_s")) -> None:
        self.speaker, self.echo_s = speaker, echo_s
        self.addr = (group, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton("127.0.0.1"))
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
        self._pending = bytearray()
        self.sent = self.muted = 0

    def send(self, pcm: bytes) -> None:
        self._pending += pcm
        while len(self._pending) >= MIC_PACKET:
            packet = bytes(self._pending[:MIC_PACKET])
            del self._pending[:MIC_PACKET]
            if self.speaker is not None and self.speaker.quiet_for() < self.echo_s:
                packet = b"\0" * MIC_PACKET
                self.muted += 1
            self.sock.sendto(packet, self.addr)
            self.sent += 1

    def close(self) -> None:
        self.sock.close()


class LaptopAudio:
    """This computer's speaker and mic, as the twin's: ``play``/``stop`` from the voice service, the mic
    sent on the loopback multicast. ``start()`` returns False (and says why, once) without a device."""

    def __init__(self) -> None:
        self.speaker = Speaker()
        self.mic = MicSender(self.speaker)
        self._streams: list = []

    def start(self) -> bool:
        try:
            import sounddevice as sd
            out = sd.RawOutputStream(samplerate=SPEAKER_RATE_HZ, channels=1, dtype="int16",
                                     callback=lambda data, frames, t, status:
                                     data.__setitem__(slice(None), self.speaker.pull(len(data))))
            inp = sd.RawInputStream(samplerate=SPEAKER_RATE_HZ, channels=1, dtype="int16",
                                    blocksize=MIC_PACKET // SPEAKER_SAMPLE_BYTES,
                                    callback=lambda data, frames, t, status: self.mic.send(bytes(data)))
            out.start()
            inp.start()
        except Exception as e:                    # no sounddevice, no device, no permission
            print(f"twin: no laptop audio ({type(e).__name__}: {e}); the live voice plays to nobody", flush=True)
            return False
        self._streams = [out, inp]
        print("twin: laptop audio: its speaker plays the robot's voice, its mic is the robot's mic", flush=True)
        return True

    def play(self, pcm: bytes) -> None:
        self.speaker.play(pcm)

    def stop(self) -> None:
        self.speaker.stop()

    def close(self) -> None:
        for s in self._streams:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        self._streams = []
        self.mic.close()
