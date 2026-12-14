"""A recording through one of g1 start's voice engines, at real time, from any machine (no robot).

    python -m g1.voice.replay CLIP.wav [gpt-live|realtime]

The clip (16 kHz mono 16-bit, e.g. from ``python -m g1.voice.probe IFACE record``) is streamed into the engine
with g1 start's real instructions and a sample menu (nothing runs). It prints what the voice heard and said,
each delegation (gpt-live: the backend model really decides, off the reading loop as in the session) or tool
call (realtime), and for each question in the clip how long after its end the first audible audio came.
Writes ``reply_<engine>.wav`` (its voice) and ``events_<engine>.jsonl`` (every event, with the audio clock)
next to the clip. Needs OPENAI_API_KEY (and OPENROUTER_API_KEY for gpt-live's backend) in .env.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
import wave
from pathlib import Path

from g1.core.sounds import Resampler, dbfs
from g1.session import DELEGATED, RoutineInfo, SkillInfo, duplex_prompt, live_prompt, live_tools, system_prompt, tools
from g1.vlm import VOICE_SETTINGS, VLMClient, load_dotenv
from g1.voice import openai_live as gl
from g1.voice import openai_realtime as rt

MENU = {516: {"name": "bow", "duration": 4.9}, 553: {"name": "wave with both hands", "duration": 6.0},
        604: {"name": "mechanical dance", "duration": 17.9}}
ROUTINES = {"g1-tpose": RoutineInfo("arms out in a T")}
SKILLS = {"g1-point-at": SkillInfo("point at {object}", fill={"object": {"note": "what to point at", "default": "the laptop"}}),
          "g1-find-the-mug": SkillInfo("find the mug and point at it")}
CHAT_TOOLS = tools(MENU, ROUTINES, SKILLS, builtins=True, see=True, look_up=True)
PACKET = 5120                          # one mic packet: 0.16 s at 16 kHz
AUDIBLE_DBFS = -40.0                   # GPT-Live streams quiet audio between words: count only louder pieces


def question_ends(pcm: bytes, quiet_db: float = -45.0, min_gap_s: float = 1.0) -> list[float]:
    """Where each question in the clip ends (s from its start): the last loud piece before min_gap_s of quiet."""
    step, ends, last_loud, quiet = 1600, [], None, 0.0          # 0.05 s pieces
    for i in range(0, len(pcm), step):
        if dbfs(pcm[i:i + step]) > quiet_db:
            last_loud, quiet = (i + step) / 32000, 0.0
        else:
            quiet += 0.05
            if last_loud is not None and quiet >= min_gap_s and (not ends or ends[-1] != last_loud):
                ends.append(last_loud)
    return ends


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    clip, engine = Path(argv[0]), (argv[1] if len(argv) > 1 else "gpt-live")
    load_dotenv()
    with wave.open(str(clip)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            print(f"{clip}: needs 16 kHz mono 16-bit")
            return 2
        pcm = w.readframes(w.getnframes())
    from websockets.sync.client import connect
    settings = {**VOICE_SETTINGS, "engine": engine}
    headers = {"Authorization": f"Bearer {os.environ[rt.KEY_VAR]}"}
    backend = None
    if engine == "gpt-live":
        ws = connect(gl.URL, additional_headers=headers, max_size=None)
        ws.send(json.dumps(gl.session_start(settings, duplex_prompt())))
        backend = VLMClient.from_env(model=settings["backend_model"], provider="openrouter")
        effort = settings["backend_reasoning_effort"]
        backend.reasoning_effort = None if effort == "default" else effort
        rate = 16000
    else:
        ws = connect(rt.url(settings), additional_headers=headers, max_size=None)
        ws.send(json.dumps(rt.session_update(settings, live_prompt(), live_tools(CHAT_TOOLS))))
        rate = 24000
    print(f"{engine}: {settings['live_model'] if engine == 'gpt-live' else settings['realtime_model']}"
          + (f", backend {settings['backend_model']}" if backend else "") + f"; {clip} ({len(pcm) / 32000:.1f} s)")
    send_lock, t0 = threading.Lock(), time.monotonic()
    t_start: list[float] = []

    def send(ev: dict) -> None:
        with send_lock:
            ws.send(json.dumps(ev))

    def stream() -> None:
        up = Resampler(16000, rate)
        kind = "session.input_audio.append" if engine == "gpt-live" else "input_audio_buffer.append"
        time.sleep(1.0)
        t_start.append(time.monotonic())
        for i in range(0, len(pcm), PACKET):                      # at real time, as the robot's mic sends it
            send({"type": kind, "audio": base64.b64encode(up.push(pcm[i:i + PACKET])).decode()})
            time.sleep(PACKET / 32000)
        time.sleep(10.0)
        ws.close()

    def decide(delegation_id: str, request: str) -> None:        # the backend, off the reading loop
        t1 = time.monotonic()
        try:
            call = backend.complete([{"role": "system", "content": system_prompt() + DELEGATED},
                                     {"role": "user", "content": request or "(nothing heard)"}], tools=CHAT_TOOLS)
        except Exception as e:
            print(f"{time.monotonic() - t0:6.1f} s  backend failed: {type(e).__name__}: {e}")
            send(gl.append("commentary", delegation_id, "Sorry, I could not think of an answer just now."))
            return
        args = json.loads(call.arguments or "{}")
        print(f"{time.monotonic() - t0:6.1f} s  backend: {call.name}({json.dumps(args)}) in {time.monotonic() - t1:.1f} s")
        line = args.get("text") if call.name == "say" else args.get("say")
        if line:
            send(gl.append("commentary", delegation_id, line))
        if call.name != "say":
            send(gl.append("thinking", delegation_id, f"The backend: {call.name} {json.dumps(args)} (a replay: not run)"))

    out, log, audible = bytearray(), [], []
    heard = said = ""
    started = False
    for raw in ws:
        ev = json.loads(raw)
        t, at = ev.get("type", ""), time.monotonic() - t0
        entry = {"at": round(at, 3), "type": t}
        entry.update({k: ev[k] for k in ("transcript", "name", "start_ms", "end_ms", "offset_ms") if k in ev})
        if "transcript" in t and "delta" in ev:
            entry["delta"] = ev["delta"]
        log.append(entry)
        if t in ("session.started", "session.updated") and not started:
            started = True
            threading.Thread(target=stream, daemon=True).start()
        elif t == "session.input_transcript.delta":
            heard += ev["delta"]
        elif t == "session.output_transcript.delta":
            said += ev["delta"]
        elif t in ("session.output_audio.delta", "response.output_audio.delta"):
            piece = base64.b64decode(ev["delta"])
            out += piece
            entry["dbfs"] = round(dbfs(piece), 1)
            if t_start and entry["dbfs"] > AUDIBLE_DBFS:
                audible.append(time.monotonic() - t_start[0])
        elif t == "conversation.item.input_audio_transcription.completed":
            print(f"{at:6.1f} s  heard: {ev['transcript']}")
        elif t == "response.output_audio_transcript.done":
            print(f"{at:6.1f} s  said:  {ev['transcript']}")
        elif t == "response.function_call_arguments.done":
            print(f"{at:6.1f} s  CALL:  {ev['name']}({ev['arguments']})")
            send(rt.tool_output(ev["call_id"], json.dumps({"result": "done (a replay: not run)"})))
            send({"type": "response.create"})
        elif t == "session.delegation.created":
            if said.strip():
                print(f"{at:6.1f} s  said:  {' '.join(said.split())}")
            request = " ".join(heard.split())
            print(f"{at:6.1f} s  heard: {request}\n{at:6.1f} s  DELEGATED")
            heard = said = ""
            threading.Thread(target=decide, args=(ev["delegation"]["id"], request), daemon=True).start()
        elif t == "error":
            print(f"{at:6.1f} s  error: {ev.get('error') or ev}")
    if said.strip():
        print(f"         said:  {' '.join(said.split())}")
    ends = question_ends(pcm)
    for n, end in enumerate(ends):
        nxt = ends[n + 1] if n + 1 < len(ends) else float("inf")
        first = next((a for a in audible if a > end), None)
        print(f"question {n + 1} ends at {end:5.1f} s: first audible audio "
              + (f"{1000 * (first - end):.0f} ms later" if first is not None and first < nxt else "none before the next"))
    reply, events = clip.with_name(f"reply_{engine}.wav"), clip.with_name(f"events_{engine}.jsonl")
    with wave.open(str(reply), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(out))
    events.write_text("".join(json.dumps(e) + "\n" for e in log))
    print(f"its voice: {reply}; every event: {events}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
