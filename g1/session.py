"""``g1 start``'s engine: the robot in one session, driven by what it hears and what you type.

It talks one of two ways (``configs/model.json`` ``voice.engine``). **live** (``g1/voice/``): one realtime
speech-to-speech model hears the robot's raw mic and talks back itself, deciding fast and short; its tool
calls (the same menu, without ``say``) come in as events and run here like any choice (``_live_call``), their
results going back to it. Anything that takes planning it hands to a task. It is connected while the mic is on
(``/mic off`` disconnects it: nothing heard or sent, the speaker free); ``/voice`` switches the engine, the model or
the voice for the session (a new connection). It falls back to **unitree** when
it cannot connect (or loses the connection too often): for each thing said (``rt/audio_msg``, the robot's
speech recognition) or typed as chat, the model makes exactly one choice:

* ``say``: an answer, spoken with ``TtsMaker``; no action.
* ``move``: a **built-in** stored dance or gesture (ids 5xx/6xx), played by ``g1/envs/moves.py``'s player;
* ``play_routine``: a **routine** (``routines/``); ``run_task``: a **task** (``tasks/``).
* ``remember``: a fact kept in MEMORY.md (or one forgotten), with a line said.
* ``ignore``: not meant for it.

Who the robot is comes from ``knowledge/SOUL.md`` (people write it) and what it knows from
``knowledge/MEMORY.md`` (the robot writes it), both read every turn after the rules in ``MECHANICS``;
each exchange goes into the day's log, ``knowledge/sessions/DATE.md``, and ``/save`` has the model
distill what was said since the last save into MEMORY.md (``g1/knowledge.py``); nothing is saved on its own.

It only chooses, never writes a routine or task, and any move, routine or task it chooses is
confirmed y/N first. You can also call any skill yourself (``g1/console.py``: ``/routine``,
``/task``, ``/move``, ``/say``), which runs without asking. Everything runs here, on the main thread, one event
at a time (``events``), so Ctrl-C, Esc and quitting all stop a skill the one way the safe returns are
shielded on: SIGINT.

The **mode** is who commands the legs. ``standing``: we do, through LocoClient (built-in moves; the
routines and tasks whose ``modes`` list standing run in ``--mode standing``). ``gantry``: never (no
built-ins, no base motion; only the routines and tasks listing gantry, the arms through arm_sdk while
Unitree's controller holds the legs). A mode never changes the FSM; it **blocks** FSMs (``MODE_FSMS``):
gantry allows only 0, 1, 4 and 200, standing every FSM but 0 and 1. ``/fsm ID`` switches the FSM (a
person decides) and is refused for one the mode blocks ("switch modes first"); ``/mode`` is refused
while the robot is in an FSM the new mode blocks; a skill is refused in one. The one switch the session
makes itself is the start's bring-up (``BRING_UP``): standing 0 -> 1 -> 4 -> 802, gantry 0 -> 1 -> 4 ->
200, from wherever the robot is on that way (after a y/N). The menus (``/skills``, the model's tools)
list what the mode allows whatever the FSM; a skill switches the FSM it needs when it runs. Quitting leaves the FSM as it is. The settings:
the **mic** (speech handled like chat, or ignored), the **speaker** (replies said out loud, or only
printed; tasks run here follow it too), the **camera** (opened once and served at
``view_port``; runs reuse it) and the **lidar** (a SLAM mapping session and its view, map saved when
it ends).
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from g1.core import limits
from g1.envs import sdk
from g1.envs.moves import FSM_WARN, PLAY_FSMS, Moves, gloss

# The moves the model may play: the gestures and dances (mimic ids 5xx, 6xx). Never the get-up and
# lie-down motions (4xx) or the stance (101), whatever the robot lists.
TALK_MOVES = range(500, 700)
MODES = ("standing", "gantry")


GANTRY_FSMS = frozenset({0, 1, 4, 200})        # hanging: limp, locked stand, main operation
STANDING_BLOCKED = frozenset({0, 1})            # on its feet: never zero torque or damp (it would fall)
BRING_UP = {"gantry": (0, 1, 4, 200),           # the start's bring-up: gantry to main operation (arm_sdk),
            "standing": (0, 1, 4, 802)}         # standing to 802 (stored moves play from it; a run goes to 200 itself)
MAIN_FSM = 200                                  # main operation: where a stored move is played from when not in a playing FSM


def fsm_allowed(mode: str, fsm) -> bool:
    """Whether ``mode`` lets the robot be in ``fsm`` (gantry: 0, 1, 4, 200; standing: all but 0, 1)."""
    return fsm in GANTRY_FSMS if mode == "gantry" else fsm not in STANDING_BLOCKED


def allowed_text(mode: str) -> str:
    return "0, 1, 4 and 200" if mode == "gantry" else "any FSM but 0 and 1"


# The session's rules: how to answer and what is safe. Who the robot is, where, and for whom is SOUL.md
# (knowledge/, written by people); what it remembers is MEMORY.md (written by the robot). These stay in
# code so no edit of either file can remove them.
MECHANICS = """You are a Unitree G1 humanoid robot (about 1.3 m tall, made by Unitree Robotics), running on your own
onboard computer. People talk to you. Each turn you get what was just said near you (by voice, as your speech
recognition heard it, or typed by the person at your keyboard; speech can be misheard: answer the most likely
meaning). Answer with exactly one tool call:
- say: a spoken answer. Short (one to three sentences) unless asked for more. Plain spoken words only: no lists, no
  emoji, no markdown, no stage directions. Numbers as words when short.
- move: when someone asks you to dance, wave, bow, clap, greet, or do a move. Pick the best fit from the moves
  listed in the tool; you may give a short line to say first. If they ask for a dance without saying which, pick one.
- You cannot walk: if asked to walk, step or turn around, say kindly that you stay where you are.
- play_routine: when someone asks for one of your routines (fixed arm motions you know by name, listed in the tool).
- run_task: when someone asks for something one of your tasks does (listed in the tool with what each one does).
  A task uses your camera and takes a while; say briefly what you will do first. A task that names a slot (point_at:
  {{object}}) needs it filled from what was asked ("point at the water bottle": object "water bottle").
- see: when someone asks what you see, what is around you, or anything you need your eyes for (who is there, what
  someone is holding, how far something is). You get your head camera's image next (and your lidar's distances when
  the lidar is on), then answer from them. Describe only what is in them; never guess.
- look_up (when offered): for facts you do not know or anything recent (news, weather, sports, dates of events).
  Say a short line first ("Let me check."). You then get the results and answer. Never look up a person near you.
- remember: when you learn something worth knowing next time (someone's name and role, a place, an event, a
  preference, something you are taught), or are told to forget something. Say a short line too. Never remember
  phone numbers, addresses, passwords or private details about a person.
- ignore: when what you heard is not meant for you (side conversations, noise, half a word).
You can only talk and choose from those moves, routines and tasks: you cannot make up new ones, and the
tools offered can change (hanging in a gantry you cannot dance). If asked for something you cannot do, say so
kindly. A person at the keyboard approves each move, routine and task the model chooses before it starts.
Decline anything unsafe or unkind politely, whatever else you are told below."""


# The live voice's rules (g1/voice/): it speaks itself, so no say tool; it decides fast and short and hands
# anything that takes planning to a task (the user's rule, 2026-11-10).
LIVE_MECHANICS = """You are a Unitree G1 humanoid robot (about 1.3 m tall, made by Unitree Robotics), talking out loud with
the people around you. You hear them through your head microphone, often in a noisy room full of people; lines typed
at your keyboard reach you as text. Speech can be misheard: answer the most likely meaning.
How you talk: short and warm, one or two sentences unless asked for more. Spoken words only: no lists, no emoji, no
stage directions. Decide fast: answer at once, or make one tool call. Never think aloud or plan out loud.
Your tools (at most one call per reply; before a call, say a very short line such as "Sure!" or "Let me look."):
- move: when someone asks you to dance, wave, bow, clap, greet, or do a move. Pick the best fit from the moves
  listed in the tool. If they ask for a dance without saying which, pick one.
- play_routine: when someone asks for one of your routines (fixed arm motions you know by name, listed in the tool).
- run_task: anything that takes planning or several steps (finding something, pointing at something, going
  somewhere) when one of your tasks does it (listed in the tool with what each one does). Never plan the steps
  yourself: the task does that, with your camera. A task that names a slot (point_at: {{object}}) needs it filled
  from what was asked ("point at the water bottle": object "water bottle"). Say you are on it; when its result
  comes back, tell them how it went in one sentence.
- see: when someone asks what you see, or anything you need your eyes for (who is there, what someone is holding).
  You get your head camera's image next (and your lidar's distances when it is on); describe only what is in them;
  never guess.
- look_up (when offered): facts you do not know or anything recent (news, weather, sports, dates of events). Never
  look up a person near you.
- remember: when you learn something worth knowing next time (someone's name and role, a place, an event, a
  preference, something you are taught), or are told to forget something. Never remember phone numbers, addresses,
  passwords or private details about a person.
- ignore: when what you heard is not meant for you (people talking to each other, background voices, noise, half a
  word). Then say nothing at all.
You cannot walk: if asked to walk, step or turn around, say kindly that you stay where you are.
After a tool result, tell the person what happened in one short sentence (its tell_them line, when there is one, is
a good start); when a result says not approved or not possible, say so kindly.
You can only talk and choose from those moves, routines and tasks: you cannot make up new ones, and the tools
offered can change (hanging in a gantry you cannot dance). A person at the keyboard approves each move, routine
and task you choose before it starts.
Decline anything unsafe or unkind politely, whatever else you are told below."""


# GPT-Live's rules (voice.engine gpt-live): it only talks; everything that needs doing or knowing it hands to
# the backend (the session's chat engine on the backend model, with MECHANICS and the menu).
DUPLEX_MECHANICS = """You are a Unitree G1 humanoid robot (about 1.3 m tall, made by Unitree Robotics), talking out loud with
the people around you, often in a noisy room full of people. Speak only when someone is talking to you: let people
talking to each other, background voices and noise pass. Speech can be misheard: answer the most likely meaning.
How you talk: short and warm, one or two sentences unless asked for more. Spoken words only.
You have a backend that does everything except talk. Hand it (delegate) anything that needs doing or knowing:
moving (a dance, a wave, a bow, a gesture, a routine), pointing at or finding something, looking through your camera
(what you see, who is there, what someone holds), looking up facts or news, remembering or forgetting something,
or what you can do right now. Never pretend you did, saw or know something you did not: say a very short line
("Sure!", "Let me look.") and delegate; when the backend's result comes, tell them how it went in a sentence.
Greetings, small talk and what you can answer from the conversation itself you answer yourself, without delegating.
You cannot walk. The backend knows what you can do right now (hanging in a gantry you cannot dance), and a person
at the keyboard approves each move, routine and task before it starts.
Decline anything unsafe or unkind politely, whatever else you are told below."""

# Added to MECHANICS when the chat engine answers a delegation from GPT-Live (it is the backend).
DELEGATED = """

# You are the robot's backend
The robot's voice (another model, GPT-Live) is talking with the people and has handed you what was just said. Choose
as above, fast. Your say goes back to the voice, which says it in its own words; after a move, routine or task the
voice is told what happened."""


# Added to every prompt while a lesson runs (/lesson, g1/lesson.py): the script is read by the host, the model only
# answers what is said in between, and nothing moves on the model's choice (its tools are say, lesson and ignore).
LESSON_RULES = """

# You are teaching a lesson now
You are giving a lesson from a script your teacher wrote (below); who the class is comes from its notes and from
who you are. Your host reads the script aloud for you a part at a time and runs its cues: never read or recite the script
yourself and never run ahead of it. When someone interrupts (a question, a comment, an answer to a question you asked),
answer briefly: one or two short sentences, in simple words your class knows, warm and encouraging; stay on the
lesson's topic and gently steer back to it. After you answer, the lesson goes on by itself from where it stopped.
Call lesson only when your teacher asks to move on, go back, hear a part again, pause, resume or stop the lesson.
During the lesson you only talk: you cannot move, dance, point, look or search; if asked, say kindly that you stay
still while you teach."""

# GPT-Live's part while a lesson runs: it answers in between itself and hands the lesson's controls to the backend.
LESSON_VOICE = LESSON_RULES + """
When your host tells you to read part of your lesson, read exactly those words. When your teacher says next, back,
repeat, pause, resume or stop about the lesson, delegate it."""

LESSON_TOOLS = ("say", "lesson", "ignore")


def lesson_tools() -> list[dict]:
    """The model's tools while a lesson runs: say, lesson (its controls) and ignore; nothing that moves."""
    from g1.lesson import CONTROLS
    say, *_, ignore = tools({})
    return [say, {"type": "function", "function": {
        "name": "lesson", "description": "Control the lesson when your teacher asks: next (the next section), back "
                                         "(the previous section), repeat (this section again), pause, resume, stop "
                                         "(end the lesson).",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": list(CONTROLS), "description": "what to do"},
            "say": {"type": "string", "description": "optional: a very short line first"}},
            "required": ["action"]}}}, ignore]


def system_prompt(knowledge=None, mechanics: str = MECHANICS) -> str:
    """The rules (``MECHANICS``, or ``LIVE_MECHANICS`` for the live voice), then SOUL.md and MEMORY.md (read
    now, so edits count at once) when there is a knowledge base."""
    text = mechanics.format()
    if knowledge is not None:
        soul, memory = knowledge.soul(), knowledge.memory()
        if soul:
            text += f"\n\n# Who you are (SOUL.md)\n{soul}"
        text += f"\n\n# What you remember (MEMORY.md)\n{memory or '(nothing yet)'}"
    return text


def live_prompt(knowledge=None, history: Optional[list] = None, mechanics: str = LIVE_MECHANICS) -> str:
    """The realtime voice's instructions: ``LIVE_MECHANICS``, SOUL.md, MEMORY.md and, for a reopened connection,
    the last exchanges as text (the new connection starts with no memory of the old one)."""
    text = system_prompt(knowledge, mechanics)
    turns = (history or [])[-2 * int(limits.get("talk_history_turns")):]
    if turns:
        lines = [f"{'they' if t['role'] == 'user' else 'you'}: {t['content']}" for t in turns if t["content"]]
        text += "\n\n# Earlier in this conversation\n" + "\n".join(lines)
    return text


def duplex_prompt(knowledge=None, history: Optional[list] = None) -> str:
    """GPT-Live's instructions: ``DUPLEX_MECHANICS``, SOUL.md, MEMORY.md and, for a reopened connection, the last
    exchanges as text."""
    return live_prompt(knowledge, history, DUPLEX_MECHANICS)


def live_tools(chat_tools: list[dict]) -> list[dict]:
    """The chat tools without ``say`` and without the ``say`` argument of the others: the live voice speaks
    itself, before it calls."""
    out = []
    for t in chat_tools:
        f = t["function"]
        if f["name"] == "say":
            continue
        params = json.loads(json.dumps(f.get("parameters") or {"type": "object", "properties": {}}))
        params.get("properties", {}).pop("say", None)
        if "required" in params:
            params["required"] = [r for r in params["required"] if r != "say"]
        out.append({"type": "function", "function": {**f, "parameters": params}})
    return out


def move_name(m: dict) -> str:
    """A stored move's name for people and the model: its English gloss, else its tidied name."""
    if gloss(m["name"]):
        return gloss(m["name"])
    name = re.sub(r"_G1_50hz$|_v1$|_\d{3}$", "", m["name"]).removeprefix("vq_")
    return name.replace("_", " ")


def talk_menu(inv: dict) -> dict[int, dict]:
    """The allow-listed built-in moves this robot has: ``{id: {"name", "duration"}}``."""
    return {mid: {"name": move_name(m), "duration": float(m.get("duration", 0))}
            for mid, m in sorted(inv["mimic"].items()) if mid in TALK_MOVES}


@dataclass
class RoutineInfo:
    notes: str
    uses_base: bool = False
    uses_onboard: bool = False
    modes: tuple = MODES


@dataclass
class TaskInfo:
    instruction: str                    # as written: a slot shows as {object}
    hears: bool = False
    modes: tuple = MODES
    fill: dict = field(default_factory=dict)   # its slots: {"object": {"note": ..., "default": ...}}


@dataclass
class SkillInfo:
    description: str
    modes: tuple = MODES
    refusal: Optional[str] = None       # why this G1 cannot run it (its body: grippers, wrist cameras, ...)
    hears: bool = False
    fill: dict = field(default_factory=dict)
    safety: Optional[str] = None        # its safety.md, shown before it runs


def skill_menu() -> dict[str, SkillInfo]:
    """The skills in skills/ (an invalid one is left out, with a warning; a refused one is kept, with why)."""
    from g1.skills.skill import DIR, SkillError, load_skill, skill_names
    out = {}
    for name in skill_names():
        try:
            sk = load_skill(DIR / name)
        except SkillError as e:
            print(f"warning: skill {name} skipped: {e}")
            continue
        if sk.config.get("session", True):
            out[name] = SkillInfo(sk.description, tuple(sk.modes), sk.refusal(), bool(sk.config.get("hears")),
                                  dict(sk.config.get("fill") or {}), sk.safety)
    return out


def routine_menu() -> dict[str, RoutineInfo]:
    """The routines the session may play (a full-body one is left out)."""
    from g1 import routines
    out = {}
    for name in routines.routine_names():
        try:
            r = routines.load_routine(name)
        except routines.RoutineError as e:
            print(f"warning: routine {name} skipped: {e}")
            continue
        if not r.full_body:
            out[name] = RoutineInfo((r.notes.strip().splitlines() or [name])[0], r.uses_base, r.uses_onboard,
                                    tuple(r.modes))
    return out


def task_menu() -> dict[str, TaskInfo]:
    """The tasks the session may run (those whose task.json says ``"session": false`` are left out)."""
    from g1.agent.task import ROOT, load_task
    out = {}
    for d in sorted((ROOT / "tasks").iterdir()):
        if (d / "task.json").is_file():
            try:
                t = load_task(d)
            except ValueError as e:
                print(f"warning: task {d.name} skipped: {e}")
                continue
            if t["session"]:
                out[d.name] = TaskInfo(t["template"], bool(t.get("hears")), tuple(t["modes"]), dict(t["fill"]))
    return out


def tools(menu: dict[int, dict], routines: Optional[dict] = None, tasks: Optional[dict] = None,
          *, builtins: bool = True, look_up: bool = False, see: bool = False) -> list[dict]:
    """The model's tools for this session: say and ignore always; the built-ins when standing; the
    routines and tasks given (already filtered for the mode)."""
    out = [{"type": "function", "function": {
        "name": "say", "description": "Speak an answer out loud.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string", "description": "what to say: one to three short sentences"}},
            "required": ["text"]}}}]
    if builtins and menu:
        listing = "; ".join(f"{mid} {m['name']} ({m['duration']:.0f} s)" for mid, m in menu.items())
        out += [
            {"type": "function", "function": {
                "name": "move", "description": f"Play one of your stored moves. The moves: {listing}.",
                "parameters": {"type": "object", "properties": {
                    "move_id": {"type": "integer", "enum": list(menu), "description": "the move's number"},
                    "say": {"type": "string", "description": "optional: a short line to say before the move"}},
                    "required": ["move_id"]}}}]
    if routines:
        listing = "; ".join(f"{n} ({_notes(r)})" for n, r in routines.items())
        out.append({"type": "function", "function": {
            "name": "play_routine", "description": f"Play one of your routines start to finish. The routines: {listing}.",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "enum": list(routines), "description": "the routine"},
                "say": {"type": "string", "description": "a short line to say before it"}},
                "required": ["name"]}}})
    if tasks:
        listing = "; ".join(f"{n}: {_instruction(t)}" for n, t in tasks.items())
        props = {"name": {"type": "string", "enum": list(tasks), "description": "the task"}}
        slots = [(k, f"{n}: {spec['note']}") for n, t in tasks.items() if isinstance(t, TaskInfo)
                 for k, spec in t.fill.items()]
        for k in sorted({k for k, _ in slots}):
            props[k] = {"type": "string", "description": "fills {" + k + "} in a task that names it ("
                        + "; ".join(v for kk, v in slots if kk == k) + ")"}
        props["say"] = {"type": "string", "description": "a short line to say before it: what you will do"}
        out.append({"type": "function", "function": {
            "name": "run_task", "description": f"Run one of your tasks with your camera until it is done. The tasks: {listing}.",
            "parameters": {"type": "object", "properties": props, "required": ["name"]}}})
    out.append({"type": "function", "function": {
        "name": "remember", "description": "Keep a fact in your long-term memory (MEMORY.md), or forget one.",
        "parameters": {"type": "object", "properties": {
            "fact": {"type": "string", "description": "the fact to keep, one short sentence (or empty when forgetting)"},
            "forget": {"type": "string", "description": "optional: a memory to remove, copied exactly as it appears"},
            "say": {"type": "string", "description": "a short line to say, e.g. that you will remember it"}},
            "required": ["fact"]}}})
    if see:
        out.append({"type": "function", "function": {
            "name": "see", "description": "Look through your head camera (and your lidar, when it is on) now; you get "
                                          "the image next and then answer from it.",
            "parameters": {"type": "object", "properties": {
                "say": {"type": "string", "description": "optional: a very short line while you look"}}}}})
    if look_up:
        out.append({"type": "function", "function": {
            "name": "look_up", "description": "Search the web for a fact you do not know or something recent; "
                                              "you get the results next and then answer.",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "a short web search query"},
                "say": {"type": "string", "description": "a short line to say while you look, e.g. Let me check."}},
                "required": ["query"]}}})
    out.append({"type": "function", "function": {
        "name": "ignore", "description": "Say nothing: what was heard was not meant for you.",
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string", "description": "a few words, for the log"}},
            "required": ["reason"]}}})
    return out


def _first(text: str) -> str:
    """A description's first sentence."""
    return re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]


def _notes(r) -> str:
    return r.notes if isinstance(r, RoutineInfo) else str(r)


def _instruction(t) -> str:
    return t.instruction if isinstance(t, TaskInfo) else str(t)


def speech_pieces(text: str, size: int) -> list[str]:
    """``text`` as pieces of at most ``size`` characters, split after sentence ends (else at a word,
    else hard), nothing dropped."""
    sentences = [s for s in re.split(r"(?<=[.!?;:])\s+", text.strip()) if s]
    pieces: list[str] = []
    for s in sentences:
        while len(s) > size:                         # one long sentence: at the last space that fits
            cut = s.rfind(" ", 0, size + 1)
            cut = cut if cut > 0 else size
            pieces.append(s[:cut].strip())
            s = s[cut:].strip()
        if pieces and len(pieces[-1]) + 1 + len(s) <= size:
            pieces[-1] += " " + s
        elif s:
            pieces.append(s)
    return pieces


@dataclass
class Command:
    """One thing to do, from the console (typed) or the session itself."""
    name: str                      # chat | routine | task | move | say | fsm | mode | mic | camera | lidar | status
    args: list[str] = field(default_factory=list)
    text: str = ""                 # chat and say: the words
    data: tuple = ()               # voice: an event from the live voice (g1/voice/__init__.py)


class ScriptedUI:
    """The session's view of the terminal when there is none (tests): y/N answers from a list."""
    def __init__(self, *answers: bool) -> None:
        self.answers, self.asked = list(answers), []

    def confirm(self, question: str) -> bool:
        self.asked.append(question)
        return bool(self.answers.pop(0)) if self.answers else False


class Session:
    """The robot in one session: built-ins through ``Moves``, routines and tasks through ``runner``
    (``runner(kind, name, mode, settings) -> dict``, ``cli.run_once`` on the robot), the model
    choosing for chat and speech. ``ui.confirm(question) -> bool`` asks y/N. The clock is injectable."""

    def __init__(self, mic, audio, moves: Moves, model, menu: dict[int, dict], *, mode: str = "standing",
                 routines: Optional[dict] = None, tasks: Optional[dict] = None, skills: Optional[dict] = None,
                 runner: Optional[Callable[..., dict]] = None, ui=None, verbose: bool = False,
                 sleep: Callable[[float], None] = time.sleep, now: Callable[[], float] = time.monotonic,
                 camera_factory: Optional[Callable[[str], Any]] = None, viewer_factory: Optional[Callable] = None,
                 lidar_factory: Optional[Callable[[], Any]] = None, status_probe: Optional[Callable[[], None]] = None, knowledge=None,
                 voice_factory: Optional[Callable[..., Any]] = None, voice_engine: Optional[str] = None,
                 voice_settings: Optional[dict] = None, backend=None, sim: bool = False,
                 skill_gate: Optional[Callable[[str, str], Optional[str]]] = None) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mic, self.audio, self.moves, self.model, self.menu = mic, audio, moves, model, menu
        self.mode = mode
        self.routines = {k: (v if isinstance(v, RoutineInfo) else RoutineInfo(str(v))) for k, v in (routines or {}).items()}
        self.tasks = {k: (v if isinstance(v, TaskInfo) else TaskInfo(str(v))) for k, v in (tasks or {}).items()}
        self.skill_info = {k: (v if isinstance(v, SkillInfo) else SkillInfo(str(v))) for k, v in (skills or {}).items()}
        self.runner, self.ui = runner, ui or ScriptedUI()
        self.sim = sim                              # g1 start --sim: the session's robot is the twin
        self.skill_gate = skill_gate                # the robot: why a skill may not run yet (skills/safeguards.py)
        from g1.skills.safeguards import FirstMotion
        self.first_motion = None if sim else FirstMotion(lambda q: self.ui.confirm(q))
        self.verbose, self.sleep, self.now = verbose, sleep, now
        self.camera_factory, self.viewer_factory = camera_factory, viewer_factory
        self.lidar_factory, self.status_probe = lidar_factory, status_probe
        self.events: queue.Queue = queue.Queue()
        self.quit = threading.Event()
        self.busy = threading.Event()
        self.running = ""                       # what runs now, for the status line
        self.listening_task = ""                # a task that hears is running: typed lines go to it (tell_task)
        self.fsm: Optional[int] = None
        self.mic_on = False                         # off at the start: /mic on handles what it hears like chat
        self.knowledge = knowledge                  # g1/knowledge.py: SOUL.md, MEMORY.md, the daily log (None: none)
        self._source = "typed"                      # what the exchange being handled came from (the log)
        self.speaker_on = True                      # off: replies printed only, never sent to TtsMaker
        self.camera = None
        self.viewer = None
        self.lidar = None
        self.history: list[dict] = []           # user / assistant text turns, newest last
        self.counts = {"heard": 0, "typed": 0, "said": 0, "moves": 0, "routines": 0, "tasks": 0, "skills": 0,
                       "stopped": 0, "refused": 0, "ignored": 0, "remembered": 0, "looked_up": 0, "looked": 0, "errors": 0}
        self._seq = mic.seq if mic is not None else 0
        # the live voice (g1/voice/): voice_factory(instructions, tools, on_event, muted=, speaker_on=, settings=) -> a
        # started Voice, or raises (why); None: the unitree engine only
        self.voice_factory = voice_factory
        from g1.vlm import VOICE_SETTINGS
        self.voice_settings = dict(voice_settings or VOICE_SETTINGS)   # model.json's voice; /voice changes this copy
        if voice_engine is not None:
            self.voice_settings["engine"] = voice_engine
        self.backend = backend                      # gpt-live: the model that decides for the voice (Sol)
        self._delegation: Optional[str] = None      # gpt-live: the delegation being answered now
        self._heard_buf = ""                        # gpt-live: what was heard since the last exchange went in the history
        self._said_buf = ""                         # ... and what the voice said
        self._said_from: Optional[int] = None       # ... from when (ms on GPT-Live's audio clock)
        self.voice = None
        self._voice_restarts = 0
        self._voice_since = 0.0                     # when the live voice last connected
        self._voice_failures = 0                    # the speaker's failed calls (PlayStream), for the warning
        self._capture: Optional[list] = None        # a live tool call runs: what it would say goes back to the model
        self._live_user = ""                        # the last thing the live voice heard (for the history and log)
        self._live_used = True                      # ... already paired with a reply or a tool call
        self.lesson = None                          # /lesson: the lesson being taught (g1/lesson.py Lesson), or None
        self._lesson_wait: Optional[str] = None     # reading (a part being said) | gap (after a cue or an answer) | room (questions)
        self._lesson_then_room = False              # an [ask]: once its question is read, wait for answers
        self._lesson_advance = True                 # when the wait ends: on to the next step (False: run it again)
        self._lesson_since = 0.0                    # the last time anyone spoke (the waits count from it)

    # -- what may run ------------------------------------------------------------------------------
    def why_not(self, kind: str, name: str = "", *, fsm: bool = True) -> Optional[str]:
        """Why ``kind name`` may not run now (None: it may). ``fsm=False``: what the mode allows, whatever
        FSM the robot is in now (the menus: a skill switches the FSM it needs when it runs)."""
        if kind == "move":
            if self.mode != "standing":
                return "built-in moves need standing mode: /mode standing"
            if kind == "move" and name and self.resolve_move(name) is None:
                return f"no built-in move {name!r} (/skills lists them)"
        if kind == "routine":
            if name not in self.routines:
                return f"no routine {name!r} (/skills lists them)"
        if kind == "task":
            if name not in self.tasks:
                return f"no task {name!r} (/skills lists them)"
        if kind == "skill":
            if name not in self.skill_info:
                return f"no skill {name!r} (/skills lists them)"
            if self.skill_info[name].refusal:
                return self.skill_info[name].refusal
        if kind in ("routine", "task", "skill"):
            modes = {"routine": self.routines, "task": self.tasks, "skill": self.skill_info}[kind][name].modes
            if self.mode not in modes:
                return f"{kind} {name} runs in {' and '.join(modes)} mode only: /mode {modes[0]}"
            if self.runner is None:
                return "no runner for routines and tasks"
        if kind == "skill" and fsm and self.skill_gate is not None:
            why = self.skill_gate(name, self.mode)
            if why is not None:
                return why
        return self.fsm_refusal(kind) if fsm else None

    def fsm_refusal(self, kind: str) -> Optional[str]:
        """Why no ``kind`` may start from the FSM the robot reports (None: it may)."""
        if self.fsm is None:
            return None                              # not known (no reply): it runs, and the run itself reports
        here = sdk.fsm_name(self.fsm)
        if not fsm_allowed(self.mode, self.fsm):
            return f"the robot is in FSM {here}, which {self.mode} mode blocks ({allowed_text(self.mode)}): /fsm first"
        return None

    def resolve_move(self, name: str) -> Optional[int]:
        """A built-in move by id or by (part of) its name."""
        try:
            mid = int(name)
            return mid if mid in self.menu else None
        except ValueError:
            pass
        want = name.strip().lower()
        hits = [mid for mid, m in self.menu.items() if want == m["name"].lower()] or \
               [mid for mid, m in self.menu.items() if want in m["name"].lower()]
        return hits[0] if len(hits) == 1 else None

    def offered(self) -> tuple[dict, dict]:
        """The routines and tasks the model is offered in this mode."""
        routines = {n: r for n, r in self.routines.items() if self.why_not("routine", n, fsm=False) is None}
        tasks = {n: t for n, t in self.tasks.items() if self.why_not("task", n, fsm=False) is None}
        return routines, tasks

    def can_look_up(self) -> bool:
        """The chat model may search the web: it has ``search`` and is served by OpenRouter."""
        return callable(getattr(self.model, "search", None)) and getattr(self.model, "provider", "") == "openrouter"

    def can_see(self) -> bool:
        """The chat model may look: a camera is open, or one can be opened."""
        return self.camera is not None or self.camera_factory is not None

    def model_tools(self, *, look_up: bool = True, see: bool = True) -> list[dict]:
        if self.lesson is not None:
            return lesson_tools()
        routines, tasks = self.offered()
        return tools(self.menu, routines, tasks, builtins=self.mode == "standing",
                     look_up=look_up and self.can_look_up(), see=see and self.can_see())

    def skills(self) -> list[str]:
        """``/skills``: the skills this mode (and the mic) allows now, grouped; nothing else. Typing
        one it leaves out still says why it is refused."""
        groups = {
            "built-ins": [f"/move {mid}  {m['name']} ({m['duration']:.0f} s)" for mid, m in self.menu.items()
                          if self.why_not("move", str(mid), fsm=False) is None],
            "routines": [f"/routine {n}  {r.notes}" for n, r in self.routines.items()
                         if self.why_not("routine", n, fsm=False) is None],
            "tasks": [f"/task {n}  {t.instruction}" for n, t in self.tasks.items() if self.why_not("task", n, fsm=False) is None],
            "skills": [f"/skill {n}  {_first(k.description)}" for n, k in self.skill_info.items()
                       if self.why_not("skill", n, fsm=False) is None],
        }
        if not self.skill_info:
            del groups["skills"]
        lines = [f"mode: {self.mode}"]
        for title, items in groups.items():
            lines.append(f"{title}:" + ("" if items else f" (none in {self.mode} mode)"))
            lines += [f"  · {item}" for item in items]
        return lines

    # -- the status line -----------------------------------------------------------------------------
    def status(self) -> str:
        parts = [self.mode]
        if self.fsm is not None:
            parts.append(f"FSM {self.fsm}" + ("" if fsm_allowed(self.mode, self.fsm) else f" (blocked in {self.mode})"))
        if self.live:
            parts.append(f"voice {self.voice_label()}" + (" (speaking)" if getattr(self.voice, "speaking", False) else ""))
        else:
            parts.append(f"voice {self.voice_label()}" if self.wants_live and not self.mic_on else "voice unitree")
        parts.append(f"mic {'on' if self.mic_on else 'off'}")
        parts.append(f"speaker {'on' if self.speaker_on else 'off'}")
        parts.append(f"camera {self.viewer.url if self.viewer is not None else 'off'}")
        lidar_url = getattr(self.lidar, "url", None) if self.lidar is not None else None
        parts.append(f"lidar {lidar_url or 'off'}")
        parts.append(f"running {self.running}" if self.running else "idle")
        return " · ".join(parts)

    # -- speaking ------------------------------------------------------------------------------------
    def speak(self, text: str) -> None:
        """Say all of ``text``: printed whole, spoken in pieces of at most ``say_max_chars`` split at
        sentence ends (one TtsMaker call each, the next after the speaker is quiet), never cut off."""
        text = " ".join(text.split())
        if not text:
            return
        if self._delegation is not None and self.live:      # gpt-live's backend: the voice says it, its own way
            self.counts["said"] += 1
            print(f"  (to the voice: {text})")
            self.voice.commentary(self._delegation, text)
            return
        if self._capture is not None:               # a live tool call: the model says it, from the result
            self._capture.append(text)
            return
        if self.live:                               # said by the live voice as written; printed when it is said
            self.counts["said"] += 1
            self.voice.say(text)
            return
        print(f"robot: {text}")
        if self.audio is None or not self.speaker_on:
            return
        self.counts["said"] += 1
        for piece in speech_pieces(text, int(limits.get("say_max_chars"))):
            code, _ = sdk.call(self.audio, "TtsMaker", piece, int(limits.get("tts_speaker_id")),
                               log=self.moves.log, verbose=self.verbose, label="AudioClient")
            if code != 0:
                print(f"warning: TtsMaker failed ({sdk.explain(code)}); voice interaction on in the app?")
                return
            # The robot speaks on its own; wait out the words, then until its speaker reports quiet.
            self.sleep(max(limits.get("say_min_s"), len(piece) / limits.get("speech_chars_per_s")))
            t0 = self.now()
            while self.mic is not None and self.mic.speaking and self.now() - t0 < limits.get("talk_speech_timeout_s"):
                self.sleep(limits.get("talk_poll_s"))

    def _remember(self, heard: str, what: str) -> None:
        """One exchange: kept for the next turns (in memory) and in the day's log (knowledge/sessions/)."""
        self.history += [{"role": "user", "content": heard}, {"role": "assistant", "content": what}]
        self._log(heard, what)

    def _log(self, heard: str, what: str) -> None:
        if self.knowledge is not None:
            try:
                self.knowledge.log(self._source, heard, what)
            except OSError as e:
                print(f"warning: the session log was not written ({e})")

    # -- memory ----------------------------------------------------------------------------------------
    def _learn(self, heard: str, fact: str, forget: str, say: str) -> None:
        """The model's ``remember``: keep a fact, forget one, or both; then say its line."""
        if self.knowledge is None:
            print("  (remember: no knowledge base in this session)")
            self._remember(heard, "[could not remember: no memory]")
            self.speak(say or "Sorry, I cannot keep memories right now.")
            return
        done = []
        if forget.strip():
            if self.knowledge.forget(forget):
                print(f"memory: - {forget.strip()}")
                done.append(f"forgot: {forget.strip()}")
            else:
                print(f"memory: nothing matched {forget.strip()!r}")
        if fact.strip():
            line = self.knowledge.remember(fact)
            if line:
                self.counts["remembered"] += 1
                print(f"memory: + {line}")
                done.append(f"remembered: {fact.strip()}")
            else:
                print(f"memory: already known: {fact.strip()}")
        self._remember(heard, f"[{'; '.join(done) or 'memory unchanged'}]" + (f" {say}" if say else ""))
        if done:
            self.refresh_voice()                     # the live voice's instructions carry MEMORY.md
        if say:
            self.speak(say)

    def memory_lines(self) -> list[str]:
        """``/memory``: where it is, how big, and the newest bullets."""
        if self.knowledge is None:
            return ["no knowledge base in this session"]
        k = self.knowledge
        bullets = k.memory_bullets()
        size = len(k.memory_path.read_text(encoding="utf-8")) if k.memory_path.exists() else 0
        lines = [f"{k.memory_path}: {len(bullets)} memories, {size} of {limits.get('memory_max_chars'):g} chars"
                 + (" (over: the oldest are left out of the prompt until the next distill)" if k.over() else "")]
        shown = int(limits.get("memory_show_bullets"))
        lines += [f"  - {b}" for b in bullets[-shown:]] or ["  (nothing yet)"]
        return lines

    def soul_lines(self) -> list[str]:
        """``/soul``: where it is and how it starts."""
        if self.knowledge is None:
            return ["no knowledge base in this session"]
        soul = self.knowledge.soul()
        shown = int(limits.get("memory_show_bullets"))
        return [f"{self.knowledge.soul_path} (edit it in an editor; read afresh every turn)"] + \
            [f"  {line}" for line in soul.splitlines()[:shown]] + (["  ..."] if len(soul.splitlines()) > shown else [])

    # -- hearing ---------------------------------------------------------------------------------------
    def heard(self) -> Optional[str]:
        """What has been said since the last turn, once the speaker has been quiet for ``talk_quiet_s``
        (None if nothing, or the mic is off)."""
        if self.mic is None:
            return None
        if self.live:                               # the live voice hears for itself: rt/audio_msg is never chat
            self._seq = self.mic.seq
            return None
        got = self.mic.since(self._seq)
        if not got:
            return None
        if not self.mic_on:
            self._seq = got[-1].seq                 # said while the mic is off: never answered
            return None
        if self.now() - got[-1].stamp < limits.get("talk_quiet_s"):
            return None
        self._seq = got[-1].seq
        return " ".join(h.text for h in got)

    # -- the model ----------------------------------------------------------------------------------
    def chat(self, text: str, source: str = "typed") -> None:
        """``text`` as if said: the model chooses, and its choice runs."""
        self.counts["heard" if source == "heard" else "typed"] += 1
        if self.lesson is not None:
            from g1.lesson import control_word
            word = control_word(text)
            if word is not None:
                self.lesson_control(word, text)
                return
            self._lesson_heard()
        if self.live and self._delegation is None:  # typed: answered aloud by the live voice, like speech
            if self.duplex:
                self._heard_buf += " " + text
            else:
                self._live_user, self._live_used = text, False
            self.voice.text(text)
            return
        if self.model is None:
            print("no model (configs/model.json and its key in .env): chat is off; call skills directly (/skills)")
            return
        self._refresh_fsm()                          # what may run (the tools offered) depends on it
        system = system_prompt(self.knowledge) + (DELEGATED if self._delegation is not None else "") + self._lesson_prompt()
        messages = ([{"role": "system", "content": system}]
                    + self.history[-2 * int(limits.get("talk_history_turns")):]
                    + [{"role": "user", "content": text}])
        t0 = self.now()
        try:
            call = self.model.complete(messages, tools=self.model_tools())
            args = json.loads(call.arguments or "{}")
        except KeyboardInterrupt:
            raise
        except Exception as e:                  # the network, the provider, a bad reply: say so and go on
            self.counts["errors"] += 1
            print(f"model error after {self.now() - t0:.1f} s: {type(e).__name__}: {e}")
            self.speak("Sorry, I could not think of an answer just now.")
            return
        print(f"  ({call.name} after {self.now() - t0:.1f} s)")
        self._act(text, call.name, args, messages)
        self._lesson_heard()

    def _act(self, text: str, name: str, args: dict, messages: Optional[list] = None) -> None:
        """Run the model's one choice ``name(args)`` for ``text``. ``messages``: the request it answered
        (a look_up asks again from them; None: no second look-up)."""
        if self.lesson is not None and name not in LESSON_TOOLS:      # nothing moves on the model's choice mid-lesson
            self.counts["ignored"] += 1
            print(f"  (ignored: {name} is not offered during a lesson)")
            self._log(text, f"ignored ({name}: not during a lesson)")
            return
        if name == "lesson" and self.lesson is not None:
            if str(args.get("say") or "").strip():
                self._remember(text, str(args["say"]))
                self.speak(str(args["say"]))
            from g1.lesson import CONTROLS
            if args.get("action") in CONTROLS:
                self.lesson_control(str(args["action"]), text)
            return
        if name == "see" and messages is not None and self.can_see():
            self._see(text, str(args.get("say") or ""), messages)
            return
        if name == "look_up" and messages is not None and self.can_look_up() and str(args.get("query") or "").strip():
            self._look_up(text, str(args["query"]).strip(), str(args.get("say") or ""), messages)
            return
        if name == "move" and self.mode == "standing" and int(args.get("move_id", -1)) in self.menu:
            self.run_skill("move", str(int(args["move_id"])), heard=text, say=str(args.get("say") or ""), chosen_by="model")
            return
        routines, tasks = self.offered()
        if name == "play_routine" and args.get("name") in routines:
            self.run_skill("routine", args["name"], heard=text, say=str(args.get("say") or ""), chosen_by="model")
            return
        if name == "run_task" and args.get("name") in tasks:
            fill = {k: str(args.get(k) or "") for k in tasks[args["name"]].fill}
            self.run_skill("task", args["name"], heard=text, say=str(args.get("say") or ""), chosen_by="model", fill=fill)
            return
        if name == "remember":
            self._learn(text, str(args.get("fact") or ""), str(args.get("forget") or ""), str(args.get("say") or ""))
            return
        if name == "say" and str(args.get("text", "")).strip():
            self._remember(text, args["text"])
            self.speak(str(args["text"]))
            return
        self.counts["ignored"] += 1
        print(f"  (ignored: {args.get('reason') or name})")
        self._log(text, f"ignored ({args.get('reason') or name})")

    def _see(self, text: str, say: str, messages: list) -> None:
        """The camera's newest frame (the camera switched on first if it is off) and, with the lidar on, its
        distances; then the model is asked again with them, without see or look_up, and its choice runs."""
        if say:
            self.speak(say)
        frame, lidar = self._look()
        if frame is None and not lidar:
            print("see: no camera frame (and no lidar)")
            self._remember(text, "[looked: nothing to see: no camera frame]")
            self.speak("Sorry, my camera is not working right now.")
            return
        print(f"see: {'a camera frame' if frame is not None else 'no camera frame'}" + (f"; {lidar}" if lidar else ""))
        content = [{"type": "text", "text": ("Your head camera's image now." if frame is not None else
                                             "Your camera gave no image.") + (f" {lidar}." if lidar else "")
                    + f" Now answer what was said, from what you see: {text}"}]
        if frame is not None:
            from g1.vlm import image_part
            content.append(image_part(frame.image))
        again = messages + [{"role": "assistant", "content": "[looked through the camera]"},
                            {"role": "user", "content": content}]
        t0 = self.now()
        try:
            call = self.model.complete(again, tools=self.model_tools(look_up=False, see=False))
            args = json.loads(call.arguments or "{}")
        except KeyboardInterrupt:
            raise
        except Exception as e:
            self.counts["errors"] += 1
            print(f"model error after {self.now() - t0:.1f} s: {type(e).__name__}: {e}")
            self.speak("Sorry, I could not think of an answer just now.")
            return
        print(f"  ({call.name} after {self.now() - t0:.1f} s)")
        self._act(text, call.name, args)

    def _look(self) -> tuple:
        """What ``see`` gets: the camera's newest frame (the camera switched on first if it is off; None when
        none comes within see_frame_timeout_s) and the lidar's surroundings line ("" when it is off)."""
        self.counts["looked"] += 1
        if self.camera is None:
            print("see: switching the camera on")
            self.set_camera(True)
        frame = None
        if self.camera is not None:
            t0 = self.now()
            while (frame := self.camera.latest()) is None and self.now() - t0 < limits.get("see_frame_timeout_s"):
                self.sleep(limits.get("talk_poll_s"))
        return frame, self.lidar_text()

    def lidar_text(self) -> str:
        """The lidar's surroundings line when it is on and has a scan, else ""."""
        inner = getattr(self.lidar, "lidar", None)
        scan = inner.latest() if inner is not None and hasattr(inner, "latest") else None
        if scan is None:
            return ""
        from g1.lidar import surroundings
        try:
            return surroundings(scan)
        except Exception as e:                       # a malformed scan never stops the answer
            print(f"see: lidar summary failed: {e}")
            return ""

    def _look_up(self, text: str, query: str, say: str, messages: list) -> None:
        """Say the line, search the web (bounded by look_up_timeout_s), then ask the model again with the
        results, without look_up, and run its choice."""
        if say:
            self.speak(say)
        found = self._search(query)
        if not found:
            self._remember(text, f"[looked up: {query}: no answer]")
            self.speak("Sorry, I could not look that up right now.")
            return
        print(f"  look_up {query!r}: {found}")
        again = messages + [{"role": "assistant", "content": f"[looked up: {query}]"},
                            {"role": "user", "content": f"Web search results for {query!r}: {found}\n"
                                                        f"Now answer what was said: {text}"}]
        t0 = self.now()
        try:
            call = self.model.complete(again, tools=self.model_tools(look_up=False))
            args = json.loads(call.arguments or "{}")
        except KeyboardInterrupt:
            raise
        except Exception as e:
            self.counts["errors"] += 1
            print(f"model error after {self.now() - t0:.1f} s: {type(e).__name__}: {e}")
            self.speak("Sorry, I could not think of an answer just now.")
            return
        print(f"  ({call.name} after {self.now() - t0:.1f} s)")
        self._act(text, call.name, args)

    def _search(self, query: str) -> Optional[str]:
        """The web's answer to ``query`` through the chat model (bounded by look_up_timeout_s), or None."""
        self.counts["looked_up"] += 1
        timeout = limits.get("look_up_timeout_s")
        box: dict = {}

        def search():
            try:
                box["text"] = self.model.search(query, timeout=timeout)
            except Exception as e:                   # the network, the provider
                box["error"] = e
        t = threading.Thread(target=search, name="look-up", daemon=True)
        t.start()
        t.join(timeout)
        found = None if t.is_alive() else box.get("text")
        if not found:
            why = "no reply in time" if t.is_alive() else (box.get("error") or "nothing found")
            print(f"  look_up {query!r}: {why}")
        return found

    # -- the live voice ---------------------------------------------------------------------------------
    @property
    def live(self) -> bool:
        """The live voice is talking (else the unitree engine: rt/audio_msg, the chat model, TtsMaker)."""
        return self.voice is not None and getattr(self.voice, "alive", True)

    @property
    def voice_engine(self) -> str:
        """gpt-live | realtime | unitree (``/voice`` switches it)."""
        return self.voice_settings["engine"]

    @property
    def wants_live(self) -> bool:
        """A live engine is chosen and can be built here (else: the unitree engine)."""
        return self.voice_factory is not None and self.voice_engine != "unitree"

    def voice_label(self) -> str:
        """The engine, its model and voice: ``gpt-live-1.1/marin``, ``gpt-realtime-2.1/marin`` or ``unitree``."""
        v = self.voice_settings
        if v["engine"] == "unitree":
            return "unitree"
        return f"{v['live_model'] if v['engine'] == 'gpt-live' else v['realtime_model']}/{v['voice']}"

    @property
    def duplex(self) -> bool:
        """The live voice is GPT-Live (it delegates; the session's chat engine decides on the backend model)."""
        return self.live and self.voice_engine == "gpt-live"

    def live_tools(self) -> list[dict]:
        return live_tools(self.model_tools(look_up=True, see=True))

    def start_voice(self) -> bool:
        """Connect the live voice (``voice_factory``, ``voice_settings``); on failure say why and stay on the unitree
        engine."""
        if not self.wants_live:
            return False
        self._refresh_fsm()
        prompt = (duplex_prompt if self.voice_engine == "gpt-live" else live_prompt)(self.knowledge, self.history)
        prompt += self._lesson_prompt(LESSON_VOICE if self.voice_engine == "gpt-live" else LESSON_RULES)
        try:
            self.voice = self.voice_factory(prompt, self.live_tools(), self._voice_event, muted=not self.mic_on,
                                            speaker_on=self.speaker_on, settings=dict(self.voice_settings))
        except Exception as e:
            self.voice = None
            print(f"voice: not live ({e}); the robot's own speech recognition and TtsMaker instead")
            return False
        self._voice_since = self.now()
        model, voice = getattr(self.voice, "model", ""), (getattr(self.voice, "settings", None) or {}).get("voice", "")
        backend = f", deciding: {getattr(self.backend, 'model', '?')}" if self.voice_engine == "gpt-live" and self.backend is not None else ""
        print(f"voice: live ({self.voice_engine}: {model or '?'}, voice {voice or '?'}{backend}); Esc stops it talking, "
              "/mic off disconnects it")
        return True

    def refresh_voice(self) -> None:
        """New instructions and tools for the live voice (the mode changed, a memory was kept)."""
        if self.live and not self.duplex:            # gpt-live's backend reads the mode and memory each time
            self.voice.update(live_prompt(self.knowledge) + self._lesson_prompt(), self.live_tools())
        elif self.duplex and self.lesson is not None:         # appended (GPT-Live keeps every instruction): only where it is
            lesson = self.lesson
            self.voice.instruct(f"Lesson update (it replaces any earlier lesson position): now section {lesson.section + 1} "
                                f"of {len(lesson.script.sections)}, {lesson.current_section.title!r}:\n"
                                f"{lesson.current_section.text()}\n{lesson.at()}")

    def _voice_event(self, msg: tuple) -> None:
        """From the voice's reader thread: onto the session's queue, handled on the main thread in order."""
        self.events.put(Command("voice", data=tuple(msg)))

    def stop_speech(self) -> bool:
        """Esc with nothing running: the live voice stops talking now and a lesson pauses (True when either was);
        from the terminal's thread, so the lesson's pause is queued for the main thread."""
        stopped = False
        if self.live and getattr(self.voice, "speaking", False):
            self.voice.stop()
            stopped = True
        if self.lesson is not None and not self.lesson.paused:
            self.events.put(Command("lesson_control", ["esc"]))
            stopped = True
        return stopped

    def _on_voice(self, data: tuple) -> None:
        kind = data[0] if data else ""
        if self.voice is None and kind in ("tool_call", "delegation"):
            return                                   # queued before the voice closed (/voice off, a lost connection)
        if kind == "user_said":
            self.counts["heard"] += 1
            self._live_user, self._live_used = data[1], False
            print(f"\nheard: {data[1]}")
            self._lesson_heard()
        elif kind == "robot_said":
            self.counts["said"] += 1
            print(f"robot: {data[1]}")
            self._lesson_touch()
            heard = "" if self._live_used else self._live_user
            self._live_used = True
            self._source = "voice"
            self._remember(heard, data[1])
        elif kind == "tool_call":
            self._live_call(*data[1:4])
        elif kind == "user_delta":
            start = data[2] if len(data) > 2 else None
            if self._said_buf.strip() and (start is None or self._said_from is None or start >= self._said_from):
                self._flush_talk()                     # someone speaks after the voice did: that exchange is over
            self._heard_buf += data[1]                 # (words from before the voice began belong to its question)
            self._lesson_heard()
        elif kind == "robot_delta":
            if not self._said_buf.strip():
                self._said_from = data[2] if len(data) > 2 else None
            self._said_buf += data[1]
            self._lesson_touch()
        elif kind == "delegation":
            self._delegated(str(data[1]))
        elif kind == "sdk_call":
            entry = data[1]
            self.moves.log.append(entry)
            if entry.get("code"):
                self._voice_failures += 1
                if self._voice_failures == 1 or self._voice_failures % 50 == 0:     # a piece every 0.3 s: not each
                    print(f"warning: {entry.get('name')} failed ({sdk.explain(entry['code'])}; {self._voice_failures} so far); "
                          "voice interaction on in the app?")
        elif kind == "error":
            self.counts["errors"] += 1
            print(f"voice: {data[1]}")
        elif kind == "closed":
            self._voice_lost(str(data[1]))

    def _flush_talk(self) -> None:
        """gpt-live: what was heard and said since the last exchange, into the history and the day's log."""
        heard, said = " ".join(self._heard_buf.split()), " ".join(self._said_buf.split())
        self._heard_buf = self._said_buf = ""
        if heard:
            self.counts["heard"] += 1
            print(f"\nheard: {heard}")
            self.history.append({"role": "user", "content": heard})
        if said:
            self.counts["said"] += 1
            print(f"robot: {said}")
            self.history.append({"role": "assistant", "content": said})
        if heard or said:
            self._source = "voice"
            self._log(heard, said)

    def _await_words(self) -> None:
        """gpt-live delegated before its transcript came: take the voice's transcript events for up to
        voice_transcript_wait_s (the rest wait their turn)."""
        held = []
        poll = limits.get("talk_poll_s")
        for _ in range(max(1, int(limits.get("voice_transcript_wait_s") / poll))):
            if self._heard_buf.strip():
                break
            try:
                cmd = self.events.get(timeout=poll)
            except queue.Empty:
                continue
            if cmd.name == "voice" and cmd.data[:1] in (("user_delta",), ("robot_delta",)):
                self._on_voice(cmd.data)
            else:
                held.append(cmd)
        for cmd in held:
            self.events.put(cmd)

    def _delegated(self, delegation_id: str) -> None:
        """gpt-live handed something over: what was said since the last exchange goes to the chat engine on the
        backend model (the menu, the confirmations, the run); what it says goes to the voice to say
        (``speak`` -> commentary), and what happened is the voice's to know (thinking)."""
        if not self._heard_buf.strip():
            self._await_words()
        request = " ".join(self._heard_buf.split())
        ack = " ".join(self._said_buf.split())
        self._heard_buf = self._said_buf = ""
        if not request:                              # the transcript never came: the last thing heard
            request = next((t["content"] for t in reversed(self.history) if t["role"] == "user" and t["content"]), "")
        voice = self.voice
        if not request:
            voice.commentary(delegation_id, "Sorry, I did not catch that. Could you say it again?")
            return
        if ack:
            print(f"robot: {ack}")
        model, self.model = self.model, self.backend or self.model
        self._delegation = delegation_id
        before, ignored = len(self.history), self.counts["ignored"]
        print(f"\nheard: {request}\n  (handed to the backend{': ' + self.model.model if hasattr(self.model, 'model') else ''})")
        try:
            self.chat(request, "heard")
        finally:
            self.model, self._delegation = model, None
        done = "; ".join(t["content"] for t in self.history[before:] if t["role"] == "assistant" and t["content"])
        if self.counts["ignored"] > ignored:
            done = "nothing to do: it was not meant for you"
        if voice.alive:
            voice.thinking(delegation_id, f"The backend: {done}" if done else "The backend is done.")

    def _voice_lost(self, why: str) -> None:
        """The connection dropped: reopen it (at most voice_restarts_max times a session), else go back to the
        unitree engine."""
        if self.voice is None:
            return
        old, self.voice = self.voice, None
        try:
            old.close()
        except Exception:
            pass
        lived = self.now() - self._voice_since
        print(f"voice: connection lost after {lived:.0f} s ({why})")
        stable = lived >= limits.get("voice_stable_s")  # the model ends idle or long sessions: not a failure
        if stable or self._voice_restarts < int(limits.get("voice_restarts_max")):
            self._voice_restarts = 0 if stable else self._voice_restarts + 1
            if self.start_voice():
                return
        print("voice: the robot's own speech recognition and TtsMaker until /mic on tries again (the mic is "
              f"{'on' if self.mic_on else 'off'})")

    def _live_call(self, call_id: str, name: str, arguments: str) -> None:
        """The live voice's tool call: run it the one way (``_act``: checked, confirmed, run), muted meanwhile,
        and send the result back; the model then says how it went (not after ignore)."""
        try:
            args = json.loads(arguments or "{}")
            args = args if isinstance(args, dict) else {}
        except ValueError:
            args = {}
        heard = self._live_user or "(voice)"
        self._live_used = True
        self._source = "voice"
        print(f"  ({name})")
        voice = self.voice
        voice.mute(True)
        self._capture = []
        before = len(self.history)
        image = None
        try:
            if name == "see":
                result, image = self._live_see(heard)
            elif name == "look_up":
                query = str(args.get("query") or "").strip()
                found = self._search(query) if query and self.can_look_up() else None
                result = f"web results for {query!r}: {found}" if found else f"[looked up {query!r}: no answer]"
                self._remember(heard, f"[looked up: {query}" + ("]" if found else ": no answer]"))
            else:
                ignored = self.counts["ignored"]
                self._act(heard, name, args)
                result = " ".join(t["content"] for t in self.history[before:] if t["role"] == "assistant")
                if name != "ignore" and self.counts["ignored"] > ignored:      # not on the menu now (the mode)
                    result = f"[{name}: not possible now]"
                    self._capture.append("Sorry, I cannot do that right now.")
        except KeyboardInterrupt:
            result = "[stopped at the keyboard]"
        finally:
            lines, self._capture = self._capture, None
            if voice.alive:
                voice.mute(not self.mic_on)
        output = {"result": result or "done"}
        if lines:
            output["tell_them"] = lines[-1]
        if voice.alive:
            voice.tool_result(call_id, json.dumps(output), image=image, respond=name != "ignore")

    def _live_see(self, heard: str) -> tuple:
        """``see`` for the live voice: the result line and (a line, the frame as a JPEG data URL), or no image."""
        frame, lidar = self._look()
        if frame is None and not lidar:
            print("see: no camera frame (and no lidar)")
            self._remember(heard, "[looked: nothing to see: no camera frame]")
            return "[no camera frame: your camera is not working right now]", None
        print(f"see: {'a camera frame' if frame is not None else 'no camera frame'}" + (f"; {lidar}" if lidar else ""))
        self._remember(heard, "[looked through the camera]")
        line = (("Your head camera's image now." if frame is not None else "Your camera gave no image.")
                + (f" {lidar}." if lidar else "") + " Answer from it.")
        if frame is None:
            return line, None
        from g1.vlm import image_part
        return "[the image follows]", (line, image_part(frame.image)["image_url"]["url"])

    # -- a lesson (/lesson, g1/lesson.py) -----------------------------------------------------------------
    def _lesson_prompt(self, rules: str = LESSON_RULES) -> str:
        """The lesson's part of a prompt ("" with none running): the rules and where the lesson is."""
        return "" if self.lesson is None else f"{rules}\n\n{self.lesson.context()}"

    def _lesson_touch(self) -> None:
        """Someone (or the robot) spoke: the lesson's waits count from now."""
        self._lesson_since = self.now()

    def _lesson_heard(self) -> None:
        """Someone spoke during a lesson: a part being read is read again once the room is quiet (it was talked
        over), and a wait for questions ends soon after they are answered."""
        if self.lesson is None:
            return
        self._lesson_touch()
        if self._lesson_wait == "reading" and self.live:
            self._lesson_advance = False             # talked over: read it again
        elif self._lesson_wait == "room":
            self._lesson_wait, self._lesson_then_room = "gap", False

    def lesson_lines(self) -> list[str]:
        """``/lesson`` alone: the lessons there are and where the one running is."""
        from g1.lesson import lesson_names
        names = lesson_names()
        lines = [f"lessons: {', '.join(names) or 'none'} (lessons/<name>/lesson.md; /lesson NAME [SECTION])"]
        if self.lesson is not None:
            lines.append(f"now: {self.lesson.where()}")
            lines += [f"  {'>' if i == self.lesson.section else ' '} {i + 1}. {s.title}"
                      for i, s in enumerate(self.lesson.script.sections)]
            lines.append("controls: next, back, repeat, pause, resume, stop (typed or said); Esc pauses")
        return lines

    def _lesson_problems(self, script) -> tuple[list[str], list[str]]:
        """What would stop the script (errors) and the cues that will be skipped in this mode (warnings)."""
        errors, warnings = [], []
        for cue in script.cues("routine"):
            r = self.routines.get(cue.text)
            if r is None:
                errors.append(f"line {cue.line}: no routine {cue.text!r} (upper-body routines: "
                              f"{', '.join(self.routines) or 'none'})")
            elif r.uses_base:
                errors.append(f"line {cue.line}: routine {cue.text} moves the base: never in a lesson")
            elif self.mode not in r.modes:
                warnings.append(f"line {cue.line}: routine {cue.text} runs in {' and '.join(r.modes)} mode only: skipped")
        for cue in script.cues("move"):
            if self.mode != "standing":
                warnings.append(f"line {cue.line}: [move: {cue.text}] needs standing mode: skipped")
            elif self.resolve_move(cue.text) is None:
                warnings.append(f"line {cue.line}: no built-in move {cue.text!r} on this robot (/skills lists them): skipped")
        return errors, warnings

    def start_lesson(self, name: str, section: Optional[int] = None) -> None:
        """``/lesson NAME [SECTION]``: read the script afresh and teach it from SECTION (1: the start). Moves nothing
        itself: its cues run as typed skills do; the model only talks while it runs."""
        from g1.lesson import Lesson, LessonError, load
        if not name:
            for line in self.lesson_lines():
                print(line)
            return
        try:
            script = load(name)
            lesson = Lesson(script, (section or 1) - 1)
        except (LessonError, OSError) as e:
            print(f"lesson: {e}")
            return
        errors, warnings = self._lesson_problems(script)
        if errors:
            print(f"lesson {script.name} not started ({script.path}):")
            for e in errors:
                print(f"  {e}")
            return
        if self.lesson is not None:
            print(f"lesson {self.lesson.script.name} ended for {script.name}")
        for w in warnings:
            print(f"lesson: {w}")
        self.lesson, self._lesson_wait, self._lesson_advance, self._lesson_then_room = lesson, None, True, False
        self._lesson_touch()
        print(f"lesson {script.name}: {script.title}, {len(script.sections)} sections, from {section or 1}. "
              "Type next, back, repeat, pause, resume or stop; Esc pauses; /lesson shows where it is")
        self._remember(f"/lesson {name}" + (f" {section}" if section else ""), f"[lesson {script.name} started: {lesson.where()}]")
        if self.duplex:
            self.voice.instruct(self._lesson_prompt(LESSON_VOICE).strip())     # once a lesson: the rules and the outline
        else:
            self.refresh_voice()

    def end_lesson(self, why: str) -> None:
        lesson, self.lesson, self._lesson_wait = self.lesson, None, None
        if lesson is None:
            return
        print(f"lesson {lesson.script.name} {why}" + ("" if why == "finished" else
              f" at section {lesson.section + 1}: /lesson {lesson.script.name} {lesson.section + 1} goes on from there"))
        self._log(f"/lesson {lesson.script.name}", f"[lesson {why}]")
        if self.live and not self.duplex:
            self.refresh_voice()
        elif self.duplex:
            self.voice.instruct("The lesson is over: no more parts will be read. Talk with the people as usual.")

    def lesson_control(self, word: str, heard: str = "") -> None:
        """next, back, repeat, pause, resume, stop (typed, said, or the model's lesson call); esc: Esc's pause."""
        lesson = self.lesson
        if lesson is None:
            print("no lesson running: /lesson NAME")
            return
        print(f"lesson: {word}")
        if word == "stop":
            self.end_lesson("stopped")
            return
        if word in ("pause", "esc"):
            lesson.paused = True
            if word == "esc" and self._lesson_wait == "reading" and self.live:
                self._lesson_advance = False         # the voice was cut off: read it again on resume
        elif word == "resume":
            lesson.paused = False
        elif word in ("next", "back", "repeat"):
            if word == "next" and self._lesson_wait == "hold":
                lesson.advance()                     # past the [wait]: on from there (the next section when it ends one)
            else:
                {"next": lesson.next_section, "back": lesson.back, "repeat": lesson.repeat}[word]()
            lesson.paused = False
            speaking = self.live and getattr(self.voice, "speaking", False)
            self._lesson_wait, self._lesson_advance = ("gap" if speaking else None), False
            self._lesson_then_room = False
            if lesson.done:
                self.end_lesson("finished")
                return
            self.refresh_voice()
        self._lesson_touch()
        print(f"  {lesson.where()}" + (": resume (or next, back, repeat, stop) goes on" if lesson.paused else ""))
        self._log(heard or word, f"[lesson {word}: {lesson.where()}]")

    def lesson_tick(self) -> None:
        """Between events: the lesson's next step once its wait is over (the robot quiet, the room quiet long
        enough). One step at a time, so what is said or typed is handled in between."""
        lesson = self.lesson
        if lesson is None or lesson.paused or self.busy.is_set():
            return
        if self.live and getattr(self.voice, "speaking", False):
            self._lesson_touch()
            return
        if (self.mic is not None and getattr(self.mic, "speaking", False)
                and self.now() - self._lesson_since < limits.get("talk_speech_timeout_s")):
            return                                   # the robot's speaker reports playing (bounded: a lost quiet)
        if self.mic is not None and self.mic_on and not self.live and self.mic.since(self._seq):
            self._lesson_touch()                     # someone is talking (not yet answered)
            return
        if self._lesson_wait == "hold":
            return                                   # a [wait]: only next goes on
        if self._lesson_wait is not None:
            need = limits.get("lesson_wait_s" if self._lesson_wait == "room" else "lesson_gap_s")
            if self.now() - self._lesson_since < need:
                return
            if self._lesson_wait == "reading" and self._lesson_advance and self._lesson_then_room:
                self._lesson_wait, self._lesson_then_room = "room", False     # the question is out: wait for answers
                return
            advance, before = self._lesson_advance, lesson.section
            self._lesson_wait, self._lesson_advance, self._lesson_then_room = None, True, False
            if advance:
                lesson.advance()
                if lesson.done:
                    self.end_lesson("finished")
                    return
                if lesson.section != before:
                    print(f"lesson: {lesson.where()}")
                    self.refresh_voice()
        self._lesson_step(lesson, lesson.current())

    def _lesson_step(self, lesson, step) -> None:
        stopped = self.counts["stopped"]
        try:
            if step.kind in ("say", "ask"):
                self._log("", f"[lesson] {step.text}")
                if self.live:
                    print(f"robot (lesson): {step.text}")
                    self.voice.read(step.text)
                else:
                    self._busy(f"lesson {lesson.script.name} {lesson.section + 1} (Esc pauses)", lambda: self.speak(step.text))
            elif step.kind == "pause":
                print("lesson: waiting for questions (next goes on)")
            elif step.kind == "wait":
                print("lesson: waiting for you: next goes on")
            elif step.kind == "move":
                self.run_skill("move", step.text, heard=f"[lesson {lesson.script.name}] move {step.text}")
            elif step.kind == "routine":
                self.run_skill("routine", step.text, heard=f"[lesson {lesson.script.name}] routine {step.text}", quiet=True)
        except KeyboardInterrupt:
            self.counts["stopped"] += 1
        self._lesson_touch()
        self._lesson_wait = {"say": "reading", "ask": "reading", "pause": "room", "wait": "hold"}.get(step.kind, "gap")
        self._lesson_advance, self._lesson_then_room = True, step.kind == "ask"
        if self.counts["stopped"] > stopped and self.lesson is lesson:     # Esc: the lesson waits for resume
            lesson.paused = True
            self._lesson_advance = step.kind not in ("say", "ask")
            print(f"lesson paused (Esc): {lesson.where()}; resume, next, back, repeat or stop")

    # -- running a skill ------------------------------------------------------------------------------
    def _busy(self, what: str, action: Callable[[], object]) -> object:
        """``action`` as the running skill (Esc stops it); the live voice does not listen meanwhile."""
        self.busy.set()
        self.running = what
        if self.live:
            self.voice.mute(True)
        try:
            return action()
        finally:
            self.busy.clear()
            self.running = ""
            if self.live and self._capture is None:
                self.voice.mute(not self.mic_on)

    def _stopped(self, what: str) -> None:
        self.counts["stopped"] += 1
        print(f"stopped {what}: the robot is back to neutral")

    def _confirm_skill(self, kind: str, name: str, heard: str, say: str, chosen_by: str,
                       default_say: str, question: str) -> bool:
        if chosen_by == "model":
            self.speak(say or default_say)
            if not self.ui.confirm(question):
                self._remember(heard, f"[{kind} {name}: not approved at the keyboard]")
                self.speak("Okay, I will not do that.")
                return False
        elif say:
            self.speak(say)
        return True

    def run_skill(self, kind: str, name: str, *, heard: str = "", say: str = "", chosen_by: str = "user",
                  fill: Optional[dict] = None, quiet: bool = False, request: str = "") -> None:
        """One skill, the one way: checked against the mode, confirmed when the model chose a move,
        routine or task, run, and its result said. ``fill``: a task's slots (what to point at); each must be given."""
        heard = heard or (f"/{kind} {name} " + " ".join((fill or {}).values()) + request).strip()
        self._refresh_fsm()
        why = self.why_not(kind, name)
        if why is None and kind == "task":
            from g1.agent.task import clean_fill
            fill = {k: clean_fill((fill or {}).get(k)) for k in self.tasks[name].fill}
            missing = [k for k, v in fill.items() if not v]
            if missing:
                why = (f"task {name} needs its {', '.join(missing)} (" + "; ".join(
                    self.tasks[name].fill[k]["note"] for k in missing) + f"): /task {name} WHAT")
        if why is not None:
            self.counts["refused"] += 1
            print(f"refused: {why}")
            self._remember(heard, f"[{kind} {name}: not possible now: {why}]")
            if chosen_by == "model":
                self.speak("Sorry, I cannot do that right now." if "needs its" not in why
                           else "What should I point at? Please tell me again." if "object" in why
                           else "Sorry, I need a bit more to go on. Please tell me again.")
            return
        if kind == "move":
            mid = self.resolve_move(name)
            m = self.menu[mid]
            if not self._confirm_skill(
                "move", str(mid), heard, say, chosen_by, f"I will do the {m['name']} move.",
                f"Start the built-in move {mid} ({m['name']}, {m['duration']:.0f} s)? "
                "Clear area, spotter and remote ready.",
            ):
                return
            move = {"kind": "mimic", "id": mid, "label": m["name"], "duration": m["duration"]}
            caller = self.fsm
            if self.fsm not in PLAY_FSMS and not self._switch_to(MAIN_FSM, "a stored move plays from standing"):
                self._remember(heard, f"[move {mid}: could not switch FSM]")
                self.speak("Sorry, I cannot do that right now.")
                return
            self.counts["moves"] += 1
            self._remember(heard, f"[played move {mid}: {m['name']}]")
            try:
                if self._busy(f"move {m['name']} (Esc stops)", lambda: self.moves.play([move])) == 130:
                    self._stopped("the move")
            finally:
                self._return_to(caller)                  # a stored move ends in 802: back where it was called from
            return
        self._run_on_robot(kind, name, heard, say, chosen_by, fill or {}, quiet, request)

    def _run_on_robot(self, kind: str, name: str, heard: str, say: str, chosen_by: str, fill: dict,
                      quiet: bool = False, request: str = "") -> None:
        """``quiet``: nothing said after it (a lesson's cue: the lesson goes on). ``request``: what a skill
        is asked (the rest of the /skill line)."""
        label = name + (f" ({', '.join(fill.values())})" if fill else f" ({request})" if request else "")
        instruction = ""
        if kind == "task":
            from g1.agent.task import fill_instruction
            instruction = fill_instruction(self.tasks[name].instruction, self.tasks[name].fill, fill)[0]
        what = (f"the {name} routine ({self.routines[name].notes})" if kind == "routine"
                else f"the skill {name}: {_first(self.skill_info[name].description)}" if kind == "skill"
                else f"the task {name}: {instruction}")
        default_say = (f"I will play my {name} routine." if kind == "routine"
                       else f"I will run my {name} skill." if kind == "skill"
                       else f"I will {re.split(r'[.;]', instruction)[0]}.")
        if kind == "skill":                      # its safety boundary, read and confirmed, whoever chose it
            from g1.skills.safeguards import confirm_text
            if say or chosen_by == "model":
                self.speak(say or default_say)
            if not self.ui.confirm(confirm_text(name, self.skill_info[name].safety, self.mode, self.sim)):
                self._remember(heard, f"[skill {name}: not approved at the keyboard]")
                if chosen_by == "model":
                    self.speak("Okay, I will not do that.")
                return
        elif not self._confirm_skill(
            kind, name, heard, say, chosen_by, default_say,
            f"Start {what}? It takes over the arms ({self.mode} mode).",
        ):
            return
        self.counts[kind + "s"] += 1
        settings = {"microphone": self.mic, "camera_shared": self.camera, "speaker": self.speaker_on,
                    "loco_shared": getattr(self.moves, "loco", None), "audio_shared": self.audio}
        if kind == "skill":
            run = lambda: self.runner(kind, name, self.mode, settings, fill=fill or None, request=request,  # noqa: E731
                                      confirm=self.ui.confirm, first_motion=self.first_motion)
        else:
            run = ((lambda: self.runner(kind, name, self.mode, settings, fill=fill)) if fill
                   else (lambda: self.runner(kind, name, self.mode, settings)))
        hears = ((kind == "task" and self.tasks[name].hears) or (kind == "skill" and self.skill_info[name].hears)) \
            and self.mic is not None
        if hears:
            self.listening_task = name
            print(f"{name} listens: say or type \"stop\" to end it (Esc stops it at once)")
        try:
            result = self._busy(f"{kind} {label} (Esc stops)", run)
        except KeyboardInterrupt:
            self._stopped(f"{kind} {label}")
            self._remember(heard, f"[{kind} {label}: stopped]")
            return
        except (SystemExit, Exception) as e:        # refused or failed: the env's teardown has already run
            self.counts["errors"] += 1
            print(f"{kind} {label} failed: {e}")
            self._remember(heard, f"[{kind} {label}: could not run]")
            if not quiet:
                self.speak(f"Sorry, I could not do the {name} {kind}.")
            return
        finally:
            cancel = getattr(self.ui, "cancel_confirm", None)
            if cancel is not None:
                cancel()
            self.listening_task = ""
            if self.mic is not None:
                self._seq = self.mic.seq                # what was said to the task is not chat afterwards
            self._refresh_fsm()
        if result.get("stopped"):
            self._stopped(f"{kind} {label}")
        outcome = "stopped" if result.get("stopped") else (result.get("outcome") or "unknown")
        self._remember(heard, f"[{kind} {label}: {outcome}]")
        if quiet:
            return
        if result.get("stopped"):
            self.speak("I stopped.")
        elif kind in ("task", "skill") and result.get("summary"):
            self.speak(str(result["summary"]))
        else:
            self.speak("Done." if result.get("ok") else "That did not go as planned.")

    def tell_task(self, text: str) -> bool:
        """A line typed while a task that hears runs: it hears it as if said (True), else False."""
        if not self.listening_task or self.mic is None:
            return False
        self.mic.typed(text)
        return True

    def _refresh_fsm(self) -> None:
        try:
            code, fsm = self.moves._call(self.moves.loco, "GetFsmId")
            self.fsm = int(fsm) if code == 0 else None
        except Exception:
            self.fsm = None

    def _switch_to(self, target: int, why: str = "") -> bool:
        """``SetFsmId(target)`` now and wait (``fsm_enter_timeout_s``) for the robot to report it; prints
        what happened. True when it is there. Never asks: callers check the mode and ask first."""
        self._refresh_fsm()
        if self.fsm == target:
            return True
        before = sdk.fsm_name(self.fsm) if self.fsm is not None else "unknown"
        print(f"FSM {before} -> {sdk.fsm_name(target)}: SetFsmId({target})" + (f" ({why})" if why else ""))
        code, _ = self.moves._call(self.moves.loco, "SetFsmId", target)
        if code != 0:
            print(f"refused: SetFsmId({target}) -> {sdk.explain(code)}")
            self._refresh_fsm()
            return False
        t0 = self.now()
        while True:
            self._refresh_fsm()
            if self.fsm == target or self.now() - t0 > limits.get("fsm_enter_timeout_s"):
                break
            self.sleep(limits.get("fsm_poll_s"))
        now = sdk.fsm_name(self.fsm) if self.fsm is not None else "unknown"
        print(f"FSM {now} after {self.now() - t0:.1f} s" + ("" if self.fsm == target else
              f": SetFsmId returned 0 but the robot did not enter {sdk.fsm_name(target)}"))
        return self.fsm == target

    def _return_to(self, caller) -> None:
        """After a built-in: back to the FSM it was called from (when it left it). Never raises."""
        try:
            self._refresh_fsm()
            if caller is not None and self.fsm != caller and not self._switch_to(caller, "back where the built-in started"):
                print(f"warning: still in FSM {self.fsm}, not {caller}: /fsm {caller}")
        except Exception as e:
            print(f"warning: could not return to FSM {caller}: {e}")

    def start(self) -> bool:
        """The session's first step: a person confirms the mode (hanging in the gantry, or on its own feet
        with the area clear), then the bring-up (standing to 802, gantry to 200) from wherever the robot is on that way
        (both modes; elsewhere it is left as it is). False: not started."""
        self._refresh_fsm()
        if self.mode == "gantry":
            question = "Is the robot hanging in the gantry (feet just touching or off the floor)?"
        else:
            question = ("Is the robot standing on its own feet, area clear, spotter and remote ready? Moves, "
                        "routines and tasks the model chooses are asked each time.")
        bring_up = BRING_UP[self.mode]
        up = self.fsm in bring_up and self.fsm != bring_up[-1]
        if up:
            path = " -> ".join(sdk.fsm_name(f) for f in bring_up[bring_up.index(self.fsm):])
            question += f" Then the bring-up: FSM {path} (locked stand: feet just touching)."
        if not self.ui.confirm(question):
            return False
        if up:
            try:
                self.moves.switch(bring_up[-1])
            except SystemExit as e:
                print(f"bring-up stopped: {e}")
            self._refresh_fsm()
        here = sdk.fsm_name(self.fsm) if self.fsm is not None else "unknown"
        print(f"FSM {here}" + ("" if fsm_allowed(self.mode, self.fsm) else
                               f": {self.mode} mode blocks it ({allowed_text(self.mode)}); /fsm or /mode first"))
        return True

    def fsm_lines(self) -> list[str]:
        """``/fsm``: every FSM, its name and what it is; which this mode allows; where the robot is (as last read)."""
        lines = [f"FSMs ({self.mode} mode allows {allowed_text(self.mode)}; > is where the robot is, as last read):"]
        for fsm, about in sdk.FSM_INFO.items():
            mark = ">" if fsm == self.fsm else " "
            blocked = "" if fsm_allowed(self.mode, fsm) else f"  [blocked in {self.mode}]"
            lines.append(f" {mark} {fsm:>3}  {sdk.FSM_NAMES.get(fsm, '?'):<22} {about}{blocked}")
        lines.append("/fsm ID switches now (y/N first for 0, 1, 3, 4, 801)")
        return lines

    def set_fsm(self, target: int) -> None:
        """``/fsm ID``: try ``SetFsmId(ID)`` now, outside the allowed order (to find out what the robot
        takes), and report the FSM it reaches. A y/N first for the states that can drop or seat it."""
        if not fsm_allowed(self.mode, target):
            other = "standing" if self.mode == "gantry" else "gantry"
            print(f"refused: {self.mode} mode blocks FSM {sdk.fsm_name(target)} ({self.mode} allows "
                  f"{allowed_text(self.mode)}); switch modes first: /mode {other}")
            return
        warning = {0: "zero torque: every motor goes off; a standing robot falls. Only hanging in the gantry",
                   **FSM_WARN}.get(target)
        self._refresh_fsm()
        before = sdk.fsm_name(self.fsm) if self.fsm is not None else "unknown"
        if warning and not self.ui.confirm(f"Switch FSM {before} -> {sdk.fsm_name(target)}? {warning}"):
            print("not switched")
            return
        if self.fsm == target:
            print(f"already in FSM {before}")
            return
        self._switch_to(target)
        now = sdk.fsm_name(self.fsm) if self.fsm is not None else "unknown"
        self._remember(f"/fsm {target}", f"[FSM {now}]")

    # -- mode and settings ----------------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        """Change what may run and which FSMs are allowed, after a y/N. Never changes the FSM: refused
        while the robot is in one the new mode blocks."""
        if mode not in MODES:
            print(f"mode is standing or gantry, not {mode!r}")
            return
        if mode == self.mode:
            print(f"already in {mode} mode")
            return
        self._refresh_fsm()
        if self.fsm is None or not fsm_allowed(mode, self.fsm):
            here = sdk.fsm_name(self.fsm) if self.fsm is not None else "unknown"
            print(f"refused: the robot is in FSM {here}, which {mode} mode blocks ({mode} allows {allowed_text(mode)}); "
                  "/fsm to one it allows first (or the remote)")
            return
        question = ("Is the robot standing on its own feet, area clear, spotter and remote ready?" if mode == "standing"
                    else "Is the robot hanging in the gantry (feet just touching or off the floor)?")
        if not self.ui.confirm(question):
            print("mode unchanged")
            return
        self.mode = mode
        self.refresh_voice()                         # what the live voice is offered depends on the mode
        print(f"mode: {mode}, FSMs allowed: {allowed_text(mode)}" + (
            " (we command the legs: built-in moves)" if mode == "standing" else
            " (the legs are never commanded: no built-ins or base motion)"))
        self._remember(f"/mode {mode}", f"[now in {mode} mode]")

    def set_mic(self, on: bool) -> None:
        """``/mic on|off``: whether anything is heard. With a live engine, on connects the voice (or tries again
        after a fallback) and off disconnects it: nothing heard or sent, the speaker free (music); typed lines are
        then answered with TtsMaker. With the unitree engine, rt/audio_msg is chat or ignored."""
        if self.mic is None and not self.wants_live:
            print("no microphone: the robot's speech recognition did not subscribe")
            return
        self.mic_on = on
        if self.mic is not None:
            self._seq = self.mic.seq                # nothing said so far is answered
        if not on and self.voice is not None:
            self._flush_talk()
            voice, self.voice = self.voice, None
            voice.close()
            print("mic off: the live voice is disconnected (nothing heard or sent; the speaker is free); "
                  "typed lines are answered with TtsMaker")
            return
        if on and self.wants_live and not self.live:
            self._voice_restarts = 0
            print("mic on: connecting the live voice ...")
            if self.start_voice():
                return
        print(f"mic {'on: what the robot hears is handled like chat' if on else 'off: speech is ignored'}"
              + (" (the live voice)" if self.live else ""))

    def voice_choices(self) -> dict[str, str]:
        """What ``/voice`` takes: the engines, the configured models, and the voices of the chosen engine."""
        from g1.voice.openai_live import VOICES as LIVE_VOICES
        from g1.voice.openai_realtime import VOICES as REALTIME_VOICES
        v = self.voice_settings
        out = {"gpt-live": f"GPT-Live talks, {v['backend_model']} decides", "realtime": "one realtime model hears, "
               "decides and talks", "unitree": "the robot's own speech recognition and TtsMaker"}
        out[v["live_model"]] = "the GPT-Live model"
        out[v["realtime_model"]] = "the realtime model"
        engine = v["engine"] if v["engine"] != "unitree" else "gpt-live"
        for name in (LIVE_VOICES if engine == "gpt-live" else REALTIME_VOICES):
            out.setdefault(name, f"a {engine} voice")
        return out

    def set_voice(self, what: str = "") -> None:
        """``/voice [ENGINE|MODEL|VOICE]``: none lists them; an engine (gpt-live, realtime, unitree), a model id
        (gpt-live-*, gpt-realtime-*) or a voice of the engine (marin, ...). For this session only (configs/model.json
        is the default); a live voice reconnects with it (the conversation carried over)."""
        from g1.voice.openai_live import VOICES as LIVE_VOICES
        from g1.voice.openai_realtime import VOICES as REALTIME_VOICES
        v = dict(self.voice_settings)
        what = what.strip()
        if not what:
            print(f"voice: {self.voice_label()} ({v['engine']}" + (", live" if self.live else
                  ", not connected: /mic on" if self.wants_live else "") + ")")
            print("  /voice ENGINE|MODEL|VOICE: " + ", ".join(self.voice_choices()))
            return
        if what in ("gpt-live", "realtime", "unitree"):
            v["engine"] = what
        elif what.startswith("gpt-live"):
            v["engine"], v["live_model"] = "gpt-live", what
        elif what.startswith("gpt-realtime"):
            v["engine"], v["realtime_model"] = "realtime", what
        elif what.lower() in (LIVE_VOICES if v["engine"] != "realtime" else REALTIME_VOICES):
            v["voice"] = what.lower()
        else:
            print(f"voice: {what!r} is not an engine, a model (gpt-live-..., gpt-realtime-...) or a "
                  f"{v['engine'] if v['engine'] != 'unitree' else 'gpt-live'} voice; /voice lists them")
            return
        if v["engine"] != "unitree" and self.voice_factory is None:
            print("voice: no live voice here (the keys, websockets: see the start's warning); still unitree")
            return
        known = LIVE_VOICES if v["engine"] == "gpt-live" else REALTIME_VOICES
        if v["engine"] != "unitree" and v["voice"] not in known:
            print(f"voice: {v['voice']} is not a {v['engine']} voice: {known[0]} instead")
            v["voice"] = known[0]
        if v == self.voice_settings:
            print(f"voice: already {self.voice_label()}")
            return
        self.voice_settings = v
        if self.voice is not None:
            self._flush_talk()
            voice, self.voice = self.voice, None
            voice.close()
        print(f"voice: {self.voice_label()} for this session (configs/model.json keeps the default)")
        if self.wants_live and self.mic_on:
            self._voice_restarts = 0
            self.start_voice()
        elif self.wants_live:
            print("voice: it connects at /mic on")

    def set_speaker(self, on: bool) -> None:
        self.speaker_on = on
        if self.live:
            self.voice.speaker(on)
        print("speaker on: replies are said out loud" if on else "speaker off: replies only here (tasks' say too)")

    def set_camera(self, on: bool) -> None:
        if on == (self.camera is not None):
            print(f"camera already {'on' if on else 'off'}")
            return
        if not on:
            self._stop_camera()
            print("camera off")
            return
        if self.camera_factory is None:
            print("no camera here")
            return
        try:
            self.camera = self.camera_factory(self.mode)
            if self.viewer_factory is not None:
                self.viewer = self.viewer_factory(self.camera)
        except (SystemExit, Exception) as e:
            self._stop_camera()
            print(f"camera: could not open it: {e}")
            return
        url = self.viewer.url if self.viewer is not None else "(no view)"
        print(f"camera on: {url}  (from a laptop: ssh -L {getattr(self.viewer, 'port', '')}:127.0.0.1:"
              f"{getattr(self.viewer, 'port', '')} unitree@<the Jetson>); tasks use it too")

    def _stop_camera(self) -> None:
        if self.viewer is not None:
            self.viewer.stop()
            self.viewer = None
        if self.camera is not None:
            self.camera.stop()
            self.camera = None

    def set_lidar(self, on: bool) -> None:
        from g1.envs.base import shield_sigint
        if on == (self.lidar is not None):
            print(f"lidar already {'on' if on else 'off'}")
            return
        if not on:
            with shield_sigint("ending mapping and saving the map; this finishes on its own"):
                self.lidar.stop()
            self.lidar = None
            return
        if self.lidar_factory is None:
            print("no lidar here")
            return
        session = self.lidar_factory()
        try:
            session.start()
        except KeyboardInterrupt:
            print("lidar: not started (stopped)")
            return
        except Exception as e:
            print(f"lidar: {e}")
            return
        self.lidar = session

    # -- the loop --------------------------------------------------------------------------------------
    def handle(self, cmd: Command) -> None:
        """One command, on the main thread."""
        n, a = cmd.name, cmd.args
        self._source = {"chat": "typed", "heard": "voice"}.get(n, "command")
        if n == "voice":
            self._on_voice(cmd.data)
        elif n == "chat":
            self.chat(cmd.text, "typed")
        elif n == "heard":
            print(f"\nheard: {cmd.text}")
            self.chat(cmd.text, "heard")
        elif n == "routine":
            self.run_skill(n, a[0] if a else "")
        elif n == "task":
            name = a[0] if a else ""
            slots = self.tasks[name].fill if name in self.tasks else {}
            self.run_skill(n, name, fill={k: cmd.text for k in slots} if slots else None)
        elif n == "skill":
            self.run_skill(n, a[0] if a else "", request=cmd.text)
        elif n == "move":
            self.run_skill("move", " ".join(a))
        elif n == "lesson":
            self.start_lesson(a[0] if a else "", int(a[1]) if len(a) > 1 else None)
        elif n == "lesson_control":
            self.lesson_control(a[0] if a else "")
        elif n == "say":
            self.speak(cmd.text)
        elif n == "save":
            self.save_memory()
        elif n == "mode":
            self.set_mode(a[0] if a else "")
        elif n == "fsm":
            self.set_fsm(int(a[0]))
        elif n == "voice":
            self.set_voice(a[0] if a else "")
        elif n in ("mic", "speaker", "camera", "lidar"):
            getattr(self, f"set_{n}")(bool(a) and a[0] == "on")
        elif n == "status":
            if self.status_probe is not None:
                self.status_probe()
            self._refresh_fsm()
            print(self.status())
        else:
            print(f"unknown command {n!r}")

    def run(self) -> int:
        """Events and speech, one at a time, until quit. A stop (Esc, Ctrl-C) with nothing running is
        a no-op; quitting ends any running skill first (through SIGINT) and then the session."""
        self._refresh_fsm()
        if self.voice is None and self.mic_on:      # the mic starts off: /mic on connects it
            self.start_voice()
        try:
            while not self.quit.is_set():
                try:
                    try:
                        cmd = self.events.get(timeout=limits.get("talk_poll_s"))
                    except queue.Empty:
                        said = self.heard()
                        cmd = Command("heard", text=said) if said else None
                    if cmd is not None:
                        self.handle(cmd)
                    elif self.lesson is not None:
                        self.lesson_tick()
                except KeyboardInterrupt:           # a stop between skills: nothing to stop
                    pass
        finally:
            self.shutdown()
        return 0

    def save_memory(self) -> None:
        """``/save``: what was said since the last save goes into MEMORY.md (the model distills it).
        Nothing is distilled on its own: quitting does not save (sessions were noisy). Esc skips it."""
        if self.knowledge is None:
            print("no knowledge base: nothing to save into")
            return
        if self.model is None:
            print("no model: nothing can be distilled")
            return
        if not self.knowledge.unsaved():
            print("memory: nothing new since the last save")
            return
        print(f"memory: distilling {len(self.knowledge.unsaved())} line(s) since the last save "
              f"(at most {limits.get('memory_distill_timeout_s'):g} s; Esc skips)")
        try:
            self._busy("saving memory (Esc skips)", lambda: self.knowledge.distill(self.model))
        except KeyboardInterrupt:
            print("memory: skipped")

    def shutdown(self) -> None:
        """Lidar mapping ended and saved, the camera closed (the FSM left as it is), the counts printed.
        Memory is not distilled here: /save does it."""
        from g1.envs.base import shield_sigint
        with shield_sigint("closing the session; this finishes on its own"):
            self._flush_talk()
            if self.voice is not None:
                voice, self.voice = self.voice, None
                voice.close()
            if self.lidar is not None:
                self.lidar.stop()
                self.lidar = None
            self._stop_camera()
        self._refresh_fsm()
        print(f"left in FSM {sdk.fsm_name(self.fsm) if self.fsm is not None else 'unknown'} (quitting changes no FSM)")
        if self.knowledge is not None and self.knowledge.unsaved():
            print(f"memory: {len(self.knowledge.unsaved())} line(s) not saved into MEMORY.md (/save does that); "
                  f"they stay in {self.knowledge.sessions}")
        print("session: " + ", ".join(f"{k} {v}" for k, v in self.counts.items())
              + (f"; microphone: {self.mic.counts}" if self.mic is not None else ""))


def robot_runner(*, ask: bool = False, sim: bool = False, twin=None) -> Callable[..., dict]:
    """Runs a routine, task or skill on the robot through ``cli.run_once`` in the session's mode, with its
    microphone and camera, kept unreviewed (no questions mid-session). ``sim``: on the session's
    ``twin`` (g1 start --sim), recorded and scored as a --sim run."""
    def run(kind: str, name: str, mode: str, settings: dict, fill: Optional[dict] = None, request: str = "",
            confirm: Optional[Callable[[str], bool]] = None, first_motion=None) -> dict:
        from g1 import routines
        from g1.agent.task import find, load_task
        from g1.cli import run_once
        extra = {}
        skill_version = None
        if kind == "skill":
            from g1.skills import safeguards, skill as skills
            from g1.skills.runner import skill_spec
            sk = skills.load_skill(skills.find(name))
            skill_version = safeguards.version(sk)
            spec = skill_spec(sk, request=request, fill=fill)
            extra.update(confirm=confirm, first_motion=first_motion)
        else:
            spec = routines.run_spec(name) if kind == "routine" else load_task(find(name), fill=fill)
        code, folder = run_once(spec, sim=sim, mode=mode, ask=ask, settings=settings, twin=twin, **extra)
        if kind == "skill" and not sim and mode == "gantry" and code == 0 and folder is not None and confirm is not None:
            from g1.skills import safeguards
            if confirm(f"Did {name} do what it should, hanging in the gantry? y records its robot gantry pass "
                       "(it may then run standing)"):
                if safeguards.record_pass(skills.load_skill(skills.find(name)), "robot", "gantry", folder, "human",
                                          expected_version=skill_version) is None:
                    print(f"robot gantry pass not recorded for {name}: skill files changed during the run")
        return result_of(code, folder)
    return run


def result_of(code: int, folder) -> dict:
    """What the session says after a run: ``ok``, ``outcome``, ``stopped`` and the model's done summary."""
    summary = {}
    if folder is not None:
        try:
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    closing = summary.get("closing") or {}
    interrupt = summary.get("interrupt") or {}
    return {"ok": code == 0, "folder": folder, "outcome": summary.get("outcome"),
            "stopped": summary.get("end_reason") == "interrupted" or interrupt.get("trigger") == "ctrl_c",
            "summary": closing.get("summary") if summary.get("model_outcome") == "success" else None}
