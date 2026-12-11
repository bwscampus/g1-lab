"""``g1 start``: the robot in one interactive session, in a Claude-Code-style terminal.

    g1 start --mode standing|gantry          the robot (UNITREE_IFACE)
    g1 start --mode standing|gantry --sim    the twin instead: the same session over DDS against the
                                             MuJoCo twin, this computer's speaker and mic for the live voice

The robot listens (its speech recognition) and you type. Plain text is chat, as if you had said it:
the model chooses (an answer, a built-in, a routine or a task; ``g1/session.py``). ``/`` commands
call things directly:

    /skills                     the built-ins, routines and tasks this mode allows
    /routine NAME · /task NAME  run one now (no y/N: you asked for it)
    /move ID|NAME               a built-in move now (standing mode)
    /say TEXT                   the robot says it
    /lesson [NAME [SECTION]]    teach lessons/NAME/lesson.md (from SECTION); none: the lessons and where it is
    /mode gantry|standing       switch mode (y/N); never changes the FSM (gantry allows 0, 1, 4, 200; standing all but 0, 1)
    /fsm [ID]                   list the FSMs, or switch to one now if the mode allows it
    /mic on|off · /speaker on|off · /camera on|off · /lidar on|off
    /voice [ENGINE|MODEL|VOICE] the voice: gpt-live | realtime | unitree, a model id, or a voice (this session)
    /memory · /soul             what the robot remembers, who it is (knowledge/)
    /status · /stop · /help · /exit

Keys: **Esc stops** what the robot is doing (to its safe neutral; the session goes on). **Ctrl-C**
clears the line; with a skill running it stops it like Esc; on an empty line twice within
``console_ctrl_c_window_s`` it exits (stopping anything running first), as does ``/exit``, Ctrl-D on an
empty line, SIGTERM and SIGHUP. Every stop is SIGINT to this process: skills run on the main thread,
where the safe returns are shielded on it, so nothing cuts a return short. The remote's L2+B (damp) is
the emergency stop, always.

The terminal runs in its own thread (prompt_toolkit), output scrolling above the input box
(``patch_stdout``), with the status line under it and ``/`` completion.
"""
from __future__ import annotations

import argparse
import os
import shlex
import signal
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from g1.core import limits
from g1.session import MODES, Command

HISTORY = Path.home() / ".g1_history"

COMMANDS: dict[str, tuple[str, str]] = {
    "skills": ("/skills", "the built-ins, routines, tasks and skills this mode allows"),
    "routine": ("/routine NAME", "play a routine now"),
    "task": ("/task NAME [WHAT]", "run a task now (WHAT fills its slot: /task point_at water bottle)"),
    "skill": ("/skill NAME [REQUEST]", "run a skill from skills/ now; REQUEST is what it is asked (fills its slot)"),
    "move": ("/move ID|NAME", "play a built-in move now (standing)"),
    "say": ("/say TEXT", "the robot says it"),
    "lesson": ("/lesson [NAME [SECTION]]", "teach a lesson from lessons/NAME/lesson.md (from SECTION); then type next, back, repeat, pause, resume, stop; none: list"),
    "mode": ("/mode gantry|standing", "switch mode (y/N); never changes the FSM. gantry allows FSM 0, 1, 4, 200; standing all but 0, 1"),
    "mic": ("/mic on|off", "listen or not: on connects the live voice, off disconnects it (nothing heard; the speaker free)"),
    "speaker": ("/speaker on|off", "say replies out loud, or only here (tasks' say too)"),
    "voice": ("/voice [ENGINE|MODEL|VOICE]", "which voice: gpt-live | realtime | unitree, a model id or a voice name (this session); none lists them"),
    "camera": ("/camera on|off", "the head camera, live at http://127.0.0.1:<view_port>; tasks use it"),
    "lidar": ("/lidar on|off", "SLAM mapping and its live view; off saves the map"),
    "memory": ("/memory", "what the robot remembers (knowledge/MEMORY.md, the newest)"),
    "soul": ("/soul", "who the robot is (knowledge/SOUL.md; edit it in an editor)"),
    "fsm": ("/fsm [ID]", "list the FSMs (no ID), or switch the robot to FSM ID now (refused if the mode blocks it; y/N for damp, sit, stand-up)"),
    "save": ("/save", "distill what was said since the last save into MEMORY.md (nothing is saved on its own)"),
    "status": ("/status", "the link, the FSM and the battery (read-only)"),
    "stop": ("/stop", "stop what the robot is doing (Esc)"),
    "help": ("/help", "this list"),
    "exit": ("/exit", "stop anything running, then exit (Ctrl-C twice)"),
}
CHOICES = {"mode": MODES, "mic": ("on", "off"), "speaker": ("on", "off"), "camera": ("on", "off"),
           "lidar": ("on", "off")}


class ParseError(ValueError):
    pass


def parse(line: str) -> Command:
    """One typed line as a ``Command``: plain text is chat; ``/name args`` is a command."""
    text = line.strip()
    if not text:
        raise ParseError("")
    if not text.startswith("/"):
        return Command("chat", text=text)
    head, _, rest = text[1:].partition(" ")
    name, rest = head.lower(), rest.strip()
    if name not in COMMANDS:
        raise ParseError(f"unknown command /{name}; /help lists them")
    usage = COMMANDS[name][0]
    if name == "say":
        if not rest:
            raise ParseError(f"usage: {usage}")
        return Command(name, text=rest)
    if name in ("task", "skill"):                  # the rest of the line is the slot or the request, as typed
        task, _, what = rest.partition(" ")
        if not task:
            raise ParseError(f"usage: {usage}")
        return Command(name, [task], text=what.strip())
    try:
        args = shlex.split(rest)
    except ValueError as e:
        raise ParseError(f"{usage}: {e}") from None
    if name == "routine":
        if len(args) != 1:
            raise ParseError(f"usage: {usage}")
    elif name == "move":
        if not args:
            raise ParseError(f"usage: {usage}")
        args = [" ".join(args)]
    elif name == "lesson":
        if len(args) > 2 or (len(args) == 2 and not (args[1].isdigit() and int(args[1]) > 0)):
            raise ParseError(f"usage: {usage} (SECTION: a number from 1)")
    elif name == "fsm":
        if len(args) > 1 or (args and not args[0].isdigit()):
            raise ParseError(f"usage: {usage} (a number, e.g. /fsm 200; no number lists them)")
    elif name == "voice":
        if len(args) > 1:
            raise ParseError(f"usage: {usage}")
    elif name in CHOICES:
        if len(args) != 1 or args[0].lower() not in CHOICES[name]:
            raise ParseError(f"usage: {usage}")
        args = [args[0].lower()]
    elif args:
        raise ParseError(f"usage: {usage}")
    return Command(name, args)


def help_lines() -> list[str]:
    width = max(len(u) for u, _ in COMMANDS.values())
    return ([f"  {u.ljust(width)}  {d}" for u, d in COMMANDS.values()]
            + ["  Esc stops what the robot is doing (or saying) · Ctrl-C clears the line (stops a running skill) · "
               "Ctrl-C twice on an empty line exits · the remote's L2+B is the emergency stop"])


class Console:
    """The terminal's logic, apart from the screen: what a submitted line, Esc and Ctrl-C do, and the
    y/N questions the session asks (``confirm``, answered by the next submitted line). The
    prompt_toolkit app (``build_app``) only calls these."""

    def __init__(self, session, *, interrupt: Optional[Callable[[], None]] = None,
                 out: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic) -> None:
        self.session = session
        session.ui = self
        self.interrupt = interrupt or (lambda: os.kill(os.getpid(), signal.SIGINT))
        self.out, self.clock = out, clock
        self._pending: Optional[tuple[threading.Event, list]] = None
        self._lock = threading.Lock()
        self._last_ctrl_c: Optional[float] = None
        self.app = None
        self._thread: Optional[threading.Thread] = None

    # -- questions ------------------------------------------------------------------------------------
    def confirm(self, question: str) -> bool:
        """Ask y/N; the next line typed answers it (Esc or quitting answers no)."""
        if self.session.quit.is_set():
            return False
        done, answer = threading.Event(), []
        with self._lock:
            self._pending = (done, answer)
        self.out(f"{question} [y/N]")
        while not done.wait(0.1):
            if self.session.quit.is_set():
                break
        with self._lock:
            self._pending = None
        return bool(answer) and answer[0] in ("y", "yes") and not self.session.quit.is_set()

    def _answer(self, text: str) -> bool:
        with self._lock:
            if self._pending is None:
                return False
            done, answer = self._pending
            answer.append(text.strip().lower())
            done.set()
            return True

    def cancel_confirm(self) -> bool:
        """Clear any pending y/N prompt as 'no' (e.g. when the skill that asked it was stopped)."""
        return self._answer("n")

    @property
    def asking(self) -> bool:
        return self._pending is not None

    # -- input ----------------------------------------------------------------------------------------
    def submit(self, text: str) -> None:
        if self._answer(text):
            return
        try:
            cmd = parse(text)
        except ParseError as e:
            if str(e):
                self.out(str(e))
            return
        busy = self.session.busy.is_set()
        if cmd.name == "help":
            for line in help_lines():
                self.out(line)
        elif cmd.name in ("skills", "memory", "soul") or (cmd.name == "fsm" and not cmd.args):
            lines = {"skills": self.session.skills, "memory": self.session.memory_lines,
                     "soul": self.session.soul_lines, "fsm": self.session.fsm_lines}[cmd.name]()
            for line in lines:
                self.out(line)
        elif cmd.name == "stop":
            self.stop()
        elif cmd.name == "exit":
            self.request_quit("/exit")
        elif cmd.name in ("mode", "fsm") and busy:
            self.out(f"a skill is running: Esc to stop it first, then /{cmd.name}")
        elif cmd.name == "chat" and busy and self.session.tell_task(cmd.text):
            self.out(f"to {self.session.listening_task}: {cmd.text}")
        else:
            if busy:
                self.out(f"queued: /{cmd.name} runs when the current skill ends (Esc stops it)")
            self.session.events.put(cmd)

    def stop(self) -> bool:
        """Esc, /stop: stop the running skill (SIGINT); with none running, the live voice stops talking
        (nothing moves, so not through SIGINT). Neither: nothing to do."""
        if self.session.busy.is_set():
            self.out("stopping: back to neutral")
            self.interrupt()
            return True
        stop_speech = getattr(self.session, "stop_speech", None)
        if stop_speech is not None and stop_speech():
            self.out("stopped talking")
            return True
        return False

    def escape(self) -> None:
        if self._answer("n"):
            return
        self.stop()

    def ctrl_c(self, line: str) -> str:
        """``clear`` (the line had text), ``stopped`` (a skill was running), ``hint`` or ``quit``."""
        if line:
            return "clear"
        if self.stop():
            return "stopped"
        now = self.clock()
        if self._last_ctrl_c is not None and now - self._last_ctrl_c <= limits.get("console_ctrl_c_window_s"):
            self.request_quit("Ctrl-C")
            return "quit"
        self._last_ctrl_c = now
        self.out("press Ctrl-C again to exit")
        return "hint"

    def request_quit(self, why: str) -> None:
        """Exit: stop anything running first (SIGINT), answer any question no, end the session."""
        if self.session.quit.is_set():
            return
        busy = self.session.busy.is_set()
        self.out(f"{why}: exiting" + (" once the robot is back to neutral" if busy else ""))
        self.session.quit.set()
        self._answer("n")
        if busy:
            self.interrupt()

    # -- the screen ------------------------------------------------------------------------------------
    def start(self, **app_kw) -> None:
        self.app = build_app(self, **app_kw)
        self._thread = threading.Thread(target=self._run_app, name="g1-console", daemon=True)
        self._thread.start()

    def _run_app(self) -> None:
        try:
            self.app.run(handle_sigint=False, set_exception_handler=False)
        except Exception as e:                       # the terminal went away: the session ends cleanly
            self.out(f"console: {e}")
        finally:
            self.request_quit("console closed")

    def close(self) -> None:
        app, self.app = self.app, None
        if app is not None:
            exit_app(app)
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def completions(console: Console, text: str) -> list[tuple[str, str]]:
    """What Tab offers for ``text`` (the line so far): ``(completion, description)``."""
    if not text.startswith("/"):
        return []
    head, space, rest = text[1:].partition(" ")
    if not space:
        return [(f"/{n}", d) for n, (_, d) in COMMANDS.items() if n.startswith(head.lower())]
    s = console.session
    options: dict[str, str] = {}
    if head == "routine":                          # only what this mode allows, as /skills
        options = {n: r.notes for n, r in s.routines.items() if s.why_not("routine", n, fsm=False) is None}
    elif head == "task":
        options = {n: t.instruction for n, t in s.tasks.items() if s.why_not("task", n, fsm=False) is None}
    elif head == "skill":
        options = {n: k.description for n, k in s.skill_info.items() if s.why_not("skill", n, fsm=False) is None}
    elif head == "move":
        options = {m["name"]: f"built-in {mid}" for mid, m in s.menu.items() if s.why_not("move", str(mid), fsm=False) is None}
    elif head == "lesson":
        from g1.lesson import lesson_names
        options = {n: "lesson" for n in lesson_names()}
    elif head == "voice":
        options = s.voice_choices()
    elif head in CHOICES:
        options = {c: "" for c in CHOICES[head]}
    return [(n, d) for n, d in options.items() if n.lower().startswith(rest.lower())]


def build_app(console: Console, *, input=None, output=None, history: Optional[Path] = HISTORY):
    """The prompt_toolkit application: an input box with a status line under it and a completion
    menu; output printed elsewhere scrolls above it (``patch_stdout``)."""
    from prompt_toolkit.application import Application
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.history import FileHistory, InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import Float, FloatContainer, HSplit, Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.layout.menus import CompletionsMenu
    from prompt_toolkit.styles import Style
    from prompt_toolkit.widgets import Frame, TextArea

    class Slash(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            word = text.rsplit(" ", 1)[-1] if " " in text else text
            for value, meta in completions(console, text):
                yield Completion(value, start_position=-len(word), display_meta=meta)

    try:
        hist = FileHistory(str(history)) if history is not None else InMemoryHistory()
    except OSError:
        hist = InMemoryHistory()
    box = TextArea(prompt="> ", multiline=False, wrap_lines=True, completer=Slash(), complete_while_typing=True,
                   history=hist)

    def accept(buffer) -> bool:
        console.submit(buffer.text)
        return False                                    # clear the line

    box.accept_handler = accept
    kb = KeyBindings()

    @kb.add("escape", eager=True)
    def _(event):
        if box.buffer.complete_state is not None:
            box.buffer.cancel_completion()
        else:
            console.escape()

    @kb.add("c-c")
    def _(event):
        if console.ctrl_c(box.text) == "clear":
            box.text = ""

    @kb.add("c-d")
    def _(event):
        if not box.text:
            console.request_quit("Ctrl-D")

    def status():
        s = console.session
        hint = "y/N?" if console.asking else "Esc stops · Ctrl-C ×2 exits · /help"
        return [("class:status", f"  {s.status()}   ({hint})")]

    root = FloatContainer(
        HSplit([Frame(box), Window(FormattedTextControl(status), height=1)]),
        floats=[Float(xcursor=True, ycursor=True, content=CompletionsMenu(max_height=12, scroll_offset=1))])
    app = Application(layout=Layout(root, focused_element=box), key_bindings=kb, full_screen=False,
                      refresh_interval=limits.get("console_refresh_s"), input=input, output=output,
                      style=Style.from_dict({"status": "fg:ansibrightblack", "frame.border": "fg:ansibrightblack"}))

    app.ttimeoutlen = limits.get("console_escape_s")     # a lone Esc counts after this long, not 0.5 s

    def watch_quit():                                    # the session ended: close the screen
        console.session.quit.wait()
        exit_app(app)
    threading.Thread(target=watch_quit, name="g1-console-quit", daemon=True).start()
    return app


def exit_app(app) -> None:
    """Close the screen, once: the session ending and ``Console.close`` both ask, and a second
    ``Application.exit`` raises (it printed "Return value already set" on the way out)."""
    def close() -> None:
        future = getattr(app, "future", None)
        if app.is_running and (future is None or not future.done()):
            app.exit()
    try:
        if app.loop is not None:
            app.loop.call_soon_threadsafe(close)
    except RuntimeError:                                 # the loop is already closed
        pass


def quit_on_signals(console: Console) -> None:
    """SIGTERM and SIGHUP (a kill, a dropped ssh) exit like /exit, stopping to neutral first."""
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, lambda signum, frame: console.request_quit(signal.Signals(signum).name))


def session_scene(names, skills=()) -> dict:
    """The twin's room for ``g1 start --sim``: the scene of the session's tasks (``names``) and skills
    (their twin.json), every object they place (by name; where the first puts it, if two disagree) and the
    first one's start. No success and no voices: each run brings its own (the twin's Begin)."""
    from g1.agent.task import find, load_task
    from g1.envs.scene import parse_object
    from g1.skills import skill as sk
    scene, objects, start, placed = "none", [], None, {}
    specs = [(name, load_task(find(name))) for name in names]
    specs += [(name, {"scene": "none", "objects": [], **sk.load_skill(sk.find(name)).twin}) for name in skills]
    for name, t in specs:
        if t["scene"] == "room":
            scene = "room"
        for spec in t["objects"]:
            obj = parse_object(spec)
            if obj[0] not in placed:
                placed[obj[0]] = (obj, name)
                objects.append(spec)
            elif placed[obj[0]][0] != obj:
                print(f"warning: task {name} puts the {obj[0]} elsewhere than {placed[obj[0]][1]}; the twin uses "
                      f"{placed[obj[0]][1]}'s")
        if t.get("start"):
            if start is None:
                start = (list(t["start"]), name)
            elif list(t["start"]) != start[0]:
                print(f"warning: task {name} starts elsewhere than {start[1]}; the twin starts at {start[1]}'s")
    return {"scene": scene, "objects": objects, "start": start[0] if start else None}


def open_session(mode: str, *, sim: bool, stack, iface: Optional[str] = None, knowledge=None):
    """Everything g1 start connects, entered on ``stack``: the twin first with ``sim`` (one for the whole
    session, in its window; every client, the camera, /status, the voice and each run on its iface and
    domain), else the robot on ``iface``. Returns ``(session, banner, twin)``."""
    from types import SimpleNamespace

    from g1.envs.link import dds_domain
    from g1.envs.moves import connect
    from g1.microphone import subscribe
    from g1.session import Session, robot_runner, routine_menu, skill_menu, talk_menu, task_menu
    from g1.vlm import VLMClient
    verbose = os.environ.get("G1_VERBOSE", "") not in ("", "0")
    routines, tasks, skills = routine_menu(), task_menu(), skill_menu()
    twin = None
    if sim:
        from g1.twin.main import TwinProcess
        from g1.twin.onboard import FSM_LOCKED_STAND
        window = os.environ.get("G1_TWIN_HEADLESS", "") in ("", "0")     # headless: tests only
        twin = stack.enter_context(TwinProcess(
            session_scene(tasks, skills), mode=mode, viewer=window, camera=True, laptop_audio=True,
            fsm=None if mode == "gantry" else FSM_LOCKED_STAND))         # gantry: limp on the rope (1)
        iface, domain = twin.iface, twin.domain
    else:
        domain = dds_domain(iface)
    try:
        model = VLMClient.from_env()
    except Exception as e:
        print(f"warning: no model ({e}): chat is off; call skills directly")
        model = None
    moves, link = connect(iface, verbose, domain=domain)
    audio = link.audio()
    audio.SetTimeout(limits.get("rpc_timeout_s"))
    audio.Init()
    mic = subscribe(link, time.monotonic)
    if mic is None:
        print("warning: no microphone (the robot's speech recognition did not subscribe): typed chat only")
    menu = talk_menu(moves.inventory())

    def open_camera(mode: str):
        from g1.cli import run_settings
        from g1.envs.robot import RobotEnv
        return RobotEnv._open_camera(SimpleNamespace(args=run_settings(sim=sim, mode=mode, iface=iface, domain=domain)))

    def view(camera):
        from g1.camera import Viewer
        v = Viewer(camera, title="g1 head camera")
        try:
            v.start()
        except OSError:
            v.port = 0
            v.start()
        return v

    def lidar():
        from g1.lidar import LidarSession
        return LidarSession(link, iface, domain, print_lines=False, verbose=verbose)

    def status():
        from g1.envs.robot import status_report
        status_report(iface, domain)

    if knowledge is None:
        from g1.knowledge import Knowledge
        knowledge = Knowledge()
    for note in knowledge.ensure():
        print(note)
    from g1.voice import VOICE_SETTINGS, Voice, available
    backend = None
    try:                                         # the model that decides for GPT-Live (Sol, on OpenRouter)
        backend = VLMClient.from_env(model=VOICE_SETTINGS["backend_model"], provider="openrouter")
        effort = VOICE_SETTINGS["backend_reasoning_effort"]
        backend.reasoning_effort = None if effort == "default" else effort
    except Exception as e:
        backend_missing = f"no backend model ({e})"
    else:
        backend_missing = None

    def voice_factory(instructions, tools, on_event, *, muted, speaker_on, settings):
        why = available(settings) or (backend_missing if settings["engine"] == "gpt-live" else None)
        if why:
            raise ConnectionError(why)
        v = Voice(iface, domain, instructions, tools, on_event, settings=settings, muted=muted,
                  speaker_on=speaker_on)
        v.start()
        return v
    why_not_live = available() or (backend_missing if VOICE_SETTINGS["engine"] == "gpt-live" else None)
    if why_not_live is not None and VOICE_SETTINGS["engine"] != "unitree":
        print(f"warning: the live voice cannot connect ({why_not_live}): the robot's own speech recognition and "
              "TtsMaker until that is fixed")
    def skill_gate(name: str, mode: str):
        from g1.skills import skill as sk
        from g1.skills.safeguards import robot_refusal
        return robot_refusal(sk.load_skill(sk.find(name)), mode)

    session = Session(mic, audio, moves, model, menu, mode=mode, routines=routines, tasks=tasks, skills=skills,
                      sim=sim, skill_gate=None if sim else skill_gate,
                      runner=robot_runner(sim=sim, twin=twin), verbose=verbose, camera_factory=open_camera,
                      viewer_factory=view, lidar_factory=None if sim else lidar,    # the twin has no lidar
                      status_probe=status, knowledge=knowledge, voice_factory=voice_factory,
                      voice_engine=VOICE_SETTINGS["engine"], backend=backend)
    moves.confirm = lambda question: True        # the session asks (start, /mode); FSM switches follow its yes
    where = (f"the twin (DDS domain {domain} on {iface}; this computer's speaker and mic)" if sim else "the robot")
    banner = (f"g1 start: {mode} mode on {where}; model {model.model if model else 'none'}; "
              f"{len(menu)} built-in moves, {len(session.routines)} routines, {len(session.tasks)} tasks. "
              "The mic is off: /mic on. /help")
    return session, banner, twin


def start_main(argv: list[str]) -> int:
    from contextlib import ExitStack

    from g1.envs.link import is_loopback
    from g1.vlm import load_dotenv
    load_dotenv()
    p = argparse.ArgumentParser(prog="g1 start", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODES, required=True,
                   help="standing: on its own feet, we command the legs (built-in moves); FSM 0 and 1 blocked. "
                        "gantry: hanging, the legs never commanded; only FSM 0, 1, 4, 200. Bring-up (y/N): standing "
                        "0 -> 1 -> 4 -> 802, gantry 0 -> 1 -> 4 -> 200; /fsm ID switches the FSM, /mode the mode; neither mode changes the FSM")
    p.add_argument("--sim", action="store_true",
                   help="the twin instead of the robot: the same session code over DDS against the MuJoCo twin "
                        "(its window), this computer's speaker and mic for the live voice; the models are the real "
                        "ones. If it works here and not on the robot, look at the link (/status)")
    a = p.parse_args(argv)
    iface = None
    if not a.sim:
        iface = os.environ.get("UNITREE_IFACE")
        if not iface:
            p.error("set UNITREE_IFACE=<iface or IP> in .env (or --sim for the twin)")
        if is_loopback(iface):
            p.error("UNITREE_IFACE is loopback: for the twin, use g1 start --sim")
    with ExitStack() as stack:
        try:
            session, banner, twin = open_session(a.mode, sim=a.sim, stack=stack, iface=iface)
        except SystemExit as e:
            print(e)
            return 1
        console = Console(session)
        quit_on_signals(console)
        if twin is not None:
            def watch_twin():                    # its window closed (or it died): the session ends
                while twin.alive and not session.quit.is_set():
                    time.sleep(limits.get("fsm_poll_s"))
                if not session.quit.is_set():
                    console.request_quit("the twin stopped")
            threading.Thread(target=watch_twin, name="g1-twin-watch", daemon=True).start()
        from prompt_toolkit.patch_stdout import patch_stdout
        with patch_stdout(raw=True):
            console.start()
            try:
                print(banner)
                if session.start():
                    session.run()
                else:
                    print("not started")
            except SystemExit as e:
                print(e)
                return 1
            finally:
                session.quit.set()
                console.close()
    return 0
