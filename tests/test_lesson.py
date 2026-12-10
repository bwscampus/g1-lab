"""g1 start's lessons (g1/lesson.py, Session's /lesson): the script's format, where the lesson is, and a lesson in a
session: read a part at a time, answered in between, steered by next/back/repeat/pause/resume/stop and Esc, and
nothing moved on the model's choice."""
import pytest

from g1.console import ParseError, parse
from g1.lesson import Lesson, LessonError, control_word, lesson_names, load, parse as parse_script
from g1.session import Command
from tests.test_session import FakeVoice, Runner, live, make

SCRIPT = """# Naming robots

Notes: sixth graders. Never read aloud.

## Hello
Hi everyone, I am a robot.
My makers call me G1.

[move: bow]

## Names

Robots get names from stories.

[ask: What would you call a robot?]

## Bye
[routine: tpose]
[pause]
Goodbye!
"""


def script(tmp_path, text=SCRIPT, name="demo"):
    d = tmp_path / name
    d.mkdir()
    (d / "lesson.md").write_text(text)
    return str(d)


# -- the format -------------------------------------------------------------------------------------

def test_a_script_is_sections_of_paragraphs_and_cues():
    s = parse_script(SCRIPT, "demo")
    assert s.title == "Naming robots" and s.notes == "Notes: sixth graders. Never read aloud."
    assert [x.title for x in s.sections] == ["Hello", "Names", "Bye"]
    hello = s.sections[0].steps
    assert [(x.kind, x.text) for x in hello] == [("say", "Hi everyone, I am a robot. My makers call me G1."), ("move", "bow")]
    assert [(x.kind, x.text) for x in s.sections[1].steps] == [("say", "Robots get names from stories."),
                                                             ("ask", "What would you call a robot?")]
    assert [x.kind for x in s.sections[2].steps] == ["routine", "pause", "say"]
    assert [c.text for c in s.cues("routine")] == ["tpose"] and s.cues("routine")[0].line == 18


@pytest.mark.parametrize("text, wrong", [
    ("## A\n[dance: wild]\n", ":2: unknown cue [dance]"),
    ("## A\n[ask]\n", "[ask] needs what"),
    ("## A\n[pause: 5]\n", "[pause] takes nothing"),
    ("## A\n[see the board]\n", "not a cue"),
    ("## A\n## B\nhello\n", "section 'A' is empty"),
    ("just notes\n", "no sections"),
    ("## A\n### deeper\n", "only one '# Title'"),
])
def test_a_wrong_script_is_refused_with_the_line(text, wrong):
    with pytest.raises(LessonError, match=None) as e:
        parse_script(text, "x")
    assert wrong in str(e.value)


def test_the_shipped_demo_parses_and_is_found_by_name():
    assert "lesson-demo" in lesson_names()
    s = load("lesson-demo")
    assert len(s.sections) >= 3 and s.notes
    assert all("<!--" not in st.text for sec in s.sections for st in sec.steps)
    with pytest.raises(LessonError, match="no lesson"):
        load("no-such-lesson")


# -- where the lesson is ----------------------------------------------------------------------------

def test_the_cursor_walks_steps_and_sections():
    lesson = Lesson(parse_script(SCRIPT))
    assert lesson.current().kind == "say"
    lesson.advance()
    assert lesson.current().text == "bow"
    lesson.advance()
    assert (lesson.section, lesson.step) == (1, 0)
    lesson.advance(); lesson.repeat()
    assert (lesson.section, lesson.step) == (1, 0)
    lesson.back()
    assert (lesson.section, lesson.step) == (0, 0)
    lesson.back()
    assert (lesson.section, lesson.step) == (0, 0)                 # the first section again
    lesson.next_section(); lesson.next_section()
    assert lesson.section == 2 and "section 3 of 3, 'Bye'" in lesson.where()
    lesson.next_section()
    assert lesson.done and lesson.current() is None
    with pytest.raises(LessonError, match="sections 1 to 3"):
        Lesson(parse_script(SCRIPT), 3)


def test_the_context_names_the_outline_and_where_it_is():
    lesson = Lesson(parse_script(SCRIPT), 1)
    ctx = lesson.context()
    assert "> 2. Names" in ctx and "  1. Hello" in ctx and "[ask: What would you call a robot?]" in ctx
    assert "You are at: Robots get names from stories." in ctx and "Notes from the teacher" in ctx


def test_control_words_are_whole_lines_only():
    assert control_word("Next!") == "next" and control_word("next please") == "next"
    assert control_word("Go back.") == "back" and control_word("continue") == "resume" and control_word("STOP") == "stop"
    assert control_word("what comes next") is None and control_word("stop it Tom") is None


def test_lesson_parses_in_the_console():
    assert parse("/lesson") == Command("lesson", [])
    assert parse("/lesson lesson-demo 3") == Command("lesson", ["lesson-demo", "3"])
    for bad in ("/lesson demo 0", "/lesson demo two", "/lesson a 1 2"):
        with pytest.raises(ParseError):
            parse(bad)


# -- a lesson in the session ------------------------------------------------------------------------

def tick_until_said(s, clock, n, limit=200):
    """Tick (the clock moving) until the robot has said ``n`` things or the lesson ends."""
    for _ in range(limit):
        if len(s.audio.said) >= n or s.lesson is None:
            return
        clock["t"] += 0.5
        s.lesson_tick()


def test_a_lesson_reads_part_by_part_and_runs_its_cues(tmp_path, capsys):
    runner = Runner()
    s, mic, clock = make(runner=runner)
    s.start_lesson(script(tmp_path))
    assert s.lesson is not None and s.lesson.section == 0
    s.lesson_tick()
    assert s.audio.said == ["Hi everyone, I am a robot. My makers call me G1."]
    s.lesson_tick()                                               # the gap: nothing yet
    assert len(s.audio.said) == 1 and s.counts["moves"] == 0
    clock["t"] += 3.0
    s.lesson_tick()
    assert s.counts["moves"] == 1                                 # [move: bow], typed-like: no y/N
    tick_until_said(s, clock, 3)
    assert s.audio.said[1:] == ["Robots get names from stories.", "What would you call a robot?"]
    tick_until_said(s, clock, 4)
    assert runner.runs and runner.runs[0][:2] == ("routine", "tpose")
    assert s.audio.said[3] == "Goodbye!"                          # the routine said nothing after itself
    tick_until_said(s, clock, 99)
    assert s.lesson is None and "lesson demo finished" in capsys.readouterr().out


def test_an_interruption_is_answered_with_the_lesson_and_then_it_goes_on(tmp_path):
    s, mic, clock = make(("say", {"text": "Great question! Names help us talk to robots."}))
    s.start_lesson(script(tmp_path))
    s.lesson_tick()
    s.chat("why do robots need names", "heard")
    assert s.model.tools[-1] == ["say", "lesson", "ignore"]       # it can only talk
    system = s.model.asked[-1][0]["content"]
    assert "You are teaching a lesson now" in system and "> 1. Hello" in system
    assert s.audio.said[-1] == "Great question! Names help us talk to robots."
    clock["t"] += 3.0
    s.lesson_tick()
    assert s.counts["moves"] == 1                                  # on from where it stopped


def test_typed_controls_steer_without_asking_the_model(tmp_path, capsys):
    s, mic, clock = make()
    s.start_lesson(script(tmp_path))
    s.handle(Command("chat", text="next"))
    assert s.lesson.section == 1 and s.model.asked == []
    s.lesson_tick()
    assert s.audio.said == ["Robots get names from stories."]
    s.handle(Command("chat", text="repeat"))
    s.lesson_tick()
    assert s.audio.said[-1] == "Robots get names from stories."
    s.handle(Command("chat", text="back"))
    assert s.lesson.section == 0
    s.handle(Command("chat", text="pause"))
    clock["t"] += 30
    s.lesson_tick()
    assert s.audio.said[-1] == "Robots get names from stories." and s.lesson.paused
    s.handle(Command("chat", text="resume"))
    s.lesson_tick()
    assert s.audio.said[-1].startswith("Hi everyone")
    s.handle(Command("chat", text="stop"))
    assert s.lesson is None and "/lesson" in capsys.readouterr().out


def test_the_model_may_steer_but_never_move_during_a_lesson(tmp_path):
    s, mic, clock = make(("move", {"move_id": 516}), ("lesson", {"action": "next", "say": "On we go!"}))
    s.start_lesson(script(tmp_path))
    s.chat("dance for us")
    assert s.counts["moves"] == 0 and s.counts["ignored"] == 1
    s.chat("can we go on to the next part")
    assert s.lesson.section == 1 and s.audio.said[-1] == "On we go!"


def test_esc_pauses_and_the_cut_off_part_is_read_again(tmp_path):
    s, mic, clock = make()
    demo = script(tmp_path)
    s.start_lesson(demo)
    s.lesson_tick()
    assert s.stop_speech() is True                                 # Esc with nothing running: a pause, queued
    s.handle(s.events.get_nowait())
    assert s.lesson.paused
    s.handle(Command("chat", text="resume"))
    clock["t"] += 3
    s.lesson_tick()
    assert s.counts["moves"] == 1 and len(s.audio.said) == 1       # the part was read whole: on to the cue

    def esc(*_):
        raise KeyboardInterrupt
    s2, _, clock2 = make()
    s2.start_lesson(demo)
    s2.speak = esc                                                 # Esc while the robot reads (SIGINT)
    s2.lesson_tick()
    assert s2.lesson.paused and s2.counts["stopped"] == 1
    del s2.speak
    s2.handle(Command("chat", text="resume"))
    clock2["t"] += 3
    s2.lesson_tick()
    assert s2.audio.said == ["Hi everyone, I am a robot. My makers call me G1."]    # read again


def test_a_lesson_that_would_move_the_base_never_starts(tmp_path, capsys):
    s, _, _ = make()
    s.start_lesson(script(tmp_path, "## A\n[routine: walkabout]\n"))
    assert s.lesson is None and "moves the base: never in a lesson" in capsys.readouterr().out
    s.start_lesson(script(tmp_path, "## A\n[routine: nope]\n", "b"))
    assert s.lesson is None and "no routine 'nope'" in capsys.readouterr().out


def test_gestures_are_skipped_in_the_gantry(tmp_path, capsys):
    s, _, clock = make(mode="gantry")
    s.start_lesson(script(tmp_path))
    assert "needs standing mode: skipped" in capsys.readouterr().out and s.lesson is not None
    tick_until_said(s, clock, 2)
    assert s.counts["moves"] == 0 and s.audio.said[1] == "Robots get names from stories."


def test_lesson_alone_lists_the_lessons_and_where_it_is(tmp_path, capsys):
    s, _, _ = make()
    s.handle(Command("lesson", []))
    assert "lesson-demo" in capsys.readouterr().out
    s.start_lesson(script(tmp_path), 2)
    s.handle(Command("lesson", []))
    out = capsys.readouterr().out
    assert "section 2 of 3" in out and "> 2. Names" in out


class LessonVoice(FakeVoice):
    def read(self, text):
        self.sent.append(("read", text))

    def instruct(self, text):
        self.sent.append(("instruct", text))


def test_the_live_voice_reads_word_for_word_and_a_talked_over_part_again(tmp_path, monkeypatch):
    monkeypatch.setattr("tests.test_session.FakeVoice", LessonVoice)
    s, voices, _ = live(engine="gpt-live")
    v = voices[0]
    s.start_lesson(script(tmp_path))
    assert v.sent[-1][0] == "instruct" and "You are teaching a lesson now" in v.sent[-1][1]
    s.lesson_tick()
    assert v.sent[-1] == ("read", "Hi everyone, I am a robot. My makers call me G1.")
    v.speaking = True
    s.handle(Command("voice", data=("user_delta", "wait why ")))   # a kid talks over it
    v.speaking = False
    s.now = lambda: 100.0
    s.lesson_tick()
    assert v.sent[-1] == ("read", "Hi everyone, I am a robot. My makers call me G1.")
    s.now = lambda: 200.0
    s.lesson_tick()
    assert s.counts["moves"] == 1


def test_a_speaker_that_never_reports_quiet_holds_the_lesson_only_so_long(tmp_path):
    s, mic, clock = make()
    s.start_lesson(script(tmp_path))
    mic.speaking = True                                            # its play_state 0 never came
    s.lesson_tick()
    assert s.audio.said == []
    clock["t"] += 16.0
    s.lesson_tick()
    assert len(s.audio.said) == 1


def live_lesson(tmp_path, monkeypatch, text=SCRIPT):
    monkeypatch.setattr("tests.test_session.FakeVoice", LessonVoice)
    s, voices, _ = live(engine="gpt-live")
    s.start_lesson(script(tmp_path, text))
    return s, voices[0]


def reads(v):
    return [m[1] for m in v.sent if m[0] == "read"]


def test_answers_streamed_after_a_question_do_not_read_it_again(tmp_path, monkeypatch):
    s, v = live_lesson(tmp_path, monkeypatch, "## A\n[ask: What would you call a robot?]\nThanks!\n")
    s.now = lambda: 0.0
    s.lesson_tick()
    assert reads(v) == ["What would you call a robot?"]
    s.now = lambda: 3.0
    s.lesson_tick()                                                # read whole: now waiting for answers
    assert s._lesson_wait == "room"
    for t, words in ((4.0, "I would call "), (4.2, "it Sparky")):   # one answer, streamed
        s.now = lambda t=t: t
        s.handle(Command("voice", data=("user_delta", words)))
    s.now = lambda: 10.0
    s.lesson_tick()
    assert reads(v) == ["What would you call a robot?", "Thanks!"]


def test_esc_during_a_live_question_reads_it_again_on_resume(tmp_path, monkeypatch):
    s, v = live_lesson(tmp_path, monkeypatch, "## A\n[ask: What would you call a robot?]\nThanks!\n")
    s.now = lambda: 0.0
    s.lesson_tick()
    v.speaking = True
    assert s.stop_speech() is True
    v.speaking = False
    s.handle(s.events.get_nowait())
    s.handle(Command("chat", text="resume"))
    s.now = lambda: 30.0
    s.lesson_tick()
    assert reads(v) == ["What would you call a robot?"] * 2


def test_a_part_too_long_for_the_live_voice_is_refused_at_load():
    with pytest.raises(LessonError, match=r":2: a part of \d+ characters"):
        parse_script("## A\n" + "word " * 400 + "\n")


def test_gpt_live_gets_long_instructions_in_pieces_none_dropped():
    from g1.voice.openai_live import CONTENT_MAX_CHARS, pieces
    text = "rules\n" + "word " * 700 + "\nthe current section"
    got = pieces(text, CONTENT_MAX_CHARS)
    assert len(got) > 1 and all(len(p) <= CONTENT_MAX_CHARS for p in got)
    assert " ".join(got).split() == text.split()


def test_gpt_live_gets_the_lesson_once_and_then_only_where_it_is(tmp_path, monkeypatch):
    s, v = live_lesson(tmp_path, monkeypatch)
    s.handle(Command("chat", text="next"))
    s.handle(Command("chat", text="next"))
    sent = [m[1] for m in v.sent if m[0] == "instruct"]
    assert len(sent) == 3 and "You are teaching a lesson now" in sent[0]
    assert all("You are teaching" not in m and "Notes" not in m for m in sent[1:])
    assert sent[2].startswith("Lesson update") and "section 3 of 3, 'Bye'" in sent[2]
    assert sent[2].endswith("You are at: [routine: tpose]")


WAITS = """## One
Hello.
[wait]
## Two
[ask: Any names?]
[wait]
Thanks!
"""


def test_a_wait_holds_until_next_even_after_questions(tmp_path):
    s, mic, clock = make(("say", {"text": "Good question!"}))
    s.start_lesson(script(tmp_path, WAITS))
    s.lesson_tick()
    assert s.audio.said == ["Hello."]
    tick_until_said(s, clock, 2, limit=40)                         # 20 s: it holds at the [wait]
    assert s.audio.said == ["Hello."] and s.lesson.section == 0
    s.chat("what is a prompt", "heard")                            # answered, and it still holds
    clock["t"] += 60
    s.lesson_tick()
    assert s.audio.said == ["Hello.", "Good question!"] and s._lesson_wait == "hold"
    s.handle(Command("chat", text="next"))
    s.lesson_tick()
    assert s.lesson.section == 1 and s.audio.said[-1] == "Any names?"
    clock["t"] += 60                                               # the [ask]'s wait passes; then the [wait] holds
    s.lesson_tick(); clock["t"] += 60; s.lesson_tick(); clock["t"] += 60; s.lesson_tick()
    assert s.audio.said[-1] == "Any names?" and s._lesson_wait == "hold"
    s.handle(Command("chat", text="next"))                         # mid-section: on past the [wait], not a section
    s.lesson_tick()
    assert s.audio.said[-1] == "Thanks!" and s.lesson.section == 1
