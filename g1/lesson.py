"""g1 start's lessons: a script a person writes (``lessons/<name>/lesson.md``), read aloud by the robot section by
section while it keeps talking with the class (``Session``: ``/lesson NAME [SECTION]``).

The format (lessons/README.md): ``# Title``; what comes before the first ``##`` is notes for the robot (context, never
read aloud); each ``## Section`` is read one paragraph (blank-line separated) at a time; cues on their own line:
``[pause]`` (wait for questions), ``[wait]`` (hold until the teacher says next), ``[ask: QUESTION]`` (ask the class, wait for answers), ``[move: NAME]`` (a built-in,
by name or id) and ``[routine: NAME]`` (an upper-body routine). A lesson is not a skill: it moves nothing itself; its
cues run through the session's checked path, and a routine with a base track is refused when the script loads.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from g1.core import limits
from g1.core.limits import ROOT

LESSONS = ROOT / "lessons"
FILE = "lesson.md"
CUES = ("pause", "wait", "ask", "move", "routine")
CUE_ARGS = {"pause": False, "wait": False, "ask": True, "move": True, "routine": True}
CONTROLS = ("next", "back", "repeat", "pause", "resume", "stop")
_ALIASES = {"continue": "resume", "go on": "resume", "keep going": "resume", "again": "repeat",
            "previous": "back", "go back": "back", "skip": "next"}
_CUE = re.compile(r"^\[\s*([A-Za-z]+)\s*(?::\s*(.*?))?\s*\]$")


class LessonError(ValueError):
    pass


@dataclass(frozen=True)
class Step:
    kind: str                          # say | pause | ask | move | routine
    text: str = ""                     # say: the words; ask: the question; move, routine: the name
    line: int = 0


@dataclass
class Section:
    title: str
    steps: list[Step] = field(default_factory=list)

    def text(self) -> str:
        """The section as the model sees it: what is read, and the cues in brackets."""
        return "\n".join(s.text if s.kind == "say" else f"[{s.kind}{': ' + s.text if s.text else ''}]" for s in self.steps)


@dataclass
class Script:
    name: str
    title: str
    notes: str
    sections: list[Section]
    path: Optional[Path] = None

    def cues(self, kind: str) -> list[Step]:
        return [s for sec in self.sections for s in sec.steps if s.kind == kind]


def _clean(text: str) -> str:
    return " ".join(text.replace("**", "").replace("`", "").split())


def parse(text: str, name: str = "lesson", path: Optional[Path] = None) -> Script:
    """A lesson script from its markdown; LessonError names the line of anything wrong."""
    where = str(path or name)
    title, notes, sections = "", [], []
    para: list[str] = []

    def flush():
        if para:
            words = _clean(" ".join(t for _, t in para))
            _fits(words, para[0][0])
            if words:
                sections[-1].steps.append(Step("say", words, para[0][0]))
            para.clear()

    def _fits(words: str, n: int) -> None:
        most = int(limits.get("lesson_part_max_chars"))
        if len(words) > most:
            raise LessonError(f"{where}:{n}: a part of {len(words)} characters: split it into paragraphs of at most "
                              f"{most} (the live voice is given one part at a time)")

    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if line.startswith("<!--") and line.endswith("-->"):
            continue
        if line.startswith("## "):
            if sections:
                flush()
            sections.append(Section(_clean(line[3:]) or f"Section {len(sections) + 1}"))
            continue
        if line.startswith("# ") and not sections and not title:
            title = _clean(line[2:])
            continue
        if line.startswith("#"):
            raise LessonError(f"{where}:{n}: only one '# Title' and '## Section' headings")
        if not sections:
            if line:
                notes.append(line)
            continue
        m = _CUE.match(line)
        if m:
            flush()
            kind, arg = m.group(1).lower(), _clean(m.group(2) or "")
            if kind not in CUES:
                raise LessonError(f"{where}:{n}: unknown cue [{kind}]; the cues: [pause], [wait], [ask: QUESTION], "
                                  "[move: NAME], [routine: NAME]")
            if CUE_ARGS[kind] and not arg:
                raise LessonError(f"{where}:{n}: [{kind}] needs what: [{kind}: ...]")
            if not CUE_ARGS[kind] and arg:
                raise LessonError(f"{where}:{n}: [{kind}] takes nothing after it")
            _fits(arg, n)
            sections[-1].steps.append(Step(kind, arg, n))
        elif line.startswith("[") and line.endswith("]"):
            raise LessonError(f"{where}:{n}: not a cue: {line} (the cues: [pause], [wait], [ask: QUESTION], [move: NAME], "
                              "[routine: NAME])")
        elif line:
            para.append((n, line))
        else:
            flush()
    if sections:
        flush()
    if not sections:
        raise LessonError(f"{where}: no sections: start each with '## Title'")
    for s in sections:
        if not s.steps:
            raise LessonError(f"{where}: section {s.title!r} is empty")
    return Script(name, title or name, " ".join(notes), sections, path)


def lesson_names() -> list[str]:
    return sorted(d.name for d in LESSONS.iterdir() if (d / FILE).is_file()) if LESSONS.is_dir() else []


def find(name: str) -> Path:
    """``name`` (a folder under lessons/) or a path to a lesson file or its folder."""
    p = Path(name).expanduser()
    for cand in (LESSONS / name / FILE, p / FILE, p):
        if cand.is_file():
            return cand
    raise LessonError(f"no lesson {name!r}: lessons/<name>/{FILE} (there: {', '.join(lesson_names()) or 'none'})")


def load(name: str) -> Script:
    path = find(name)
    lesson = path.parent.name if path.name == FILE else path.stem
    return parse(path.read_text(encoding="utf-8"), lesson, path)


def control_word(text: str) -> Optional[str]:
    """A whole line that is one of the controls (next, back, repeat, pause, resume, stop), else None."""
    t = re.sub(r"[^a-z ]", "", text.lower()).strip()
    t = " ".join(t.split())
    for prefix in ("please ", "robot "):
        t = t.removeprefix(prefix)
    t = t.removesuffix(" please")
    t = _ALIASES.get(t, t)
    return t if t in CONTROLS else None


class Lesson:
    """Where the robot is in a script: the section and the step in it (the next to run)."""

    def __init__(self, script: Script, section: int = 0) -> None:
        if not 0 <= section < len(script.sections):
            raise LessonError(f"{script.name} has sections 1 to {len(script.sections)}")
        self.script, self.section, self.step = script, section, 0
        self.paused = False
        self.done = False

    @property
    def current_section(self) -> Section:
        return self.script.sections[min(self.section, len(self.script.sections) - 1)]

    def current(self) -> Optional[Step]:
        """The step to run next (None when the lesson is over)."""
        if self.done:
            return None
        return self.current_section.steps[self.step]

    def advance(self) -> None:
        """The current step is done: on to the next (the next section's first, or the end)."""
        if self.done:
            return
        self.step += 1
        if self.step >= len(self.current_section.steps):
            self.next_section()

    def next_section(self) -> None:
        self.step = 0
        if self.section + 1 >= len(self.script.sections):
            self.done = True
        else:
            self.section += 1

    def back(self) -> None:
        """The previous section from its start (the first one again when there is none)."""
        self.done = False
        self.section, self.step = max(0, self.section - 1), 0

    def repeat(self) -> None:
        """The current section again from its start."""
        self.done = False
        self.step = 0

    def where(self) -> str:
        if self.done:
            return f"{self.script.name}: finished"
        n = len(self.script.sections)
        return (f"{self.script.name}: section {self.section + 1} of {n}, {self.current_section.title!r}, "
                f"step {self.step + 1} of {len(self.current_section.steps)}" + (" (paused)" if self.paused else ""))

    def at(self) -> str:
        """The step it is at, as the model is told it."""
        here = self.current()
        if here is None:
            return "The lesson is finished."
        return f"You are at: {here.text if here.kind == 'say' else '[' + here.kind + (': ' + here.text if here.text else '') + ']'}"

    def context(self) -> str:
        """The lesson as the model is told it: the title, the notes, the outline and the current section."""
        outline = "\n".join(f"{'>' if i == self.section else ' '} {i + 1}. {s.title}"
                            for i, s in enumerate(self.script.sections))
        at = self.at()
        return (f"Lesson: {self.script.title}\n" + (f"Notes from the teacher: {self.script.notes}\n" if self.script.notes else "")
                + f"Sections (> is the current one):\n{outline}\n"
                + f"The current section, {self.current_section.title!r}:\n{self.current_section.text()}\n{at}")
