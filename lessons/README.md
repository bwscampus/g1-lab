# Lessons

A lesson is a script the robot teaches in `g1 start`: it reads it aloud a part at a time and keeps talking with the
class in between. It is a session command, not a skill: it moves nothing itself, the model only talks while it runs
(no moves, routines, tasks, camera or web on its own choice), and nothing in a lesson moves the base.

    /lesson                      the lessons, and where the running one is
    /lesson lesson-demo          teach lessons/lesson-demo/lesson.md from the start
    /lesson lesson-demo 3        ... from section 3 (after a stop, or to rehearse one part)

The file is read afresh at each `/lesson`, so an edit counts without restarting `g1 start`.

## The format: `lessons/<name>/lesson.md`

```markdown
# The lesson's title

Notes for the robot (never read aloud): who the class is, the goal, facts it may use to answer questions.

## A section's title

A paragraph is read aloud in one go. Keep each to two or three sentences:
the class can interrupt between paragraphs, and a talked-over one is read again.

[ask: A question for the class?]

## Next section
...
```

- `# Title` (once), then `## Section` headings; every section needs something in it.
- Text before the first `##` is notes: context for answering questions, never read.
- Paragraphs (separated by a blank line) are read one at a time, word for word. `**bold**` and backticks are dropped.
- `<!-- ... -->` on one line is a comment.
- Cues, each alone on its line:

| cue | what happens |
|---|---|
| `[wait]` | holds until you type or say `next` (questions are still answered meanwhile); put it where a slide changes |
| `[pause]` | waits for questions; goes on once nobody has spoken for `lesson_wait_s` (configs/limits.json), or at `next` |
| `[ask: QUESTION]` | asks the class, waits for answers as `[pause]` does, answers them briefly |
| `[move: NAME]` | a built-in gesture, by name or id (`/skills` lists them; standing mode only, skipped in gantry). Use stationary gestures only (greet, bow, salute), never a dance that steps |
| `[routine: NAME]` | an upper-body routine skill (`skills/` with a `routine.json`); one with a base track is refused when the lesson loads |

A wrong cue, an unknown routine or an empty section is an error naming the line when you type `/lesson`, never in
the middle of class. A move this robot does not have, or one the mode does not allow, is a warning then and is
skipped. (The twin's stand-in moves are `twin wave` and `twin shake`, so a robot gesture is skipped in `--sim`.)

## During the lesson

- Someone interrupts: the robot answers in a sentence or two, in sixth-grade words, then the lesson goes on from
  where it stopped.
- Type (or say, as the whole sentence): `next` (next section), `back` (previous section), `repeat` (this section
  again), `pause`, `resume`, `stop` (end the lesson). The model also takes "can you say that again?" and the like.
- **Esc** stops what the robot is saying or doing and pauses the lesson; `resume` reads the cut-off part again.
- Lost? `/lesson` shows the section; `/lesson NAME N` starts again at section N.
- The live voice (`gpt-live`) may paraphrase a part; `/voice unitree` (the robot's own TTS) reads it exactly.
