# Skills

A skill teaches the robot one task. Its structure is Unitree RobotSkills'
([unitreerobotics/unitree_robotskills](https://github.com/unitreerobotics/unitree_robotskills) at
`f9f7c09f9ac6c0c86e651726d0b29f49669f9561`, `docs/skill-conventions.md`), which is the
[Agent Skills](https://agentskills.io/specification) standard:

```
skills/<robot>-<task>/
  SKILL.md           YAML frontmatter, then the instructions the model follows
  README.md          for people: install, calibrate, use, known limits
  safety.md          this skill's own safety boundary
  requirements.txt   its own dependencies, in its own venv (skills/<name>/.venv, git-ignored)
  scripts/ src/      its tools: run in that venv, in their own process, never in g1-lab's
  tests/             offline checks: no hardware, no network
  g1.json            what g1-lab needs beyond the standard: robot, needs, modes, source (imports)
```

`SKILL.md` must start with frontmatter holding `name` (lowercase letters, digits and single hyphens,
the folder's name) and `description` (what it does and when to use it, at most 1024 characters). The
only optional fields are `license`, `compatibility`, `metadata` and `allowed-tools`. Shell scripts must
parse (`bash -n`). Skills never depend on each other.

The name's first word is the robot: `g1` is ours (the 29-DoF G1, no hands); Unitree's `g1d` skills are
for the G1-D with Dex1 grippers and wrist cameras. A skill whose body this G1 lacks is imported and
listed, and refused with the reason when it is run.

```
g1 skill list                                       # every skill, and whether this G1 can run it
g1 skill import https://github.com/unitreerobotics/unitree_robotskills/tree/f9f7c09f9ac6c0c86e651726d0b29f49669f9561/skills/g1d-draw
g1 skill import https://example.org/skills.git#skills/g1-wave    # any git URL: the folder after #
g1 skill import ~/src/my-skills/skills/g1-wave                    # a folder
g1 skill check g1-wave                              # valid? builds its venv, runs its tests/ in it
```

An import copies the skill (no submodule) and writes `g1.json` `source`: the URL at the resolved
commit, the folder, the date and a digest of its files. Importing from the same repository again
updates it. An imported skill runs in `gantry` mode only until a person widens `modes` in its g1.json.

## Ours

`g1-point-at` (offered in g1 start), and, not yet tried on the robot (`"session": false`), `g1-point-at-the-laptop`,
`g1-find-the-mug`, `g1-find-and-point-at-the-laptop`, `g1-sit-in-the-chair` and `g1-point-at-what-you-hear`: no
scripts; the model works through each one `g1 tool` call at a time (`docs/writing-a-skill.md`), and its
`twin.json` holds the twin's room, voices and success criteria, which the model never sees. `g1-tpose`,
`g1-sixseven` and `g1-arms-up` are routines: a skill with a `routine.json`, played start to finish with no model
(`g1 run NAME`, `/routine NAME`, `g1 tool play_routine --routine NAME`; `docs/writing-a-routine.md`).

## Safeguards

Every skill, ours or imported, runs behind the same safeguards (`g1/skills/safeguards.py`):

- g1 start shows its `safety.md` and asks y/N before it runs, typed or chosen by the model; on the
  robot a skill without `safety.md` is refused.
- The twin first: on the robot it runs only once it has passed on the twin (`g1 start --sim`) in the
  same mode at its current version (a digest of its files). Passes go to `skills/<name>/passes.json`:
  commit it, since that is how the robot's computer knows. Any change to the skill needs a new pass.
- Gantry first: a skill that runs in gantry runs standing on the robot only after a gantry run on the
  robot the person at the keyboard judged right (asked after the run).
- The first motion of each robot session waits for a y/N.
- Esc and Ctrl-C end a running command's whole process group, then the safe return runs.
- A skill's commands run in a sandbox with no network: they move the robot only through `g1 tool`,
  so the dry-run, the limits and the modes hold.
