# Writing a skill

A skill is a folder under `skills/` in Unitree RobotSkills' structure (the Agent Skills standard, as
of unitreerobotics/unitree_robotskills@`f9f7c09`; `skills/README.md` has the format and the importer).
Ours have no code: a `SKILL.md` the model follows, the robot's tools doing the moving, one `g1 tool`
call at a time. `g1 start` runs it: the model may choose it, or you call it with `/skill NAME [REQUEST]`.
A fixed motion with no model in it is a **routine**: a skill with a `routine.json`
(`docs/writing-a-routine.md`). How a run goes, and what a skill's own scripts may do, is
`docs/skill-runner.md`.

```
mkdir skills/g1-find-the-marker              # SKILL.md, safety.md, g1.json, twin.json (below)
g1 skill check g1-find-the-marker            # valid? its venv and its offline tests
g1 start --mode standing --sim               # on the twin, then: /skill g1-find-the-marker
g1 start --mode standing                     # on the robot (after a twin pass), then: /skill g1-find-the-marker
```

## The files

`SKILL.md`: frontmatter, then what the model reads (its system prompt carries it):

```
---
name: g1-find-the-marker
description: "Find the marker and stop in front of it. Use when someone asks for the marker (standing only: it walks)."
---

# Find the marker

Look around with `g1 tool look`, walk with `g1 tool walk_forward` and `g1 tool turn`; stop about 0.5 m from it.
```

`name` is the folder's (the robot first: `g1` is ours, the 29-DoF G1 with no hands); `description` says
what it does and when to use it (the menus and the session's model read it). `safety.md` is its safety
boundary: rules for the robot's behaviour ("never walk backward without looking back first"), shown to
the person (y/N) before every run and to the model in its system prompt. A skill without one is refused
on the robot.

`g1.json` (what g1-lab needs beyond the standard; the model sees `objective` only):

```json
{"robot": "g1", "objective": "find the marker and stop in front of it", "modes": ["standing"],
 "max_decisions": 30, "max_time_s": 600}
```

`twin.json` (the twin only; never sent to the model, and the runner's `read_file` and sandbox refuse it):

```json
{"scene": "room", "objects": ["marker@1.2,-0.8"], "notes": "for people; the model never sees this"}
```

| key | file | meaning |
|---|---|---|
| `objective` | g1.json | the goal in one line, sent with every observation (needs a model key). Without it the person's request is, else the description. |
| `fill` | g1.json | slots the objective names as `{name}`: `{"object": {"note": "what to point at, as the person named it", "default": "laptop"}}`. g1 start fills them from the request (the model's `run_skill` arguments, or `/skill g1-point-at water bottle`: the rest of the line fills the first slot) and refuses the skill without them; a run without them (the twin's scoring) uses each `default`, so a `success` is scored on the default. |
| `modes` | g1.json | required: the `--mode`s it runs in. `["standing"]` when it walks or sits (it commands the legs); `["gantry", "standing"]` when the arms and waist are enough (in gantry the walking tools are not offered). An imported skill starts as `["gantry"]` until a person widens it. |
| `walks` | g1.json | `false`: the base is never driven, in any mode: no `move`, `walk_forward`, `turn` or `sit`. Default `true`. |
| `turns_waist` | g1.json | `false`: the waist is locked straight and stiff (`waist_lock_kp`/`kd` in every arm_sdk message), and `look`, `point_to` and `arm_path` are not offered. Default `true`. |
| `tilts_waist` | g1.json | `false`: the waist's roll and pitch are held at 0, the whole waist stiff; yaw still turns (`look`, `point_to`). Tilting the torso tipped the robot; `g1-point-at` uses it. Default `true`. |
| `hears` | g1.json | `true`: the run listens: the robot's speech recognition (`rt/audio_msg`) reaches the model as `heard` in every observation, and `listen` is offered. On the robot, voice interaction must be on in the Unitree app. |
| `camera` | g1.json | every observation carries a fresh head-camera image (default: yes for ours, no for imported ones). |
| `session` | g1.json | `false` keeps it out of g1 start's menus (not yet tried on the robot). Default `true`. |
| `max_decisions`, `max_time_s` | g1.json | the budget; a rejected reply costs a decision too. `max_time_s` stops the run (with the safe return). |
| `needs` | g1.json | the body it needs (`grippers`, `wrist_cameras`, ...): a part this G1 lacks refuses it, with the reason. |
| `source` | g1.json | written by `g1 skill import`: the URL at the resolved commit, the folder, the date and a digest. |
| `scene`, `objects` | twin.json | the twin's room (`g1 twin fetch` once) and what to put in it: `name@x,y[,z]` (`mug`, `marker`, `cracker_box`, `mustard`, `pencil`, `chair`, `laptop`; chair and laptop face the start). z defaults to the floor; the table's top is at z = 0.77 (its centre is x 2.2, y −1.5, 1.2 × 0.7 m). The room spans x −2..4, y −3..3. |
| `start` | twin.json | where the robot starts, `[x, y, yaw_deg]` (default the origin facing +x). |
| `camera_size` | twin.json | the twin's head camera, `"HxW"` (default `480x640`; the robot streams `720x1280`). |
| `voices` | twin.json | a person speaking to it, `[{"at_s": 5, "text": "Point at the mug."}, ...]`, each line heard on `rt/audio_msg` `at_s` after the takeover, as the robot's speech recognition publishes it. |
| `success` | twin.json | what counts as done, scored from the simulator's truth every tick (`outcome_source: twin`). `point_at` with `within_deg` and `for_s`; `requests` (with `voices`); `feet_drift_max_m`, `feet_yaw_drift_max_deg`; `no_contact`. Angle criteria pass up to `success_margin_deg` beyond their number. A fall always fails. |
| `notes` | twin.json | for people: how it is set up on the twin and the robot, and what the model is not told. |

**The model knows only what the robot can sense.** `SKILL.md`, `safety.md`, `README.md` and the
objective are model-readable: write rules and goals there ("find a free-standing chair"), never where
things are ("the chair 1.5 m ahead"). World facts for people go in twin.json `notes`.
`tests/agent/test_what_the_model_knows.py` guards it.

## The safeguards

Every skill, ours or imported, runs behind the same safeguards (`g1/skills/safeguards.py`): its
`safety.md` shown with a y/N before it runs; on the robot, only after a twin pass in the same mode at
its current version (`skills/<name>/passes.json`, recorded by a passing `--sim` run: commit it), and
standing only after a gantry run on the robot the person approved (g1 start asks after the run; `g1 run`
records no robot pass); twin passes are per mode; the first motion of each robot
session waits for a y/N; Esc and Ctrl-C end its commands' process group, then the safe return runs. A
twin pass is the twin's `success` when the skill has one, else a run the model finished with no fall and
no limit violation. Any change to the skill's files needs a new pass.

## What a run produces

`skills/<name>/runs/<ts>_<env>_<...>/` (`<env>`: `sim` or `robot`) and one line in
`skills/<name>/results.jsonl` (both git-ignored). Every run has `summary.json`, `config.json` (the system
prompt with SKILL.md, the tools, limits, model, the skill's digest and a restorable code snapshot),
`trace.npz`, one `step_NNNN.json` + `.png` per query to the model, and `work/` (what its commands wrote).
See `docs/architecture.md`, "The record".

A run on the twin asks nothing: it is kept, and its outcome is the twin's verdict when the skill has
`success`; otherwise `unreviewed`. `summary.json` keeps the model's own conclusion (`model_outcome`) and
`false_done` (it said done, the twin disagreed). A run on the robot from g1 start is kept `unreviewed`;
label it afterwards (`g1.agent.task.label_run`).

## Demos: what earlier runs teach the next

A successful run can become a **demo** of its skill: the next run's model is shown it, at the head of
every request (its tool calls, its notes, what it was shown back, a few of its frames). Only a success
counts: one the twin scored or one you labelled. A person chooses; nothing is promoted on its own.

```python
from g1.agent.demos import promote
promote("skills/g1-point-at-the-laptop/runs/20261030-074440_sim_find-the-laptop-by-turning-your-_success")
# -> skills/g1-point-at-the-laptop/demos/<run>/ (demo.json + its frames; commit it)
```

* A demo is shown only to runs in the same place it came from (twin to twin, robot to robot), the
  fewest decisions first, then the newest, at most `agent.demos_max` (`configs/model.json`; 0 turns them off).
* A demo carries the model's own words and what it was shown, never the host's truth: no measured base
  pose, no twin verdict or criteria, no `success`, not the done summary or hindsight.
* Each run's `config.json` records which demos it was shown (`demos.ids`).

## Measuring

g1-training's `g1t bench` ([bwscampus/rl-training](https://github.com/bwscampus/rl-training)) is parked:
it still reads the retired `tasks/` and has not moved to skills. Until it does, measure a skill by
running it on the twin (`g1 start --sim`) and reading its `results.jsonl`.

## Writing a good skill

* Say what done looks like ("stop in front of it", "with the mug in the lower third of the image").
  `done` is the model's conclusion; it calls it when its image matches your words.
* Put rules in `safety.md`, not facts about the room. The head camera looks 48° down, so the robot
  cannot see behind it or on a table more than about 1.5 m away: write rules that make it look ("look
  back before walking backward", "walk closer to inspect things on furniture").
* Run it with `g1 start --sim` (the MuJoCo window shows it), then on the robot (`/camera on`) only after
  reading `docs/running-on-the-robot.md`. `--mode gantry` never walks.
* The robot's tools are the same in every skill (`g1/tools/`, `g1 tool help`), plus `play_routine` for the
  upper-body routine skills (on the robot each keeps its own safeguards). If a skill needs a motion the
  menu lacks, that is a tool or a routine to write, not a line to add.
