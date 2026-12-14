# Writing a routine

A routine is our reference motion: a skill (`skills/g1-NAME/`, `docs/writing-a-skill.md`) with a
`routine.json` (and, for a recorded motion, a `motion.npz`), no code. Beside it: `SKILL.md` (frontmatter
`name` and `description`; the body says how to play it), `safety.md` (shown with a y/N before it plays)
and `g1.json` (`{"robot": "g1", "modes": [...]}`, the same modes as routine.json). It plays start to
finish with no model in the loop: `g1 run NAME` plays it, `g1 start` can choose it (or you, with
`/routine`), and a skill's model can play an upper-body one as a single step
(`g1 tool play_routine --routine NAME`).

```
mkdir skills/g1-salute                 # SKILL.md, safety.md, g1.json, routine.json
g1 skill check g1-salute               # valid? (g1.json modes must match routine.json's)
g1 run g1-salute --sim --mode gantry   # on the twin, fully checked; a clean run records its gantry twin pass
g1 run g1-salute --mode gantry         # on the robot, hanging (an upper-body routine), after that pass
```

Like every skill, a routine plays on the robot only after it passed on the twin in the same mode at
its current version (`skills/NAME/passes.json`: commit it), and standing only after a gantry run on the
robot you approved (g1 start asks after a gantry `/routine` run; `g1 run` records no robot pass); a twin
pass is per mode (`g1 run NAME --sim` alone is standing). Played from another skill (`play_routine`), it
keeps those safeguards.

A built-in is different: it comes with the robot and runs on Unitree's controller (g1 start's `/move`).
A skill without a routine.json is different too: the model decides each step.

## routine.json: a timeline of tracks

```json
{
  "notes": "Right hand to the brow in a salute, held, then down. The first line is what talk's menu shows.",
  "modes": ["gantry", "standing"],
  "tracks": {
    "upper_body": {"keyframes": [
      {"t": 1.5, "joints": {"right_shoulder_pitch": -1.2, "right_shoulder_roll": -0.3, "right_elbow": -0.6}, "label": "salute"},
      {"t": 3.5, "joints": {"right_shoulder_pitch": -1.2, "right_shoulder_roll": -0.3, "right_elbow": -0.6}, "label": "holding"},
      {"t": 5.0, "joints": {"right_shoulder_pitch": 0.2, "right_shoulder_roll": -0.2, "right_elbow": 1.28}, "label": "down"}
    ]},
    "base": [],
    "onboard": []
  }
}
```

`modes` (required) is the `--mode`s it plays in: a routine with a `base` window commands the legs, so it
lists only `["standing"]` (listing gantry is a load error); arms, waist and onboard gestures may list both.

Each track is one level of control the SDK offers:

| track | what it does | how it runs |
|---|---|---|
| `upper_body` | waist and arm joint targets (the joint names in `g1/core/config.py:JOINTS`, within their limits). `keyframes`: `t` is when the pose is **reached**, in seconds from the start; between keyframes the motion is eased; a joint a keyframe leaves out keeps its previous target. Or `samples`: `"motion.npz"` with `t` [N], `q` [N, J] and `joints` [J] names, a recorded or trained motion, reached smoothly at its first sample and then played linearly sample to sample (at most `routine_sample_rate_max_hz`, the 50 Hz control rate). | arm_sdk, the weight blended in and out by the takeover and handback; Unitree's controller keeps the robot balanced. |
| `base` | velocity windows `{"t0", "t1", "vx", "vy", "vyaw"}` (m/s, m/s, rad/s; within `base_vx_max`, `base_vy_max`, `base_vyaw_max`). | LocoClient `Move`. `--mode standing` only: its `modes` must be `["standing"]`. |
| `onboard` | `{"t", "call": "WaveHand" \| "ShakeHand", "seconds", "args"}`: an onboard gesture at time `t`. The timeline pauses there: the arms are handed to the onboard controller (`gesture_ramp_s`), the gesture plays for `seconds`, the arms are taken back, then the timeline goes on. | LocoClient, allow-listed (`config.LOCO_METHODS`). |
| `full_body` | all 29 joints. Kept in the format so recorded or trained full-body motions have a place; **playing one is refused** until a tracking controller exists (open-loop full-body playback with Unitree's balance off would drop the robot). | not yet. |

Rules the loader checks (`g1/routines.py`, before anything moves):

* With an `upper_body` track, every base `t0`/`t1` and every onboard `t` falls **on a keyframe
  (or sample) time**: a smooth segment is never split. Put a keyframe where a window starts and
  ends (repeat the pose to hold it).
* A gesture never starts inside a base window.
* At most `routine_keyframes_max` keyframes and `routine_duration_max_s` in all.
* Angles within each joint's limits; legs only in `full_body`.

## What happens when it plays

* The routine compiles to the same `Segment`s every tool plays (`compile_segments`), and the
  whole of it is **dry-run** through the joint monitor from the commanded start pose before the
  takeover: a joint limit, a command speed over `command_vel_max` or a base speed over the
  ceiling refuses the routine and nothing moves.
* Then: the takeover (the weight 0 to 1 holding the pose the arms are in), the routine, the right
  arm lowered if it ends pointing, the handback (1 to 0 holding where it ended). Nothing moves the
  arms to a neutral pose that the routine does not say: start from where the arms are, or make
  the stand pose your first keyframe.
* Ctrl-C (in `g1 run`; in `g1 start`, Esc or Ctrl-C) runs the safe return: from the last commanded pose to the stand
  pose, the weight to 0, the base stopped.
* Runs land under `skills/NAME/runs/` (git-ignored) with `summary.json`, `config.json` and
  `trace.npz`; g1-training's `g1t trace compare` compares two of them (the twin's and the robot's).

`skills/g1-tpose` and `skills/g1-sixseven` are the examples: keyframes written out from the presets
they used to be; `skills/g1-arms-up` holds a pose for about 2 minutes.
