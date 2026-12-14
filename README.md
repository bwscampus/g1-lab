# g1-lab

A Unitree G1 (29-DoF) that a vision-language model drives one **tool** at a time, in
GPT-Policy's shape ([arXiv:2609.19138](https://arxiv.org/abs/2609.19138), see
[Acknowledgements](#acknowledgements)): the model looks at the head camera and the joint
state, picks a tool from a menu and fills in its arguments; the host plans the motion,
checks it against the joint and speed limits, runs it, waits for the joints to settle and
reports what happened; the model looks again. `g1 start` sits on top, a Claude-Code-style session:
the robot listens and you type, and for each thing said it answers or chooses what the robot does: a built-in (Unitree's own dances and walking),
a routine (our fixed joint motion) or a skill. All of it runs on a MuJoCo twin of the robot and on the robot.

```
g1 start --mode standing             # the session: it listens, you type (/help); Esc stops a skill, Ctrl-C twice exits
g1 start --mode standing --sim       # the same session on the twin, in the MuJoCo window (/skill g1-point-at laptop: needs a model key)
g1 run g1-tpose --sim                # a routine on the twin, in the MuJoCo window: the robot code, over DDS
g1 run g1-tpose --mode gantry        # the routine on the robot, hanging in a gantry (never walks); --view: its camera
g1 twin fetch                        # once: the twin's model, walker and room
g1 skill list|import SOURCE|check NAME   # the skills in skills/; import one from Unitree RobotSkills or any git repo
g1 tool help                         # the robot's tools as command lines (what a skill moves the robot with)
```

That is the whole command line. In g1 start, `/skill NAME [REQUEST]` runs a skill, `/routine NAME` a routine, `/move` a built-in, `/status`
asks whether it is the link or the robot refusing (read-only), `/lidar on` maps with the head lidar
(a live 3D view at :8766; `off` saves the map), `/help` lists the rest. `g1 run` plays routine skills only.
Measuring and training live in [bwscampus/rl-training](https://github.com/bwscampus/rl-training)
(`g1-training/`: `g1t bench SUITE`, parked until it is moved to skills: it still reads the retired `tasks/`; `g1t trace compare RUN_A RUN_B` says how far
the twin is from the robot); it depends on this repo, never the reverse. Everything else lives in a file: what a skill does in its
`SKILL.md` and `g1.json`, every number and default in `configs/limits.json`, which model is asked in
`configs/model.json`, and in
`.env` only what is private to one machine: the model's key and the robot's address and key. `G1_VERBOSE=1` prints every SDK call and a health line a second.

The words to know, the first two GPT-Policy's:

* a **tool** is a bounded program with parameters — a name, a prompt, a JSON-schema
  `params` and a `segments()` method in one Python class. It ends by construction (a motion
  has a duration) and never watches the camera while it runs: the model is the closed loop.
  **Students write tools**: a file in `g1/tools/`.
* a **skill** is a folder under `skills/` in Unitree RobotSkills' structure (the Agent Skills
  standard): a `SKILL.md` the model follows, a `safety.md`, a `g1.json` (its objective, modes and
  budget) and, for the twin, a `twin.json` the model never sees. The model works through it one
  `g1 tool` call at a time, shown the **demos** a person promoted from earlier successful runs.
  A skill may bring scripts of its own; they run in its own venv, in a sandbox with no network.
  **Students write skills**, and `g1 skill import` brings in Unitree's.
* a **routine** is a skill with a `routine.json`: our reference motion as a timeline (upper-body
  joint keyframes or recorded samples, base velocity windows, onboard gestures), played start to
  finish with no model.
* a **built-in** comes with the robot: Unitree's stored dances and gestures, and its walking.

The menu the model gets: `move`, `arm_path`, `hold`, `check`, `say` (the onboard
text-to-speech), `wave_hand`/`shake_hand` (onboard gestures), `play_routine` (an upper-body routine skill),
`done`, `give_up`.

## Install

Python 3.10+ on macOS or Linux (developed on macOS, Python 3.10 in conda).

### 1. The twin — everyone

```
conda create -n g1 python=3.10 -y && conda activate g1     # or: python3 -m venv .venv && source .venv/bin/activate
git clone https://github.com/bwscampus/g1-lab.git && cd g1-lab
pip install -e ".[sim,dev]"                                # numpy, jsonschema, Pillow, MuJoCo (+ mjpython on macOS), onnxruntime, pytest
g1 twin fetch                                              # the twin's G1 model, walker and room, into assets/
```

`--sim` needs `unitree_sdk2py` too (step 3, the control part): the twin is a separate process the
robot code talks to over DDS on the loopback interface, exactly as it talks to the G1.

The twin is unitree_mujoco's 29-DoF G1 (free base, torque motors at the real limits) behind a
stand-in for the onboard controller, which answers LocoClient and AudioClient, blends arm_sdk,
stands, and walks with NVIDIA's GR00T whole-body controller (two small networks, Balance and
Walk, on the CPU; they see the arms, so a moving arm doesn't knock it over). Nothing is pinned or
slid: a base command makes it step, the arms sag at arm_sdk's kp 60 as the robot's do, and a bad
motion can knock it over, which fails the run. `g1 twin fetch` copies the model from a
`unitree_mujoco` clone next to this repo if there is one, else downloads it and the walker from
pinned commits (sha256-checked; the walker's weights are under the NVIDIA Open Model License). Check:

```
g1 run g1-tpose --sim                # the MuJoCo window opens, the arms go out to a T and back, PASS, it closes
pytest                               # ~120 tests on the twin in-process, headless (~2 min); pytest -m dds: over DDS
```

### 2. The model — to run a skill

```
cp .env.example .env            # git-ignored; exported variables win over it
```

Put a Hugging Face token in it (`HF_TOKEN=hf_...`; a fine-grained token with "Make calls to
Inference Providers", from https://huggingface.co/settings/tokens), or an OpenRouter key
(`OPENROUTER_API_KEY=sk-or-...`) and set `"provider": "openrouter"` in `configs/model.json`. That
file holds the provider, a model id for each, `reasoning_effort`, `max_tokens` and `temperature`;
every other setting is in `configs/limits.json` (see `docs/vision-model.md`). Then:

```
g1 start --mode standing --sim       # then /skill g1-point-at laptop: a whole skill on the twin; recorded
```

### 3. The robot — control, then the camera

**Network.** Plug into the G1 (or join its network) so the laptop has an address on
`192.168.123.x`; `ifconfig`/`ip a` shows the interface (`en7`, `eth0`, ...). Put it in `.env`
as `UNITREE_IFACE=en7`, and the robot's address as `UNITREE_ROBOT_IP=192.168.123.161` for the
camera.

**Control: `unitree_sdk2py`.** Not on PyPI. It needs CycloneDDS 0.10.x, which on macOS (and
on Linux without a system package) is built from source first:

```
cd ~/Robotics
git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x
cd cyclonedds && mkdir build install && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=../install && cmake --build . --target install
export CYCLONEDDS_HOME=~/Robotics/cyclonedds/install            # needed for the next step

cd ~/Robotics
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python && pip install -e .                      # installs cyclonedds==0.10.2 against CYCLONEDDS_HOME
```

Check without moving anything: `g1 start --mode standing`, then `/status` (read-only; prints the LowState
rate, the FSM and a one-line verdict — `docs/running-on-the-robot.md` says what each means). Then the first
motion. A skill runs on the robot only after it passed on the twin in the same mode (each passing `--sim`
run records its mode's pass in `skills/g1-tpose/passes.json`: commit it), and standing only after a gantry
run on the robot you approved in g1 start (it asks after the run; `g1 run` records no robot pass):

```
g1 run g1-tpose --sim --mode gantry  # the twin, hanging: the gantry twin pass
g1 run g1-tpose --sim                # the twin, standing: the standing twin pass
g1 start --mode gantry               # hanging, then /routine g1-tpose; answer y if it did what it should
g1 run g1-tpose --mode standing      # then on its feet, under its own controller
```

**Camera: `unitree_webrtc_connect`.** Also not on PyPI; it brings `aiortc` and PyAV, which
decode the robot's H.264 stream. (It also pulls in `opencv-python` as a dependency of its own;
this repo never imports it — see `docs/architecture.md` — and the two coexist as long as
nothing loads `cv2` into a running process.)

```
cd ~/Robotics
git clone https://github.com/legion1581/go2_webrtc_connect.git
cd go2_webrtc_connect && pip install -e .
cd ~/Robotics/g1-lab && pip install -e ".[camera]"
```

Firmware 1.5.1 and later needs the robot's AES-128 key; it is per device and does not change.
Fetch it once with the account the robot is bound to in the Unitree Explorer app and put it in
`.env`:

```
unitree-fetch-aes-key --email you@example.com --sn <serial> --quiet      # --region cn for the Chinese cloud
# .env:  UNITREE_AES_128_KEY=<32 hex characters>
```

Close the Unitree app (the robot takes one WebRTC client), then the real thing, spotter on L2+B.
`--view` puts the head camera in a browser at `http://127.0.0.1:8765` while it runs (the app
cannot watch at the same time, so this is the only live picture):

```
g1 run g1-tpose --mode standing --view  # a routine with the camera live
g1 start --mode standing                # then /camera on, /skill g1-point-at laptop
```

`docs/running-on-the-robot.md` has the pre-flight for walking, what the two modes do, and
what to do when the robot seems stuck.

## Write a tool

A file in `g1/tools/` with a `Tool` subclass is in the menu on the next run. A whole tool:

```python
class Bow(Tool):
    name = "bow"
    prompt = ("Bow from the waist by angle_deg degrees over down_s seconds, hold the bow for hold_s, "
              "then straighten up over up_s. A greeting toward a person in front of the robot.")
    params = {"angle_deg": num(5.0, 30.0, 15.0, "how far to bend forward, degrees"),
              "down_s": num(0.5, 5.0, 1.5, "seconds to bend down"),
              "hold_s": num(0.0, limit("hold_seconds_max"), 1.0, "seconds to stay bowed"),
              "up_s": num(0.5, 5.0, 1.5, "seconds to straighten up")}

    def segments(self):
        bowed = {WAIST_PITCH: math.radians(self.angle_deg)}
        return (Segment(bowed, self.down_s, label="bowing"),
                Segment(bowed, self.hold_s, label="holding the bow"),
                Segment({WAIST_PITCH: 0.0}, self.up_s, label="straightening up"))
```

Parameters are numbers with ranges, in seconds, metres and degrees — never a `slow|fast`
switch — so one tool serves every situation. A tool touches only the joints it is about and
leaves them where it ends: nothing moves the arms to a neutral pose at the start or end of a
run, or while walking. `{limit:name}` in the prompt and `limit("name")` in a range come from
`configs/limits.json`, so what the model is told never differs from what the host enforces.
Try it on the twin: `python -c "from g1.cli import run; from g1.tools import parse_chain; from tests.doubles
import sim_env; print(run(parse_chain('bow:20:1:0.5:1,hold:1,bow:angle_deg=10'), sim_env()))"`.

`docs/writing-a-tool.md` has the rest: the joints and their conventions, base motion, the
onboard gestures, what `check` and the monitor do with it, and why no tool watches the
camera.

## Write a skill

`skills/g1-find-the-marker/` (the name is the folder's: the robot, then the task):

```
SKILL.md     ---
             name: g1-find-the-marker
             description: Find the marker and stop in front of it. Use when ... (standing only: it walks).
             ---
             What to do, step by step, with `g1 tool NAME --arg value` lines.
safety.md    its safety boundary: shown before every run, y/N
g1.json      {"objective": "find the marker and stop in front of it", "modes": ["standing"],
              "max_decisions": 30, "max_time_s": 600}
twin.json    {"scene": "room", "objects": ["marker@1.2,-0.8"], "notes": "for people; the model never sees this"}
```

```
g1 skill check g1-find-the-marker    # valid? its venv and its offline tests
g1 start --mode standing --sim       # then /skill g1-find-the-marker: one run on the twin (its pass is recorded)
```

Every run lands under the skill's `runs/` with every frame, decision and result and its
`trace.npz`, and adds a line to `results.jsonl`. See `docs/writing-a-skill.md` and `skills/README.md`.

## Layout

```
g1/
  cli.py          g1 start | run | twin; run_settings() (what an env reads), run(), safe_return
  core/           config (joints, limits table, stand pose), limits (every tunable number), action
                  (Action, Obs, Segment, Runnable), poses, images (RGB, Pillow), worker
  tools/          STUDENTS WRITE: one file per tool, found by import; base.py is the contract,
                  move / arms / routines / gestures / speech / control are the shipped ones
  envs/           base (Env), monitor (the per-tick safety check), robot (RobotEnv: the G1 or the twin),
                  link (the SDK seam), sim (the in-process twin the tests use), scene (the room), trace
  twin/           the twin: model, walker, onboard controller, services, loopback, DDS bridge, TwinProcess
  session.py      g1 start's engine: answers, or chooses a built-in, a routine or a skill; mode, mic, camera, lidar
  console.py      g1 start's terminal: the input box, status line, / commands; Esc stops, Ctrl-C twice exits
  routines.py     routines: the timeline format, its checks, compiled to the segments tools play
  skills/         the skill format and importer, each skill's venv, the runner (/skill), g1 tool, the sandbox, the safeguards
  lidar.py        the head lidar through Unitree's SLAM: Scan (points + pose), MapAccumulator, write_pcd; g1 start's /lidar
  lidar_view.py   /lidar's live 3D view in a browser
  camera.py       the robot's head camera over WebRTC (a laptop) or straight from the video hub (on its Jetson); the twin's over shared memory; DirCamera replays frames
  vlm.py          the model client (Hugging Face or OpenRouter)
  agent/          agent (settle -> snapshot -> think -> act -> feedback), decider (the model I/O
                  contract), episode (the run record), task (a run spec), demos (in-context demos)
skills/           STUDENTS WRITE: one folder per skill (SKILL.md, safety.md, g1.json, twin.json or routine.json,
                  passes.json, demos/; runs/, results.jsonl and .venv/ are git-ignored)
configs/limits.json   every limit and default, with its unit and where the number came from
configs/model.json    which model is asked (provider, model id per provider) and how
docs/             architecture, writing-a-tool, writing-a-skill, writing-a-routine, skill-runner, running-on-the-robot, vision-model
tests/            pytest, mirroring g1/; everything runs on the twin in-process
```

**Every number is in one file.** Speeds, the ranges the model may ask for, timeouts, settle
tolerances, the model and its token budget, the robot's bring-up and teardown waits, the twin's
gains and stand-ins: `configs/limits.json`, each entry with a unit, a note and a `source`
(`guess` = never verified, review these first).
`G1_LIMITS=other.json g1 ...` swaps it for a run.

**Ctrl-C is safe.** An interrupted run (Ctrl-C, the skill's `max_time_s`, an error) never drops
the arms where they are: the runner brings them from the last commanded pose to the stand pose
over 3 s, then fades the arm_sdk weight to 0 over 2 s so the onboard controller takes over,
base stopped from the first tick. Further Ctrl-Cs during that return, and during the robot's
hand-over, are ignored — there is no forced release. With `--sim` the twin keeps running until
that is done.

## Acknowledgements

The decision loop in this repo is inspired by **GPT-Policy**, *In-Context Robot
Learning with VLM Agents* ([arXiv:2609.19138](https://arxiv.org/abs/2609.19138),
[code](https://github.com/cheng-haha/GPT-Policy)). These ideas are theirs:

* a frozen vision-language model choosing one tool per turn from a catalog, with a `note`
  on every action; every tool a fixed motion planned by the host from the arguments, so the
  model is the only closed loop
* one structured observation per turn, carrying the measured state and the result of the
  previous action as feedback
* errors returned to the model as feedback instead of retried
* no knowledge of the world in the context: the model infers the scene from the images
* `locate_point` (here: one monocular camera, so a direction only) and host-written summaries
  of older turns
* a human assigning the success label after the run, and the run trace (events,
  transcript, protocol, states, usage)

This repo reimplements that design for a Unitree G1. It contains none of their code, which
had no licence granted when this was written. The executor, the tools, the joint monitor,
the safe return and the simulator are this repo's own, and any fault in how their design
was adapted is ours.

```bibtex
@article{cheng2026incontext,
  title   = {In-Context Robot Learning with VLM Agents},
  author  = {Cheng, Dongzhou and Yi, Taoran and Fang, Ye and Zhang, Xingwu and
             Feng, Fan and Li, Yixuan and Zhuang, Gengxiong and Wang, Rongze and
             Yang, Shuai and Song, Wei and Xue, Weizhi and Wu, Minyan and
             Gui, Jie and Wang, Jiaqi and Wu, Tong},
  journal = {arXiv preprint arXiv:2609.19138},
  year    = {2026}
}
```
