# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Unitree G1 (29-DoF, no hands) driven one **tool** at a time by a vision-language model, in GPT-Policy's
shape (arXiv:2609.19138): the model picks a tool from a menu and fills in its arguments; the host plans a
fixed motion from them, checks it, runs it, waits for the joints to settle and reports. What the robot can
be asked to do is a **skill** (Unitree RobotSkills' structure). `g1 start` is the one interactive session:
the robot listens, you type (plain text is chat, `/` commands call skills and settings), and it chooses
from a fixed menu (a built-in, a routine, a skill, or just an answer); `g1 run SKILL` plays a routine skill
(`RobotEnv`, live via `unitree_sdk2py`); `--sim` runs the *same* `RobotEnv` code over DDS against the
**twin** (`g1/twin/`): unitree_mujoco's 29-DoF G1 with a free base and torque motors, behind a stand-in
onboard controller that answers LocoClient/AudioClient, blends arm_sdk, stands and walks with NVIDIA's
GR00T whole-body controller (Balance and Walk networks, onnxruntime). Nothing is pinned or slid.
Run it with `--sim` before the robot for anything new (for skills it is enforced).

## Vocabulary (GPT-Policy's, plus skill; use these words in code, CLI, docs)

- **tool** — one class in `g1/tools/`: `name`, `prompt`, `params` (JSON-schema fragments), `segments()`.
  A fixed motion (or a query) computed from the arguments; ends by construction; **never watches
  the camera while it runs** — the model is the closed loop. Visible to the model by default.
- **skill** — a folder `skills/<robot>-<task>/` in Unitree RobotSkills' structure (the Agent Skills standard,
  as of unitreerobotics/unitree_robotskills@f9f7c09, `skill.UNITREE_COMMIT`; `skills/README.md`): `SKILL.md`
  (frontmatter `name`, `description`; the body the model follows), `safety.md`, `g1.json` (ours: objective,
  modes, fill, walks, waist, hears, budget, source), `twin.json` (the twin's room, voices and `success`; never
  model-readable), `passes.json`, `demos/`, optionally `requirements.txt`, `scripts/`, `tests/`. The robot's
  name comes first (`g1`: ours; Unitree's `g1d` needs grippers: imported, listed, refused with why). Approved
  by the user 2026-12-11 (ALE-13); `tasks/` and `routines/` were converted and retired.
- **instruction** — the goal text: g1.json `objective` (slots filled), with what the person asked.
  **demos**: successful past runs a person promoted (`skills/<name>/demos/`). **observation / decision /
  execution result / verdict** — as in the paper.
- **routine** — a skill with a `routine.json`: our reference motion, a timeline of tracks (upper body via
  arm_sdk, base via LocoClient, onboard gestures; full body kept but not played), start to finish, no model.
- **built-in** — a motion that comes with the robot and runs on Unitree's controller (the stored dances and
  gestures, walking): g1 start's `/move` and talk's `move`.
- The robot's menu is built-ins, routines and skills; talk chooses among them and never authors one.
- Retired, do not reintroduce: a `tasks/` or `routines/` folder, *policy* (until a trained closed-loop
  controller exists), *primitive*, *goal*, a catalog file, a tool that servos on vision, a per-tool timeout.
  (`g1/agent/task.py` keeps the run-spec plumbing under its old name.)
- **policy** returns once g1-training produces a trained one: `g1 run` will load it (today `g1 run` plays routines).

## Commands

The whole CLI. Everything else is in a file: the skill's `g1.json`, `configs/limits.json`, `configs/model.json`, `.env`.
Do not add flags; add a g1.json key or a limit (`--sim` on `g1 start` is the one exception the user allowed,
2026-12-08). `.env` is private to one machine (secrets and the robot's address): never an editable setting.

```
pip install -e ".[sim,dev]"          # unitree_sdk2py (needed for --sim too) / unitree_webrtc_connect come from their repos
g1 twin fetch                        # once: the twin's model (unitree_mujoco), walker (NVIDIA GR00T) and room into assets/

g1 start --mode standing|gantry [--sim]   # the one interactive session (Claude-Code-style terminal); --sim: on one TwinProcess
                                     # (its window, this computer's speaker and mic, the real models). It listens (the live
                                     # voice: GPT-Live on the raw mic, Sol deciding; else rt/audio_msg) and you type: plain text
                                     # is chat; the model answers or chooses a built-in (5xx/6xx move; standing only; never walks),
                                     # a routine or a skill. /routine /skill NAME [REQUEST] /move /say call one directly; /lesson NAME [N]
                                     # teaches lessons/NAME/lesson.md (not a skill); /skills /mode /fsm /mic /speaker /voice /camera
                                     # /lidar /memory /soul /save /status /stop /help /exit. /status: read-only probe. /lidar on: SLAM
                                     # mapping, live 3D view at :8766; off saves runs/lidar/<time>/map.pcd. Esc stops what runs, to
                                     # neutral (or the voice talking); Ctrl-C clears the line (stops a running skill); twice exits.
                                     # Modes block FSMs (gantry: only 0 1 4 200; standing: not 0 1); /fsm ID switches; the start
                                     # brings it up 0 -> 1 -> 4 -> 802 standing, -> 200 gantry (y/N); quitting changes no FSM
g1 run SKILL --sim [--mode gantry]   # a routine skill on the twin in the MuJoCo window (mjpython; headless only in tests:
                                     # G1_TWIN_HEADLESS=1); a passing run records its twin pass (skills/NAME/passes.json)
g1 run SKILL --mode standing|gantry [--view]   # the robot; --mode required; standing may walk, gantry never does; --view: its
                                     # head camera at :8765. Routine skills only: another skill is refused with a pointer to /skill
g1 twin fetch|status
g1 skill list|import SOURCE|check NAME   # import from a folder, a GitHub URL or git URL#folder, pinned (g1.json source);
                                     # check: valid, its venv, its offline tests
g1 tool help|NAME --help|NAME --ARG V ...   # the robot's tools as lines (g1/skills/gtool.py); outside a skill run it only
                                     # checks the line; inside one, `see` and `status` are answered by the runner

SKILL = a folder under skills/ (g1-tpose) or a path. .env: UNITREE_IFACE, UNITREE_ROBOT_IP, UNITREE_AES_128_KEY,
UNITREE_DOMAIN, HF_TOKEN, VLM_BASE_URL, OPENROUTER_API_KEY, OPENAI_API_KEY (the live voice); G1_VERBOSE=1 prints every SDK call.
```

`configs/model.json` is which model is asked and how (`provider`, `models`, `reasoning_effort`, `max_tokens`,
`temperature`; `agent`: budget, timeouts, retries, image size, history windows; `voice`: the live voice's engine
gpt-live | realtime | unitree, its models and voice). It may be tuned; `configs/limits.json` holds the robot's
and the run's hard limits, never changed to make a skill pass. VLM_MODEL etc. in .env are refused.

```
pytest                               # all tests, on the in-process twin
pytest -m dds                        # also: g1 run --sim end to end over DDS (needs unitree_sdk2py)
```

Two repos: g1-lab runs the robot; bwscampus/rl-training (`g1-training/`) trains and evaluates (`g1t bench`,
`g1t trace compare|show`). It depends on g1-lab, never the reverse. Its `archive/` (the old `g1t bench`) still
reads the retired `tasks/`: parked, not to be fixed from here.

## Layout

```
g1/cli.py          the command table (start | run | twin | skill | tool), run_main (routine skills only); run_settings()
                   (every setting an env reads), run_once() (+ the skill safeguards), routine_refusal, twin_verdict(), run(), safe_return
g1/core/           config (joint table, STAND_Q, UPPER_BODY, LOCO_METHODS, BASE_VEL_MAX, the URDF's chains), limits, aim
                   (pixel+distance -> a point: point_to), action (Action, Obs, Segment, Runnable, ease, EPS), poses, images, worker
g1/tools/          __init__: discovery (TOOLS), menu(), renderings, parse_tool/parse_chain, Chain (internal); base: the Tool
                   contract + player + validate_args + num/integer/text/flag/limit; move · arms (arm_path, look, point, point_to,
                   lower_arm) · routines (play_routine, RoutineTool, routine_program) · gestures · posture (sit) · speech (say)
                   · control (hold, listen, check + dry_run, done, give_up, takeover, handback)
g1/envs/           base (Env, EnvAbort, shield_sigint, sdk_log), monitor (JointMonitor), scene, robot (RobotEnv, ArmSdk,
                   BaseCommander, Health, probe: /status), moves (stored moves, FSM path), sdk (call, explain, FSM_NAMES),
                   link (DdsLink: the SDK seam), sim (SimEnv: the tests' env), trace (trace.npz)
g1/twin/           assets, model, walker (GR00T), onboard (the stand-in controller), services, core (Twin, Evaluator, begin),
                   loopback, audio, bridge (DDS), shm (camera frames), main (TwinProcess, serve, fetch)
g1/skills/         skill (the format, g1.json/twin.json schemas, UNITREE_COMMIT, Skill.refusal), importer (g1 skill import:
                   fetch, validate, copy, pin), venv (each skill's own venv and process group, no g1-lab secrets), cli (g1 skill),
                   runner (SkillAgent: read_file, run, view_image, say, ask, done, give_up; skill_spec; docs/skill-runner.md),
                   commands (what run may start), gtool (g1 tool lines, see, status), sandbox (bubblewrap | sandbox-exec),
                   safeguards (safety.md y/N, twin-first passes, gantry-first, FirstMotion, version)
g1/camera.py       Frame, Camera, DirCamera, WebRTCCamera (laptop), DirectCamera (Jetson: multicast, hardware decode), ShmCamera, Viewer
g1/lidar.py        Scan, MapAccumulator, write_pcd, SlamLidar (a child process), LidarSession (/lidar); lidar_view.py (the 3D view)
g1/microphone.py   Microphone (rt/audio_msg, an utterance log); sounds in g1/core/sounds.py
g1/vlm.py          VLMClient (Hugging Face or OpenRouter), load_dotenv, VOICE_SETTINGS
g1/session.py      g1 start's engine (Session: mode, mic/speaker/camera/lidar, events, chat -> one choice; SkillInfo, skill_menu;
                   run_skill: the one executor; robot_runner: cli.run_once; the live voice: _on_voice, _delegated, _live_call -> _act)
g1/voice/          the live voice: Voice, child (MicSocket, Player -> PlayStream), openai_live (GPT-Live), openai_realtime;
                   replay and probe (python -m, for development)
g1/lesson.py       /lesson's script format · g1/knowledge.py: knowledge/ (SOUL.md, MEMORY.md, sessions/), remember, /save
g1/console.py      g1 start's terminal (prompt_toolkit thread: input, status line, completion; Esc/Ctrl-C/y-N; open_session)
g1/routines.py     routine.json: SCHEMA, load_routine, routine_names (skills/ with a routine.json), compile_segments, run_spec
g1/agent/          agent (Agent: the decision step; routine_gate), decider, episode (EpisodeWriter), task (run-spec plumbing:
                   load_task, run_config, code_snapshot, record_result, label_run), demos (promote, load_demos)
skills/            README.md (the format); g1-point-at (point at {object}; in g1 start), and "session": false: g1-point-at-the-laptop,
                   g1-find-the-mug, g1-find-and-point-at-the-laptop, g1-sit-in-the-chair, g1-point-at-what-you-hear;
                   routines: g1-tpose, g1-sixseven, g1-arms-up. .venv/, runs/, results.jsonl git-ignored; passes.json, demos/ not
lessons/           lesson-demo/lesson.md (README.md: the format)
docs/              architecture, writing-a-tool, writing-a-skill, writing-a-routine, skill-runner, running-on-the-robot, vision-model
tests/             mirrors g1/ (core, tools, envs, agent, twin, skills, voice) + test_camera, test_cli, test_session, ...;
                   doubles.py (RedBallDecider, sim_env, scripted_sim); conftest keeps tests away from the real .env
```

Absolute imports (`from g1.core.config import ...`); tests are a package, pytest gets the root via `pythonpath`.
`limits.ROOT` is the repo root (configs/, skills/, assets/, .env resolve from it).

## Rules that are easy to break

- **A skill runs in its own process and moves only through `g1 tool`.** Its dependencies live in its own venv
  (`skills/<name>/.venv`) and its scripts run in their own process group in an OS sandbox (`skill_sandbox`:
  required; bubblewrap or sandbox-exec): no network, writes only to the run's `work/`, g1-lab's .env and the
  host-only files (twin.json, passes.json, runs, demos) unreadable, ended with their group on Esc/Ctrl-C or
  `skill_command_timeout_s`. Never import a skill's code into g1-lab's process (so the no-OpenCV rule holds).
  `run` allows only `g1 tool ...` and the skill's own files (`commands.py`, closed default); a `g1 tool` line
  runs as the agent runs any tool (clamped, dry-run, settled, fed back). A skill whose scripts drive DDS
  itself cannot run here. The runner is ours and model-agnostic (configs/model.json), no Claude Code or Codex.
- **The safeguards are the same for every skill** (`g1/skills/safeguards.py`, ours and imported): g1 start
  shows its safety.md and asks y/N before it runs, typed or model-chosen (no safety.md: refused on the
  robot); on the robot only after a twin pass in that mode at its current version (a digest of its files;
  `passes.json`, committed) and standing only after a gantry robot run the person approved in g1 start; the first
  motion of each robot session waits for a y/N (`FirstMotion`). A routine a skill plays (`play_routine`)
  keeps its own safeguards on the robot (`cli.routine_refusal` -> `Agent.routine_gate`). A twin pass
  fails closed: no fall, zero violations, joint_check pass, and the twin's `success` (else the model's done;
  a routine's own success). Never weaken a safeguard to make a skill run.
- **A skill is pinned and checked.** `g1 skill import` copies (no submodule) and writes g1.json `source` (URL
  at the resolved commit, folder, date, digest); an import starts in `["gantry"]` only. SKILL.md frontmatter is
  validated strictly (Agent Skills fields only); a skill needing a part this G1 lacks loads and is refused.
- **Tool metadata lives in the class, nowhere else.** Prompt + `params` + code in one file; the menu is
  generated by import (`g1/tools/__init__.py:discover`). Limits are referenced (`limit("name")`,
  `{limit:name}`) and resolved when the schema is read, never copied. Every limit is in
  `configs/limits.json` with a unit, a note and a source; a name the file lacks fails at import.
  No tunable number is a literal in code, tool ranges and defaults included (`test_limits.py` guards
  the robot and twin timing); a word setting has unit `text` (and `choices`). Plumbing (thread joins,
  queue lengths, seqlock retries) and robot facts (joint table, poses, SDK ids) stay in code.
- **Parameters are numbers with ranges** (`num(lo, hi, default)`), unit-suffixed (`_s`, `_m`, `_deg`,
  `_rad`, or `seconds`), never enums for a continuous quantity; a property without a default is
  required; `note` is added automatically to motion and query tools (required of the model, "" for code).
  `tests/tools/test_tools.py::test_parameters_are_numbers_with_ranges_not_switches` enforces this.
- **A tool never overrides `step`** and never reads the camera. The player in `Tool` interpolates
  `segments()`. Query tools implement `query(cmd, joints)`; terminal tools end the run.
- **Seed from the last commanded q, never the measured one** when composing (Chain composes segments;
  the Agent seeds each tool from its own `_cmd`). On the robot the measured pose lags by gravity sag.
- **Never ignore an SDK return code.** Every LocoClient/AudioClient call goes through `envs/sdk.call`
  (`RobotEnv._call`): timed, code named (`sdk.explain`: 3102/3104 = the DDS link, other codes = the robot
  refused), appended to `env.sdk_log`. In `setup` a
  failure raises `SystemExit` with a hint **before** arm_sdk is touched (`_require`); in teardown it is printed,
  never raised. `--mode standing` refuses a robot not in `sdk.STANDING_FSMS` and restores only such an FSM.
  g1 start's `/status` is the read-only probe; `G1_VERBOSE=1` prints every call and a per-second health line.
- **No pose reset.** The bookends only blend the weight (`takeover`: 0→1 holding the observed pose; `handback`:
  1→0 holding the last pose); walking tools use `{}`; only `arm_path` and the arm presets move the arms, and a tool
  that needs a starting pose makes it its own first segment. No countdown. Exceptions: the Ctrl-C safe return (ends
  at STAND), and `point`, which leaves the right arm up so the next image shows the aim (`lower_arm` lowers it;
  walking and gestures refused meanwhile; a run ending with it up lowers it before the hand-back; the settle then
  checks only the arm's speed and the waist's pitch and roll).
- **Every movement is dry-run before it executes** (`g1/tools/control.py:dry_run` through a
  `JointMonitor` from the commanded pose); a violation is `motion_not_executed`, spends a decision,
  moves nothing. **Errors are feedback**: no re-ask loop.
- **Ctrl-C runs the safe return to completion** (`cli.safe_return`: last commanded pose → STAND 3 s,
  weight → 0 over 2 s, base stopped, SIGINT shielded). Never add a second-Ctrl-C release or a keypress that
  escapes a safe return. In `g1 start`, **Esc stops** the running built-in, routine or skill to its neutral
  (a skill's command ends with its process group first) and the session goes on; Ctrl-C clears the line or
  stops a running skill like Esc; **Ctrl-C twice** on an empty line exits (so do /exit, SIGTERM, SIGHUP),
  stopping anything running first. Every stop is SIGINT to the process (skills run on the main thread), so
  every stop takes the one shielded path. With nothing running, Esc stops the live voice talking
  (`Session.stop_speech`; not SIGINT). The remote's L2+B (damp) is the emergency stop. Never call the SDK
  from `step`. Walking is `LocoClient.Move` in `--mode standing` only; no low-level leg control. Onboard calls
  are allow-listed — `config.LOCO_METHODS` (`WaveHand`, `ShakeHand`; `Sit`: `config.LOCO_FSM`, `SetFsmId(3)`,
  standing only, teardown stands up with 801) and `config.AUDIO_METHODS` (`TtsMaker`) — routed in
  `RobotEnv._command`; a failed speech warns, a failed gesture raises. `PlayStream`/`SetVolume`/`LedControl`
  are never reachable from a reply; `config.VOICE_METHODS` only from `g1/voice/` (`tests/voice/test_voice.py`).
  Built-ins play only from g1 start (`/move`, talk), ids 5xx/6xx, standing mode; only `/fsm`, the bring-up and
  a built-in move (and back) change the FSM outside a run. The session runs a routine or skill only through
  `cli.run_once` (`tests/test_session.py` guards it). `/lidar` makes only `config.SLAM_METHODS` (1801, 1802,
  1901) and switches only `lidar.SERVICES`, off again at the end only those it switched on. It never navigates.
- **The mode is who commands the legs.** `gantry`: we never do (no Move, Sit, stored move or walk mode; the arms
  through arm_sdk in FSM 200; hanging). `standing`: we do, through LocoClient only. Every skill declares
  `"modes"` in g1.json (required; a routine's routine.json must match; anything that walks or sits lists only
  standing), and `g1 run --mode X` and the session refuse the others before anything connects. A run changes no
  FSM: it ends in the FSM it finds (`sdk.RUN_FSMS`: 4, 200, 500, 501, 801, 802; warns outside 200); only a gantry
  robot found limp gets Damp → 4 → 200 first, and only a sit is stood up from. In `g1 start` **a mode never
  changes the FSM; it blocks FSMs** (`session.GANTRY_FSMS` 0, 1, 4, 200; `STANDING_BLOCKED` 0, 1): `/fsm ID`
  switches (refused for a blocked FSM; y/N for 0, 1, 3, 4, 801); `/mode` (y/N) is refused from an FSM the new mode
  blocks; a skill is refused from a blocked FSM. The bring-up (`session.BRING_UP`, y/N) ends in 802 standing and
  200 gantry. Menus list what the mode allows whatever the FSM (`why_not(..., fsm=False)`). A **built-in move**
  switches to 200 when needed and back (`Session._return_to`); a **routine or skill** runs in the FSM it finds.
- **Routines compile to segments and are dry-run first.** A routine's timeline (upper body, base windows,
  onboard gestures at keyframe times; a smooth segment is never split) becomes the `Segment`s every tool plays
  (`ease`: smooth for keyframes, linear between dense samples), dry-run whole before the takeover. Full-body
  routines are refused until a tracking controller exists; skills may play upper-body routines (`play_routine`).
- **Demos carry the model's own words, never host truth.** `promote` copies each step's tool call, its note and
  the result the model was shown next; never the measured base pose or error, the twin's evaluation, the
  success, or the done summary/hindsight. Demos are same-env only and never say where they ran;
  `tests/agent/test_what_the_model_knows.py` checks every request body.
- **Point clouds are decoded off the run's process.** PointCloud2 arrives as ~0.5 MB a scan; `SlamLidar`
  subscribes in a spawned child and hands numpy bytes back, as the camera's decoder is a child on the Jetson.
- **The camera on the Jetson is direct.** On the robot's Jetson `RobotEnv` reads the video hub's RTP multicast
  with a GStreamer child process (`DirectCamera`, chosen when `on_the_jetson()`); a laptop uses WebRTC. Never
  decode video in the run's own Python process on the Jetson: next to rt/lowstate it starves for the GIL.
- **A run polls rt/lowstate, never subscribes it with a callback.** `ArmSdk.poll()` takes the newest sample each
  tick from `link.lowstate_reader()` (KeepLast 1, no listener): a Python callback per ~1000 samples/s falls behind
  and delays every RPC reply (3104). `lowstate(callback)` is for short probes only (`/status`).
- **Frames are RGB everywhere**; image I/O only through `g1/core/images.py` (Pillow). OpenCV is not
  used and must not be imported (its bundled ffmpeg collides with PyAV's, which decodes the robot's video).
- **The view never touches the tick.** `--view` (live runs) serves the env's camera slot (`Env.source()`)
  from its own threads; `cli.run` starts it after `env.reset()` and stops it inside `with env`. The robot
  takes one WebRTC client, so the live picture must come out of our process.
- **A skill may keep the robot still.** g1.json `walks: false`: no move, walk_forward, turn or sit, in any mode;
  `turns_waist: false` hides look, point_to, arm_path (`moves_waist`) and `ArmSdk` holds the waist at 0 with
  `waist_lock_kp`/`kd`; `tilts_waist: false` holds only roll and pitch (yaw turns) at those gains. g1-point-at uses
  `walks: false` and `tilts_waist: false`: on the robot the torso tilting at kp 60 tipped it; locking the yaw too
  left `point` aiming along the torso's heading (the shoulder is 12 cm right of the camera), so it missed.
- **A skill may take a slot.** g1.json `fill` declares each `{name}` its objective names (a note and the default
  the twin's `success` is scored on); filled and cleaned (`task_fill_max_chars`), and `success` dropped when a
  value is not its default. In g1 start the model fills them through `run_skill`'s arguments (`/skill g1-point-at
  water bottle` typed); a skill without slots gets what the person asked as its request. `"session": false`
  keeps a skill out of g1 start's menus.
- **g1 start's chat sees on demand.** Its `see` tool takes the camera's newest frame (switching the camera on if
  it is off; `see_frame_timeout_s`) and, with the lidar on, `lidar.surroundings` (the nearest thing in each of 8
  directions from one SLAM scan, the floor left out), then asks the model again with them, without `see` or `look_up`.
  Only that turn carries the image; the history keeps text.
- **Only g1 start's chat searches the web.** Its `look_up(query)` tool runs `VLMClient.search` (OpenRouter's web
  plugin, `web.max_results` in configs/model.json, bounded by `look_up_timeout_s`), then asks the model again with
  the results and without `look_up`. A skill's model never searches: it knows only what the robot senses.
- **Where the models come from.** The chat and skill model's provider is `provider` in `configs/model.json`
  (Hugging Face or OpenRouter; `g1/vlm.py:PROVIDERS`); a provider is added there, its key in `.env`, never as a
  flag. **g1 start's live voice** is an OpenAI voice model, directly (`OPENAI_API_KEY`), `voice` in model.json;
  skills never use it. Fakes are test doubles only (`tests/doubles.py`).
- **The live voice decides fast and short** (the user's rule, 2026-11-10); anything that takes planning or several
  steps goes to a skill (`run_skill`), whose agent loop plans. **gpt-live** (the default): GPT-Live talks full duplex
  and runs no tools; it delegates (`session.delegation.created`) and `Session._delegated` sends what was heard to
  the session's chat engine on `voice.backend_model` (Sol): the whole menu, one choice, `_act`, the y/N; what to
  say goes back as `session.commentary.append`. **realtime**: one model hears, decides and calls the menu itself
  (through `Session._act`, muted meanwhile; `tell_them` returns the result). The voice hears the raw mic
  multicast (239.168.123.161:5555) in its own process (`g1/voice/child.py`), which plays it (`PlayStream`,
  `voice_play_ahead_s` ahead; `PlayStop` `voice_release_s` after each reply; all-zero audio dropped). A failed
  connection is reopened `voice_restarts_max` times, then the session is on unitree (rt/audio_msg, TtsMaker);
  while live, rt/audio_msg is never chat. `/mic` is whether it is connected (starts off), `/speaker` whether
  replies are said, `/voice` the engine, model or voice for the session.
- **Sim is the robot code.** `--sim` runs `RobotEnv` itself over DDS against the twin process; the tests'
  `SimEnv` only swaps the link (`envs/link.py`). Never give sim its own path for something the robot does;
  robot code takes every SDK object, sleep and clock from `self.link`. Sim-only behaviour lives in the twin
  (`g1/twin/onboard.py`), every number it adds a `twin_*` limit; the walker's trained constants are
  `g1/twin/walker.py:Trained` (not tunable). Call it the *walker* or *gait network* (never a policy).
  `g1 start --sim` runs the session's whole robot path on one `TwinProcess`: every client gets the twin's iface
  and domain explicitly, runs go through `run_once(twin=)`, and what only the session asks (FSMs 501/801/802,
  stored moves, PlayStream, the mic multicast) the twin answers with stand-ins, never the session with a sim path.
- The twin blends arm_sdk as the robot does (target, kp and kd all `(1-w)*onboard + w*arm_sdk`: the arms sag
  at kp 60, a joint left out goes limp). Walking, the walker holds the waist whatever arm_sdk sends; standing,
  arm_sdk's gains apply (the waist sags and is underdamped at kp 60). The strict sim monitor holds the legs to
  the hardware limits without the joint margin.
- The twin serves only on a loopback interface and refuses DDS domain 0 (the robot's); `--sim` gives it a
  private domain and reads its camera from shared memory. With `--sim` the monitor is strict and the twin's
  `Summary` (its `twin` service) fails the run on a fall.
- Joint indexing is DDS order (= the twin model's motor order); index 29 is the arm_sdk weight slot.

- **The twin judges sim runs.** A skill's `success` (twin.json) is scored by `g1/twin/core.py:Evaluator` from
  the simulator's truth every tick (the arm's ray to a target, the feet's drift, forbidden contacts, a fall),
  sent back in the twin's Summary, and labels the `--sim` run (`cli.twin_verdict`, `outcome_source: twin`,
  `false_done`). Each run starts its scoring with the twin service's `Begin` (sent by `RobotEnv.reset`), so a
  twin that outlives many runs (g1 start --sim) scores each from its own start. Feet, not pelvis: the pelvis twists over planted feet. Never sent to the model.
- **The model knows only what the robot knows**: its tools, the camera, the skill's objective, SKILL.md and safety.md,
  its own joints (measured), IMU and commands, and its own earlier turns. Never the room's layout (no
  furniture, wall or object positions or sizes) and never the twin's truth (true base pose, contacts), in sim
  or on the robot: `Obs.base_pose` reaches only the records. Model-readable files (SKILL.md, safety.md, README.md,
  g1.json) hold behaviour rules and goals; world facts go in twin.json `notes` (host-only). `tests/agent/test_what_the_model_knows.py` guards it.
- **The knowledge base is the session's only.** `knowledge/SOUL.md` (people write it), `MEMORY.md` (the robot
  writes it: `remember`, `/save`) and `sessions/` are per robot and git-ignored. Only `g1 start` reads them, after
  `session.MECHANICS` (the tools and safety lines, in code); skills and `g1/agent/` never import `g1.knowledge`
  (`tests/test_knowledge.py`). Persona and setting belong in SOUL.md, never in code.
- **A line typed while a hearing skill runs in g1 start is heard.** `Microphone.typed` logs it as an utterance
  (`Session.tell_task`), so "stop" works typed as well as said; nothing said to the skill is chat. A skill that
  hears runs with the mic off too (`/mic` governs chat only).
- **Hearing is a sense like the camera.** A skill with `hears` subscribes `rt/audio_msg` (the robot's speech
  recognition) through the link (`g1/microphone.py`); each observation carries `heard` (other languages and the
  robot's own speech dropped). `listen` is a hold the Agent ends when something is heard. In sim the twin speaks
  twin.json `voices` on that topic after the takeover; the model never sees the script.

## The decision step (`g1/agent/agent.py`)

takeover → settle (0.03 rad, 0.05 rad/s, 10 ticks, ≥ 0.5 s, 3 s timeout) → snapshot (a fresh frame) → think
(background `Decider.request`; the loop holds) → act (the whole tool, one step file) → settle → feedback
(`previous_result`: residuals, commanded base displacement, settle report | the error) → … `done`/`give_up` end
it; `check` answers via `dry_run`; `point_to` is bound to the turn's image and measured joints/IMU (`g1/core/aim.py`),
its result's `aim` the measured miss; turns older than `history_full_turns` are one host-written line each;
overload retried with backoff; quota or `step_timeout` fails the run; `max_decisions` ends as `budget_exhausted`;
`close()` renames the run directory (`_success`/`_failed`/`_unreviewed`/`_interrupted`). A skill run is this
step with the runner's tools as its menu (`SkillAgent`). After a robot run `cli.run_once` asks "Save this run?"
and the verdict (`task.label_run`); `--sim` runs ask nothing.
Records: `skills/<name>/runs/<ts>_<env>_<instruction>_<outcome>/` with exactly `summary.json`, `config.json` (skill,
tools, prompt, limits, model, code snapshot), `step_NNNN.json/.png` (one per model query, as sent/received),
`trace.npz` and, for a skill, `work/`. Each fact is stored once; a new file needs an argument; the tests assert the
set. Every run's code is restorable (`code.snapshot`, kept by `refs/g1-runs/<sha>`). The model answers with one
**tool call** (OpenAI `tools`, `tool_choice: required`); `Decision.parse` validates and clamps with a note; no
call, or several, is an invalid selection.
