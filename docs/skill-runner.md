# The skill runner

`/skill NAME [REQUEST]` in `g1 start` runs a skill (`skills/<robot>-<task>/`, Unitree RobotSkills'
structure, `skills/README.md`) with whichever model `configs/model.json` names. The runner is g1-lab's
own: no Claude Code or Codex dependency. This page says why it is shaped the way it is, then how it works.

## Why an embedded loop (compared on 2026-12-11)

| | Loop | Tools the model gets | What bounds a command | Fit for the G1 |
| --- | --- | --- | --- | --- |
| **Codex CLI** 0.177.1 (openai/codex, Rust) | its own agent loop, any OpenAI-compatible model | shell, apply_patch, view_image, MCP | an OS sandbox around every spawned command (Seatbelt on macOS, bubblewrap on Linux; `read-only`, `workspace-write`, network off by default) plus an approval policy (`on-request`, `never`; `untrusted` is retired, now a project trust level) and execpolicy `.rules` (prefix rules: allow, prompt, forbidden; preview) | the sandbox design is right for us; the CLI is a coding agent around a repository, a separate Rust binary with its own model plumbing and no notion of a robot that must hold still while it thinks |
| **opencode** (anomalyco/opencode, v2 permissions) | TypeScript agent server, any provider | read, edit, glob, grep, shell, webfetch, skill, subagent | ordered permission rules `{action, resource, effect: allow \| ask \| deny}`, the last match wins, `ask` when none matches; shell lines are scanned into resources | the permission model is right for us (we take it with a closed default: deny); no OS sandbox of its own, and a Node server in the robot's loop |
| **mini-SWE-agent** 2.4.6 | ~100 lines of Python: one bash action per turn, linear history | bash only (no tool calling needed) | each action a fresh `subprocess.run`; isolation by environment class (local, docker, bubblewrap, ...) | the loop shape is ours already (one action, its result, the next turn); bash-only would let the model run anything |
| **smolagents** 1.26.0 | CodeAgent (the model writes Python) or ToolCallingAgent | Python functions | `LocalPythonExecutor` (an AST-restricted interpreter in the host process); remote executors (the Wasm one was removed in 1.26) | model-written Python in g1-lab's own process is exactly what must not happen next to the 50 Hz loop and rt/lowstate |

**Confirmed: an embedded Python loop in g1-lab**, which is the agent's decision step (`g1/agent/agent.py`,
GPT-Policy's shape) with the runner's tools as its menu. It already observes standing still, asks the
model in the background while the robot holds, runs one tool at a time through the dry-run, settles,
feeds back, records every step, and returns safely on Esc or Ctrl-C. From the others it takes:

* **Codex**: an OS sandbox around every spawned command (bubblewrap, Seatbelt), network off, writes only
  to one folder. Unlike Codex there is no unsandboxed fallback: `skill_sandbox` is `required`.
* **opencode**: allow/ask/deny with a closed default (`g1/skills/commands.py`), and `ask` as a tool the
  model calls (a y/N to the person at the keyboard).
* **mini-SWE-agent**: one action per turn, a stateless process per command, a linear record.

Adjusted from the plan: none of substance. `g1 tool` lines from the model run in g1-lab's own process
(they are the robot's tools; no subprocess is needed to call them), so only a skill's own scripts go
through the sandbox.

## How a run goes

```
/skill g1-hello              -> skill_spec (g1.json, twin.json) -> cli.run_once -> SkillAgent on RobotEnv
takeover -> settle -> observe -> ask the model (background; the robot holds) -> one call -> ... -> handback
```

The model's tools:

| tool | what it does |
| --- | --- |
| `read_file(path, start_line)` | a file of the skill (relative to its folder) or of this run (`work/...`); nothing else |
| `run(command)` | one command line, never a shell (below) |
| `view_image(path)` | an image file of the skill or of `work/`, shown with the next observation |
| `say(text)` | the robot's say tool (TtsMaker) |
| `ask(question)` | y/N to the person at the keyboard (g1 start's prompt); no answer is no |
| `done(summary)`, `give_up(reason)` | end the run; the arms are handed back |

`run` allows, and denies everything else (`g1/skills/commands.py`):

* `g1 tool NAME --argument value ...`: one of the robot's tools (`g1/tools/`), offered as the run allows
  (no walking tools when the skill or the mode keeps the base still, no waist tools when the waist is
  locked). It runs exactly as the agent runs any tool: clamped to its ranges, dry-run from the commanded
  pose, executed, settled and reported. `g1 tool help` lists them.
* `g1 tool see` (the head camera's newest frame, saved to `work/see-N.png` and shown with the next
  observation) and `g1 tool status` (mode, walking, the waist, the right arm, the budget left and failed
  robot calls; nothing moves): answered by the runner itself. Outside a run, `g1 tool NAME --arg v ...`
  only checks the line (`ok: ...` or why not) and moves nothing.
* the skill's own files: `scripts/NAME`, `python FILE`, `python -m MODULE`, `bash FILE`, with the skill's
  venv; each in its own process group, inside the sandbox (no network, writes only to the run's `work/`,
  g1-lab's .env unreadable), ended with its group after
  `skill_command_timeout_s`. The robot holds its pose meanwhile. Its exit code, the end of its output and
  the files it wrote come back.

Every observation carries the measured state, the head camera's newest image when the skill sees
(`"camera"` in g1.json; this robot's skills do), what was heard when it hears, and the last call's result.

Esc or Ctrl-C ends a running command's whole process group, then the safe return runs to completion
(`cli.safe_return`), as for any run.

## The record

`skills/<name>/runs/<time>_<env>_<instruction>_<outcome>/`: the agent's `summary.json`, `config.json` (the
system prompt with SKILL.md, the tools, the model, the skill's files digest and source), one step file per
model call (the query as sent, the reply, the command, its full result: stdout and stderr up to
`skill_record_max_chars`), `trace.npz`, and `work/`: everything the skill's commands wrote. One line per run
goes to `skills/<name>/results.jsonl`. Both are git-ignored.
