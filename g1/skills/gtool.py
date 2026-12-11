"""``g1 tool NAME --arg value ...``: the robot's tools (g1/tools/) as a command line, the one way a skill
moves the robot. The skill runner parses the line here and runs the tool as the agent runs any tool:
planned from its arguments, dry-run from the commanded pose, executed, settled, reported.

Arguments are the tool's own parameter names (``--distance_m 1.5``; ``--distance-m`` works too), each
checked and clamped against its schema; objects and arrays are JSON (``--waypoints '[...]'``),
booleans ``true`` or ``false``. ``g1 tool help`` (or ``g1 tool NAME --help``) is the reference.
"""
from __future__ import annotations

import json
from typing import Optional, Sequence

from g1.tools import Tool, parameters
from g1.tools.base import format_text

HELP = ("help", "-h", "--help")

# Two lines the runner answers itself (no motion, no tool class): what a skill's scripts or the model
# may want between motions.
RUNNER_LINES = {
    "see": ("g1 tool see",
            "Save the head camera's newest image to work/see-N.png (for the skill's own scripts to read) and show "
            "it with the next observation. Only in a skill that sees."),
    "status": ("g1 tool status",
               "The run's state without moving: what this skill may move (walks, waist), whether the right arm is "
               "up, the decisions left and any failed robot calls."),
}


class ToolLineError(ValueError):
    """A ``g1 tool`` line that names no offered tool or gives bad arguments."""


def offered(menu: Sequence[type[Tool]]) -> dict[str, type[Tool]]:
    """The tools a skill may call through ``g1 tool``: the run's menu, its ending tools left out (a
    skill ends with the runner's own done or give_up)."""
    return {t.name: t for t in menu if t.kind != "terminal"}


def _value(tool: str, key: str, spec: dict, raw: str):
    kind = spec.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "string")
    try:
        if kind == "number":
            return float(raw)
        if kind == "integer":
            return int(raw)
        if kind == "boolean":
            low = raw.strip().lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no"):
                return False
            raise ValueError
        if kind in ("object", "array"):
            return json.loads(raw)
    except (ValueError, json.JSONDecodeError):
        raise ToolLineError(f"g1 tool {tool}: --{key} must be {kind}, got {raw!r}") from None
    return raw


def parse(argv: Sequence[str], tools: dict[str, type[Tool]], menu: Sequence[type[Tool]] = (),
          note: str = "") -> tuple[type[Tool], dict]:
    """The tool class and its arguments (not yet validated: constructing the tool does that)."""
    argv = list(argv)
    if not argv or argv[0] in HELP:
        raise ToolLineError(reference(tools, menu))
    name = argv[0]
    if name in RUNNER_LINES:
        raise ToolLineError(f"{RUNNER_LINES[name][0]}\n    {RUNNER_LINES[name][1]}")
    if name not in tools:
        raise ToolLineError(f"no g1 tool {name!r} in this run; tools: {', '.join(tools)}")
    cls = tools[name]
    props = parameters(cls, menu)["properties"]
    if any(a in HELP for a in argv[1:]):
        raise ToolLineError(describe(cls, menu))
    args: dict = {}
    i = 1
    while i < len(argv):
        token = argv[i]
        if not token.startswith("--") or token == "--":
            raise ToolLineError(f"g1 tool {name}: expected --ARGUMENT VALUE, got {token!r}")
        key, eq, raw = token[2:].partition("=")
        key = key.replace("-", "_")
        if not eq:
            if i + 1 >= len(argv):
                raise ToolLineError(f"g1 tool {name}: --{key} needs a value")
            raw = argv[i + 1]
            i += 1
        i += 1
        if key not in props or key == "note":
            allowed = [k for k in props if k != "note"]
            raise ToolLineError(f"g1 tool {name}: unknown argument --{key} (its arguments: "
                                f"{', '.join('--' + k for k in allowed) or 'none'})")
        if key in args:
            raise ToolLineError(f"g1 tool {name}: --{key} given twice")
        args[key] = _value(name, key, props[key], raw)
    if "note" in props:
        args["note"] = note or "(no note)"
    return cls, args


def _arg(key: str, spec: dict) -> str:
    kind = spec.get("type")
    rng = f" {spec['minimum']}..{spec['maximum']}" if "minimum" in spec and "maximum" in spec else ""
    if spec.get("enum"):
        rng = " " + "|".join(map(str, spec["enum"]))
    default = f", default {spec['default']}" if "default" in spec and spec["default"] not in ("", None) else ""
    shape = f"<{kind}{rng}{default}>"
    return f"--{key} {shape}" if "default" not in spec else f"[--{key} {shape}]"


def describe(cls: type[Tool], menu: Sequence[type[Tool]] = ()) -> str:
    props = parameters(cls, menu)["properties"]
    line = " ".join(_arg(k, v) for k, v in props.items() if k != "note")
    return f"g1 tool {cls.name} {line}".rstrip() + f"\n    {format_text(cls.prompt).strip()}"


def reference(tools: dict[str, type[Tool]], menu: Sequence[type[Tool]] = (), runner: bool = True) -> str:
    lines = [describe(cls, menu) for cls in tools.values()]
    if runner:
        lines += [f"{usage}\n    {text}" for usage, text in RUNNER_LINES.values()]
    return "\n".join(lines)


def build(argv: Sequence[str], tools: dict[str, type[Tool]], menu: Sequence[type[Tool]] = (),
          note: str = "") -> Tool:
    """The tool instance for a ``g1 tool`` line (its arguments validated and clamped)."""
    cls, args = parse(argv, tools, menu, note)
    try:
        return cls(**args)
    except (KeyError, ValueError, TypeError) as e:
        raise ToolLineError(f"g1 tool {cls.name}: {e}") from None


def help_requested(argv: Sequence[str]) -> Optional[str]:
    """``g1 tool help`` and ``g1 tool NAME --help`` answer with text, not a motion."""
    return "help" if not argv or argv[0] in HELP or any(a in HELP for a in argv[1:]) else None


def main(argv: list[str]) -> int:
    """``g1 tool``: the reference, and a line checked without moving anything. A line moves the robot only
    inside a skill run (g1 start's /skill), where the runner plans, dry-runs and executes it."""
    from g1.tools import TOOLS
    tools = {n: t for n, t in TOOLS.items() if t.kind != "terminal" and t.visible}
    menu = list(tools.values())
    try:
        tool = build(argv, tools, menu, note="checked")
    except ToolLineError as e:
        text = str(e)
        print(text)
        return 0 if help_requested(argv) or (argv and argv[0] in RUNNER_LINES) else 2
    shown = " ".join(f"--{k} {json.dumps(v) if isinstance(v, (dict, list)) else v}"
                     for k, v in tool.args.items() if k != "note")
    print(f"ok: g1 tool {tool.name} {shown}".rstrip())
    print("    (checked only: a g1 tool line moves the robot inside a skill run, /skill NAME in g1 start, "
          "where it is dry-run first)")
    return 0
