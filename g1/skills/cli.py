"""``g1 skill``: the skills in skills/, importing one, checking one.

    g1 skill list             every skill, and whether this G1 can run it (and why not)
    g1 skill import SOURCE    a skill folder, its GitHub URL, or a git URL#folder: validated, copied, pinned
    g1 skill check NAME       validate it, build its venv, run its offline tests in it
"""
from __future__ import annotations

import argparse
import sys

from g1.core import limits
from g1.skills.skill import DIR, SkillError, find, load_skill, skill_names, validate, validation_unavailable

TESTS_TIMEOUT = limits.get("skill_tests_timeout_s")


def list_skills() -> int:
    names = skill_names()
    if not names:
        print(f"no skills in {DIR}")
        return 0
    for name in names:
        try:
            s = load_skill(DIR / name)
        except SkillError as e:
            print(f"  {name:<28} invalid: {'; '.join(e.errors)}")
            continue
        why = s.refusal()
        origin = f" [{s.source['url']}]" if s.source else ""
        print(f"  {name:<28} {'refused: ' + why if why else ', '.join(s.modes)}{origin}")
        print(f"  {'':<28} {s.description[:110] + ('...' if len(s.description) > 110 else '')}")
    return 0


def check(name: str) -> int:
    from g1.skills import venv
    folder = find(name)
    errors, warnings, *_ = validate(folder)
    for e in errors:
        print(f"error: {e}")
    for w in warnings:
        print(f"warning: {w}")
    if errors:
        return 1
    skill = load_skill(folder)
    print(f"{skill.name}: valid" + (f"; refused on this G1: {skill.refusal()}" if skill.refusal() else ""))
    tests = skill.dir / "tests"
    if not tests.is_dir():
        print(f"{skill.name}: no tests/")
        return 0
    py = venv.ensure_venv(skill, extra=["pytest"])
    r = venv.run(skill, [str(py), "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], cwd=skill.dir,
                 timeout=TESTS_TIMEOUT)
    sys.stdout.write(r.stdout[-4000:])
    sys.stderr.write(r.stderr[-2000:])
    if r.timed_out:
        print(f"{skill.name}: its tests took longer than {TESTS_TIMEOUT:.0f} s")
    return 0 if r.returncode == 0 and not r.timed_out else 1


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="g1 skill", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    sub.add_parser("list", help="every skill, and whether this G1 can run it")
    imp = sub.add_parser("import", help="a skill from a folder, its GitHub URL, or a git URL#folder; pins the commit")
    imp.add_argument("source")
    chk = sub.add_parser("check", help="validate a skill, build its venv, run its offline tests")
    chk.add_argument("name")
    args = p.parse_args(argv)
    if why := validation_unavailable():
        print(f"error: {why}", file=sys.stderr)
        return 1
    try:
        if args.what == "list":
            return list_skills()
        if args.what == "check":
            return check(args.name)
        from g1.skills.importer import import_skill
        from g1.skills.venv import VenvError, ensure_venv
        skill = import_skill(args.source)
        why = skill.refusal()
        if why:
            print(f"refused on this G1: {why} (kept in skills/{skill.name}; no venv built)")
            return 0
        try:
            ensure_venv(skill)
        except VenvError as e:
            print(f"warning: {e}")
        return 0
    except SkillError as e:
        for err in e.errors:
            print(f"error: {err}", file=sys.stderr)
        return 1
