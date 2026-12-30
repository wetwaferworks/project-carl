#!/usr/bin/env python3
"""Rule 8 directive census gate (Power of Ten, preprocessor restraint).

Counts, over the 27 scope files: conditional-compilation openings
(#if, #ifdef, #ifndef), token pasting (##) inside macro definitions,
and variadic macros. Recorded on the Pass 4 tree at Pass R10
(2026-12-28): 40 conditional openings, 0 token pasting,
0 variadic macros, the baseline's own Rule 8 PASS profile.

The gate fails if token pasting or a variadic macro appears at all,
or if conditional openings exceed the recorded 40 (a new conditional
needs a ruling or a recorded amendment, per the charter's treatment
of the tree's dispatch architecture). Counts below the recorded
values are reported, never failures.

GZ-07 extension (Instrument Integrity P1): the original census read
physical lines, so it missed token pasting on a continuation line
of a multiline macro definition and variadic macros whose bodies
never mention __VA_ARGS__. Macro definitions are now read as
logical lines (continuations joined), pasting is searched over the
whole logical definition, and a macro counts as variadic when its
parameter list ends in an ellipsis or when __VA_ARGS__ appears
anywhere in its logical definition. Findings are reported at the
definition's first physical line.

Exit 0: census within the recorded profile. Exit 1: violation.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SCOPE = [
    "src/doom_env.c", "src/learner.c", "src/learner_u16.c", "src/main.c",
    "src/render.c", "src/genesis_doom.h", "src/win_compat.h",
    "vendor/genesis/gen_audit.c", "vendor/genesis/gen_backward.c",
    "vendor/genesis/gen_e.c", "vendor/genesis/gen_forward.c",
    "vendor/genesis/gen_journal.c", "vendor/genesis/gen_learn.c",
    "vendor/genesis/gen_model.c", "vendor/genesis/gen_tasks.c",
    "vendor/genesis/gen_u16train.c", "vendor/genesis/gen_udec16.c",
    "vendor/genesis/gen_internal.h",
    "vendor/genesis/include/genesis/gen_audit.h",
    "vendor/genesis/include/genesis/gen_genesis.h",
    "vendor/genesis/include/genesis/gen_journal.h",
    "vendor/genesis/include/genesis/gen_tasks.h",
    "vendor/genesis/include/genesis/gen_u16train.h",
    "vendor/genesis/include/genesis/gen_udec16.h",
    "tools/gnck_convert.c", "tools/gnck_eval.c", "tools/u16_check.c",
]

RECORDED_CONDITIONALS = 40

_DEFINE_RE = re.compile(r"#\s*define\b")
_MACRO_HEAD_RE = re.compile(
    r"\s*#\s*define\s+([A-Za-z_]\w*)\(([^)]*)\)", re.S)


def main():
    cond = 0
    pasting = []
    variadic = []
    for rel in SCOPE:
        path = os.path.join(ROOT, rel)
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        i = 0
        while i < len(lines):
            n = i + 1
            raw = lines[i]
            s = raw.strip()
            i += 1
            if not s.startswith("#"):
                continue
            if re.match(r"#\s*(if|ifdef|ifndef)\b", s):
                cond += 1
            if "__VA_ARGS__" in s:
                variadic.append("%s:%d" % (rel, n))
            if _DEFINE_RE.match(s):
                # GZ-07: read the definition as one logical line,
                # joining backslash continuations, so a ## or an
                # ellipsis on a continuation line is seen.
                logical = raw
                while logical.rstrip().endswith("\\") and i < len(lines):
                    logical += "\n" + lines[i]
                    i += 1
                if "##" in logical:
                    pasting.append("%s:%d" % (rel, n))
                site = "%s:%d" % (rel, n)
                head = _MACRO_HEAD_RE.match(logical)
                is_variadic = "__VA_ARGS__" in logical
                if head and "..." in head.group(2):
                    is_variadic = True
                if is_variadic and site not in variadic:
                    variadic.append(site)
    print("directive gate: %d conditional openings (recorded %d), "
          "%d token-pasting definitions, %d variadic macro lines"
          % (cond, RECORDED_CONDITIONALS, len(pasting), len(variadic)))
    fail = False
    if cond > RECORDED_CONDITIONALS:
        print("directive gate: FAIL, conditional openings exceed the "
              "recorded count")
        fail = True
    for p in pasting:
        print("directive gate: FAIL, token pasting at %s" % p)
        fail = True
    for v in variadic:
        print("directive gate: FAIL, variadic macro at %s" % v)
        fail = True
    if fail:
        return 1
    print("directive gate: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
