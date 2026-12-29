#!/usr/bin/env python3
"""No-allocation-in-loops gate (Power of Ten, JD's Allocation Discipline).

Runs the campaign's direct allocation census (gates/alloc_census.py, the
baseline instrument) over the scope files and fails if any acquiring call
classified loop-body or loop-condition is not recorded in
gates/alloc-loop-remainder.txt. A recorded site that no longer appears is
shrinkage: reported, never a failure. New sites fail the build until the
pass that introduced them either closes them or the remainder is amended
by a ruling, never silently.

Exit 0: no unrecorded loop-class allocation sites.
Exit 1: at least one unrecorded site (printed).
"""
import csv
import io
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# The baseline's code-bearing scope files (18 C files plus the win_compat
# header, which carries gd_getline). Changing this list is a baseline
# amendment, not a gate edit.
SCOPE = [
    "src/doom_env.c", "src/learner.c", "src/learner_u16.c", "src/main.c",
    "src/render.c", "src/win_compat.h",
    "vendor/genesis/gen_audit.c", "vendor/genesis/gen_backward.c",
    "vendor/genesis/gen_e.c", "vendor/genesis/gen_forward.c",
    "vendor/genesis/gen_journal.c", "vendor/genesis/gen_learn.c",
    "vendor/genesis/gen_model.c", "vendor/genesis/gen_tasks.c",
    "vendor/genesis/gen_u16train.c", "vendor/genesis/gen_udec16.c",
    "tools/gnck_convert.c", "tools/gnck_eval.c", "tools/u16_check.c",
]


def key(row):
    fn = " ".join(row["function"].split())
    src = " ".join(row["source"].split())
    return "%s | %s | %s | %s" % (row["file"], fn, row["call"], src)


def main():
    out = subprocess.run(
        [sys.executable, os.path.join(HERE, "alloc_census.py"), ROOT] + SCOPE,
        capture_output=True, text=True)
    if out.returncode != 0:
        print("alloc gate: census instrument failed")
        print(out.stderr)
        return 1
    rows = list(csv.DictReader(io.StringIO(out.stdout)))
    current = {}
    for r in rows:
        if r["class"] in ("loop-body", "loop-condition"):
            current[key(r)] = r
    recorded = set()
    with open(os.path.join(HERE, "alloc-loop-remainder.txt")) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                recorded.add(line)
    extra = sorted(set(current) - recorded)
    gone = sorted(recorded - set(current))
    print("alloc gate: %d loop-class acquiring sites, %d recorded, "
          "%d unrecorded, %d closed since recording"
          % (len(current), len(recorded), len(extra), len(gone)))
    for k in gone:
        print("alloc gate: closed (remove from remainder): %s" % k)
    for k in extra:
        r = current[k]
        print("alloc gate: UNRECORDED loop allocation: %s:%s %s in %s"
              % (r["file"], r["line"], r["call"], r["function"]))
    if extra:
        print("alloc gate: FAIL")
        return 1
    print("alloc gate: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
