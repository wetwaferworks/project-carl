#!/usr/bin/env python3
"""Rule 9 pointer spelling gate (Power of Ten, pointer restriction).

Guards against the recurrence recorded at Gate 4, package item 37 and
item 28: Pass R9 closed vendor/genesis/gen_audit.c at zero double star
spellings, and a later decomposition silently reopened it, because no
gate keyed the spelling census by content. The allocation remainder
file keys its sites by function name, so a renamed function can move
a site past that gate; this gate keys by file path and by content.

The baseline, gates/starstar-baseline.txt, records for every scope
file: the file path, the count of lines containing the double star
spelling, the SHA-256 of the canonical sorted list of those spelling
lines (each line stripped of surrounding whitespace, sorted, joined
with newlines), and the canonical sorted list itself.

The gate fails if:
  - a scope file recorded at zero spellings now has any, or
  - any scope file's spelling count rises above its recorded count, or
  - any scope file's canonical spelling list differs from the
    recorded list (so a renamed function, or any other edit to a
    spelling line, cannot move a spelling past the guard unnoticed).

Counts below the recorded values with a matching content change are
also failures under the third rule: closing a recorded spelling is
done by amending the baseline in the same pass that closes it, with
the change stated in that pass's report, never silently.

Scope: the same 27 files the campaign's censuses use (the directive
census list in gates/directive_census.py, which is the R9 report's
scope). Vendored code outside that list is outside the grading scope.

Exit 0: every scope file matches its recorded baseline.
Exit 1: at least one violation (printed).

Regenerate the baseline after a ruled change, from the subtree root:
  python3 gates/starstar_gate.py --write-baseline
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASELINE = os.path.join(HERE, "starstar-baseline.txt")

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

SPELLING = "**"


def canonical_lines(path):
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if SPELLING in line:
                out.append(line.strip())
    return sorted(out)


def digest_of(lines):
    data = ""
    if lines:
        data = "\n".join(lines) + "\n"
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def current_census():
    census = {}
    for rel in SCOPE:
        lines = canonical_lines(os.path.join(ROOT, rel))
        census[rel] = (len(lines), digest_of(lines), lines)
    return census


def write_baseline():
    census = current_census()
    with open(BASELINE, "w", encoding="utf-8") as f:
        f.write("# Rule 9 pointer spelling baseline (Gate 5).\n")
        f.write("# Keyed by file path and by content: per scope file, the\n")
        f.write("# count of lines containing the double star spelling, the\n")
        f.write("# SHA-256 of the canonical sorted list of those lines, and\n")
        f.write("# the canonical sorted list itself (each line stripped).\n")
        f.write("# Regenerate only in a pass that rules on a spelling change:\n")
        f.write("#   python3 gates/starstar_gate.py --write-baseline\n")
        for rel in SCOPE:
            count, digest, lines = census[rel]
            f.write("file %s\n" % rel)
            f.write("count %d\n" % count)
            f.write("sha256 %s\n" % digest)
            for line in lines:
                f.write("line %s\n" % line)
            f.write("end\n")
    total = sum(v[0] for v in census.values())
    print("starstar gate: baseline written, %d scope files, "
          "%d spellings" % (len(SCOPE), total))
    return 0


def read_baseline():
    recorded = {}
    rel = None
    count = None
    digest = None
    lines = []
    with open(BASELINE, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            if line.startswith("file "):
                rel = line[5:]
                count = None
                digest = None
                lines = []
            elif line.startswith("count "):
                count = int(line[6:])
            elif line.startswith("sha256 "):
                digest = line[7:]
            elif line.startswith("line "):
                lines.append(line[5:])
            elif line == "end":
                recorded[rel] = (count, digest, lines)
                rel = None
            else:
                raise ValueError("unparsed baseline line: %s" % line)
    return recorded


def main():
    if "--write-baseline" in sys.argv[1:]:
        return write_baseline()
    try:
        recorded = read_baseline()
    except (OSError, ValueError) as exc:
        print("starstar gate: baseline unreadable: %s" % exc)
        print("starstar gate: FAIL")
        return 1
    fail = False
    total = 0
    for rel in SCOPE:
        path = os.path.join(ROOT, rel)
        if rel not in recorded:
            print("starstar gate: FAIL, no baseline entry for %s" % rel)
            fail = True
            continue
        if not os.path.exists(path):
            print("starstar gate: FAIL, scope file missing: %s" % rel)
            fail = True
            continue
        lines = canonical_lines(path)
        count = len(lines)
        total += count
        digest = digest_of(lines)
        rcount, rdigest, rlines = recorded[rel]
        if rcount == 0 and count > 0:
            print("starstar gate: FAIL, zero baseline file gained a "
                  "spelling: %s (%d)" % (rel, count))
            fail = True
        if count > rcount:
            print("starstar gate: FAIL, spelling count above baseline: "
                  "%s (%d over recorded %d)" % (rel, count, rcount))
            fail = True
        if lines != rlines or digest != rdigest or count != rcount:
            if count <= rcount and not (rcount == 0 and count > 0):
                print("starstar gate: FAIL, spelling content differs "
                      "from baseline: %s (recorded %d, current %d)"
                      % (rel, rcount, count))
            fail = True
        for line in lines:
            if line not in rlines:
                print("starstar gate: unrecorded spelling: %s: %s"
                      % (rel, line))
    extra = sorted(set(recorded) - set(SCOPE))
    for rel in extra:
        print("starstar gate: FAIL, baseline entry outside scope: %s"
              % rel)
        fail = True
    print("starstar gate: %d spellings in %d scope files"
          % (total, len(SCOPE)))
    if fail:
        print("starstar gate: FAIL")
        return 1
    print("starstar gate: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
