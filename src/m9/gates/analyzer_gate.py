#!/usr/bin/env python3
"""Static analysis gate (Power of Ten Rule 10): gcc -fanalyzer.

Runs gcc 13.3 -fanalyzer over the 18 first-party C files with the
build's include set, and fails if any finding is not dispositioned
in gates/analyzer-dispositions.txt. A disposition records the
finding for its owning pass; it is not a fix and not a dismissal.
A disposition whose finding no longer fires is reported as stale
so the owning pass can retire it; staleness is not a failure.

Key format: file | -Wanalyzer-class | first quoted symbol in the
message. Line numbers are printed for humans but are not part of
the key, because later passes move lines.

Exit 0: zero undispositioned findings. Exit 1: at least one,
or any analyzer invocation itself failed (GZ-01: the gate fails
closed; a failed analyzer run certifies nothing).

Qualification compiler: GCC 13.3. This gate's PASS record is a
statement about that compiler's analyzer at the invocation above.
Diagnostics produced by any other toolchain are recorded and
triaged separately (first instance: the GZ-C11 triage,
2026-12-30) and are never silently absorbed into this gate's
PASS record; another toolchain's findings neither extend nor
revoke the qualification until they are dispositioned.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

FILES = [
    "src/doom_env.c", "src/learner.c", "src/learner_u16.c", "src/main.c",
    "src/render.c",
    "vendor/genesis/gen_audit.c", "vendor/genesis/gen_backward.c",
    "vendor/genesis/gen_e.c", "vendor/genesis/gen_forward.c",
    "vendor/genesis/gen_journal.c", "vendor/genesis/gen_learn.c",
    "vendor/genesis/gen_model.c", "vendor/genesis/gen_tasks.c",
    "vendor/genesis/gen_u16train.c", "vendor/genesis/gen_udec16.c",
    "tools/gnck_convert.c", "tools/gnck_eval.c", "tools/u16_check.c",
]

INC = ["-Isrc", "-Ivendor/genesis/include", "-Ivendor/genesis",
       "-Ivendor/mjolnir/include", "-Ivendor/pchie/include",
       "-Ivendor/hs-doom/include", "-Ivendor/hs-doom/src/doom"]

WARN = re.compile(r"^(.+?):(\d+):(\d+): warning: (.*) "
                  r"\[(-Wanalyzer-[a-z0-9-]+)\]$")


def finding_key(path, cls, message):
    quoted = re.findall(r"'([^']*)'", message)
    symbol = quoted[0] if quoted else ""
    return "%s | %s | %s" % (path, cls, symbol)


def main():
    findings = {}
    for rel in FILES:
        out = subprocess.run(
            ["gcc", "-std=gnu11", "-O2", "-ffp-contract=off", "-fanalyzer"]
            + INC + ["-c", rel, "-o", os.devnull],
            cwd=ROOT, capture_output=True, text=True)
        if out.returncode != 0:
            print("analyzer gate: FAIL: analyzer invocation for %s "
                  "exited with status %d; a failed analyzer run "
                  "certifies nothing" % (rel, out.returncode))
            for line in (out.stderr or "").splitlines():
                print("analyzer gate: gcc stderr: %s" % line)
            return 1
        for line in (out.stderr or "").splitlines():
            # gcc renders its quotes per the locale: ASCII in some
            # environments, U+2018/U+2019 in others. Normalize so the
            # finding keys are stable across environments.
            line = line.replace("‘", "'").replace("’", "'")
            m = WARN.match(line.strip())
            if m:
                path, ln, _col, message, cls = m.groups()
                findings[finding_key(path, cls, message)] = (path, ln, cls)
    recorded = {}
    with open(os.path.join(HERE, "analyzer-dispositions.txt")) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|", 3)]
            if len(parts) == 4:
                recorded[" | ".join(parts[:3])] = parts[3]
    extra = sorted(set(findings) - set(recorded))
    stale = sorted(set(recorded) - set(findings))
    print("analyzer gate: gcc -fanalyzer, %d findings, %d dispositioned, "
          "%d undispositioned, %d stale dispositions"
          % (len(findings), len(recorded), len(extra), len(stale)))
    for k in stale:
        print("analyzer gate: stale disposition (retire it): %s" % k)
    for k in extra:
        path, ln, cls = findings[k]
        print("analyzer gate: UNDISPOSITIONED finding: %s:%s %s"
              % (path, ln, cls))
    if extra:
        print("analyzer gate: FAIL")
        return 1
    print("analyzer gate: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
