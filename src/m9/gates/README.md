# Power of Ten gates

Wired at Pass R10 (Rule 10) under the ratified Power of Ten Refactor
Charter and the completion plan's DQ9 recommendation. These gates are
part of the build: build.sh runs gates/run_gates.sh after a successful
build, and a gate failure fails the build. Every later pass must clear
them. The gates check form and discipline only; they fix nothing.

## The gates, and their exact invocations

1. Warnings as errors (in build.sh itself). First-party C compiles
   with: gcc -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic
   -Werror, over every first-party C file in the tree, including the
   coverage objects (gen_audit.c, gen_u16train.c, learner_u16.c) and
   the u16_check tool added by the DQ9 coverage amendment. The
   vendored Doom engine still compiles with -w and is outside the
   grading scope; that boundary stands wherever the tree's Rule 10
   state is claimed.

2. No-allocation-in-loops gate:
     python3 gates/alloc_loop_gate.py
   Runs the campaign census (gates/alloc_census.py, the baseline
   instrument) and fails on any acquiring call classified loop-body
   or loop-condition that is not recorded in
   gates/alloc-loop-remainder.txt (19 sites at Pass R10). Recorded
   sites that disappear are reported as closed.

3. Rule 8 directive census:
     python3 gates/directive_census.py
   Fails on any token pasting in a macro definition, any variadic
   macro, or conditional-compilation openings above the recorded 40.

4. Static analysis gate:
     python3 gates/analyzer_gate.py
   Runs gcc 13.3 -fanalyzer over the 18 first-party C files and fails
   on any finding not dispositioned in
   gates/analyzer-dispositions.txt (8 findings at 6 sites at
   Pass R10, each recorded for its owning pass). A disposition is a
   record, not a fix and not a dismissal.

5. Rule 9 pointer spelling gate (added at Gate 5):
     python3 gates/starstar_gate.py
   Counts lines containing the double star spelling over the 27
   scope files and compares each file against
   gates/starstar-baseline.txt, which records, per file, the count,
   the SHA-256 of the canonical sorted list of spelling lines, and
   that list itself. Fails if a zero baseline file gains a spelling,
   if any file's count rises above its recorded count, or if any
   file's spelling content differs from the recorded list. At Gate 5
   the baseline stands at 6 spellings, the named platform signatures
   only, with vendor/genesis/gen_audit.c at zero.

6. LeakSanitizer test configuration (separate, longer):
     bash gates/run_lsan.sh [scratch-dir]
   Builds the tree with -fsanitize=leak in a scratch copy and runs
   u16_check and a threads-10 trainer smoke under the sanitizer.

## Amending the recorded files

gates/alloc-loop-remainder.txt and gates/analyzer-dispositions.txt
are campaign records. A pass removes a remainder line or retires a
disposition only by closing the underlying site, and says so in its
report. Adding a line to either file to silence a gate is falsifying
the record; new sites and new findings are closed, ruled on, or
reported, in that order of preference. The same rule governs
gates/starstar-baseline.txt: it is regenerated only in a pass that
rules on a spelling change, and that change is stated in the pass's
report.
