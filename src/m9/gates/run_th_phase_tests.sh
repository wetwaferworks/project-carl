#!/bin/bash
# Timing Handshake qualification Q6 driver: policy behavior
# under negative testing of the run's own machinery (design
# Section 10). Builds tests/test_th_phase.c against the
# products of the normal build (run ./build.sh first) and
# runs its three modes.
#   ok:   the phase commits, rc 0.
#   fail: the phase does not commit; the FREEZE diagnostic
#         names the phase and the failing job; the return is
#         the job's list index, not a completion artifact.
#   hang: the run FREEZEs at the boundary; the timeout finds
#         it still frozen, the trace names the phase and the
#         hung job, no PHASE END appears, nothing commits,
#         and the pre-freeze state file is byte-identical.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
WORK="${1:-$ROOT/build/th-phase-tests}"
mkdir -p "$WORK"
BIN="$WORK/test_th_phase"
INC="-Isrc -Ivendor/genesis/include -Ivendor/genesis -Ivendor/mjolnir/include -Ivendor/pchie/include -Ivendor/hs-doom/include -Ivendor/hs-doom/src/doom"
CF="-O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror"
gcc -std=gnu11 $CF $INC -c tests/test_th_phase.c -o "$WORK/test_th_phase.o" ||
  { echo "TH Q6: FAIL (test build)"; exit 1; }
gcc -o "$BIN" "$WORK/test_th_phase.o" build/linux/gen_th.o build/linux/mj_par.o -lm -lpthread ||
  { echo "TH Q6: FAIL (test link)"; exit 1; }
fail=0

"$BIN" ok > "$WORK/ok.out" 2> "$WORK/ok.err"
rc=$?
if [ "$rc" = 0 ] && grep -q "^COMMITTED$" "$WORK/ok.out" && grep -q "TH PHASE END phase=q6-ok-phase" "$WORK/ok.err"; then
  echo "Q6 ok-mode: phase commits, boundary reached in order"
else
  echo "Q6 ok-mode: FAIL (rc=$rc)"; fail=1
fi

"$BIN" fail > "$WORK/fail.out" 2> "$WORK/fail.err"
rc=$?
if [ "$rc" = 10 ] && grep -q "^RUN_JOBS_RC 2$" "$WORK/fail.out" && grep -q "^NOT-COMMITTED$" "$WORK/fail.out" && grep -q "TH FREEZE phase=q6-fail-phase job=job-b status=-7" "$WORK/fail.err"; then
  echo "Q6 fail-mode: FREEZE at the boundary, phase and job named, no commit"
else
  echo "Q6 fail-mode: FAIL (rc=$rc)"; fail=1
fi

printf 'pre-freeze state\n' > "$WORK/state.expected"
timeout 5 "$BIN" hang "$WORK/state.txt" > "$WORK/hang.out" 2> "$WORK/hang.err"
rc=$?
if [ "$rc" = 124 ] && grep -q "TH JOB START phase=q6-hang-phase job=job-b" "$WORK/hang.err" && ! grep -q "TH PHASE END" "$WORK/hang.err" && ! grep -q "COMMITTED" "$WORK/hang.out" && cmp -s "$WORK/state.txt" "$WORK/state.expected"; then
  echo "Q6 hang-mode: FREEZE at the boundary (still frozen at timeout), phase and job named, no partial commit, pre-freeze state byte-identical"
else
  echo "Q6 hang-mode: FAIL (rc=$rc)"; fail=1
fi

if [ "$fail" != 0 ]; then
  echo "TH Q6: FAIL (outputs in $WORK)"
  exit 1
fi
echo "TH Q6: PASS"
