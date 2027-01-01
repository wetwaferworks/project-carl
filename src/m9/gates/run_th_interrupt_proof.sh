#!/bin/bash
# Prong 1 design Step 4, grown learn path: the interruption proof
# (a separate, longer run by design, like gates/run_lsan.sh).
#
# Builds tests/test_th_interrupt.c against the products of the
# normal build (run ./build.sh first), then runs three processes:
#   full  : T1 T2, zero-update check, T3 T4, uninterrupted.
#   part1 : T1 T2, GNCK3G checkpoint, then waits; this script
#           SIGKILLs it once the checkpoint has landed. The
#           process dies with no cleanup; only the checkpoint
#           on disk survives.
#   part2 : a fresh process: load the checkpoint, zero-update
#           check, T3 T4.
# The proof passes iff every comparison below is identity:
# part1's checkpoint-time digest equals full's at the same point;
# part2's loaded digest equals it too; both zero-update checks
# move zero counts with the composed digest unchanged; and
# part2's final composed digest and residual digest equal
# full's exactly. Identity, not closeness (design Step 4).
# Usage:
#   bash gates/run_th_interrupt_proof.sh [work-dir]
# Default work dir: build/interrupt-proof under the tree. The
# checkpoint is ~95 MB; keep the work dir on a disk with room.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
WORK="${1:-$ROOT/build/interrupt-proof}"
mkdir -p "$WORK"
BIN="$WORK/test_th_interrupt"
export TH_THREADS="${TH_THREADS:-8}"
CLIB="../../../udecimal-runtime/c-lib"
INC="-Isrc -Ivendor/genesis/include -Ivendor/genesis -Ivendor/mjolnir/include -Ivendor/pchie/include -Ivendor/hs-doom/include -Ivendor/hs-doom/src/doom"
CF="-O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror"
GENOBJS="build/linux/gen_model.o build/linux/gen_udec16.o build/linux/gen_forward.o build/linux/gen_backward.o build/linux/gen_journal.o build/linux/gen_learn.o build/linux/mj_hash.o build/linux/mj_common.o"
UDECOBJS=""
for f in udec udec_detect udec_exact udec_batch udec_matrix udec_conv udec_hub udec_simd; do
  UDECOBJS="$UDECOBJS build/linux/$f.o"
done
for o in build/linux/gen_grown.o build/linux/gen_gstate.o build/linux/gen_spaces.o build/linux/gen_u16train.o $GENOBJS $UDECOBJS; do
  if [ ! -f "$o" ]; then
    echo "TH INTERRUPT PROOF: FAIL (missing build product $o; run ./build.sh first)"
    exit 1
  fi
done
gcc -std=gnu11 $CF $INC -DUDEC_STATIC -I$CLIB -c tests/test_th_interrupt.c -o "$WORK/test_th_interrupt.o" ||
  { echo "TH INTERRUPT PROOF: FAIL (test build)"; exit 1; }
gcc -o "$BIN" "$WORK/test_th_interrupt.o" build/linux/gen_grown.o build/linux/gen_gstate.o build/linux/gen_spaces.o build/linux/gen_th.o build/linux/mj_par.o $GENOBJS build/linux/gen_u16train.o $UDECOBJS -lm -lpthread ||
  { echo "TH INTERRUPT PROOF: FAIL (test link)"; exit 1; }
echo "interrupt proof: test built"

"$BIN" full > "$WORK/full.log" 2>&1
echo "interrupt proof: full run exit $?"

"$BIN" part1 "$WORK/ckpt.gnck3g" > "$WORK/part1.log" 2>&1 &
pid=$!
ready=0
for i in $(seq 1 600); do
  if grep -q "^READY$" "$WORK/part1.log" 2>/dev/null; then ready=1; break; fi
  kill -0 "$pid" 2>/dev/null || break
  sleep 1
done
if [ "$ready" != 1 ]; then
  echo "TH INTERRUPT PROOF: FAIL (part1 never reached the checkpoint)"
  kill -9 "$pid" 2>/dev/null
  exit 1
fi
kill -9 "$pid"
wait "$pid" 2>/dev/null
echo "interrupt proof: part1 SIGKILLed after checkpoint (wait status $?)"

"$BIN" part2 "$WORK/ckpt.gnck3g" > "$WORK/part2.log" 2>&1
echo "interrupt proof: part2 run exit $?"

get() { grep "^$2 " "$1" 2>/dev/null | head -1 | awk '{print $2}'; }
fail=0
cmp2() {
  a="$(get "$WORK/full.log" "$1")"
  b="$(get "$WORK/part2.log" "$1")"
  if [ -n "$a" ] && [ "$a" = "$b" ]; then
    echo "interrupt proof: $1 identical: $a"
  else
    echo "interrupt proof: $1 DIVERGES: full=$a part2=$b"
    fail=1
  fi
}
p1post="$(get "$WORK/part1.log" POST_DIGEST)"
fpost="$(get "$WORK/full.log" POST_DIGEST)"
if [ -n "$fpost" ] && [ "$fpost" = "$p1post" ]; then
  echo "interrupt proof: checkpoint-time digest identical: $fpost"
else
  echo "interrupt proof: checkpoint-time digest DIVERGES: full=$fpost part1=$p1post"
  fail=1
fi
loaded="$(get "$WORK/part2.log" LOADED_DIGEST)"
if [ -n "$loaded" ] && [ "$loaded" = "$p1post" ]; then
  echo "interrupt proof: loaded digest equals checkpoint digest: $loaded"
else
  echo "interrupt proof: loaded digest DIVERGES: loaded=$loaded checkpoint=$p1post"
  fail=1
fi
cmp2 ZERO_MOVED
cmp2 ZERO_DIGEST_SAME
zm="$(get "$WORK/part2.log" ZERO_MOVED)"
zs="$(get "$WORK/part2.log" ZERO_DIGEST_SAME)"
if [ "$zm" = "0" ] && [ "$zs" = "1" ]; then
  echo "interrupt proof: resumed zero-update check holds (moved 0, digest unchanged)"
else
  echo "interrupt proof: resumed zero-update check FAILS (moved=$zm digest_same=$zs)"
  fail=1
fi
cmp2 FINAL_DIGEST
cmp2 RESIDUAL_DIGEST
if [ "$fail" != 0 ]; then
  echo "TH INTERRUPT PROOF: FAIL (logs in $WORK)"
  exit 1
fi
echo "TH INTERRUPT PROOF: PASS"
