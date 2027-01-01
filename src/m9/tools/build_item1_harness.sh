#!/bin/bash
# Build the Item 1 harness (tools/item1_run.c, tools/item1_ctrl.c)
# against this tree's sources. Ported from the run crew's
# item1-harness/build_bench.sh (udecimal-runtime/item1-harness),
# with paths made relative to this tree. The harness additions
# in src/gen_grown.* and src/gen_gstate.* are the run crew's
# code under PROTOCOL-ITEM1.md, ported verbatim (see the
# Timing Handshake qualification report).
set -e
cd "$(dirname "$0")/.."
M=$PWD
CLIB=$M/../../../udecimal-runtime/c-lib
G=$M/vendor/genesis; MJ=$M/vendor/mjolnir
INC="-I$M/src -I$G/include -I$G -I$MJ/include -I$CLIB"
CF="-O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror"
B=$M/build/item1-harness; mkdir -p $B
for f in udec udec_detect udec_exact udec_batch udec_matrix udec_conv udec_hub udec_simd; do
  gcc -std=c11 -O2 -DUDEC_STATIC -I$CLIB -c $CLIB/$f.c -o $B/$f.o
done
gcc -std=gnu11 $CF $INC -DUDEC_STATIC -c $M/src/gen_gstate.c -o $B/gen_gstate.o
gcc -std=gnu11 $CF $INC -DUDEC_STATIC -c $M/src/gen_grown.c -o $B/gen_grown.o
gcc -std=gnu11 $CF $INC -DUDEC_STATIC -c $M/src/gen_th.c -o $B/gen_th.o 2>/dev/null || true
gcc -std=gnu11 $CF $INC -c $M/src/gen_spaces.c -o $B/gen_spaces.o
gcc -std=gnu11 $CF $INC -c $G/gen_model.c -o $B/gen_model.o
gcc -std=gnu11 $CF $INC -c $G/gen_udec16.c -o $B/gen_udec16.o
gcc -std=gnu11 $CF $INC -c $G/gen_u16train.c -o $B/gen_u16train.o
gcc -std=gnu11 $CF $INC -c $MJ/mj_hash.c -o $B/mj_hash.o
gcc -std=gnu11 $CF $INC -c $MJ/mj_common.c -o $B/mj_common.o
gcc -std=gnu11 $CF $INC -c $MJ/mj_par.c -o $B/mj_par.o
GENOBJS="$B/gen_gstate.o $B/gen_spaces.o $B/gen_model.o $B/gen_udec16.o $B/gen_u16train.o $B/mj_hash.o $B/mj_common.o"
UDECOBJS="$B/udec.o $B/udec_detect.o $B/udec_exact.o $B/udec_batch.o $B/udec_matrix.o $B/udec_conv.o $B/udec_hub.o $B/udec_simd.o"
THOBJS=""
if [ -f $B/gen_th.o ]; then THOBJS="$B/gen_th.o $B/mj_par.o"; fi
gcc -std=gnu11 $CF $INC -DUDEC_STATIC -c $M/tools/item1_run.c -o $B/item1_run.o
gcc -o $B/item1_run $B/item1_run.o $B/gen_grown.o $GENOBJS $UDECOBJS $THOBJS -lm -lpthread
gcc -std=gnu11 $CF $INC -c $M/tools/item1_ctrl.c -o $B/item1_ctrl32.o
gcc -o $B/item1_ctrl32 $B/item1_ctrl32.o $GENOBJS $THOBJS -lm
gcc -std=gnu11 $CF $INC -DCTRL_FP64 -c $M/tools/item1_ctrl.c -o $B/item1_ctrl64.o
gcc -o $B/item1_ctrl64 $B/item1_ctrl64.o $GENOBJS $THOBJS -lm
echo BUILD OK
