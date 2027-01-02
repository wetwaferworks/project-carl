#!/bin/bash
# Build the headless Linux Genesis Doom trainer (and the Windows exe if MinGW is installed).
set -e
cd "$(dirname "$0")"
G=vendor/genesis; M=vendor/mjolnir; P=vendor/pchie; H=vendor/hs-doom
INC="-Isrc -I$G/include -I$G -I$M/include -I$P/include -I$H/include -I$H/src/doom"
CF="-O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror"
DF="-Isrc/wincompat -std=gnu11 -O2 -fno-strict-aliasing -DNORMALUNIX -I$H/include -I$H/src/doom -w"
mkdir -p build/linux
OBJS=""
for f in $G/gen_model.c $G/gen_udec16.c $G/gen_forward.c $G/gen_backward.c $G/gen_journal.c $G/gen_learn.c $M/mj_hash.c $M/mj_common.c $P/src/pet_emotion_probe.c src/learner.c src/render.c src/main.c; do
  o=build/linux/$(basename $f .c).o; gcc -std=gnu11 $CF $INC -c $f -o $o; OBJS="$OBJS $o"
done
o=build/linux/doom_env.o; gcc -std=gnu11 $CF $INC -c src/doom_env.c -o $o; OBJS="$OBJS $o"
for f in $(ls $H/src/doom/*.c | sort) $H/src/hs_doom.c; do
  o=build/linux/hs_$(basename $f .c).o; gcc $DF -c $f -o $o; OBJS="$OBJS $o"
done
# UDEC16 adoption (JD's ruling, 2026-12-30; landed 2027-01-01): the
# default trainer hs_doom_genesis links the UDEC16 learner
# (src/learner_u16.c + gen_u16train.c) in place of learner.c and writes
# GNCK2 checkpoints. The FP32 learner (src/learner.c) is the frozen
# comparison arm: unmodified, and built only as the explicitly selected
# hs_doom_genesis_fp32.
for f in $G/gen_u16train.c src/learner_u16.c; do
  o=build/linux/$(basename $f .c).o; gcc -std=gnu11 $CF $INC -c $f -o $o
done
U16OBJS=$(echo "$OBJS" | sed "s|build/linux/learner.o|build/linux/learner_u16.o build/linux/gen_u16train.o|")
gcc -o build/linux/hs_doom_genesis $U16OBJS -lm -lpthread
gcc -o build/linux/hs_doom_genesis_fp32 $OBJS -lm -lpthread
echo "Built build/linux/hs_doom_genesis (UDEC16 default) and build/linux/hs_doom_genesis_fp32 (frozen FP32 arm)"
# Item 3 tools: GNCK checkpoint conversion and task-suite evaluation.
for f in $G/gen_tasks.c $G/gen_e.c; do
  o=build/linux/$(basename $f .c).o; gcc -std=gnu11 $CF $INC -c $f -o $o
done
GENOBJS="build/linux/gen_model.o build/linux/gen_udec16.o build/linux/gen_forward.o build/linux/gen_backward.o build/linux/gen_journal.o build/linux/gen_learn.o build/linux/mj_hash.o build/linux/mj_common.o"
for t in gnck_convert gnck_eval; do
  gcc -std=gnu11 $CF $INC -c tools/$t.c -o build/linux/$t.o
done
gcc -std=gnu11 $CF $INC -c tools/path_same.c -o build/linux/path_same.o
gcc -o build/linux/gnck_convert build/linux/gnck_convert.o build/linux/path_same.o $GENOBJS -lm
gcc -o build/linux/gnck_eval build/linux/gnck_eval.o $GENOBJS build/linux/gen_tasks.o build/linux/gen_e.o -lm
echo "Built build/linux/gnck_convert and build/linux/gnck_eval"
# Power of Ten Rule 10 coverage amendment (DQ9): the remaining first-party C
# files are built by this build, so every first-party C file in the tree sits
# under the flags above. gen_audit.c is a library file (its callers link this
# object); gen_u16train.c and src/learner_u16.c are compiled above, where the
# default trainer links them (UDEC16 adoption). tools/u16_check.c is a tool
# and is linked as one; this retires the baseline battery's hand link.
o=build/linux/gen_audit.o; gcc -std=gnu11 $CF $INC -c $G/gen_audit.c -o $o
gcc -std=gnu11 $CF $INC -c tools/u16_check.c -o build/linux/u16_check.o
gcc -o build/linux/u16_check build/linux/u16_check.o $GENOBJS build/linux/gen_tasks.o build/linux/gen_e.o build/linux/gen_u16train.o -lm
echo "Built build/linux/u16_check and coverage object (gen_audit)"
if [ "${1:-}" = "win" ] && command -v x86_64-w64-mingw32-gcc >/dev/null; then
  mkdir -p build/win; W=x86_64-w64-mingw32-gcc; WOBJS=""
  for f in $G/gen_model.c $G/gen_udec16.c $G/gen_forward.c $G/gen_backward.c $G/gen_journal.c $G/gen_learn.c $G/gen_u16train.c $M/mj_hash.c $M/mj_common.c $P/src/pet_emotion_probe.c src/learner.c src/learner_u16.c src/render.c src/main.c; do
    o=build/win/$(basename $f .c).o; $W -std=gnu11 -include src/win_compat.h $CF $INC -c $f -o $o; WOBJS="$WOBJS $o"
  done
  o=build/win/doom_env.o; $W -std=gnu11 -include src/win_compat.h $CF $INC -c src/doom_env.c -o $o; WOBJS="$WOBJS $o"
  for f in $(ls $H/src/doom/*.c | sort) $H/src/hs_doom.c; do
    o=build/win/hs_$(basename $f .c).o; $W $DF -c $f -o $o; WOBJS="$WOBJS $o"
  done
  WU16OBJS=$(echo "$WOBJS" | sed "s|build/win/learner.o||")
  WFP32OBJS=$(echo "$WOBJS" | sed "s|build/win/learner_u16.o||; s|build/win/gen_u16train.o||")
  $W -o build/win/hs_doom_genesis.exe $WU16OBJS -lm -lgdi32 -luser32 -static
  $W -o build/win/hs_doom_genesis_fp32.exe $WFP32OBJS -lm -lgdi32 -luser32 -static
  echo "Built build/win/hs_doom_genesis.exe (UDEC16 default) and build/win/hs_doom_genesis_fp32.exe (frozen FP32 arm)"
  # Latent + JEPA cross build: the c-lib objects, the grown
  # modules, and their proof test, under the same UDEC_STATIC
  # seam as the Linux build. The frozen _fp32 exe above links
  # none of these objects.
  CLIB="../../../udecimal-runtime/c-lib"
  WUDECOBJS=""
  for f in udec udec_detect udec_exact udec_batch udec_matrix udec_conv udec_hub udec_simd; do
    o=build/win/$f.o; $W -std=c11 -O2 -DUDEC_STATIC -I$CLIB -c $CLIB/$f.c -o $o; WUDECOBJS="$WUDECOBJS $o"
  done
  for f in src/gen_spaces.c src/gen_gstate.c; do
    o=build/win/$(basename $f .c).o; $W -std=gnu11 -include src/win_compat.h $CF $INC -c $f -o $o
  done
  $W -std=gnu11 -include src/win_compat.h $CF $INC -DUDEC_STATIC -I$CLIB -c src/gen_grown.c -o build/win/gen_grown.o
  $W -std=gnu11 -include src/win_compat.h $CF $INC -DUDEC_STATIC -I$CLIB -c tests/test_grown.c -o build/win/test_grown.o
  $W -o build/win/test_grown.exe build/win/test_grown.o build/win/gen_grown.o build/win/gen_gstate.o build/win/gen_spaces.o build/win/gen_model.o build/win/gen_udec16.o build/win/gen_u16train.o build/win/mj_hash.o build/win/mj_common.o $WUDECOBJS -lm -static
  echo "Built build/win/test_grown.exe (Latent + JEPA cross build)"
  $W -std=gnu11 -include src/win_compat.h $CF $INC -DUDEC_STATIC -I$CLIB -c tests/test_hemi.c -o build/win/test_hemi.o
  $W -o build/win/test_hemi.exe build/win/test_hemi.o build/win/gen_grown.o build/win/gen_gstate.o build/win/gen_spaces.o build/win/gen_model.o build/win/gen_udec16.o build/win/gen_u16train.o build/win/mj_hash.o build/win/mj_common.o $WUDECOBJS -lm -static
  echo "Built build/win/test_hemi.exe (hemisphere extension cross build)"
fi
# Power of Ten gates (Rule 10): the no-allocation-in-loops census, the
# Rule 8 directive census, and the gcc -fanalyzer disposition gate run on
# every build; a gate failure fails the build. See gates/README.md. The
# LeakSanitizer test configuration is gates/run_lsan.sh.
gcc -std=gnu11 $CF $INC -c vendor/mjolnir/mj_par.c -o build/linux/mj_par.o
gcc -std=gnu11 $CF $INC -c tests/test_genesis_core.c -o build/linux/test_genesis_core.o
gcc -o build/linux/test_genesis_core build/linux/test_genesis_core.o $GENOBJS build/linux/gen_tasks.o build/linux/gen_e.o build/linux/gen_u16train.o build/linux/pet_emotion_probe.o build/linux/gen_audit.o build/linux/mj_par.o -lm -lpthread
gcc -std=gnu11 $CF $INC -c tests/test_learner_and_render.c -o build/linux/test_learner_and_render.o
LR_OBJS=$(echo "$OBJS" | sed "s|build/linux/main.o||")
gcc -o build/linux/test_learner_and_render build/linux/test_learner_and_render.o $LR_OBJS -lm -lpthread
echo "Built build/linux/test_genesis_core and build/linux/test_learner_and_render"
gcc -std=gnu11 $CF $INC -c tests/test_u16_learner.c -o build/linux/test_u16_learner.o
U16LR=$(echo "$U16OBJS" | sed "s|build/linux/main.o||")
gcc -o build/linux/test_u16_learner build/linux/test_u16_learner.o $U16LR -lm -lpthread
gcc -std=gnu11 $CF $INC -c tests/test_cli_and_tools.c -o build/linux/test_cli_and_tools.o
gcc -o build/linux/test_cli_and_tools build/linux/test_cli_and_tools.o $GENOBJS -lm
echo "Built UDEC16 learner tests and CLI/tool tests"
# Prong 1 (grown Carl, in m9): the six-space layout and Weight Storage
# Layer (src/gen_spaces.c, Ruling G backend) and its regression-floor
# test. The floor test reads the stored baselines from ../../weights.
gcc -std=gnu11 $CF $INC -c src/gen_spaces.c -o build/linux/gen_spaces.o
gcc -std=gnu11 $CF $INC -c tests/test_spaces.c -o build/linux/test_spaces.o
gcc -o build/linux/test_spaces build/linux/test_spaces.o build/linux/gen_spaces.o $GENOBJS build/linux/gen_u16train.o -lm
echo "Built build/linux/test_spaces (six-space floor test)"
gcc -std=gnu11 $CF $INC -c src/gen_gstate.c -o build/linux/gen_gstate.o
gcc -std=gnu11 $CF $INC -c tests/test_gstate.c -o build/linux/test_gstate.o
gcc -o build/linux/test_gstate build/linux/test_gstate.o build/linux/gen_gstate.o build/linux/gen_spaces.o $GENOBJS build/linux/gen_u16train.o -lm
echo "Built build/linux/test_gstate (grown stored-state proofs)"
# Prong 1, Latent + JEPA (2027-01-01, JD's word): the UDecimal C
# library (udecimal-runtime/c-lib) compiled into the m9 build as
# objects, per the conversion report's Phase B seam design: the
# grown compute model (src/gen_grown.c) routes every arithmetic
# operation through the library's public surface under AUTO.
# UDEC_STATIC: the library is consumed statically, so its export
# decoration is empty on every platform. The frozen FP32 arm
# never links any of these objects.
CLIB="../../../udecimal-runtime/c-lib"
UDECOBJS=""
for f in udec udec_detect udec_exact udec_batch udec_matrix udec_conv udec_hub udec_simd; do
  o=build/linux/$f.o; gcc -std=c11 -O2 -Wall -Wextra -Wpedantic -DUDEC_STATIC -I$CLIB -c $CLIB/$f.c -o $o; UDECOBJS="$UDECOBJS $o"
done
gcc -std=gnu11 $CF $INC -DUDEC_STATIC -I$CLIB -c src/gen_grown.c -o build/linux/gen_grown.o
gcc -std=gnu11 $CF $INC -DUDEC_STATIC -I$CLIB -c tests/test_grown.c -o build/linux/test_grown.o
gcc -o build/linux/test_grown build/linux/test_grown.o build/linux/gen_grown.o build/linux/gen_gstate.o build/linux/gen_spaces.o $GENOBJS build/linux/gen_u16train.o $UDECOBJS -lm
echo "Built build/linux/test_grown (Latent + JEPA on the UDecimal library)"
# Prong 1, hemisphere extension (design Step 3.2): the proof test for
# the hemisphere-inclusive grown model, against the same gen_grown
# objects. The original test_grown proofs are untouched by it.
gcc -std=gnu11 $CF $INC -DUDEC_STATIC -I$CLIB -c tests/test_hemi.c -o build/linux/test_hemi.o
gcc -o build/linux/test_hemi build/linux/test_hemi.o build/linux/gen_grown.o build/linux/gen_gstate.o build/linux/gen_spaces.o $GENOBJS build/linux/gen_u16train.o $UDECOBJS -lm
echo "Built build/linux/test_hemi (hemisphere extension proofs)"
# First-game seating (2027-01-01, JD's word): the grown Carl
# plays Doom through the tree's own hs-doom environment. Linux
# only, like the Item 3 tools: it links the trainer's Doom
# objects (minus the miniature's main, learner and renderer)
# with the grown objects instead of the miniature learner.
SEATOBJS=$(echo "$OBJS" | sed "s|build/linux/main.o||; s|build/linux/learner.o||; s|build/linux/render.o||")
gcc -std=gnu11 $CF $INC -DUDEC_STATIC -I$CLIB -c tools/grown_doom_seat.c -o build/linux/grown_doom_seat.o
gcc -o build/linux/grown_doom_seat build/linux/grown_doom_seat.o $SEATOBJS build/linux/gen_grown.o build/linux/gen_gstate.o build/linux/gen_spaces.o build/linux/gen_u16train.o $UDECOBJS -lm -lpthread
echo "Built build/linux/grown_doom_seat (grown Carl, first game)"
# Second-game seating (2027-01-01, JD's word): the doorway
# experiment. Two arms over the first game's trained grid:
# exploration plus interleaved learning, the reward verbatim
# (Arm 1) or WAIT earning exactly zero (Arm 2). Same link
# shape as the first seat.
gcc -std=gnu11 $CF $INC -DUDEC_STATIC -I$CLIB -c tools/grown_doom_seat2.c -o build/linux/grown_doom_seat2.o
gcc -o build/linux/grown_doom_seat2 build/linux/grown_doom_seat2.o $SEATOBJS build/linux/gen_grown.o build/linux/gen_gstate.o build/linux/gen_spaces.o build/linux/gen_u16train.o $UDECOBJS -lm -lpthread
echo "Built build/linux/grown_doom_seat2 (grown Carl, second game)"
bash gates/run_gates.sh
