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
gcc -o build/linux/hs_doom_genesis $OBJS -lm -lpthread
echo "Built build/linux/hs_doom_genesis"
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
# under the flags above. gen_audit.c and gen_u16train.c are library files
# (their callers link these objects); src/learner_u16.c is the UDEC16 learner
# variant, compiled to an object here (campaign U16 binaries link it in place
# of learner.c). tools/u16_check.c is a tool and is linked as one; this retires
# the baseline battery's hand link.
for f in $G/gen_audit.c $G/gen_u16train.c src/learner_u16.c; do
  o=build/linux/$(basename $f .c).o; gcc -std=gnu11 $CF $INC -c $f -o $o
done
gcc -std=gnu11 $CF $INC -c tools/u16_check.c -o build/linux/u16_check.o
gcc -o build/linux/u16_check build/linux/u16_check.o $GENOBJS build/linux/gen_tasks.o build/linux/gen_e.o build/linux/gen_u16train.o -lm
U16OBJS=$(echo "$OBJS" | sed "s|build/linux/learner.o|build/linux/learner_u16.o build/linux/gen_u16train.o|")
gcc -o build/linux/hs_doom_genesis_u16 $U16OBJS -lm -lpthread
echo "Built build/linux/hs_doom_genesis_u16, build/linux/u16_check, and coverage objects"
if [ "${1:-}" = "win" ] && command -v x86_64-w64-mingw32-gcc >/dev/null; then
  mkdir -p build/win; W=x86_64-w64-mingw32-gcc; WOBJS=""
  for f in $G/gen_model.c $G/gen_udec16.c $G/gen_forward.c $G/gen_backward.c $G/gen_journal.c $G/gen_learn.c $M/mj_hash.c $M/mj_common.c $P/src/pet_emotion_probe.c src/learner.c src/render.c src/main.c; do
    o=build/win/$(basename $f .c).o; $W -std=gnu11 -include src/win_compat.h $CF $INC -c $f -o $o; WOBJS="$WOBJS $o"
  done
  o=build/win/doom_env.o; $W -std=gnu11 -include src/win_compat.h $CF $INC -c src/doom_env.c -o $o; WOBJS="$WOBJS $o"
  for f in $(ls $H/src/doom/*.c | sort) $H/src/hs_doom.c; do
    o=build/win/hs_$(basename $f .c).o; $W $DF -c $f -o $o; WOBJS="$WOBJS $o"
  done
  $W -o build/win/hs_doom_genesis.exe $WOBJS -lm -lgdi32 -luser32 -static
  echo "Built build/win/hs_doom_genesis.exe"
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
bash gates/run_gates.sh
