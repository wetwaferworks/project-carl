#!/bin/bash
# Build Project CARL M8 (Linux binary, M6 regression test, and Windows x86_64 .exe).
set -e
cd "$(dirname "$0")"
G=vendor/genesis; M=vendor/mjolnir; P=vendor/pchie; H=vendor/hs-doom
INC="-Isrc -I$G/include -I$G -I$M/include -I$P/include -I$H/include -I$H/src/doom"
CF="-O2 -ffp-contract=off -Wall -Wextra"
DF="-Isrc/wincompat -std=gnu11 -O2 -fno-strict-aliasing -DNORMALUNIX -I$H/include -I$H/src/doom -w"
# M6 sensory modules compiled WITHOUT $H/include or $H/src/doom (compile-time zero engine access!)
M6_INC="-Isrc"
M6_FILES="src/sound_radar.c src/pixel_hud.c src/sensory_m6.c"
CORE_FILES="$G/gen_model.c $G/gen_forward.c $G/gen_backward.c $G/gen_journal.c $G/gen_learn.c $M/mj_hash.c $M/mj_common.c $P/src/pet_emotion_probe.c src/wander.c src/goal_layer.c src/learner.c src/render.c src/handhold.c"

mkdir -p build/linux
CORE_OBJS=""
for f in $M6_FILES; do
  o=build/linux/$(basename $f .c).o; gcc -std=gnu11 $CF $M6_INC -c $f -o $o; CORE_OBJS="$CORE_OBJS $o"
done
for f in $CORE_FILES; do
  o=build/linux/$(basename $f .c).o; gcc -std=gnu11 $CF $INC -c $f -o $o; CORE_OBJS="$CORE_OBJS $o"
done
o=build/linux/doom_env.o; gcc -std=gnu11 $CF $INC -c src/doom_env.c -o $o; CORE_OBJS="$CORE_OBJS $o"
for f in $(ls $H/src/doom/*.c | sort) $H/src/hs_doom.c; do
  o=build/linux/hs_$(basename $f .c).o; gcc $DF -c $f -o $o; CORE_OBJS="$CORE_OBJS $o"
done

gcc -std=gnu11 $CF $INC -c src/main.c -o build/linux/main.o
gcc -o build/linux/hs_doom_genesis_m8 $CORE_OBJS build/linux/main.o -lm -lpthread -ldl
echo "Built build/linux/hs_doom_genesis_m8"

if [ -f tests/test_m8_modules.c ]; then
  gcc -std=gnu11 $CF -Isrc -c tests/test_m8_modules.c -o build/linux/test_m8_modules.o
  gcc -o build/linux/test_m8_modules build/linux/test_m8_modules.o build/linux/wander.o build/linux/goal_layer.o build/linux/handhold.o build/linux/sound_radar.o build/linux/pixel_hud.o build/linux/sensory_m6.o -lm
  echo "Built build/linux/test_m8_modules"
fi

if [ -f tests/test_m8_runtime.c ]; then
  gcc -std=gnu11 $CF $INC -c tests/test_m8_runtime.c -o build/linux/test_m8_runtime.o
  gcc -o build/linux/test_m8_runtime build/linux/test_m8_runtime.o $CORE_OBJS -lm -lpthread -ldl
  echo "Built build/linux/test_m8_runtime"
fi

if [ -f src/m6_regression_test.c ]; then
  gcc -std=gnu11 $CF $INC -c src/m6_regression_test.c -o build/linux/m6_regression_test.o
  gcc -o build/linux/m6_regression_test $CORE_OBJS build/linux/m6_regression_test.o -lm -lpthread -ldl
  echo "Built build/linux/m6_regression_test"
fi

if [ -f src/m5_regression_test.c ]; then
  gcc -std=gnu11 $CF $INC -c src/m5_regression_test.c -o build/linux/m5_regression_test.o
  gcc -o build/linux/m5_regression_test $CORE_OBJS build/linux/m5_regression_test.o -lm -lpthread -ldl
  echo "Built build/linux/m5_regression_test"
fi

if [ -f src/m7_regression_test.c ]; then
  gcc -std=gnu11 $CF $INC -c src/m7_regression_test.c -o build/linux/m7_regression_test.o
  gcc -o build/linux/m7_regression_test $CORE_OBJS build/linux/m7_regression_test.o -lm -lpthread -ldl
  echo "Built build/linux/m7_regression_test"
fi

if [ "$1" = "win" ] && command -v x86_64-w64-mingw32-gcc >/dev/null; then
  mkdir -p build/win; W=x86_64-w64-mingw32-gcc; WOBJS=""
  for f in $M6_FILES; do
    o=build/win/$(basename $f .c).o; $W -std=gnu11 -include src/win_compat.h $CF $M6_INC -c $f -o $o; WOBJS="$WOBJS $o"
  done
  for f in $CORE_FILES src/main.c; do
    o=build/win/$(basename $f .c).o; $W -std=gnu11 -include src/win_compat.h $CF $INC -c $f -o $o; WOBJS="$WOBJS $o"
  done
  o=build/win/doom_env.o; $W -std=gnu11 -include src/win_compat.h $CF $INC -c src/doom_env.c -o $o; WOBJS="$WOBJS $o"
  for f in $(ls $H/src/doom/*.c | sort) $H/src/hs_doom.c; do
    o=build/win/hs_$(basename $f .c).o; $W $DF -c $f -o $o; WOBJS="$WOBJS $o"
  done
  $W -o build/win/hs_doom_genesis_m8.exe $WOBJS -lm -lgdi32 -luser32 -static
  echo "Built build/win/hs_doom_genesis_m8.exe"
fi
