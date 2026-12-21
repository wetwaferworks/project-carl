#!/bin/bash
# Build the headless Linux Genesis Doom trainer (and the Windows exe if MinGW is installed).
set -e
cd "$(dirname "$0")"
G=vendor/genesis; M=vendor/mjolnir; P=vendor/pchie; H=vendor/hs-doom
INC="-Isrc -I$G/include -I$G -I$M/include -I$P/include -I$H/include -I$H/src/doom"
CF="-O2 -ffp-contract=off -Wall -Wextra"
DF="-Isrc/wincompat -std=gnu11 -O2 -fno-strict-aliasing -DNORMALUNIX -I$H/include -I$H/src/doom -w"
mkdir -p build/linux
OBJS=""
for f in $G/gen_model.c $G/gen_forward.c $G/gen_backward.c $G/gen_journal.c $G/gen_learn.c $M/mj_hash.c $M/mj_common.c $P/src/pet_emotion_probe.c src/learner.c src/render.c src/main.c; do
  o=build/linux/$(basename $f .c).o; gcc -std=gnu11 $CF $INC -c $f -o $o; OBJS="$OBJS $o"
done
o=build/linux/doom_env.o; gcc -std=gnu11 $CF $INC -c src/doom_env.c -o $o; OBJS="$OBJS $o"
for f in $(ls $H/src/doom/*.c | sort) $H/src/hs_doom.c; do
  o=build/linux/hs_$(basename $f .c).o; gcc $DF -c $f -o $o; OBJS="$OBJS $o"
done
gcc -o build/linux/hs_doom_genesis_m1 $OBJS -lm -lpthread
echo "Built build/linux/hs_doom_genesis_m1"
if [ "${1:-}" = "win" ] && command -v x86_64-w64-mingw32-gcc >/dev/null; then
  mkdir -p build/win; W=x86_64-w64-mingw32-gcc; OBJS=""
  for f in $G/gen_model.c $G/gen_forward.c $G/gen_backward.c $G/gen_journal.c $G/gen_learn.c $M/mj_hash.c $M/mj_common.c $P/src/pet_emotion_probe.c src/learner.c src/render.c src/main.c; do
    o=build/win/$(basename $f .c).o; $W -std=gnu11 -include src/win_compat.h $CF $INC -c $f -o $o; OBJS="$OBJS $o"
  done
  o=build/win/doom_env.o; $W -std=gnu11 -include src/win_compat.h $CF $INC -c src/doom_env.c -o $o; OBJS="$OBJS $o"
  for f in $(ls $H/src/doom/*.c | sort) $H/src/hs_doom.c; do
    o=build/win/hs_$(basename $f .c).o; $W $DF -c $f -o $o; OBJS="$OBJS $o"
  done
  $W -o build/win/hs_doom_genesis_m1.exe $OBJS -lm -lgdi32 -luser32 -static
  echo "Built build/win/hs_doom_genesis_m1.exe"
fi
