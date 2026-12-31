@echo off
rem Build hs_doom_genesis.exe on Windows with MinGW-w64 gcc on PATH (gcc or x86_64-w64-mingw32-gcc).
rem One command:  build_win.bat
setlocal
cd /d "%~dp0"
set CC=gcc
where gcc >nul 2>nul || set CC=x86_64-w64-mingw32-gcc
set INC=-Isrc -Ivendor/genesis/include -Ivendor/genesis -Ivendor/mjolnir/include -Ivendor/pchie/include -Ivendor/hs-doom/include -Ivendor/hs-doom/src/doom
if not exist build\win mkdir build\win
del /q build\win\*.o 2>nul
for %%f in (src\sound_radar.c src\pixel_hud.c src\sensory_m6.c) do (
  %CC% -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -include src\win_compat.h -Isrc -c %%f -o build\win\%%~nf.o || goto fail
)
for %%f in (vendor\genesis\gen_model.c vendor\genesis\gen_forward.c vendor\genesis\gen_backward.c vendor\genesis\gen_journal.c vendor\genesis\gen_learn.c vendor\mjolnir\mj_hash.c vendor\mjolnir\mj_common.c vendor\pchie\src\pet_emotion_probe.c src\wander.c src\goal_layer.c src\handhold.c src\learner.c src\render.c src\main.c src\doom_env.c) do (
  %CC% -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -include src\win_compat.h %INC% -c %%f -o build\win\%%~nf.o || goto fail
)
for %%f in (vendor\hs-doom\src\doom\*.c vendor\hs-doom\src\hs_doom.c) do (
  %CC% -std=gnu11 -O2 -fno-strict-aliasing -DNORMALUNIX -Isrc\wincompat -Ivendor/hs-doom/include -Ivendor/hs-doom/src/doom -w -c %%f -o build\win\hs_%%~nf.o || goto fail
)
%CC% -o hs_doom_genesis.exe build\win\*.o -lm -lgdi32 -luser32 -static || goto fail
%CC% -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -include src\win_compat.h -Isrc -c tests\test_m8_modules.c -o build\win\test_m8_modules.o || goto fail
%CC% -o build\win\test_m8_modules.exe build\win\test_m8_modules.o build\win\wander.o build\win\goal_layer.o build\win\handhold.o build\win\sound_radar.o build\win\pixel_hud.o build\win\sensory_m6.o -lm -static || goto fail
%CC% -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -include src\win_compat.h %INC% -c tests\test_m8_runtime.c -o build\win\test_m8_runtime.o || goto fail
%CC% -o build\win\test_m8_runtime.exe build\win\test_m8_runtime.o build\win\learner.o build\win\render.o build\win\doom_env.o build\win\wander.o build\win\goal_layer.o build\win\handhold.o build\win\sound_radar.o build\win\pixel_hud.o build\win\sensory_m6.o build\win\pet_emotion_probe.o build\win\gen_model.o build\win\gen_forward.o build\win\gen_backward.o build\win\gen_journal.o build\win\gen_learn.o build\win\mj_hash.o build\win\mj_common.o build\win\hs_*.o -lm -lgdi32 -luser32 -static || goto fail
echo Built hs_doom_genesis.exe, build\win\test_m8_modules.exe, and build\win\test_m8_runtime.exe
echo Run: hs_doom_genesis.exe --wad freedoom1.wad --skill 1 --threads 10
exit /b 0
:fail
echo BUILD FAILED
exit /b 1
