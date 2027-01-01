@echo off
rem Build hs_doom_genesis.exe (UDEC16 default), hs_doom_genesis_fp32.exe (frozen FP32 arm), and tools on Windows with MinGW-w64 gcc.
rem One command:  build_win.bat
setlocal
cd /d "%~dp0"
set CC=gcc
where gcc >nul 2>nul || set CC=x86_64-w64-mingw32-gcc
set INC=-Isrc -Ivendor/genesis/include -Ivendor/genesis -Ivendor/mjolnir/include -Ivendor/pchie/include -Ivendor/hs-doom/include -Ivendor/hs-doom/src/doom
set CF=-std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -include src\win_compat.h
if not exist build\win mkdir build\win
del /q build\win\*.o 2>nul
for %%f in (vendor\genesis\gen_model.c vendor\genesis\gen_udec16.c vendor\genesis\gen_forward.c vendor\genesis\gen_backward.c vendor\genesis\gen_journal.c vendor\genesis\gen_learn.c vendor\genesis\gen_tasks.c vendor\genesis\gen_e.c vendor\genesis\gen_audit.c vendor\genesis\gen_u16train.c vendor\mjolnir\mj_hash.c vendor\mjolnir\mj_common.c vendor\mjolnir\mj_par.c vendor\pchie\src\pet_emotion_probe.c src\learner.c src\learner_u16.c src\render.c src\main.c src\doom_env.c) do (
  %CC% %CF% %INC% -c %%f -o build\win\%%~nf.o || goto fail
)
for %%f in (tools\gnck_convert.c tools\path_same.c tools\gnck_eval.c tools\u16_check.c tests\test_genesis_core.c tests\test_learner_and_render.c tests\test_u16_learner.c tests\test_cli_and_tools.c) do (
  %CC% %CF% %INC% -c %%f -o build\win\%%~nf.o || goto fail
)
for %%f in (vendor\hs-doom\src\doom\*.c vendor\hs-doom\src\hs_doom.c) do (
  %CC% -std=gnu11 -O2 -fno-strict-aliasing -DNORMALUNIX -Isrc\wincompat -Ivendor/hs-doom/include -Ivendor/hs-doom/src/doom -w -c %%f -o build\win\hs_%%~nf.o || goto fail
)
set GENOBJS=build\win\gen_model.o build\win\gen_udec16.o build\win\gen_forward.o build\win\gen_backward.o build\win\gen_journal.o build\win\gen_learn.o build\win\mj_hash.o build\win\mj_common.o
set COMMONOBJS=%GENOBJS% build\win\pet_emotion_probe.o build\win\render.o build\win\main.o build\win\doom_env.o build\win\hs_*.o
rem UDEC16 adoption (JD's ruling, 2026-12-30; landed 2027-01-01): the default
hs_doom_genesis.exe links the UDEC16 learner and writes GNCK2 checkpoints.
rem The FP32 learner (src\learner.c) is the frozen comparison arm: unmodified,
rem and built only as the explicitly selected hs_doom_genesis_fp32.exe.
%CC% -o hs_doom_genesis.exe %COMMONOBJS% build\win\learner_u16.o build\win\gen_u16train.o -lm -lgdi32 -luser32 -static || goto fail
%CC% -o hs_doom_genesis_fp32.exe %COMMONOBJS% build\win\learner.o -lm -lgdi32 -luser32 -static || goto fail
%CC% -o build\win\gnck_convert.exe build\win\gnck_convert.o build\win\path_same.o %GENOBJS% -lm -static || goto fail
%CC% -o build\win\gnck_eval.exe build\win\gnck_eval.o %GENOBJS% build\win\gen_tasks.o build\win\gen_e.o -lm -static || goto fail
%CC% -o build\win\u16_check.exe build\win\u16_check.o %GENOBJS% build\win\gen_tasks.o build\win\gen_e.o build\win\gen_u16train.o -lm -static || goto fail
%CC% -o build\win\test_genesis_core.exe build\win\test_genesis_core.o %GENOBJS% build\win\gen_tasks.o build\win\gen_e.o build\win\gen_u16train.o build\win\pet_emotion_probe.o build\win\gen_audit.o build\win\mj_par.o -lm -static || goto fail
%CC% -o build\win\test_learner_and_render.exe build\win\test_learner_and_render.o %GENOBJS% build\win\pet_emotion_probe.o build\win\render.o build\win\learner.o build\win\doom_env.o build\win\hs_*.o -lm -lgdi32 -luser32 -static || goto fail
%CC% -o build\win\test_u16_learner.exe build\win\test_u16_learner.o %GENOBJS% build\win\pet_emotion_probe.o build\win\render.o build\win\learner_u16.o build\win\gen_u16train.o build\win\doom_env.o build\win\hs_*.o -lm -lgdi32 -luser32 -static || goto fail
%CC% -o build\win\test_cli_and_tools.exe build\win\test_cli_and_tools.o %GENOBJS% -lm -static || goto fail
rem The static gates are part of the build: if Python cannot run them, the build fails.
where python >nul 2>nul
if errorlevel 1 (
  echo BUILD FAILED: python was not found, so the static gates could not run
  exit /b 1
)
python -B gates\alloc_loop_gate.py || goto fail
python -B gates\directive_census.py || goto fail
python -B gates\starstar_gate.py || goto fail
echo Built hs_doom_genesis.exe (UDEC16 default), hs_doom_genesis_fp32.exe (frozen FP32 arm), and tools
echo Run: hs_doom_genesis.exe --wad DOOM.WAD --skill 1 --threads 10
exit /b 0
:fail
echo BUILD FAILED
exit /b 1
