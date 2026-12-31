@echo off
rem Build hs_doom_genesis.exe with MSVC. Run from a "x64 Native Tools Command Prompt for VS".
setlocal
cd /d "%~dp0"
set INC=/I src /I src\msvc /I vendor\genesis\include /I vendor\genesis /I vendor\mjolnir\include /I vendor\pchie\include /I vendor\hs-doom\include /I vendor\hs-doom\src\doom
if not exist build\msvc mkdir build\msvc
cl /nologo /O2 /std:c11 /experimental:c11atomics /D_CRT_SECURE_NO_WARNINGS /D_CRT_NONSTDC_NO_DEPRECATE /Dstrcasecmp=_stricmp /Dstrncasecmp=_strnicmp /FI src\win_compat.h /I src /I src\msvc /c src\sound_radar.c src\pixel_hud.c src\sensory_m6.c /Fo:build\msvc\ || goto fail
cl /nologo /O2 /std:c11 /experimental:c11atomics /D_CRT_SECURE_NO_WARNINGS /D_CRT_NONSTDC_NO_DEPRECATE /Dstrcasecmp=_stricmp /Dstrncasecmp=_strnicmp /FI src\win_compat.h %INC% /c vendor\genesis\gen_model.c vendor\genesis\gen_forward.c vendor\genesis\gen_backward.c vendor\genesis\gen_journal.c vendor\genesis\gen_learn.c vendor\mjolnir\mj_hash.c vendor\mjolnir\mj_common.c vendor\pchie\src\pet_emotion_probe.c src\wander.c src\goal_layer.c src\handhold.c src\learner.c src\render.c src\main.c src\doom_env.c /Fo:build\msvc\ || goto fail
cl /nologo /O2 /D_CRT_SECURE_NO_WARNINGS /D_CRT_NONSTDC_NO_DEPRECATE /DNORMALUNIX /Dstrcasecmp=_stricmp /Dstrncasecmp=_strnicmp /FI src\msvc\doom_msvc.h /I src\wincompat /I vendor\hs-doom\include /I vendor\hs-doom\src\doom /c vendor\hs-doom\src\doom\*.c vendor\hs-doom\src\hs_doom.c /Fo:build\msvc\ || goto fail
cl /nologo /Fe:hs_doom_genesis.exe build\msvc\*.obj gdi32.lib user32.lib || goto fail
echo Built hs_doom_genesis.exe
exit /b 0
:fail
echo BUILD FAILED
exit /b 1
