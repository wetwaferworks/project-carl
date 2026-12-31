# Genesis Doom: Mjolnir Genesis learns to play Doom

Clean-room experiment. Mjolnir Genesis (595,712-parameter FP32 model, trained from
scratch) plays Doom through the pure-C hs-doom core. Bolt PCHIE ideas are used for
the game interface (reset / step / telemetry) and for the emotion probe rules in the status panel.

## What it does
- Each decision, the 320x200 Doom frame is downsampled to 32 brightness tokens (an 8x4 grid).
  The left Genesis hemisphere sees the cells in scan order, the right hemisphere in reverse order.
- The first 9 of the 128 Genesis outputs are the actions: FORWARD, BACK, TURN_L, TURN_R,
  STRAFE_L, STRAFE_R, FIRE, USE, WAIT. One action is held for 4 tics.
- Reward per decision: small survival reward, +1 per kill, penalty for damage, small reward
  for moving, -2 for dying, +5 for finishing the level.
- After each episode a dream runs: decisions from the last 6 episodes whose discounted return
  is above average become (observation -> action) examples, split into training and held-out
  validation batches. One Genesis learn transaction decides KEEP (accepted) or ROLLBACK
  (rolled back) with L_val(candidate) <= L_val(start) + eps_tol, and appends to the
  hash-chained Genesis journal.
- --threads N splits per-example gradients and validation losses across threads by static
  ranges, with no mutexes; results are summed in example order. --threads 1 uses the
  unmodified Genesis gen_learn().
- The status panel shows the PCHIE emotion probe applied to a distribution mapped from numeric
  indices (action confidence, hemisphere agreement, health, recent reward). There is no language
  model, so it is labeled NUMERIC AFFECT (MAPPED) and is not a claim about feelings. The probe
  floors (coverage 0.05, top 0.01) decide UNDETERMINED.

## Build
Linux: ./build.sh gives build/linux/hs_doom_genesis (headless), plus the GNCK tools
build/linux/gnck_convert and build/linux/gnck_eval.
Linux cross-compile for Windows: ./build.sh win gives build/win/hs_doom_genesis.exe.
Windows with MinGW-w64: build_win.bat.

## Run
    hs_doom_genesis --wad freedoom1.wad --skill 1 --episodes 30 --threads 10 --save-dir runs/skill1
    hs_doom_genesis.exe --wad freedoom1.wad --skill 1 --threads 10 --save-dir runs

Flags: --wad PATH (freedoom1.wad or DOOM.WAD), --skill 1..5 (default 1, 5 = Nightmare),
--episodes N (0 = continuous), --scale 1|2, --headless, --save-dir DIR,
--threads N (Windows default 10, Linux default 1), --tics-per-action N (default 4),
--max-tics N (episode cap, default 2100), --fast (window: no real-time pacing),
--preview FILE.png --preview-at TIC (write one composite frame and exit).

Window keys: 1 = 320x240 Doom pane, 2 = 640x480 Doom pane, Space = pause, Esc = quit.
The window opens without taking focus (SW_SHOWNOACTIVATE).

Checkpoints (genesis-doom-weights.gnck) and the journal (genesis-doom-journal.txt)
are written only to --save-dir.

Directory modes: a fresh launch refuses a --save-dir that already holds a run.
--resume continues from the saved weights, and --overwrite replaces the previous
run. --resume and --overwrite together are rejected. Resume restores the saved
weights only: episode and dream counters, replay data, and random-generator state
start again, so the first episode after a resume uses the episode-1 train/validation
split. The UDEC16 trainer restores the stored codes and group scales, so resuming
without a learning step leaves the checkpoint unchanged. --u16-headroom is optional
and only affects a fresh UDEC16 grid; it is off by default.


## Contents
- src/: the experiment (doom_env.c, learner.c, render.c, main.c, genesis_doom.h, win_compat.h, wincompat/)
- vendor/: copies of Mjolnir Genesis and Mjolnir hash/common sources (MIT), the Bolt PCHIE
  emotion probe (MIT), and the hs-doom core (GPL-2.0-only, from id Software DOOM).
  Only local changes: Windows portability fixes in the hs-doom copy (mkdir arity in d_main.c,
  renaming strupr/filelength in w_wad.c).
- freedoom1.wad is not included in this repository (supply locally via --wad) in the drop folder for convenience (Freedoom, BSD license).
