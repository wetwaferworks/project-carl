# Mjolnir / Genesis — Priority 1.5 Commission Report: Evaluator Isolation

**Date:** 2026-12-21  
**Branch:** Experimental only (`/workspace/doom-ai-exp/project-marine-m8-p1/`)  
**Frozen Incumbent:** `/workspace/doom-ai-exp/current_incumbent_cc72dffa.gnck` (`cc72dffa273bb31b`)  
**Standing:** Genesis learning efficacy remains **NOT ratified** (no training runs executed; Priority 2 NOT started). Production `m8`, `m7`, and TheWorkstation were not touched. All 34 PCHIE computational affect channels remained enabled (`--m7-all --sensory-all`). Gate was not loosened.

---

## 0. Unfavorable Results & Caveats First

1. **Prior Priority 1 gate verdicts inside `±2.263` remain invalid as learning signals.** The root cause was a real in-process evaluator state leak (`core->audio_err` in `hs_doom_t` plus unzeroed software SFX mixer channels `g_chans[]`), meaning any historical candidate/parent gate delta smaller than `2.263` (roughly 45× the `0.050` gate tolerance) that ran after a held-out evaluation or prior episode was confounded by audio Bresenham phase drift.
2. **Razor-thin incumbent margins amplified a 1-sample audio phase shift into a `-9.053` single-seed collapse.** Even with 100% identical Doom video frames, RNG indices, and player coordinates through decision step 40 (`tic = 160`), a 1-frame PCM length shift (`1371` vs `1372` stereo samples per tic) shifted a Sound Radar overlay token and flipped a `0.000002` logit margin (`FIRE = 0.127599` vs `BACK = 0.127597`, `FORWARD = 0.125009`) on seed `9003`. This underscores why Priority 2 (Policy Stability, staged next) is essential once commissioned.
3. **`gametic` remains monotonic across in-process resets.** Resetting `gametic` directly is unsafe without resetting `d_net.c` (`maketic`, `lowtic`, `nettics[]`, `oldentertics`) and `i_system.c` clock state. In single-player Ultimate DOOM E1M1, `gametic` does not affect gameplay or scoring (verified bit-exact against Fresh-process D across all sequences A–D and 4 full 4200-tic episodes), but in Doom II Revenant homing missiles (`p_enemy.c:1029`, `if (gametic & 3)`) it could leak if Doom II maps are ever evaluated in-process.
4. **Statistical protocol note (G.I.Z.M.O. Section 4):** The `2.263` figure was an observed maximum swing from a deterministic audio-phase leak across repeats, not a statistical noise bound. Now that same-seed determinism is restored to `0.000000`, future campaigns must judge candidates on paired per-seed differences on fresh, uncontaminated evaluation banks.

---

## 1. EV-03: First-Divergence Trace (Root Cause Isolated)

Comparing `B_Gate1` (fresh-matching, `mean = 36.332981`) vs `B_Gate2` (post-held-out, `mean = 34.069695`, `-2.263286`) BEFORE the fix on frozen incumbent `cc72dffa273bb31b`:
- Seeds `9001`, `9002`, and `9004` were bit-exact identical.
- **Seed `9003`** diverged from `38.998829` (`act_hash = 1f49bef13b7ff10e`) to `29.945688` (`act_hash = b0440d44a514b2ef`), a `-9.053141` drop, despite having the **exact same pre-fix `gd_doom_state_digest()` = `67dee910107b1c73`**.

### Exact Timeline of Divergence on Seed `9003`

| Milestone | Decision Step | Tic | Video Hash (`vid_dig`) | Audio PCM Hash (`aud_dig`) | Observation Hash (`obs_dig`) | Internal Verifier Digest (`ver_dig`) | `prnd` / `rnd` / `eval_rng` | Selected Action |
|---|---:|---:|---|---|---|---|---|---|
| **Initial state** | 0 | 0 | `d58d6bfcd46a19cf` (IDENTICAL) | `88c8562eabbf9fe5` (IDENTICAL) | `a025a203ec9561a5` (IDENTICAL) | `93f121d451b8539e` vs `398bfbe7ec6100e4` (`gametic` 2115 vs 10555) | `74 / 188 / 8d5094d535dcecdd` | `6 (FIRE)` == `6 (FIRE)` |
| **First Audio PCM Divergence** | **4** | **16** | `91332fddeb809c2d` (IDENTICAL) | **`2f7b49109586f1ed` vs `76ca6a9a12142485`** | `0122eff10a93b59e` (IDENTICAL) | `b118593c75d2d5ff` vs `f8c42925e1369ed4` | `80 / 205 / 8d5094d535dcecdd` | `0 (FORWARD)` == `0 (FORWARD)` |
| **First Observation & Action Divergence** | **40** | **160** | `be1dde562730039a` (**STILL IDENTICAL**) | **`82f6a3304c9db36d` vs `68f1cbc563adf8dd`** | **`8180a85ae8886cfe` vs `93763859f2b973e1`** | `e171b48d1f8136b0` vs `b0115d98696c5055` | `143 / 102 / 8d5094d535dcecdd` | **`6 (FIRE)` vs `0 (FORWARD)`** |
| **First Video Frame Divergence** | 42 | 168 | `141acb4fd13d7c38` vs `4095f81cd5ab2633` | `d185d5c5baf3d855` vs `3333a1e94881ae55` | `1f4b30717f997d4e` vs `b6a5c4221364b37a` | `5a3f76c9e933582d` vs `9c7dc62b20287891` | `143 / 110 / 8d5094d535dcecdd` | `0 (FORWARD)` vs `1 (BACK)` |

### Full EV-03 Record at First Trajectory Divergence (Seed `9003`, Decision Step `40`, Tic `160`)

- **Player coordinates & vitals (both runs):** `x = 69202307`, `y = -228575533`, `hp = 100`, `leveltime = 165`
- **RNG state (both runs):** `prndindex = 143`, `rndindex = 102`, `eval_rng = 0x8d5094d535dcecdd`
- **Reward components at step 40 (both runs):** `extrinsic = 0.000000`, `intrinsic (WANDER) = 0.018361`, `shaping = 0.000000`, `total = 0.018361`
- **All 9 valid action logits (`0..8`):**
  - **`B_Gate1` (Fresh-matching, selected `6 = FIRE`):**
    `[0: 0.125009, 1: 0.127597, 2: 0.033069, 3: 0.098780, 4: 0.114544, 5: 0.056796, 6: 0.127599, 7: 0.115805, 8: 0.103966]`
  - **`B_Gate2` (Post-held-out, selected `0 = FORWARD`):**
    `[0: 0.128827, 1: 0.124473, 2: 0.033164, 3: 0.094884, 4: 0.109280, 5: 0.056813, 6: 0.128778, 7: 0.109121, 8: 0.103459]`

### Root-Cause Mechanism
In `vendor/hs-doom/src/hs_doom.c:237-244`, every tic computes the 48 kHz stereo PCM frame count using a 7-state Bresenham accumulator:
```c
n_pcm = 1371u;
core->audio_err += 3u;
if (core->audio_err >= 7u) { core->audio_err -= 7u; n_pcm++; }
hs_doom_sound_mix(slot->pcm, n_pcm);
```
`gd_doom_reset()` never reset `core->audio_err` (nor `core->tic_count`, `core->slots`, or `i_sound.c:g_chans[]`). Running held-out evaluation (`B_Held1` / `C_Held1`) left `core->audio_err` at a different residue mod 7, shifting the `1371`/`1372` PCM frame cadence on seed `9003`, which shifted active SFX channel resampling phase (`g_chans[i].pos_fp`), altered `sound_radar_tic()` stereo energy, perturbed the M6 Sound Radar overlay pixels in `sensory_m6_render_obs_frame()`, and flipped the `0.000002` logit margin at step 40.

---

## 2. EV-01: Complete Environment Reset Audit (All 9 Categories)

| # | State Category | Exact Symbols / Files | Captured by `gd_doom_state_digest()`? | Reset Between Evaluations? | Could Differ Under Same Digest (Before Fix)? |
|---|---|---|---|---|---|
| 1 | **Input & held-key state** | `gamekeydown[256]`, `turnheld`, `mousearray[4]`, `mousex/y`, `dclick*`, `joy*`, `eventhead/tail`, `localcmds`, `netcmds` (`doom_env.c:37-50,104-129`), `core->prev_pad`, `core->cur_weapon` (`hs_doom.h:87,90`) | **Partial** (`gamekeydown`, `turnheld`, `core->prev_pad` hashed) | **Yes** (`clear_transient_input_state()` before & after `G_InitNew`) | No |
| 2 | **RNG state** | `prndindex`, `rndindex` (`m_random.c`, `doom_env.c:51-52,152-153`); `eval_rng` (`main.c:273`); `L->rng`, `L->hh_rng` (`learner.c`, unused in greedy eval) | **Yes** (`prndindex`, `rndindex`) | **Yes** (`G_InitNew` calls `M_ClearRandom()`, then `gd_doom_reset` seeds both from `seed`; `eval_rng` local per seed) | No |
| 3 | **Static engine variables** | `hs_doom_t`: **`core->audio_err`**, `core->tic_count`, `core->back_idx/front_idx`, `core->slots[2]` (`hs_doom.h:83-90`); `i_sound.c:31-32`: **`g_chans[8]`**, `g_next_handle`; `g_game.c`: `gametic`, `levelstarttic`; `p_setup.c`: `leveltime`, `totalkills`, `bodyqueslot`, `thinkercap`, `iquehead/tail`; `p_spec.c`: `activeplats`, `activeceilings`, `buttonlist`; `st_stuff.c`: `st_facecount`, `st_oldhealth`, `st_firsttime`; `r_main.c`: `validcount`, `framecount` | **Before fix: Partial** (missed `audio_err`, `tic_count`, `pcm_frames`, audio/video hashes, `totalkills`, `bodyqueslot`). **After fix: Yes** (all audio phase/PCM/video/slot fields added). | **Before fix: Partial** (`P_SetupLevel`/`P_SpawnSpecials`/`ST_Start`/`S_Start` reset map/thinkers/status bar, but **`core->audio_err`**, `core->tic_count`, `core->slots`, `g_chans` were NOT reset). **After fix: Yes** (all reset in `clear_transient_input_state()`; `gametic` stays monotonic for `d_net.c` safety, zero E1M1 effect). | **YES (ROOT CAUSE)** — `core->audio_err` differed across evaluations sharing an identical digest, causing the `-2.263` gate swing. **Fixed & now captured in digest.** |
| 4 | **Audio radar state** | `sensory_m6_t.radar` (`sound_radar_t`, `src/sound_radar.c`: 0 mutable statics) | No (local to eval loop) | **Yes** (`sensory_m6_init(&em6, &S->a.m6)` per seed in `main.c:293`) | No (only perturbed downstream by leaked `hs-doom` PCM!) |
| 5 | **Sensory buffers** | `sensory_m6_t` (`src/sensory_m6.c`: 0 statics); `pixel_hud.c:71` (`static uint16_t hist[512]`, `memset` every call); `main.c:277` (`static uint32_t eval_obs_rgb[320*200]`, fully overwritten by `sensory_m6_render_obs_frame` before read) | No (local/overwritten) | **Yes** (`sensory_m6_init` per seed; `hist` zeroed per call) | No |
| 6 | **WANDER goal state** | `wander_ctx_t ew` (`src/wander.c`: 0 mutable statics); `goal_state_t eg` (`src/goal_layer.c`: 0 mutable statics) | No (local to eval loop) | **Yes** (`wander_init(&ew, ...)` & `goal_init(&eg)` per seed in `main.c:291-292`) | No |
| 7 | **Computational affect state** | `pchie_pet_emotion_probe` (`vendor/pchie/src/pet_emotion_probe.c`: 0 statics); `fill_affect()` (`src/learner.c:430-531`, telemetry only, not called during eval) | No (not used in eval) | N/A (pure function; 34 channels active in training/telemetry only, never mutates eval) | No |
| 8 | **Reward accumulators** | `static struct G` in `src/doom_env.c:340-360` (`d_*`, `p_*`, `sector_seen`, `cell_seen`, `door_done`, `mon[]`, `win_*`, `ep`) | No (grader state) | **Yes** (`gd_grader_reset()` frees arrays, `memset(&G, 0, sizeof G)`, rescans initial state per seed in `main.c:295`) | No |
| 9 | **Episode counters & exploration scheduling** | `S->episode`, `L->dreams`, `L->temp`, `L->eps`, `m7_persist_counter` (`main.c`, `learner.c`) | No (not used in greedy eval) | N/A (`gd_learner_act_model()` is pure greedy `gen_forward` with zero dependence on episode/dream counters or temperature) | No |

---

## 3. Fixes Applied (Experimental Branch Only)

1. **`src/doom_env.c` (`clear_transient_input_state`):** Added `I_SetChannels()` and reset `core->audio_err = 0`, `core->tic_count = 0`, `core->back_idx = 0`, `core->front_idx = 1`, `memset(core->slots, 0, sizeof(core->slots))` on every `gd_doom_reset()`.
2. **`src/doom_env.c` (`gd_doom_state_digest`):** Expanded verifier-side digest to include `totalkills`, `bodyqueslot`, `core->audio_err`, `core->tic_count`, `core->slots[core->front_idx].pcm_frames`, and both `hs_doom_hash_state()` video and audio 64-bit hashes. Zero changes to CARL's sensory inputs.
3. **`src/learner.c` (Ruling 2 — `NO_CHANGE` classification):** In `run_dream()`, when `L->last_weight_delta_l2 == 0.0 && !strcmp(startd, candd)`, the outcome is classified as **`NO_CHANGE`** (reason `WEIGHTS UNCHANGED`) in stdout, CSV (`dream_outcome` & `dream_outcome_ext`), and journal (`rec.outcome = "NO_CHANGE"`), with neither `L->keeps` nor `L->rollbacks` incremented.

---

## 4. EV-02: Evaluation-Order Independence (Before Fix vs. After Fix)

Frozen incumbent `cc72dffa273bb31b`, Gate seeds `9001..9004`, Held-out seeds `0xC7E10000..0xC7E10003`, `eval_tics = 1050`, `tpa = 4`, `--m7-all --sensory-all`, greedy mode.

| Test | Eval Step | BEFORE Fix Mean (Seed 9003) | BEFORE Fix Seed 9003 `act_hash` | AFTER Fix Mean (Seed 9003) | AFTER Fix Seed 9003 `act_hash` | Match Fresh-Process D/H? |
|---|---|---:|---|---:|---|:---:|
| **D (Ref)** | Fresh Gate #1 | `36.332981` (`38.998829`) | `1f49bef13b7ff10e` | `36.332981` (`38.998829`) | `1f49bef13b7ff10e` | **REF (EXACT)** |
| **D (Ref)** | Fresh Gate #2 | `36.332981` (`38.998829`) | `1f49bef13b7ff10e` | `36.332981` (`38.998829`) | `1f49bef13b7ff10e` | **PASS (EXACT)** |
| **H (Ref)** | Fresh Held-out | `28.060528` | `[65e9..,f055..,98c0..,9d1c..]` | `28.060528` | `[65e9..,f055..,98c0..,9d1c..]` | **REF (EXACT)** |
| **A** | Gate 1 → Gate 2 | `36.332981` → `36.332981` | `1f49bef13b7ff10e` → `1f49bef13b7ff10e` | `36.332981` → `36.332981` | `1f49bef13b7ff10e` → `1f49bef13b7ff10e` | **PASS (EXACT)** |
| **B** | Gate 1 → Held 1 → Gate 2 | `36.332981` → `28.060528` → **`34.069695`** (`29.945688`, **FAIL**) | `1f49bef13b7ff10e` → **`b0440d44a514b2ef`** | **`36.332981` → `28.060528` → `36.332981`** (`38.998829`) | **`1f49bef13b7ff10e` → `1f49bef13b7ff10e`** | **PASS (EXACT)** |
| **C** | Held 1 → Gate 1 → Held 2 | `28.060528` → **`34.069695`** (`29.945688`, **FAIL**) → `28.060528` | **`b0440d44a514b2ef`** | **`28.060528` → `36.332981`** (`38.998829`) **→ `28.060528`** | **`1f49bef13b7ff10e`** | **PASS (EXACT)** |

All 4 seeds per bank (`9001..9004` and `0xC7E10000..+3`) matched Fresh-process D/H on **every** score (to 6 decimal places), **every** action-trajectory hash, **every** step count (`262` × 4), and **every** expanded initial-state digest (`[3bafd1f854c8ed65, 306ffa145ad40174, 1a1edea482b1cd7d, 2d88895fdbb8c53c]`).

---

## 5. `--dream-lr 0.0` End-to-End `NO_CHANGE` Verification (4 Full Episodes)

Run directory: `p1_runs/p15_zero_lr_verify/` (`--episodes 4 --ep-tics 4200 --eval-tics 1050 --eval-seeds 4 --eval-mode greedy --dream-mode d30 --dream-lr 0.0 --action-mask-9 --elig-mask-adv --sensory-all --m7-all`).

| Ep | CSV `dream_outcome` | Journal `outcome` | Reason | Cum KEEP / RB | `wL2` | `argmax_flip` | `KL_9` | Gate (`9001..9004`) | Held-out (`0xC7E10000..+3`) | Digest Mismatches |
|---:|---|---|---|---:|---:|---:|---:|---|---|---:|
| 1 | **`NO_CHANGE`** | **`NO_CHANGE`** | `WEIGHTS UNCHANGED` | `0 / 0` | `0.000000` | `0.000000` | `0.000000` | `36.333 → 36.333 (+0.000)` | `28.061 → 28.061 (+0.000)` | `0` |
| 2 | **`NO_CHANGE`** | **`NO_CHANGE`** | `WEIGHTS UNCHANGED` | `0 / 0` | `0.000000` | `0.000000` | `0.000000` | `36.333 → 36.333 (+0.000)` | `28.061 → 28.061 (+0.000)` | `0` |
| 3 | **`NO_CHANGE`** | **`NO_CHANGE`** | `WEIGHTS UNCHANGED` | `0 / 0` | `0.000000` | `0.000000` | `0.000000` | `36.333 → 36.333 (+0.000)` | `28.061 → 28.061 (+0.000)` | `0` |
| 4 | **`NO_CHANGE`** | **`NO_CHANGE`** | `WEIGHTS UNCHANGED` | `0 / 0` | `0.000000` | `0.000000` | `0.000000` | `36.333 → 36.333 (+0.000)` | `28.061 → 28.061 (+0.000)` | `0` |

- **Journal hash-chain verification:** `VERIFIED (head b91772692c021ff5)`
- **Final weights SHA-256:** `cc72dffa273bb31b004dc21c67f2933d1c771ff5daf08b65e24071fb8f0af22c` (bit-exact incumbent)

---

## 6. Build, Sensory-Isolation (`nm -u`), Regression & Guardrail Verification

- **Build (`./build.sh`):** Clean, **0 warnings**, all 4 binaries built.
- **`nm -u` sensory isolation:**
  - `pixel_hud.o`: `memset` only (0 Doom engine symbols)
  - `sound_radar.o`: `sqrt` only (0 Doom engine symbols)
  - `sensory_m6.o`: `pixel_hud_read`, `sound_radar_*` only (0 Doom engine symbols)
- **Regression suites:** `m5_regression_test` **6/6 PASS**, `m6_regression_test` **7/7 PASS**.
- **34 PCHIE affect channels:** Enabled throughout (`--m7-all --sensory-all`).
- **Scope:** Experimental branch only; no production or Workstation changes; Priority 2 not started.
