# Mjolnir / Genesis — Priority 1 Commission Execution Report

**Date:** 2026-12-21 (ET)
**Branch (isolated experimental clone):** `/workspace/doom-ai-exp/project-marine-m8-p1/` (cloned from `/workspace/doom-ai-exp/project-marine-m8/`; production `m8`, `m7`, and Workstation untouched)
**Archived Incumbent Checkpoint:** `/workspace/doom-ai-exp/current_incumbent_cc72dffa.gnck` (SHA-256 prefix `cc72dffa273bb31b`, 595,712 params, 128-output Genesis architecture preserved)
**Binary:** `/workspace/doom-ai-exp/project-marine-m8-p1/build/linux/hs_doom_genesis_m8`
**FD Verification Harness:** `/workspace/doom-ai-exp/project-marine-m8-p1/p1_runs/fd_check_p1`
**Standing:** Genesis learning efficacy remains **NOT ratified**. Production learning remains unauthorized. All 34 PCHIE affect channels remained enabled (`--m7-all --sensory-all`). The PCHIE dream gate was not loosened; held-out test seeds (`0xC7E10000..+15`) remained untouched during candidate selection.

---

## 0. Unfavorable Results & Caveats First

1. **No statistically significant competency gain above the measured noise floor.** Neither 9-action masked softmax (`--action-mask-9`), nor explicit negative-advantage masking (`--elig-mask-adv`), nor micro-LR down to `0.00025` produced a gate or held-out gain exceeding the measured evaluator noise floor (`±2.263` same-seed gate nondeterminism; `±8.959` 4-seed gate 95% CI; `±12.200` 4-seed held-out 95% CI).
2. **Real same-seed gate evaluator nondeterminism caught (`±2.263` on `9001..9004`).** On **unchanged, bit-exact identical weights** (`cc72dffa273bb31b`) and **identical seeds `9001..9004`** with **identical initial-state digest `42ea0f442395b059`**, three back-to-back runs scored `36.333`, `36.333`, and `34.070` (`-2.263` drop). In Step 1 (`--dream-lr 0.0`), Episodes 2–4 scored `parent=34.070 -> cand=36.333 (+2.263)` on bit-exact identical weights because `m7_heldout_eval` ran between dreams and perturbed residual `hs-doom` state not captured by `gd_doom_state_digest()`. By contrast, held-out seeds `0xC7E10000..+3` were **100.000% deterministic** (`28.060528` across all 3 repeats and all 4 zero-LR episodes).
3. **Razor-thin incumbent action margins (`mean = 0.0077`, `p10 = 0.0010`) cause out-of-batch argmax flips even when dream-batch `argmax_flip_rate == 0.000000`.** At `Arm D lr = 0.0005` Ep 1, `wL2 = 0.000086`, `KL_9 < 5e-7`, and `0/96` dream-batch actions flipped — yet gate competency still collapsed `36.333 -> 14.098 (-22.235)` and held-out dropped `28.061 -> 10.613 (-17.447)`, directly confirming G.I.Z.M.O.'s Section 2.5 warning.
4. **Pre-filter saturation limits step-level `--elig-mask-adv` leverage in `d30`.** Because `gd_learner_dream` already pre-filters the sampled replay pool to `ret >= return_baseline - 0.10 * return_std`, `96.35%` of steps entering `d30` training batches already had `adv > 0` (`64/72` Ep1, `60/72` Ep2, `72/72` Ep3–6 & 8). Explicit masking removed only the `-0.10 <= adv <= 0.0` sliver in `d30`; its full leverage will show on unfiltered chronological replay (`d60/d120`) and trajectory-level SDC v1.

---

## Build, `nm -u` Architectural Law & Affect-Channel Verification

- **Build:** `./build.sh` compiled `hs_doom_genesis_m8`, `m5_regression_test`, `m6_regression_test`, and `m7_regression_test` cleanly with **zero warnings and zero errors**.
- **`nm -u` Project CARL Architectural Law (zero internal Doom engine symbols):**
  - `build/linux/pixel_hud.o`: `memset`
  - `build/linux/sound_radar.o`: `sqrt`
  - `build/linux/sensory_m6.o`: `pixel_hud_read sound_radar_init sound_radar_mean_confidence sound_radar_mean_intensity sound_radar_render_overlay sound_radar_tic`
- **34 PCHIE affect channels:** Enabled on every run via `--m7-all --sensory-all` (`m4+w4, m6_flags=0x2b, schema=v6`).
- **Journal auditability:** Every dream in `genesis-doom-journal.txt` now records `action_mask_9`, `elig_mask_adv`, `elig_rule`, `elig_count`, `elig_total`, `elig_frac`, `elig_w_mean`, `elig_w_sum`, `batch_hash`, `batch_ret_mean`, `val_l128`, `val_l9`, `val_pv`, `decomp_err`, `argmax_flip_rate`, `kl9_mean`, `pmargin_mean`, and `cmargin_mean`.

---

## Step 1 — Zero-LR Fix & Strict CLI Validation

### 1a. Strict `--dream-lr` CLI Validation (No Silent Default Substitution)

| Input to `--dream-lr` | Exit Code | Error Message |
|---|---:|---|
| `-0.01` | 2 | `error: invalid --dream-lr '-0.01' (must be finite float >= 0.0)` |
| `NaN` | 2 | `error: invalid --dream-lr 'NaN' (must be finite float >= 0.0)` |
| `Inf` | 2 | `error: invalid --dream-lr 'Inf' (must be finite float >= 0.0)` |
| `-Inf` | 2 | `error: invalid --dream-lr '-Inf' (must be finite float >= 0.0)` |
| `abc` | 2 | `error: invalid --dream-lr 'abc' (must be finite float >= 0.0)` |
| `<missing>` | 2 | `error: --dream-lr requires a finite float value >= 0.0` |

### 1b. End-to-End `--dream-lr 0.0` Identity Check (4 Episodes on `cc72dffa273bb31b`)

| Ep | Outcome | `dream_lr` | `weight_delta_l2` | SHA-256 Identical | `KL_9` | `argmax_flip_rate` | Gate (`9001..9004`) | Held-out (`0xC7E10000..+3`) | `decomp_max_abs_err` |
|---:|---|---:|---:|:---:|---:|---:|---|---|---:|
| 1 | KEEP | 0.000000 | 0.000000 | Yes | 0.000000 | 0.000000 | 36.333 → 36.333 (`+0.000`) | 28.061 → 28.061 (`+0.000`) | 0.000e+00 |
| 2 | KEEP | 0.000000 | 0.000000 | Yes | 0.000000 | 0.000000 | 34.070 → 36.333 (`+2.263`*) | 28.061 → 28.061 (`+0.000`) | 0.000e+00 |
| 3 | KEEP | 0.000000 | 0.000000 | Yes | 0.000000 | 0.000000 | 34.070 → 36.333 (`+2.263`*) | 28.061 → 28.061 (`+0.000`) | 0.000e+00 |
| 4 | KEEP | 0.000000 | 0.000000 | Yes | 0.000000 | 0.000000 | 34.070 → 36.333 (`+2.263`*) | 28.061 → 28.061 (`+0.000`) | 0.000e+00 |

**Same-seed gate evaluator nondeterminism (`±2.263`, see Step 4) on bit-exact identical weights; held-out delta is exact `+0.000` on all 4 episodes.*

---

## Step 2 — 9-Action Masked Softmax & Exact `L_128 = L_9 - ln(P_valid)` Decomposition

- `--action-mask-9` sets `cfg.action_vocab_limit = 9` while preserving all 128 Genesis output logits (`GEN_V = 128`). Unused logits `9..127` receive exact `0.0` loss gradient.
- Across all 32 dreams in Step 6 and all 18 dreams in Step 7, algebraic identity `|L_128 - (L_9 - ln(P_valid))|` held to **`0.000e+00`** (far below the `1e-5` threshold).
- **Direct proof of dead-class bookkeeping in 128-class Control (Arm A vs Arm D, Ep 1 at `lr = 0.0025`):**
  - **Arm A (128-class):** `val_l128` fell `4.76906 → 4.76799 (-0.00107)` while `val_l9` **worsened** `2.21392 → 2.21418 (+0.00026)` because `val_P_valid` rose `0.07768 → 0.07779` (all loss reduction came from dead classes `9..127`).
  - **Arm D (9-action mask):** `val_l9` **improved** `2.21392 → 2.21389 (-0.00003)` with `val_P_valid` stable (`0.07768 → 0.07769`).

---

## Step 3 — Explicit Reinforcement Eligibility Masking (`--elig-mask-adv`)

- **Rule (`adv_gt_0_v1`):** If `adv <= 0.0f` → weight is strictly `0.0f` (overriding `goal_done` and all additive terms). If `adv > 0.0f` → `clamp(1.0 + 0.65 * adv + (goal_done ? 0.50 : 0.0), 0.0, 3.0)`. If `wsum <= 1e-12`, gradient is zeroed cleanly (zero step, no NaN).
- **Step 6 eligibility summary (8 episodes per arm):**
  - Arms A & B (`legacy_clamp_0.20`): `elig_frac = 1.0000` (`72/72` every episode), mean weight `1.8118` (A) / `1.8215` (B).
  - Arms C & D (`adv_gt_0_v1`): `elig_frac = 0.9635` (`64/72` Ep1, `60/72` Ep2, `71/72` Ep7, `72/72` Ep3–6 & 8), mean weight `1.7762` (C) / `1.7860` (D).

---

## Step 4 — Frozen-Weight Evaluator Noise-Floor Pass (`cc72dffa273bb31b`)

| Metric | Gate Bank (`9001..9016`) | Held-out Bank (`0xC7E10000..+15`) |
|---|---:|---:|
| **Same-seed repeatability (3 back-to-back runs of 4 seeds)** | `36.333, 36.333, 34.070` (**max swing `2.263`**) | `28.061, 28.061, 28.061` (**`0.000` exact**) |
| **16-seed bank mean** | `29.842` | `25.998` |
| **16-seed bank SD** | `9.142` | `12.449` |
| **16-seed SE / 95% CI** | `2.285` / `±4.479` | `3.112` / `±6.100` |
| **4-seed SE / 95% CI (standard gate/held-out size)** | `4.571` / **`±8.959`** | `6.225` / **`±12.200`** |
| **Even-8 vs Odd-8 seed parity** | `29.763` vs `29.921` (`-0.158`) | `23.233` vs `28.764` (`-5.531`) |
| **Min / Max single-seed score** | `10.513` (9012) / `40.763` (9002) | `6.867` (+13) / `38.512` (+5) |

**Published Noise Floors:**
- **Gate same-seed nondeterminism floor:** **`±2.263`** (minimum delta to distinguish from evaluator state drift on `9001..9004`)
- **Gate 4-seed sampling 95% CI:** **`±8.959`**
- **Held-out 4-seed sampling 95% CI:** **`±12.200`** (same-seed repeatability: `0.000`)

---

## Step 5 — Central Finite-Difference Gradient Verification (`eps = 1e-3`, 18 Groups across `L, R, C, W, A, M`)

| Mode | Overall Cosine Sim | Overall Sign Agree | `M.W2(0..8)` Cos / Sign | `M.b2(0..8)` Cos / Sign | Unused `W2[9..127]` Ana / FD (7616 / 24) | Unused `b2[9..127]` Ana / FD (119 / 16) |
|---|---:|---:|---:|---:|---:|---:|
| **Mode 1:** `--action-mask-9` alone | **`1.000000`** | `93.9%` | `0.999998` / `100.0%` | `1.000000` / `100.0%` | **`0.000e+00` / `0.000e+00`** | **`0.000e+00` / `0.000e+00`** |
| **Mode 2:** `--action-mask-9 --elig-mask-adv` (`8/16` elig) | **`1.000000`** | `99.2%` | `0.999999` / `100.0%` | `1.000000` / `100.0%` | **`0.000e+00` / `0.000e+00`** | **`0.000e+00` / `0.000e+00`** |

---

## Step 6 — Four-Arm Factorial Comparison (A / B / C / D, 8 Episodes Each, `d30`, `lr = 0.0025`)

- **Dream 1 Identical Batch Proof:** All 4 arms started from `cc72dffa273bb31b` and trained Dream 1 on the **exact same 72-step train / 24-step val batch** (`train_batch_hash = daf8091444a981b1`, `train_batch_ret_mean = 0.425136`, `ep1_comp = 50.144`).

| Arm | 9-Action Mask | Elig Mask | KEEP / RB | Mean Gate Δ (vs `±2.263` floor) | Mean Held-out Δ (vs `±12.200` CI) | Final Committed Held-out | Mean `wL2` | Mean `argmax_flip` | `val_l128` (pre→post) | `val_l9` (pre→post) | `val_P_valid` (pre→post) | Mean `elig_frac` |
|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A — Control** | No | No | `0 / 8` | **`-23.486`** | **`-11.378`** | `28.061` (unchanged) | `0.001857` | `3.78%` | `4.7546→4.7534` | `2.2012→2.2012` | `0.0778→0.0779` | `1.0000` |
| **B — Action-domain** | Yes | No | **`2 / 8`** | **`-13.122`** | **`-4.771`** | **`29.984`** (`+1.923`) | `0.000628` | `2.34%` | `4.7557→4.7558` | `2.2022→2.2022` | `0.0778→0.0778` | `1.0000` |
| **C — Selective reinf.** | No | Yes | `0 / 8` | **`-23.946`** | **`-12.454`** | `28.061` (unchanged) | `0.001862` | `3.78%` | `4.7546→4.7534` | `2.2012→2.2013` | `0.0778→0.0779` | `0.9635` |
| **D — Combined** | Yes | Yes | **`2 / 8`** | **`-13.443`** | **`-4.581`** | **`29.984`** (`+1.923`) | `0.000644` | `2.47%` | `4.7557→4.7558` | `2.2022→2.2022` | `0.0778→0.0778` | `0.9635` |

- **Key factorial takeaway:** `--action-mask-9` (Arms B & D) cut weight displacement by **3×** (`0.00186 → 0.00063`), reduced mean gate collapse by **+10.4 points** (`-23.49 → -13.12`), reduced mean held-out collapse by **+6.8 points** (`-11.38 → -4.58`), and produced `2/8` KEEPs (Ep3 `+1.439`, Ep5 `+1.780`; note both gate deltas sit inside the `±2.263` same-seed noise floor, and the `+1.923` held-out gain sits inside the `±12.200` 4-seed CI). Margin distribution on the incumbent remained razor-thin (`mean = 0.0077–0.0078`, `p10 = 0.00095–0.00102`, `median = 0.0057–0.0059`).

---

## Step 7 — Incumbent Micro-LR Sweep (`cc72dffa273bb31b`, 2 Episodes per LR, `d30`)

### Arm D (`--action-mask-9 --elig-mask-adv`)

| LR | Ep | Outcome | `wL2` | `KL_9` | `argmax_flip` | Margin (pre→post) | `val_l128` | `val_l9` | `val_P_valid` | Gate Δ (floor `±2.263`) | Held-out Δ (CI `±12.200`) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.0` | 1 | KEEP | `0.000000` | `0.000000` | `0.000000` | `0.00748→0.00748` | `4.76906→4.76906` | `2.21392→2.21392` | `0.07768→0.07768` | `+0.000` | `+0.000` |
| `0.0` | 2 | KEEP | `0.000000` | `0.000000` | `0.000000` | `0.00776→0.00776` | `4.74935→4.74935` | `2.19441→2.19441` | `0.07770→0.07770` | `+2.263`* | `+0.000` |
| `0.00025` | 1 | ROLLBACK | `0.000043` | `<5e-7` | `0.000000` | `0.00748→0.00747` | `4.76906→4.76905` | `2.21392→2.21391` | `0.07768→0.07768` | `-2.112` | `-4.408` |
| `0.00025` | 2 | KEEP | `0.000076` | `<5e-7` | `0.000000` | `0.00778→0.00781` | `4.75358→4.75360` | `2.20061→2.20063` | `0.07785→0.07785` | `+2.872` | `-2.360` |
| `0.0005` | 1 | ROLLBACK | `0.000086` | `<5e-7` | `0.000000` | `0.00748→0.00746` | `4.76906→4.76905` | `2.21392→2.21391` | `0.07768→0.07768` | `-22.235` | `-17.447` |
| `0.0005` | 2 | ROLLBACK | `0.000151` | `<5e-7` | `0.000000` | `0.00778→0.00783` | `4.75358→4.75361` | `2.20061→2.20065` | `0.07785→0.07785` | `-5.424` | `-3.183` |
| `0.0010` | 1 | ROLLBACK | `0.000171` | `<5e-7` | `0.020833` | `0.00748→0.00744` | `4.76906→4.76904` | `2.21392→2.21391` | `0.07768→0.07768` | `-28.270` | `-16.197` |
| `0.0010` | 2 | ROLLBACK | `0.000302` | `<5e-7` | `0.010417` | `0.00778→0.00789` | `4.75358→4.75363` | `2.20061→2.20069` | `0.07785→0.07785` | `-7.744` | `-1.783` |
| `0.0025` | 1 | ROLLBACK | `0.000428` | `<5e-7` | `0.041667` | `0.00748→0.00739` | `4.76906→4.76901` | `2.21392→2.21389` | `0.07768→0.07769` | `-28.747` | `-11.599` |
| `0.0025` | 2 | ROLLBACK | `0.000755` | `<5e-7` | `0.031250` | `0.00778→0.00806` | `4.75358→4.75371` | `2.20061→2.20080` | `0.07785→0.07785` | `-8.952` | `-3.540` |

### Arm A (Control — 128-class, legacy clamp 0.20)

| LR | Ep | Outcome | `wL2` | `argmax_flip` | `val_l128` | `val_l9` | `val_P_valid` | Gate Δ (floor `±2.263`) | Held-out Δ (CI `±12.200`) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `0.00025` | 1 | ROLLBACK | `0.000190` | `0.000000` | `4.76906→4.76895` | `2.21392→2.21394` | `0.07768→0.07769` | `-22.235` | `-17.447` |
| `0.00025` | 2 | ROLLBACK | `0.000202` | `0.000000` | `4.75358→4.75347` | `2.20061→2.20064` | `0.07785→0.07786` | `-2.986` | `-1.880` |
| `0.0005` | 1 | ROLLBACK | `0.000379` | `0.010417` | `4.76906→4.76884` | `2.21392→2.21397` | `0.07768→0.07770` | `-28.270` | `-14.961` |
| `0.0005` | 2 | ROLLBACK | `0.000403` | `0.010417` | `4.75358→4.75335` | `2.20061→2.20066` | `0.07785→0.07787` | `-15.141` | `-7.873` |
| `0.0010` | 1 | ROLLBACK | `0.000758` | `0.010417` | `4.76906→4.76863` | `2.21392→2.21402` | `0.07768→0.07772` | `-28.291` | `-13.819` |
| `0.0010` | 2 | ROLLBACK | `0.000806` | `0.020833` | `4.75358→4.75312` | `2.20061→2.20070` | `0.07785→0.07789` | `-33.655` | `-16.682` |
| `0.0025` | 1 | ROLLBACK | `0.001896` | `0.031250` | `4.76906→4.76799` | `2.21392→2.21418` | `0.07768→0.07779` | `-29.613` | `-11.073` |
| `0.0025` | 2 | ROLLBACK | `0.002015` | `0.041667` | `4.75358→4.75242` | `2.20061→2.20084` | `0.07785→0.07796` | `-22.602` | `-20.612` |

---

## Artifacts
- **Report:** `/workspace/doom-ai-exp/project-marine-m8-p1/priority1_report_20261221.md`
- **Experimental binary:** `/workspace/doom-ai-exp/project-marine-m8-p1/build/linux/hs_doom_genesis_m8`
- **FD checker binary:** `/workspace/doom-ai-exp/project-marine-m8-p1/p1_runs/fd_check_p1`
- **Run directories (CSVs, journals, logs):** `/workspace/doom-ai-exp/project-marine-m8-p1/p1_runs/`
