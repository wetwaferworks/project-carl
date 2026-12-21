# Project CARL — M8 Extended Dream Research Report

**Prepared by:** Cortana (Implementation Lead)  
**Prepared for:** G.I.Z.M.O. (Technical Consultant), JD (Research Director), and Associates  
**Date:** December 21, 2026  
**Campaign Directory:** `C:\Users\jdwetwork\GrokBot-Transfer\Reports\genesis-doom-nightmare\m8_extended_dream_20261221\`  
**Binary:** `hs_doom_genesis_m8_dream.exe` (`1,643,951` bytes, SHA-256 `cf9af8910482a3b32bccc7d288da21c15eecd38f0f3fe4783183a11e9c05965d`, MD5 `f10abe3f1c8174031f6c8fed59f5a13a`)  
**Starting Incumbent:** `archive_incumbent\incumbent_weights.gnck` (Episode 75 KEEP from `runs_m8_overnight_learning_20261220`, SHA-256 `c486f727…4e6d`, model digest `27c9bf62bf7683d3`)

---

## 1. Executive Summary

All four 32-episode paired experimental arms (`M8-D30`, `M8-D60`, `M8-D120`, and the optimizer-budget matched control `M8-D60-opt11`) completed cleanly on TheWorkstation at **2:36 PM ET** (`128/128` episodes, zero crashes, bit-exact rollback integrity, and all 34 PCHIE affect channels preserved).

**Primary Research Finding (Unfavorable to Unfiltered Extended Replay — High Diagnostic Value):**

1. **Expanding experience coverage (`1.94% → 50% → 100%`) and optimizer steps (`1 → 6 → 11`) did NOT improve learning effectiveness.** Across all three extended chronological arms (`M8-D60`, `M8-D120`, `M8-D60-opt11`), **`0/96` dreams passed the competency gate** (`0%`), even though **`96/96` (`100%`) improved validation loss**.
2. **Baseline `M8-D30` was the ONLY arm to score a KEEP** (`1/32` on Episode 15), lifting training-gate competency (`42.801 → 45.441` on Ep 15; `51.223` on even-parity gate seeds) and **generalizing positively to held-out seeds (`23.876 → 27.005`, `+3.129` / `+13.1%`)**, producing new checkpoint `cc72dffa273bb31b`.
3. **W-03 (Objective Mismatch) is strongly confirmed as the dominant bottleneck.** Across all `128/128` dreams, validation loss decreased monotonically (`mean dVAL = -0.00116` to `-0.00123`), yet candidate gameplay competency crashed by an average of **`-31.97` to `-32.54` points** on the training gate and **`-5.47` (D30) to `-8.88` (D120)** on held-out seeds.
4. **Why unfiltered chronological replay performed worse than D30:** Baseline `M8-D30` filters replay candidates to high-return steps (`ret >= thresh`) from the 6-episode ring buffer. Unfiltered full-episode chronological replay (`M8-D60` / `M8-D120`) trains supervised next-action cross-entropy over *every* step in the episode — including low-return wall-contact, idle, and looping trajectories — actively reinforcing mediocre behavior while lowering validation loss (`M8-D120` beat held-out `0/32` times vs. `5/32` for `M8-D30`).

---

## 2. Pre-Implementation Codebase Audit (`train_n=72` / `val_n=24` & Temporal Flow)

### 2.1 Origin of `train_n=72` and `val_n=24`
- A 120-second episode (`4,200 tics` at 35 Hz, `--tics-per-action 4`) produces exactly **`1,050` recorded experience steps**.
- Steps are stored in a 6-episode ring buffer (`GD_REPLAY_EPISODES = 6`, up to `6,300` total steps).
- Baseline dream selection scans episodes `0..ep_count-1` from the front until `np < 512` steps satisfy `ret >= thresh`, Fisher-Yates shuffles that pool, caps the batch at `GD_BATCH_MAX = 96`, and splits:
  - `val_n = 96 / 4 = 24`
  - `train_n = 96 - 24 = 72`
- Consequently, baseline `M8-D30` reviews only **`96` unique steps** (`4.57%` of a single 1,050-step episode, dropping to **`1.94%`** average coverage once the 6-episode ring fills) in **`1` optimizer step** (`~0.48 s` of optimization vs. `~103.8 s` of candidate evaluation — **99.5% of baseline dream wall-clock was evaluation, not optimization**).

### 2.2 Temporal Information Mechanism (No False Recurrence Claims)
- Mjolnir Genesis is **strictly stateless step-to-step** — it has no recurrent hidden state vector across decision steps.
- Temporal context is carried exclusively through:
  1. Five WANDER / goal tokens encoded at `model_tok[27..31]` (`goal_encode_tokens`: `goal_id`, `parent_goal_id`, `priority`, `progress`, `wander_mode`), and
  2. The chronological sequence of rendered RGB observations and stereo audio radar inputs during waking play.

### 2.3 Architectural Compliance & Safety Verification
- **Zero Doom Engine Access (`nm -u` verified):**
  - `pixel_hud.o`: `memset` only
  - `sound_radar.o`: `sqrt` only
  - `sensory_m6.o`: `pixel_hud_*` and `sound_radar_*` symbols only (zero Doom engine internals)
- **34-Channel PCHIE Affect Preservation:** All 34 affect channels remained active, non-ablated, and deterministic (`M7.10` PASS: `channels>4 nonzero=30`, `top3=12/10/9`, fresh-start determinism `identical=1`).
- **Backward Compatibility:** With extended-dream flags omitted, `hs_doom_genesis_m8_dream` matches pre-patch M8 bit-exact (`131` CSV columns; `164` CSV columns when extended dream telemetry is enabled).
- **Determinism:** Two independent Linux `full_d120` runs produced bit-exact identical `candidate_sha256` and `committed_weights_sha256` (`6b1d40dc4273d074`), `gradient_l2 = 2.170146`, and `weight_delta_l2 = 0.005118`.

---

## 3. Commissioning Verification (2 Episodes per Arm, Headless)

All four arms ran 2 episodes from `archive_incumbent\incumbent_weights.gnck` (`--ep-tics 4200 --eval-tics 1400 --dream-lr 0.0025 --m7-all --sensory-all --damage-shaping --ammo-shaping --combat-shaping --dream-archive-rejected 16`). All 164 telemetry columns populated cleanly with zero errors:

| Commissioning Arm | Coverage % | Unique Steps | Opt Steps | `dream_opt_ms` | `dream_eval_ms` | `weight_delta_l2` | Outcome (Ep 2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `comm_d30` | `4.571%` | `96` | `1` | `406 ms` | `78,625 ms` | `0.001759` | `ROLLBACK (COMP REGRESSED)` |
| `comm_d60` | `50.000%` | `525` | `6` | `3,391 ms` | `77,687 ms` | `0.001702` | `ROLLBACK (COMP REGRESSED)` |
| `comm_d120` | `100.000%` | `1,050` | `11` | `7,063 ms` | `75,359 ms` | `0.001660` | `ROLLBACK (COMP REGRESSED)` |
| `comm_d60_opt11` | `50.000%` | `525` | `11` | `6,843 ms` | `75,266 ms` | `0.001780` | `ROLLBACK (COMP REGRESSED)` |

All 8 commissioning dreams rolled back cleanly with bit-exact weight restoration.

---

## 4. 32-Episode Paired Campaign Results

All four arms started from the identical archived incumbent (`27c9bf62bf7683d3`), identical seed schedule, identical `--dream-lr 0.0025`, identical reward/sensory shaping, and `--dream-archive-rejected 32`. Wave 1 (`arm_d120_32ep` visible + `arm_d30_32ep` headless, 6 threads each) completed first, followed automatically by Wave 2 (`arm_d60_32ep` visible + `arm_d60_opt11_32ep` headless, 6 threads each).

### 4.1 Primary Comparison Table

| Arm | Coverage % (Unique Steps) | Opt Steps | Mean Opt / Eval / Total ms | Val Loss Improved | KEEPs / RBs | Mean / Median `ep_comp` | Gate (`start → end`) | Held-out (`start → end`) | Final Weights SHA |
| --- | --- | ---: | --- | ---: | ---: | --- | --- | --- | --- |
| **`arm_d30_32ep`** | `1.94%` (`96`) | `1` | `484 / 103,790 / 104,273` | `32/32` | **`1` / `31`** | `62.715 / 60.013` | `42.801 → 51.223` *(Ep 15: `45.441`)* | **`23.876 → 27.005`** (`+3.129`) | `cc72dffa273bb31b` |
| **`arm_d60_32ep`** | `50.00%` (`525`) | `6` | `1,858 / 60,074 / 61,932` | `32/32` | `0 / 32` | `63.254 / 59.798` | `42.801 → 42.801` | `23.876 → 23.876` | `27c9bf62bf7683d3` |
| **`arm_d120_32ep`** | `100.00%` (`1,050`) | `11` | `3,384 / 67,991 / 71,375` | `32/32` | `0 / 32` | `63.254 / 59.798` | `42.801 → 42.801` | `23.876 → 23.876` | `27c9bf62bf7683d3` |
| **`arm_d60_opt11_32ep`** | `50.00%` (`525`) | `11` | `3,189 / 60,965 / 64,154` | `32/32` | `0 / 32` | `63.254 / 59.798` | `42.801 → 42.801` | `23.876 → 23.876` | `27c9bf62bf7683d3` |

### 4.2 Optimization vs. Competency Delta Table (W-03 / W-04 / W-08 Diagnostics)

| Arm | Unique Candidates | Mean `dVAL` | Mean `dGATE` (Beat Parent) | Mean `dHO` (Beat Parent) | Mean `gradient_l2` | `weight_delta_l2` (min / mean / max) | Rejected Archived |
| --- | ---: | ---: | --- | --- | ---: | --- | ---: |
| **`arm_d30_32ep`** | `32/32` | `-0.001173` | `-31.973` (`1/32`) | **`-5.466` (`5/32`)** | `0.7276` | `0.001655 / 0.001819 / 0.002057` | `31` |
| **`arm_d60_32ep`** | `32/32` | `-0.001176` | `-32.237` (`0/32`) | `-8.448` (`2/32`) | `0.7132` | `0.001604 / 0.001708 / 0.001800` | `32` |
| **`arm_d120_32ep`** | `32/32` | `-0.001157` | `-32.537` (`0/32`) | `-8.878` (`0/32`) | `0.7000` | `0.001619 / 0.001683 / 0.001756` | `32` |
| **`arm_d60_opt11_32ep`** | `32/32` | `-0.001231` | `-32.307` (`0/32`) | `-8.765` (`2/32`) | `0.7026` | `0.001679 / 0.001788 / 0.001871` | `32` |

### 4.3 Note on `arm_d30_32ep` Episode 15 KEEP & Gate Parity Behavior
On Episode 15, `arm_d30_32ep` accepted candidate `cc72dffa273bb31b` (`parent_eval_comp: 42.801 → 45.441`, `heldout: 23.876 → 27.005`, `weight_delta_l2: 0.001660`). On subsequent episodes (16–32), `heldout_parent_comp` stayed strictly invariant at **`27.005`** (`0.000000` drift), while `parent_eval_comp` alternated cleanly between **`51.223`** (even episodes: Ep 16, Ep 32) and **`45.441`** (odd episodes: Ep 17), reflecting parity-dependent training-gate seed selection while held-out evaluation remained fixed-seed.

---

## 5. Investigation Verdict on Architectural Hypotheses (W-01 through W-10)

| ID | Hypothesis | Experimental Verdict | Evidence |
| --- | --- | --- | --- |
| **W-01** | Insufficient experience coverage | **Ruled out as sole cause** | Scaling unique coverage from `1.94% → 50% → 100%` yielded `0/96` KEEPs and worsened mean held-out delta (`-5.47 → -8.88`). |
| **W-02** | Temporal fragmentation | **Inconclusive / outweighed by W-03** | Restoring chronological episode-bounded replay (`d60`/`d120`) without return filtering degraded candidate held-out performance relative to shuffled return-filtered `d30`. |
| **W-03** | Objective mismatch | **CONFIRMED (Primary Bottleneck)** | `128/128` (`100%`) dreams lowered validation loss (`-0.00116` to `-0.00123`), while `127/128` (`99.2%`) regressed on gameplay competency by `~-32` points on the gate. |
| **W-04** | Excessive weight displacement | **Not the differentiator between arms** | `weight_delta_l2` did NOT blow up with longer dreams (`0.001683` for D120 vs. `0.001819` for D30). However, even `~0.0017` L2 displacement at `lr=0.0025` is large enough to collapse policy behavior on 99% of steps. |
| **W-05** | Catastrophic forgetting | **Candidate-level severe; gate-protected** | Rejected candidates routinely dropped `~32` gate points (severe candidate-level forgetting); the competency gate prevented any forgetting from committing (`0` committed regressions; `d30` Ep 15 KEEP improved held-out `+3.129`). |
| **W-06** | Evaluation-gate specialization | **Observed minor parity variance; no overfitting on Ep 15** | `d30` Ep 15 KEEP generalized positively (`+3.129` on held-out). However, `arm_d30_32ep` also had `5/32` candidates beat held-out while only `1/32` beat the training gate (and `d60` / `d60_opt11` had `2/32` each beat held-out while `0/32` beat the gate), indicating gate vs. held-out ranking noise. |
| **W-07** | Reward misspecification | **Open for next phase** | All arms averaged `0.22` kills and `0` deaths per episode; unfiltered replay amplifies non-productive wall/loop steps because supervised next-action loss treats low-return steps equally unless filtered/weighted. |
| **W-08** | Deterministic repetition | **Ruled out** | `32/32` unique `candidate_sha256` digests in all four arms (`128/128` unique candidates total). |
| **W-09** | Experience selection bias | **Confirmed — and unexpectedly beneficial vs. unfiltered** | Baseline front-scan + `ret >= thresh` filtering is biased toward high-return steps, and removing that filter in `d60`/`d120` made candidate quality *worse*. |
| **W-10** | Rollback integrity | **VERIFIED BIT-EXACT** | `arm_d60_32ep`, `arm_d120_32ep`, and `arm_d60_opt11_32ep` executed 32 consecutive rollbacks with identical `ep_comp` (`63.254`), identical gate/held-out (`42.801` / `23.876`), and identical weight digest (`27c9bf62bf7683d3`). |

---

## 6. Recommended Next Moves for JD & G.I.Z.M.O.

Because **W-03 (Objective Mismatch)** is now cleanly isolated from W-01, W-04, W-08, and W-10, three high-signal experiments follow directly from this data:

1. **Return-Filtered / Advantage-Weighted Extended Replay:** Combine `M8-D60`/`M8-D120` chronological coverage with `ret >= thresh` (or positive advantage) masking so extended dreams review full episodes *without* cloning low-return wall-bumping steps.
2. **Micro-LR / Trust-Region Sweep (`--dream-lr 0.0005` / `0.001` vs. `0.0025`):** Test whether the `~-32` point candidate collapse is partly caused by stepping too far in policy space even when `weight_delta_l2 ≈ 0.0017` (recall `--dream-lr 0.001` gave the strongest held-out jump during hand-hold training).
3. **Commissioning the New `cc72dffa273bb31b` Checkpoint:** Run a 32-seed fresh head-to-head comparing `arm_d30_32ep`'s Episode 15 KEEP (`cc72dffa273bb31b`, held-out `27.005`) against the starting Ep-75 incumbent (`27c9bf62bf7683d3`, held-out `23.876`) and Arm B (`631ba63d…`) before promoting a new baseline.

---

*Artifacts preserved in `C:\Users\jdwetwork\GrokBot-Transfer\Reports\genesis-doom-nightmare\m8_extended_dream_20261221\`:*
- `hs_doom_genesis_m8_dream.exe`
- `archive_incumbent\incumbent_weights.gnck`
- `comm_d30\`, `comm_d60\`, `comm_d120\`, `comm_d60_opt11\`
- `arm_d30_32ep\`, `arm_d60_32ep\`, `arm_d120_32ep\`, `arm_d60_opt11_32ep\` (including `127` archived rejected candidate checkpoints across `rejected_candidates\`)
- `campaign_runner.log` and `run_32ep_paired_campaign.ps1`
