# Project CARL M8 — Hand-Hold Dream Report (2026-12-20)

## Input Artifacts
- **Binary:** `hs_doom_genesis_m8.exe` (SHA-256 `841fe8f5f202bb3e0663f443cc3ba5f5d2609d7f3af6c328c43a302ad53558df`)
- **Starting Weights (M8 Learning Ep 172, 6 KEEPs):** `runs_m8_genesis_learning_v2\genesis-doom-weights.gnck` (SHA-256 `26f6d50a34c97b85b1f4a5b8c6297d2196890fdb973f5bdca777a36991db767a`)
- **Hand-Hold Recording (JD on E1M1, uncapped, M8 sensory flags):** `handhold_demos\jd_e1m1_m8_20261220.hh` (SHA-256 `0038df339b5c7ca14c97b92214b240897980c76b1884c5c327b9b768468a0c2d`, 736,656 bytes)
  - 6 episodes, **5,115 total decision steps** (Ep 1: 1,720 steps / 6,879 tics; Ep 2: 1,163 / 4,651; Ep 3: 210 / 839; Ep 4: 1,082 / 4,327; Ep 5: 924 / 3,695; Ep 6: 16 / 61)

## Dream Pass Configuration
- `--handhold-train jd_e1m1_m8_20261220.hh --dream-lr 0.0025 --eval-tics 1400 --threads 8 --m7-all --sensory-all --damage-shaping --ammo-shaping --combat-shaping`
- `hh_sequential_review()` walked 100% of all **5,115 steps** sequentially across **54 bounded windows** (96 steps/window, deterministic, zero learner RNG).

## Dream Outcomes
| Dream | Outcome | Reason | 4-Seed Gate (Parent -> Cand) | 4-Seed Held-Out (Parent -> Cand) | Weight L2 Delta | Steps / Windows |
|---|---|---|---|---|---|---|
| 1 | ROLLBACK | COMP REGRESSED | 43.393 -> 30.837 (-12.556) | **24.961 -> 28.362 (+3.401)** | 0.002594 | 5,115 / 54 |
| 2 | ROLLBACK | COMP REGRESSED | 43.393 -> 30.837 (-12.556) | **24.961 -> 28.362 (+3.401)** | 0.002594 | 5,115 / 54 |
| 3 | ROLLBACK | COMP REGRESSED | 43.393 -> 30.837 (-12.556) | **24.961 -> 28.362 (+3.401)** | 0.002594 | 5,115 / 54 |

*(Stopped after Dream 3 because `hh_sequential_review()` is deterministic on unchanged parent weights, so Dreams 4–6 would repeat the exact same rollback.)*

## Key Diagnostic Finding for Gizmo
1. **The hand-hold candidate genuinely improved generalization:** on the 4 unseen held-out seeds (`3353411584`, zero overlap), competency rose **`24.961 -> 28.362` (`+3.401`, +13.6%)**.
2. **Why the gate rejected it:** the M8 incumbent weights (`26f6d50a…`) had already accumulated 6 KEEPs selected specifically on the 4 fixed gate seeds (where parent scored `43.393`, vs. only `24.961` on held-out seeds — a `18.43`-point gate-vs-heldout gap). Stepping toward JD's human gameplay broke that narrow gate-seed specialization (`43.393 -> 30.837`) even while raising held-out performance (`+3.401`).
3. **Why Dreams 2 and 3 repeated identically:** `hh_sequential_review()` has no RNG, so once Dream 1 rolls back, `L->m` is unchanged and every subsequent dream at the same `--dream-lr` reproduces the exact same candidate.

---

## Addendum — #3 `--dream-lr` Sweep & #2 `--handhold-watch` Per-Episode Results (2026-12-20)

### 1. Three-Arm `--dream-lr` Sweep (All 6 Runs Concatenated, 1 Dream Each)
Incumbent baseline: Gate `43.393`, Held-out `24.961`, Combined Mean `34.177` (`26f6d50a…`).

| `--dream-lr` | Outcome | Gate (Parent -> Cand, Δ) | Held-Out (Parent -> Cand, Δ) | Combined Mean Δ | Weight L2 Δ |
|---|---|---|---|---|---|
| `0.0025` | ROLLBACK | 43.393 -> 30.837 (-12.556) | 24.961 -> 28.362 (+3.401) | -4.577 | 0.002594 |
| `0.001` | ROLLBACK | 43.393 -> 40.238 (-3.155) | **24.961 -> 31.213 (+6.252)** | **+1.549** | 0.001036 |
| `0.0005` | ROLLBACK | 43.393 -> 41.457 (-1.936) | 24.961 -> 24.275 (-0.686) | -1.311 | 0.000517 |
| `0.00025` | **KEEP (COMP NON-REGRESS)** | 43.393 -> 43.393 (0.000) | 24.961 -> 24.961 (0.000) | 0.000 | 0.000258 |

### 2. Per-Episode `--handhold-watch` at `--dream-lr 0.001` (Rebuilt Binary SHA-256 `a221f057…`)
- Strict per-episode windows (zero cross-episode windows; 56 windows across Runs 1–5).
- Run 6 (`16 steps / 61 tics`, auto-started stub right before `Esc`) skipped cleanly (`< 32 min`).
- Note on Run 3: JD confirmed Run 3 (`210 steps / ~24s`) was a pacifist speedrun straight to the E1M1 exit without engaging enemies.
- Architecture note: Genesis is stateless step-to-step (no hidden recurrent state vector carried across steps; temporal context is carried in the WANDER/goal tokens `[27..31]` recorded continuously during JD's live runs).
- **Agreement formula (`src/main.c:1766-1779`):** Pre-update deterministic greedy (`explore = 0`) argmax over 9 discrete actions (`gd_learner_act(S->L, tok, &S->st, 0) == d->action`), averaged over episode length `L_`. Currently measured pre-update only.

| Run | Steps / Windows | Pre-Update Agreement | Gate Δ (`43.393 ->`) | Held-Out Δ (`24.961 ->`) | Combined Mean Δ | wL2 | Saved Candidate (`runs_m8_handhold_watch_lr001_20261220\`) |
|---|---|---|---|---|---|---|---|
| Run 1 | 1,720 / 18 | 3.8% | 42.339 (-1.054) | 24.890 (-0.071) | -0.563 | 0.001235 | `cand_ep1.gnck` (`2d354055…`) |
| **Run 2** | **1,163 / 13** | **4.1%** | **41.387 (-2.006)** | **30.924 (+5.963)** | **+1.979** | 0.000936 | `cand_ep2.gnck` (`631ba63d…`) |
| Run 3 (speedrun) | 210 / 3 | 5.7% | 26.572 (-16.821) | **31.421 (+6.460)** | -5.181 | 0.000954 | `cand_ep3.gnck` (`ba051b8f…`) |
| **Run 4** | **1,082 / 12** | **3.2%** | **40.238 (-3.155)** | **31.213 (+6.252)** | **+1.549** | 0.001029 | `cand_ep4.gnck` (`a4104fd6…`) |
| Run 5 | 924 / 10 | 5.8% | 30.637 (-12.756) | 24.812 (-0.149) | -6.453 | 0.000942 | `cand_ep5.gnck` (`1dff8cae…`) |
| Run 6 | 16 (skipped) | — | — | — | — | — | skipped (`< 32` steps) |

Incumbent `genesis-doom-weights.gnck` (`26f6d50a…`) remains untouched; all 5 candidates are preserved separately for fresh seed-bank evaluation and overnight checkpoint selection.
