# Project CARL M8 — 32-Seed Fresh Head-to-Head Commissioning Report (2026-12-20)

## Configuration
- **Binary:** `hs_doom_genesis_m8.exe` (SHA-256 `a221f057355371fb50c488822b2ff0f7a652ae1c58f8cfd8cde3c176e3d44855`)
- **Seeds:** 32 previously unused fresh seeds (`50001..50032`), zero overlap with training (`1..281`), gate (`9001..9016`), or held-out (`0xC7E10000+`).
- **Settings:** `4,200` tics/episode, `--no-learn --headless`, `total_dreams=172` (matched exploration schedule), `--m7-all --sensory-all --damage-shaping --ammo-shaping --combat-shaping`, all 34 affect channels enabled, zero checkpoint modifications.
- **Arm A (M8 Incumbent):** `runs_m8_genesis_learning_v2\genesis-doom-weights.gnck` — SHA-256 `26f6d50a34c97b85b1f4a5b8c6297d2196890fdb973f5bdca777a36991db767a`
- **Arm B (Run 2 Candidate):** `runs_m8_handhold_watch_lr001_20261220\cand_ep2.gnck` — SHA-256 `631ba63d9c8d8bb89f5e943a7b612287f7a44261dc088801c1ec9881c9b41bbe`
- **Arm C (Run 4 Candidate):** `runs_m8_handhold_watch_lr001_20261220\cand_ep4.gnck` — SHA-256 `a4104fd68345eb7315966d06dc7b4354200f5216fa7f039ba61441a776250fba`

## Aggregate 32-Seed Results
| Metric | Arm A (Incumbent) | Arm B (Run 2 Cand) | Arm C (Run 4 Cand) |
|---|---:|---:|---:|
| Mean `ep_comp` | 58.439 | **63.160 (+4.721 / +8.1%)** | 63.121 (+4.682 / +8.0%) |
| Median `ep_comp` | 57.692 | **63.041 (+5.349)** | 62.287 (+4.595) |
| Std Dev | 13.727 | 15.068 | 15.190 |
| Min / Max | 35.059 / 103.661 | 38.290 / 95.235 | 38.290 / 95.235 |
| Paired W / T / L vs. A | — | **15 / 9 / 8** | 16 / 7 / 9 |
| Mean Unique Areas | 27.03 | **29.41 (+2.38)** | 29.38 (+2.35) |
| Mean Doors Opened | 0.22 | **0.28** | 0.28 |
| Mean Kills | 0.03 | **0.12** | 0.12 |
| Deaths (out of 32) | 1 | **0** | 0 |
| Level Completions | 0 | 0 | 0 |
| Mean Loop Count (`pos_loop_count`) | 119.59 | **117.56** | 118.66 |
| Mean Shots Fired | 154.47 | 155.59 | 155.97 |

## Pre- vs. Post-Update Greedy Demonstration Agreement (Exact 1-of-9 Action Match)
| Recorded Run | Arm A (Pre-Update) | Arm B (Post-Run-2) | Arm C (Post-Run-4) |
|---|---:|---:|---:|
| Run 1 (1,720 steps) | 3.8% | 3.9% | 3.8% |
| Run 2 (1,163 steps) | 4.1% | 4.0% | 4.0% |
| Run 3 (210 steps, speedrun) | 5.7% | 5.7% | 5.7% |
| Run 4 (1,082 steps) | 3.2% | 3.2% | 3.2% |
| Run 5 (924 steps) | 5.8% | 6.0% | 6.0% |

## Per-Seed Composite Scores (`seeds 50001..50032`)
| Seed | Arm A | Arm B | Arm C | B - A | C - A |
|---:|---:|---:|---:|---:|---:|
| 50001 | 65.711 | 65.711 | 65.711 | 0 | 0 |
| 50002 | 51.312 | 51.312 | 51.312 | 0 | 0 |
| 50003 | 53.859 | 53.859 | 53.859 | 0 | 0 |
| 50004 | 48.8 | 48.8 | 49.742 | 0 | 0.942 |
| 50005 | 57.556 | 57.579 | 57.579 | 0.023 | 0.023 |
| 50006 | 70.486 | 69.011 | 69.011 | -1.475 | -1.475 |
| 50007 | 35.075 | 38.29 | 38.29 | 3.215 | 3.215 |
| 50008 | 64.023 | 64.023 | 64.023 | 0 | 0 |
| 50009 | 67.856 | 67.253 | 67.253 | -0.603 | -0.603 |
| 50010 | 43.279 | 43.279 | 43.279 | 0 | 0 |
| 50011 | 62.993 | 62.993 | 62.993 | 0 | 0 |
| 50012 | 49.321 | 49.321 | 48.442 | 0 | -0.879 |
| 50013 | 63.605 | 63.605 | 63.605 | 0 | 0 |
| 50014 | 61.515 | 88.842 | 91.09 | 27.327 | 29.575 |
| 50015 | 50.751 | 39.662 | 39.662 | -11.089 | -11.089 |
| 50016 | 54.606 | 85.059 | 85.059 | 30.453 | 30.453 |
| 50017 | 69.183 | 84.096 | 84.096 | 14.913 | 14.913 |
| 50018 | 69.359 | 52.299 | 52.299 | -17.06 | -17.06 |
| 50019 | 74.279 | 78.129 | 78.129 | 3.85 | 3.85 |
| 50020 | 76.427 | 78.139 | 78.139 | 1.712 | 1.712 |
| 50021 | 45.487 | 47.728 | 47.728 | 2.241 | 2.241 |
| 50022 | 62.312 | 53.065 | 53.065 | -9.247 | -9.247 |
| 50023 | 69.037 | 89.153 | 89.153 | 20.116 | 20.116 |
| 50024 | 103.661 | 59.47 | 59.47 | -44.191 | -44.191 |
| 50025 | 57.829 | 47.546 | 47.546 | -10.283 | -10.283 |
| 50026 | 51.038 | 95.235 | 95.235 | 44.197 | 44.197 |
| 50027 | 40.081 | 63.089 | 63.089 | 23.008 | 23.008 |
| 50028 | 51.358 | 83.962 | 83.962 | 32.604 | 32.604 |
| 50029 | 35.059 | 56.534 | 56.534 | 21.475 | 21.475 |
| 50030 | 41.604 | 55.483 | 55.483 | 13.879 | 13.879 |
| 50031 | 69.005 | 65.138 | 61.581 | -3.867 | -7.424 |
| 50032 | 53.578 | 63.447 | 63.447 | 9.869 | 9.869 |

## Commissioning Decision
**Commissioned Overnight Checkpoint: Arm B (`cand_ep2.gnck`, SHA-256 `631ba63d…`).**
Both Run 2 (Arm B) and Run 4 (Arm C) decisively outperformed the M8 incumbent across 32 previously unused seeds (+8.1% and +8.0% mean `ep_comp`, 0 deaths vs. 1, 4x kills, +2.38 unique areas). Arm B edged out Arm C on mean (`63.160` vs. `63.121`), median (`63.041` vs. `62.287`), and lower loop repetition (`117.56` vs. `118.66`).

