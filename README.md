# Project CARL

Project CARL is the Wet Wafer Works research project in which Mjolnir Genesis, a 595,712-parameter model trained from scratch, learns to play Doom through the pure-C hs-doom core. It grew out of the Genesis Doom Nightmare and Project Marine milestone work (M1 through M8).

This repository gathers the source, model weights, reports and run data in one place so Jaydee (JD), Elfie and G.I.Z.M.O. can continue the research.

## Current standing (December 21, 2026)

- Genesis learning efficacy is **not ratified**, and ratification is suspended until the evaluator is shown to be deterministic.
- Production learning is not authorized. The work in `src/m8-priority1` is an isolated experimental branch.
- The Priority 1 commission found the training machinery sound (backpropagation checked by finite differences, clean action-label alignment, disjoint train/validation splits) and found three defects in how the learner is taught:
  1. Actions with negative advantage still received a positive imitation weight, because the weight was floored at +0.20.
  2. About 92.9% of the output probability sat on the 119 unused output classes (Doom uses 9 of the 128 Genesis outputs).
  3. `--dream-lr 0.0` was silently ignored and fell back to the default learning rate of 0.02.
- Priority 1 also found that the training-gate evaluator is not deterministic: identical weights on identical seeds scored 36.333, 36.333 and 34.070.
- Priority 1.5 (Evaluator Isolation) traced that to leftover audio state in hs-doom (`core->audio_err` and the software SFX mixer channels `g_chans[]`) that survived between evaluations. The experimental branch now resets that state, records more state in the digest, and journals unchanged candidates as `NO_CHANGE` instead of `KEEP`. See `reports/priority1_5_evaluator_isolation_20261221/`.

## Layout

| Folder | Contents |
|---|---|
| `src/m8/` | Production M8 source (extended dreams) |
| `src/m8-priority1/` | Experimental Priority 1 branch: zero-LR fix, nine-action masked objective, eligibility masking, flip-rate and KL_9 telemetry |
| `src/m9/` | M9 milestone: formed 2027-01-01 from the UDEC16-routed `genesis-doom-nightmare` tree: UDEC16 default learner, GNCK2 checkpoints, FP32 learner retained as the explicit `hs_doom_genesis_fp32` variant |
| `src/m7/`, `src/m6/`, `src/m5/`, `src/m1/` | Earlier milestone sources |
| `src/genesis-doom-nightmare/` | The original Genesis Doom Nightmare source |
| `src/workstation-snapshot/` | Source snapshot kept with the Workstation report folder |
| `weights/` | The three key checkpoints, with `weights/README.md` listing the SHA-256 of every checkpoint in the repository |
| `reports/` | The M8 extended dream report, the Priority 1 commission report, and the Priority 1.5 evaluator isolation report |
| `research-data/genesis-doom-nightmare/` | Workstation research folder: milestone runs and archives, handhold demos, head-to-head, overnight runs, and the M8 extended dream campaign, including journals, episode CSVs, manifests, logs and saved checkpoints |
| `research-data/learner-correctness-audit/` | Data from the Priority 1 learner correctness audit (learning-rate sweeps, finite-difference checks, policy checks) |
| `research-data/priority1-runs/` | Priority 1 runs: zero-LR check, noise floor, four-arm factorial (A to D), incumbent micro-learning-rate sweep |
| `research-data/priority1_5-evaluator-isolation/` | Priority 1.5 evidence: evaluation-order results, first-divergence trace, isolation harness source, zero-LR verification run |

Each source folder builds with `./build.sh` on Linux or `build_win.bat` on Windows. Doom game data (`DOOM.WAD`, `DOOM2.WAD`, `freedoom1.wad`) is not included and must be supplied locally.

## Credits

- Jaydee Wetwork (JD), Wet Wafer Works: research director and executive design
- Elfie: registrar
- G.I.Z.M.O.: technical consultant
- Cortana: implementation and audits
- Built with Grok Bot by SpaceX SI

## Active development tree (2026-12-30)

- `src/genesis-doom-nightmare/` is the actively maintained trainer, Genesis engine, UDEC16/GNCK2 toolchain, static gates, and automated test suite.
- `src/m8/` (production M8) and `src/m8-priority1/` (Priority 1 experimental) retain full Windows and Linux build scripts plus evaluator isolation.
- See `LICENSE` for combined distribution terms (MIT first-party components and GPL-2.0-only vendored `hs-doom`).
