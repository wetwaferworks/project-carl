# Project CARL

CARL, the Continuous Abstract Recurrent Learner, is the Wet Wafer Works research model at the center of this repository. Carl began as Mjolnir Genesis, a 595,712-parameter model trained from scratch to play Doom through the pure-C hs-doom core, in the Genesis Doom Nightmare and Project Marine milestone work (M1 through M8). He has since been grown to a configuration of about 15.7 million parameters and now trains under the Timing Handshake scheduler on the UDEC16 weight format.

This repository gathers the source, model weights, reports and run data in one place so the research record stays public and complete.

## Current standing (January 2, 2027)

- **The grown configuration.** Carl as currently built holds 15,728,640 parameters across six spaces:
  - Left hemisphere: 524,288
  - Right hemisphere: 524,288
  - JEPA: 1,048,576
  - J-Space: 1,048,576
  - Latent: 4,194,304
  - Metacognate: 8,388,608
- Five of the six spaces have their grown compute built and in use. The Metacognate is seated at its full count of 8,388,608 parameters; its grown compute is not yet built, and it is not yet an apply target for learning updates.
- **UDEC16 is canonical.** Carl's weights are UDecimal values in the UDEC16 format, stored as the GNCK2 grid behind the Weight Storage Layer (Ruling G: the grid stays the weight representation behind the storage layer; raw library values remain a later option). The FP32 learner is retained only as the explicit `hs_doom_genesis_fp32` build variant, kept for comparison.
- **The Timing Handshake is the training scheduler.** Training work moves in batches that hand off at phase boundaries; producers compute, boundaries compose, and no accumulation is ever split. The implementation is qualified at identity: 1, 2, 4 and 8 threads reproduce the serial result bit for bit. The current research runs in the 8-thread form, which measured about 3.3 times the serial throughput at the same digests.
- **Claim ceiling, stated plainly.** Learning efficacy is **not ratified**. Production learning is **not authorized**. Everything below is a sealed research record, not a claim that Carl learns well.

## The first games (January 1, 2027)

The grown Carl has played his first two games of The Ultimate Doom (E1M1, skill 1), through the tree's own hs-doom environment, on a genuine DOOM.WAD supplied locally. Game data is not in this repository.

- **Game 1** ended in a WAIT fixed point: 240 of 240 decisions were WAIT, with 0 kills and 0 deaths. The record showed the stillness was behavior, not a wiring fault.
- **Game 2** added exploration and learning interleaved between episodes, in two reward arms. The frame fixed point broke in both arms (dozens of distinct frames per episode, against 3 in game 1). The read's WAIT dominance held in both arms, including the arm where WAIT earned exactly zero. Score stayed 0 kills, 0 deaths in both arms. The diagnosis on record: the fixed point lives in the read, not the frame, and the interleave was too weak to move it.

## Resumed Experiment Cycle (opened January 1, 2027)

A five-item experiment cycle on the grown configuration, run under frozen protocols with paired seeds and a frozen analysis. Of 104 planned runs, 88 are sealed with zero incidents; Items 1 through 4 are complete and Item 5 (dream consolidation) is in progress.

- **Item 1, residual conservation (32 runs, sealed).** The ledger-read arm ended higher than the stochastic arm: 1B minus 1A final validation loss = +0.001300, resolved in all 8 replicates. The ledger-read arm tracked the FP64 control almost exactly.
- **Item 2, adaptive scaling (24 runs, sealed).** Adaptive scaling wins: 2B minus 2A = -0.000877, resolved, lower in all 8 replicates. Its saturation census ran higher than the fixed-scale arm's, and that is recorded alongside the win.
- **Item 3, JEPA grading validity (16 runs, sealed).** The persistence predictor (tomorrow looks like today, no learning) beat the trained JEPA layer decisively on graded error. The primary contrast for training itself was small and resolved: 3A minus 3B = -0.000080. The grading instrument detects the training it was asked to detect; what it measures does not beat the trivial baseline at this budget.
- **Item 4, the Latent space (16 runs, sealed).** The Latent space does not earn its parameters at its current size. The redistribution arm (no Latent; its parameters spread across the other spaces, same total) beat the as-built arm in all 8 replicates: 4A minus 4B = +0.025401, resolved, and the retention guard fell the same way.
- **Next round's candidate, not yet built.** JD's direction from the Item 4 evidence: a compact Latent of 2,097,152 parameters (double the two hemispheres combined, in place of the current quadruple), with the freed 2,097,152 parameters moved to the Metacognate, holding the total at 15,728,640. The decision is taken when Item 5 completes. It is a direction on record, not a built fact.

## Earlier record (December 2026)

- The Priority 1 commission found the miniature's training machinery sound (backpropagation checked by finite differences, clean action-label alignment, disjoint train/validation splits) and found three defects in how the learner was taught: negative-advantage actions still received a positive imitation weight floored at +0.20; about 92.9% of the output probability sat on the 119 unused output classes (Doom uses 9 of the 128 Genesis outputs); and `--dream-lr 0.0` was silently ignored, falling back to the default learning rate of 0.02.
- Priority 1 also found the training-gate evaluator was not deterministic. Priority 1.5 (Evaluator Isolation) traced that to leftover audio state in hs-doom that survived between evaluations; the experimental branch resets that state and records more state in the digest. See `reports/priority1_5_evaluator_isolation_20261221/`.

## Layout

| Folder | Contents |
|---|---|
| `src/m9/` | M9 milestone: the active tree. Formed 2027-01-01 from the UDEC16-routed `genesis-doom-nightmare` tree; holds the grown configuration, the Weight Storage Layer, the GNCK2/GNCK3G grids, the Timing Handshake training build and the Doom seating tools |
| `src/m8/` | Production M8 source (extended dreams) |
| `src/m8-priority1/` | Experimental Priority 1 branch: zero-LR fix, nine-action masked objective, eligibility masking, flip-rate and KL_9 telemetry |
| `src/m7/`, `src/m6/`, `src/m5/`, `src/m1/` | Earlier milestone sources |
| `src/genesis-doom-nightmare/` | The original Genesis Doom Nightmare source |
| `src/workstation-snapshot/` | Source snapshot kept with the Workstation report folder |
| `weights/` | The three key checkpoints, with `weights/README.md` listing the SHA-256 of every checkpoint in the repository |
| `reports/` | The M8 extended dream report, the Priority 1 commission report, and the Priority 1.5 evaluator isolation report |
| `research-data/genesis-doom-nightmare/` | Workstation research folder: milestone runs and archives, handhold demos, head-to-head, overnight runs, and the M8 extended dream campaign, including journals, episode CSVs, manifests, logs and saved checkpoints |
| `research-data/learner-correctness-audit/` | Data from the Priority 1 learner correctness audit (learning-rate sweeps, finite-difference checks, policy checks) |
| `research-data/priority1-runs/` | Priority 1 runs: zero-LR check, noise floor, four-arm factorial (A to D), incumbent micro-learning-rate sweep |
| `research-data/priority1_5-evaluator-isolation/` | Priority 1.5 evidence: evaluation-order results, first-divergence trace, isolation harness source, zero-LR verification run |

Branches: `main` carries the m9 tree as it stands. The `th-carl-v1` branch carries the Timing Handshake training build (the m9 lineage plus the scheduler implementation); the Resumed Experiment Cycle's sealed runs are built from that branch. The `udec16-adoption` branch is the adoption lineage `main` now carries.

Each source folder builds with `./build.sh` on Linux or `build_win.bat` on Windows. Doom game data (`DOOM.WAD`, `DOOM2.WAD`, `freedoom1.wad`) is not included and must be supplied locally.

## Credits

- Jaydee Wetwork (JD), Wet Wafer Works: research director and executive design
- Elfie: registrar
- G.I.Z.M.O.: technical consultant
- Cortana: implementation and audits
- Built with Grok Bot by SpaceX SI

## Active development tree (2027-01-02)

- `src/m9/` is the actively maintained tree: grown configuration, UDEC16/GNCK2 toolchain, Timing Handshake training build, static gates, and automated test suite.
- The Timing Handshake build used for the current campaign lives on the `th-carl-v1` branch.
- A distributed form of the Timing Handshake (pull-based job batches, row authorities, results sealed on arrival) exists as a design only; no code for it is in this repository yet.
- See `LICENSE` for combined distribution terms (MIT first-party components and GPL-2.0-only vendored `hs-doom`).
