# Project Marine M5 — Evaluation Integrity and Goal Calibration

Clean-room pure-C implementation of Gizmo & E.L.F.I.E.'s M5 Repair Charter on Mjolnir Genesis + Bolt PCHIE + hs-doom (Grok Bot by SpaceX SI / Wet Wafer Works).

## M5 Changes
- **M5.0 Environment Reset Integrity (`src/doom_env.c`):** Clears `gamekeydown[]`, `turnheld`, mouse/joy buttons & axes, pending `D_PostEvent` queue (`eventhead`/`eventtail`), `localcmds`/`netcmds`, and `core->prev_pad` before `G_InitNew()` and warmup. Deterministically seeds `prndindex`/`rndindex` from the reset seed and exposes `gd_doom_state_digest()` to assert 100% initial-state parity across paired evaluations.
- **M5.1 Competency Evaluation Integrity (`src/learner.c`, `src/main.c`):** Removes stale `cached_parent_comp` caching. Evaluates `parent` and `cand` contemporaneously on matched seed sets (`--eval-seeds`, default 4), asserting initial-state digest parity per seed. Preserves `--eps-comp 0.05` default and separates `--eval-mode greedy` vs `--eval-mode stochastic --eval-eps 0.15`.
- **M5.2 WANDER Integrity (`src/wander.c`):** Replaces `turn_only_streak` with windowed spatial progress detection over `W=12` decision steps (requiring net displacement >= 24 map units or new area cell), suppresses stationary fire-flash novelty, and masks HUD/weapon-flash cells in `obs_signature()`. Engine coordinates are used strictly for grading/progress gating and never fed to the policy network.
- **M5.3 Goal System Calibration (`src/goal_layer.c`):** Adds bounded `GOAL_MAINTAIN_RESOURCES` persistence (60 steps) + 120-step cooldown with critical-health (<25) or new-deficit override, fallback exploration during cooldown, and explicit `goals_completed`, `goals_expired`, `goals_abandoned`, and `maintain_res_timeouts` accounting.
- **M5.4 Telemetry & Rollback State Classification (`src/learner.c`, `src/main.c`):**
  - **Rollback-managed training state** (restored byte-for-byte on ROLLBACK/ABORT): model weights (`L->m`) and M3 running baseline (`has_baseline`, `return_baseline`, `return_std`, `return_count`).
  - **Persistent experience state** (intentionally preserved across rollbacks): replay buffer (`L->eps[]`) and exploration RNG (`L->rng`).
  - Separates `ep_comp`, `rolling_ep_comp` (actual gameplay EMA, never blended with `parent_eval_comp`), `parent_eval_comp`, `cand_eval_comp`, and `eval_delta` in `episodes.csv`.
