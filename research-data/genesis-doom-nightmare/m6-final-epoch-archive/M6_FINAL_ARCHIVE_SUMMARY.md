# M6 final epoch archive

Archived Saturday, December 19, 2026, about 9:18 PM ET, on TheWorkstation, ahead of the fresh-weights M7 Genesis overnight campaign.

## How M6 ended

- Both M6 lanes ran on DOOM.WAD, skill 1, arm m4 + wander w4, 4200-tic (2-minute) episodes and 1050-tic dream evaluations, launched at 6:01:25 PM ET with a 512-episode cap.
- M6 Learning (PID 14408, runs_m6_2min_learning, all M6 sensory and shaping flags ON, 8 threads, visible window) was stopped by exact PID at 9:17:03 PM ET, shortly after episode 80 finished and its dream result, journal line and weights were written (9:16:50 PM ET). Episode 80 ended in ROLLBACK, so the saved weights are unchanged from the last accepted dream (episode 47).
- M6 Control (PID 24796, runs_m6_2min_control_nolearn, M6 flags OFF, --no-learn --headless, 4 threads) was stopped by exact PID at the same time, 9:17:03 PM ET, after episode 465 was written (9:16:46 PM ET).
- No M1-M6 binary, run folder, log or weight file was modified, moved or deleted. Everything in this folder is a copy, checked against the originals by SHA-256.

## Final results

| Lane | Episodes | KEEP / ROLLBACK | Mean ep_comp | Final ep_comp | Final rolling_ep_comp | Kills | Deaths | Survival rate | Total tics |
|---|---|---|---|---|---|---|---|---|---|
| M6 Learning (runs_m6_2min_learning) | 80 | 11 / 69 | 62.99 | 52.87 | 64.75 | 11 | 7 | 91.25% | 330,650 |
| M6 Control (runs_m6_2min_control_nolearn) | 465 | n/a (no learning, 465 SKIP) | 61.21 | 48.86 | 50.81 | 52 | 24 | 94.84% | 1,937,574 |

Additional notes:
- Learning, first 15 episodes: mean ep_comp 65.95. Episodes 16-80: mean ep_comp 62.31. Last 25 episodes: mean ep_comp 64.76.
- Control, first 15 episodes: mean ep_comp 60.80. Last 25 episodes: mean ep_comp 59.65.
- Dream-evaluation digest mismatches reported: 0 in both lanes.
- Learning mean unique areas per episode 29.64; control 28.49.
- The two lanes did not share the same sensory configuration: the learning manifest records m6_flags 0x7f (all sensory and shaping flags ON), while the control manifest records m6_flags 0x00 (all M6 flags OFF). Their ep_comp values are the same common metric, but the lanes are not a matched-configuration pair.
- The control lane ran headless and therefore completed far more episodes in the same wall-clock time.
- "Final" values are from each lane's last completed episode. Mean ep_comp is the plain average over all completed episodes.

## Preserved M6 weights

| Weight file | Bytes | File SHA-256 | Weight digest recorded in episodes.csv |
|---|---|---|---|
| runs_m6_2min_learning\genesis-doom-weights.gnck | 2,382,945 | 0601B1D3DEE0FC6E3ABE6A7BE6639836C4AEBD1398B86B7AF3AF7BF3B06B222D | d2adfd73e5ca1e8953f74105a1df5c313cd6b6cfac55bf116654f05a730bafa8 |

The checkpoint stays in its original run folder, untouched. The control lane does not save weights; its logged weight digest stayed at the initial 938b2bdd... throughout. The M6 binary hs_doom_genesis_m6.exe has SHA-256 6C4DB7C0A324252937202B5E96B76E009E3E7785117D8AB66E9EEE44738A89DD.

Under the new standing rule, these M6 weights are archived history only. They are not carried forward into the primary M7 Genesis baseline; they remain available for explicitly designated transfer-learning experiments.

## Contents of this folder

- M6_FINAL_ARCHIVE_SUMMARY.md: this summary.
- M6_WEIGHTS_MANIFEST.txt: SHA-256, size and path of the M6 weights, binaries, original logs and archived copies.
- learning\: copies of episodes.csv, manifest.json, genesis-doom-journal.txt, m6_learning_launch.log and m6_learning_launch.err from the M6 learning lane.
- control\: copies of episodes.csv, manifest.json, genesis-doom-journal.txt, m6_control_launch.log and m6_control_launch.err from the M6 control lane.
