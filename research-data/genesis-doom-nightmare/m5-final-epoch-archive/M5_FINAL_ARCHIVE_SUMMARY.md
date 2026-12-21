# M5 final epoch archive

Archived Saturday, December 19, 2026, about 6:01 PM ET, on TheWorkstation, ahead of the switch to M6.

## How M5 ended

- All M5 runs used freedoom1.wad, skill 1, arm m4 + wander w4.
- The M5 learning run (PID 25052, runs_m5_2min_learning_part3, 2-minute episodes) was stopped by exact PID at 6:00:32 PM ET, right after episode 57 finished and its dream result, journal line and weights were written (6:00:20-6:00:21 PM ET). Episode 57 ended in ROLLBACK, so the saved weights are unchanged from the last accepted dream.
- The M5 control run (PID 19172, runs_m5_2min_control_part3) had already exited before this transition began. Its last episode (330) was written at 5:05:35 PM ET. It was not stopped by this transition.
- No M5 binary, run folder, log or weight file was modified, moved or deleted. The logs in this folder are copies, checked against the originals by SHA-256.

## Per-segment results

| Segment | Episodes | KEEP / ROLLBACK | Mean ep_comp | Final ep_comp | Final rolling_ep_comp | Kills | Deaths |
|---|---|---|---|---|---|---|---|
| runs_m5_learning (1-min episodes, 2100 tics) | 44 | 42 / 2 | 27.24 | 19.91 | 24.63 | 0 | 0 |
| runs_m5_control_nolearn (1-min) | 128 | n/a (no learning) | 37.40 | 39.93 | 39.68 | 9 | 0 |
| runs_m5_2min_learning (part 1) | 27 | 27 / 0 | 64.82 | 61.99 | 67.14 | 9 | 1 |
| runs_m5_2min_learning_part2 | 5 | 5 / 0 | 68.76 | 60.07 | 67.19 | 2 | 1 |
| runs_m5_2min_learning_part3 | 57 | 36 / 21 | 68.52 | 70.49 | 66.57 | 15 | 4 |
| runs_m5_2min_control_nolearn (part 1) | 128 | n/a (no learning) | 58.27 | 58.29 | 54.93 | 18 | 6 |
| runs_m5_2min_control_part2 | 54 | n/a (no learning) | 57.38 | 60.53 | 59.63 | 7 | 0 |
| runs_m5_2min_control_part3 | 330 | n/a (no learning) | 57.18 | 57.92 | 63.40 | 41 | 13 |

## Cumulative totals

| Phase | Episodes | KEEP / ROLLBACK | Mean ep_comp | Final ep_comp | Final rolling_ep_comp | Kills | Deaths |
|---|---|---|---|---|---|---|---|
| 1-min phase, learning | 44 | 42 / 2 | 27.24 | 19.91 | 24.63 | 0 | 0 |
| 1-min phase, control (no learning) | 128 | n/a (no learning) | 37.40 | 39.93 | 39.68 | 9 | 0 |
| 2-min phase, learning (parts 1-3) | 89 | 68 / 21 | 67.41 | 70.49 | 66.57 | 26 | 6 |
| 2-min phase, control (parts 1-3) | 512 | n/a (no learning) | 57.47 | 57.92 | 63.40 | 66 | 19 |

Notes:
- Each part restarted its own episode numbering at 1, so cumulative counts are the sum of the parts. The 2-min learning parts carried weights forward with --load-weights from the previous part.
- "Final" values are from the last episode of the last part. Mean ep_comp is the plain average over all episodes in the phase.
- Control lanes run with learning off, so every dream is logged as SKIP (no-learn twin) and there are no KEEP or ROLLBACK decisions.
- 1-minute and 2-minute episodes are different lengths, so ep_comp values across the two phases are not directly comparable.

## Preserved M5 weights

| Weight file | Bytes | SHA-256 |
|---|---|---|
| runs_m5_learning\genesis-doom-weights.gnck | 2382913 | 1880AB407A4C5349129916BDE9233593657E8FA967AC81F20C6142A18BE374B0 |
| runs_m5_2min_learning\genesis-doom-weights.gnck | 2382913 | 42F0BC98E015B45DD0C4E5AEDADD85F4D9FA7462C51482DD19CBFF385E250C93 |
| runs_m5_2min_learning_part2\genesis-doom-weights.gnck | 2382913 | AB66A073020867ECD4FC994D8968D5A5D915766C1593082EAD11CA669B038798 |
| runs_m5_2min_learning_part3\genesis-doom-weights.gnck | 2382913 | 087C78B3299820D4BD06FE597AF7DD113DF7E3A7B3C0BD5A78DC365AB263B143 |

The control lanes do not save weights. Full hashes of every file, including the archived copies, are in M5_WEIGHTS_MANIFEST.txt.

## Contents of this folder

- M5_FINAL_ARCHIVE_SUMMARY.md: this summary.
- M5_WEIGHTS_MANIFEST.txt: SHA-256, size and path of all preserved weights, M5 binaries, original logs and archived copies.
- One subfolder per M5 run folder, holding copies of episodes.csv, genesis-doom-journal.txt and launch.log / launch.err where they exist.
