# GMAtari Import Record
## Prepared by Elfie, 2026-12-22 evening, at JD's instruction. Staged locally; nothing committed or pushed.

## What was imported

- GMAtari benchmark: Keen-Technologies/atari_benchmark, cloned and verified at commit bb796ec0cc5fb0fe9de9987cb8a26366cc5841dd, which is exactly the pin recorded in PCH Upgrade Packet Amendment 2. License: Apache-2.0. A vendored snapshot of the tree at that commit (28 files, no .git) sits at vendor/gmatari/atari_benchmark, with its SHA-256 tree manifest at vendor/gmatari/ATARI_BENCHMARK-TREE-MANIFEST.sha256.
- ALE: the Arcade Learning Environment (the E is Environment), Farama-Foundation/Arcade-Learning-Environment, cloned at e783261feaa47c719c87caf930b96ff143e2345a into the integration staging area at ~/workspace/carl-research/gmatari-import/ale. It is deliberately NOT vendored into this repository yet: ALE is GPL-licensed, and whether its source enters this repo or stays an external dependency is a decision for the GMAtari planning conversation. The benchmark itself does not vendor ALE; it depends on the Python package ale-py==0.12.1 (requirements.txt, line 1).

## Game verification (JD's question)

JD's position was that the games are included with the ALE that the GMAtari benchmark brings in, so no separate game purchase is needed. Verified in substance, with one precision:

- Neither git repository carries the game ROMs. The ALE source tree ships only a tetris.bin sample ROM.
- The ROMs arrive with the ale-py package itself. The ale-py 0.12.1 wheel (the exact version the benchmark pins) bundles 108 ROM .bin files. All 32 benchmark games were checked by name against the wheel contents: 32 of 32 present, none missing. The wheel is kept as evidence at ~/workspace/carl-research/gmatari-import/wheelcheck/.
- Conclusion: installing the benchmark's pinned dependency brings every game the benchmark needs. No separate purchase, no ROM hunting. Recommendation for the planning conversation: do not commit ROM binaries into this repository; let them arrive with the pinned package, as upstream intends.

## The 32 benchmark games (from atari_bench.py, game_list)

alien, amidar, assault, asterix, bank_heist, battle_zone, beam_rider, berzerk, bowling, breakout, centipede, chopper_command, crazy_climber, defender, demon_attack, gopher, hero, jamesbond, kangaroo, krull, kung_fu_master, ms_pacman, name_this_game, phoenix, qbert, road_runner, robotank, seaquest, space_invaders, time_pilot, up_n_down, yars_revenge.

## Open for the GMAtari planning conversation

- ALE: vendored source (GPL) versus external pinned dependency (the benchmark's own design).
- A2 bridge shape: C11-to-Python compatibility layer versus other routes; pure-C doctrine is the tension, as recorded in Amendment 2.
- Amendment 2 formal adoption word (JD's).
- Commit and push of this vendor staging: awaiting JD's word.
