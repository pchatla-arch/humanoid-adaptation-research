# DECIDE final shutdown and recovery status — 2026-12-06

Pod ld95fuhtf8jwrq: stop API returned EXITED and subsequent independent get_pod returned EXITED, around 09:06 UTC, before 09:10 UTC deadline. No restart or deletion.

Chain finished 08:44:35 UTC, exit 0. Runner reported validated 40 cells × 8 paired IDs. Pre-stop file listing shows 40/40 cell NPZ files (for partial screens this is only a file count, not an independently verified CSV row count or trace check). No full final row aggregation or combining performed.

Final data location: pod persistent volume `/workspace/decide-runpod/runs/g1_references_20261206T075505Z_128/` (episodes.csv, manifest.json, plan.json, status.json, SHA256SUMS, raw NPZ traces, launcher.log).  Chain log and exit markers: `/workspace/decide-overnight/`. Analysis files/plots where generated: run path with suffix `_analysis`.

Final text artifacts were retrieved into the execution process before stop, but **the GitHub publishing attempt failed** because commit metadata lacked a base-tree SHA; transient retrieved content was not retained after that invocation. No final CSV, SHA256SUMS or PNG upload is claimed. Persistent pod volume was retained; recovery of post-snapshot outputs requires a separately authorized method, not restarting in this watchdog. The final branch contains this recovery status plus the earlier verified snapshot, not the final data.

Last verified GitHub snapshot: https://github.com/pchatla-arch/humanoid-adaptation-research/tree/f560940ef1c00a068cad58907011cb58fd7cf29a/results/watchdog_20261206/61050-references (112 screen/reference rows at interim). Raw NPZ remained on persistent volume. Both scenario seeds are exploratory, not independent PPO training seeds; A6000 vs A40 confound. Reference shard is same seed; duplicates must not be pooled without pairing and validation.
