# DECIDE final shutdown and recovery status — 2026-12-06

Pod mwxat1sfoav4jd: stop API returned EXITED and subsequent independent get_pod returned EXITED, around 09:06 UTC, before 09:10 UTC deadline. No restart or deletion.

Chain finished 08:48:34 UTC, exit 1. Runner reported incomplete diagnostic, no completion marker; do not promote as a completed screen. Pre-stop file listing shows 56/75 cell NPZ files (for partial screens this is only a file count, not an independently verified CSV row count or trace check). No full final row aggregation or combining performed.

Final data location: pod persistent volume `/workspace/decide-runpod/runs/g1_screen_20261206T075235Z_2915/` (episodes.csv, manifest.json, plan.json, status.json, SHA256SUMS, raw NPZ traces, launcher.log). Smoke run: `/workspace/decide-runpod/runs/g1_smoke_20261206T073916Z_152/` (previously validated 30/30). Chain log and exit markers: `/workspace/decide-overnight/`. Analysis files/plots where generated: run path with suffix `_analysis`.

Final text artifacts were retrieved into the execution process before stop, but **the GitHub publishing attempt failed** because commit metadata lacked a base-tree SHA; transient retrieved content was not retained after that invocation. No final CSV, SHA256SUMS or PNG upload is claimed. Persistent pod volume was retained; recovery of post-snapshot outputs requires a separately authorized method, not restarting in this watchdog. The final branch contains this recovery status plus the earlier verified snapshot, not the final data.

Last verified GitHub snapshot: https://github.com/pchatla-arch/humanoid-adaptation-research/tree/0d1eb0eeb3bb5bfcc3138c29263d6e2a5ccd7d8b/results/watchdog_20261206/62050 (192 screen/reference rows at interim). Raw NPZ remained on persistent volume. Both scenario seeds are exploratory, not independent PPO training seeds; A6000 vs A40 confound. Reference shard is same seed; duplicates must not be pooled without pairing and validation.
