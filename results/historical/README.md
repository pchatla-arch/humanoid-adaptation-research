# Historical G1 episode data (not DECIDE results)

Copied from pinned upstream commit 485de8008e0ab64a7b75c7b5976cbce8cdd59a83; all declared telemetry and 300 ticks. Seven source CSVs, 1368 episode rows. Raw files preserve original field names. In particular gain_abs_error is a legacy RLS diagnostic, not RSSM accuracy. All reported 'falls' are the upstream termination flag, potentially including nonfinite/other termination; nonfinite is tracked separately. The original task's scalar loss includes post-termination penalty. Each cell contains 8 scenarios; development and old test are separate. Adapted PPO checkpoints differ. No inference that historical results validate DECIDE.

| File | Source | Git blob | Rows |
|---|---|---|---:|
| [bench_dev_cpu_v1_frozen](raw/bench_dev_cpu_v1_frozen.csv) | [source](https://github.com/pchatla-arch/anticipatory-balance/blob/485de8008e0ab64a7b75c7b5976cbce8cdd59a83/results/bench_dev_cpu_v1_frozen/declared/episodes.csv) | a5f06b30fd10775e2a73b1d2f00281f06710e6db | 288 |
| [bench_dev_wm_v0](raw/bench_dev_wm_v0.csv) | [source](https://github.com/pchatla-arch/anticipatory-balance/blob/485de8008e0ab64a7b75c7b5976cbce8cdd59a83/results/bench_dev_wm_v0/declared/episodes.csv) | 4f169b167d0644dbfa09ad3fd6c718f6480b1dff | 144 |
| [bench_dev_wm_cautious_v0](raw/bench_dev_wm_cautious_v0.csv) | [source](https://github.com/pchatla-arch/anticipatory-balance/blob/485de8008e0ab64a7b75c7b5976cbce8cdd59a83/results/bench_dev_wm_cautious_v0/declared/episodes.csv) | 4cffe927fba01a3f06fd64e08fa69ad279ddf1a9 | 24 |
| [bench_test_cpu_v1_frozen](raw/bench_test_cpu_v1_frozen.csv) | [source](https://github.com/pchatla-arch/anticipatory-balance/blob/485de8008e0ab64a7b75c7b5976cbce8cdd59a83/results/bench_test_cpu_v1_frozen/declared/episodes.csv) | 22edd2e10739d2ebdb31f31028513cdc4822c636 | 128 |
| [bench_test_wm_v0](raw/bench_test_wm_v0.csv) | [source](https://github.com/pchatla-arch/anticipatory-balance/blob/485de8008e0ab64a7b75c7b5976cbce8cdd59a83/results/bench_test_wm_v0/declared/episodes.csv) | d921243904769ed57f5a1fd324a1177186ce7406 | 64 |
| [bench_dev_finetuned_v0](raw/bench_dev_finetuned_v0.csv) | [source](https://github.com/pchatla-arch/anticipatory-balance/blob/485de8008e0ab64a7b75c7b5976cbce8cdd59a83/results/bench_dev_finetuned_v0/declared/episodes.csv) | 406acf9024cb26cd7d2f152101deafa2ae870a93 | 288 |
| [bench_dev_memory_v0](raw/bench_dev_memory_v0.csv) | [source](https://github.com/pchatla-arch/anticipatory-balance/blob/485de8008e0ab64a7b75c7b5976cbce8cdd59a83/results/bench_dev_memory_v0/declared/episodes.csv) | 163b2f482b52d1e66f870ea4f9a0ccbf64fd735c | 432 |

[summary.csv](summary.csv) aggregates each source/family/method separately. See [rendered evidence](../../docs/architecture/SYSTEM_DESIGN.md). No raw traces or videos have been copied in this import.
