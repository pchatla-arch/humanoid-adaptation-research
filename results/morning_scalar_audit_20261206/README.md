# DECIDE — consolidated morning evidence, 2026-12-06 PT

**Decision: HOLD learned decision critic; the first complete five-family action grid does not meet the registered practical headroom threshold.** No additional training or simulations authorized or executed in this review. This supplements the [08:36 morning row audit](https://github.com/pchatla-arch/humanoid-adaptation-research/issues/1#issuecomment-7460917401) with additional independent metadata checks, reference comparisons, verified scalar exports and billed cost. The original coursework is unchanged. The issue/PR description status predates the subsequently registered overnight owner authorization.

## Execution and cost

All three dedicated pods independently queried and EXITED, prior shutdown at approximately 09:06 UTC (01:06 PT), deadline 09:10 UTC. No other pods modified. Actual RunPod hourly pod ledger, queried morning Dec 6 (UTC window 07:00–17:00, latest returned records through the 15:00–16:00 bucket):

| Pod | GPU | Disk | Total |
|---|---:|---:|---:|
| u6lrn7uhr1avs6 | 1.283666 | .096991 | 1.380657 |
| mwxat1sfoav4jd | .866897 | .092824 | .959721 |
| ld95fuhtf8jwrq | .826640 | .088657 | .915297 |
| Total USD | 2.977203 | .278472 | 3.255675 |

No further GPU billing in returned buckets after 09:00–10:00 UTC; stopped storage continues incurring cost. These are actual reported amounts, not final invoice; compute prior estimate ~$2.96. Each pod retains 40 GB persistent /workspace; ledger reports 50 GB billed disk space. **Do not terminate** before safe recovery.

| Scope | Raw published | Final runner / recovery status |
|---|---:|---|
| 61050 A6000 | 328 rows/41 cells | 52/75 NPZ files observed; exit 1, incomplete |
| 62050 A40 | 192/24 | 56/75 NPZ files observed; exit 1, incomplete |
| 61050 A6000 same-seed reference shard | 112/14 | 40/40 cells, runner reports 320 rows, exit 0 |

Both smoke stages passed 30/30 (60 total). Final CSV/JSON/log/checksum retrieval occurred before stop but upload failed due to base-tree SHA; transient content not retained. Final raw trace replay and checksum readback not possible now. Recovery records: [61050](https://github.com/pchatla-arch/humanoid-adaptation-research/blob/4374a9bf7fe2a292a4744711ad0ff2b768c80ddb/results/final_20261206/61050/RECOVERY_STATUS.md), [62050](https://github.com/pchatla-arch/humanoid-adaptation-research/blob/131c2f227516fe7a9b8765529f82087f5ab40ede/results/final_20261206/62050/RECOVERY_STATUS.md), [shard](https://github.com/pchatla-arch/humanoid-adaptation-research/blob/966036ae321e605d5300aad9e223e0162942c281/results/final_20261206/61050-references/RECOVERY_STATUS.md). No new final data claimed, no restart or allocation. CPU-only data retrieval requires separate owner authorization.

## Primary diagnostic

Raw CSV sources: [61050](https://github.com/pchatla-arch/humanoid-adaptation-research/tree/595eb7d7a3cc22fcbdfdacf391a06758ad77e150/results/watchdog_20261206/61050), [62050](https://github.com/pchatla-arch/humanoid-adaptation-research/tree/0d1eb0eeb3bb5bfcc3138c29263d6e2a5ccd7d8b/results/watchdog_20261206/62050), [shard](https://github.com/pchatla-arch/humanoid-adaptation-research/tree/f560940ef1c00a068cad58907011cb58fd7cf29a/results/watchdog_20261206/61050-references). All 632 available rows in 79 observed cells: 8/8 registered IDs, matching paired onset/return/command, family gain/sensor scale, policy, scheduled-action and telemetry labels, finite loss in [0,4], termination consistency and recorded correction/slew limits (0.2 rad, 2 rad/s within numerical tolerance); zero invalid rows, duplicates, pre-fault failures or nonfinite flags. Score is original planar commanded motion, terminated ticks charged 4. No independent NPZ replay. Primary/shard matching manifest except expected protocol/runner/commit/cap/cell list, no overlapping cell keys in captured snapshots. Provisional matching metadata union 440 rows/55 cells; not trace-validated full merge. Seeds share frozen policy checkpoint hashes and differ in GPU model (A6000 vs A40). Not independent PPO training or confirmatory seeds.

All 35 scheduled-action cells (280 episodes) in 61050 are available. Equal weighting over five families, in-sample onset-privileged action selection:
| Family | Fixed 75% loss | Best scheduled action | Minimum loss | Paired headroom |
|---|---:|---|---:|---:|
| Healthy | .026731 | 0% | .026358 | .000373 |
| Motor .70 | .030570 | 75% | .030570 | 0 |
| Sensor .70 | .025784 | 50% | .025024 | .000760 |
| Motor .55 | .037763 | 75% | .037763 | 0 |
| Sensor .55 | .029781 | 25% | .025336 | .004445 |
| Mean | .030126 | Mode known | .029010 | .001116 |

All 75% and family-best cells 0/8 terminations. Best fixed rule gives 3.70% optimistic family-specific selection headroom; no family crosses .01 absolute registered threshold or stricter .02 / two-extra-terminations criterion proposed by Claude. Physical .55 no correction: 8/8 terminations, loss 2.435738; 75% 0/8 .037763. Physical .55 optimum applied to matched sensor .55 vs no correction yields +.003452 loss, 0/8 both. Sensor .70 analogous difference -.000616, 0/8 both. Sensor harmful offset can be material (.095505 rad with 75% at sensor .55) without crossing task-loss/fall threshold. Seed 62050 .55 no correction 8/8, loss 2.393195; 50% correction 0/8, .040632. Remaining seed-62050 full grid not published; no claim full replication, timing, causal selection or conference novelty.

Provisional same-seed, paired PPO comparisons from separate reference shard: motor .55 fixed .037763 vs fine-tuned PPO .039606 and history PPO .066973 (all 0/8). Gain vs strongest PPO only .001843, not practical margin. Healthy causal RLS .026314, minimax .026365, cautious .026360 vs fixed .026731. Sensor .55 minimax .025421 vs fixed .029781, both 0/8; complete causal reference set inaccessible. No generalized headroom claim. See [paired cell table](decide_cells.csv), [audit JSON](decide_snapshot_audit.json), [action-grid plot](decide_action_grid.svg).

## Separate coursework confirmatory dataset

Three evaluation CSVs have identical Git blob hashes across [artifact evaluation](https://github.com/pchatla-arch/humanoid-adaptation-research/tree/fce090328e245861f6c7a49066c0c28e9dc7cfe4/artifacts/claude-evaluation), [Claude branch](https://github.com/pchatla-arch/anticipatory-balance/tree/61f51d1ec673477ec0c1db3fa5c9da7f85bce988/results/gpu_confirm_n64_20261206T065439Z) and [results branch](https://github.com/pchatla-arch/anticipatory-balance/tree/11312cbb5007c7c22cb3e7165b0ec88747582405/results/gpu_confirm_n64_20261206T065439Z). Re-derived 10,368 episodes, 162 complete 64-ID cells: nominal declared 4032/63, nominal exact 4032/63, fine-tuned declared 2304/36. No duplicate/pairing/finite/termination/bound violations from CSV. Different telemetry and checkpoints analyzed separately.

Severe gain .55 nominal declared: no adapter 64/64 terminations, 2.646735 loss; oracle 0/64 .036230; RLS inverse 0/64 .041626; heuristic 54/64 2.167077; WM inverse 50/64 1.702076; WM rollout 0/64 .054582; WM cautious 0/64 .044651. Cautious minus RLS = +.003026 loss, -.071710 rad mean harmful offset; substantial improvement over gate, not superiority over RLS. Stale telemetry cautious minus RLS = +.095516 loss; important limitation. Nominal exact severe: RLS .036970, cautious .035516, oracle .036715, each 0/64; separate cohort. Fine-tuned declared severe no adapter .051236 (0/64), RLS .038603 (0/64). These are coursework results, not DECIDE validation.

## Raw training and scalar artifacts

Pinned capture inventories 139 s2 + 89 s3 + 100 evaluation entries = 328, all paths and byte sizes match GitHub trees, SHA-256 fields present; checkpoint binary payloads not restored or independently rehashed. Raw JAX/Brax TensorBoard event streams seven (four s2, three s3) with manifests and train logs. PyTorch learned estimator models and RSSM weights are separate from PPO.

- [s2](https://github.com/pchatla-arch/humanoid-adaptation-research/tree/cd1cc2d3b780aed0b294b2a3a624048ffa505b51/artifacts/claude-s2): committed Orbax 21,790,720-step .85, .70, .55 fine-tune checkpoints; partial memory .85 at 5,406,720 / 100M steps, intermediate .55 at 19,496,960 also retained.
- [s3](https://github.com/pchatla-arch/humanoid-adaptation-research/tree/bb36fc530418ad4d9d13b0153f8ec8f0fa4b2727/artifacts/claude-s3): committed 21,790,720-step .85, .70; .55 partial 2,293,760 / 20M.
- [evaluation](https://github.com/pchatla-arch/humanoid-adaptation-research/tree/fce090328e245861f6c7a49066c0c28e9dc7cfe4/artifacts/claude-evaluation): nominal s1/s2 at 202,342,400; fine-tune .55 at 21,790,720; history .55 at 102,727,680. Estimator GRU/MLP/Transformer .pt files and figures; RSSM model.pt/weights.npz and metrics/manifests, evaluation CSV/config/registration/summary. Snapshot time 07:36–07:40 UTC, not final overnight capture. No additional final s3 .55 or s2 memory checkpoint verified.
- NEW: independent scalar export from five completed stage logs, all 7,435 TFRecord records passed length/payload CRC32C; 7,430 scalar values including 100 eval episode reward points. Matched event blob IDs and sizes and 20M manifest / 21,790,720 commit markers. [Scalar CSV](scalars.csv), [audit](scalar_audit.json), [actual reward plot](ppo_eval_reward.svg). No partial stages included, no claim of independent checkpoint restore or reward as matched controller evaluation. The reward curves are stage-local.

## Next decision

Recover raw files without repeating simulation, independently verify trace original-command losses and same-seed duplicates, consolidate full available reference grid with second scenario seed. If small headroom persists close core DECIDE hypothesis as negative; do not train critic or tune new scenarios to rescue it. Keep coursework strong classical compensation/false-offset reduction/stale-telemetry limitations; render honest results for Dec 7 deadline. Separate research branch; no merge or modification of original coursework.
