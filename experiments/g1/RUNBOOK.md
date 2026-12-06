# G1 feasibility runbook — review and approval required

## What is delivered
- `gate_bench.py`: fork of the pinned upstream benchmark, preserving nominal control/measurement semantics while adding leg-only onset-matched sensor scale, scheduled intervention and original-command-preserving derating, richer evaluation traces.
- `run_gate.py`: plan-only by default; explicit --execute; output directory cannot be reused; supervised wall-clock ceiling; manifest with code and checkpoint hashes; no paid pod launch, billing stop or automatic git push.
- `validate_smoke.py`: actual JAX smoke invariants, including healthy sensor-only identity under no adapter, onset/effort alignment, prefix equality, command scaling and correction limits.
- `analyze_gate.py`: complete paired rows and trace-loss validation, per-cell metrics, optimistic in-sample headroom, action-swap penalties and PNG plots.
- `tests/test_analysis_fixture.py`: synthetic analysis test, not a robot run. Analysis script passed locally and was byte-matched to the uploaded blob. Full G1 integration and smoke checks have NOT run here.

## Setup on an existing configured machine

Use your existing MuJoCo Playground/JAX environment; do not reinstall or launch a pod merely to review. A separate clean pinned upstream checkout is required; never detach the active coursework checkout. The pin is the previous ChatGPT research branch commit, not latest main.

```bash
cd /workspace  # or your chosen working directory
git clone --branch research/g1-feasibility-v1 \
  https://github.com/pchatla-arch/humanoid-adaptation-research.git
git clone --no-checkout \
  https://github.com/pchatla-arch/anticipatory-balance.git decide-upstream
git -C decide-upstream checkout --detach 012c30810c4a5d4d062327b96c2cbea06c0a1410
export UPSTREAM="$(pwd)/decide-upstream"
cd humanoid-adaptation-research
# Activate the existing simulator environment as appropriate for your machine.
python -c "import jax; print(jax.devices()); import mujoco"
python -m py_compile experiments/g1/*.py
python tests/test_analysis_fixture.py
```

Check the upstream nominal, fine-tuned/history checkpoints (if requested), frozen heuristic JSON and RSSM weights; if an upstream file is absent, stop and report, do not silently substitute another. Clean tracked source is required. On CPU use JAX backend; on GPU use JAX or Warp only after CPU smoke. Matplotlib and NumPy required for analysis. All runs use 300 control ticks and declared telemetry.

## Stage 0: plan and smoke
First print the plan; this does not simulate or create output.
```bash
RUN=results/g1_smoke_$(date -u +%Y%m%dT%H%M%SZ)
python experiments/g1/run_gate.py --upstream "$UPSTREAM" --out "$RUN" \
  --stage smoke --impl jax --allow-cpu --max-minutes 20
```
After explicit owner approval and Claude review:
```bash
python experiments/g1/run_gate.py --upstream "$UPSTREAM" --out "$RUN" \
  --stage smoke --impl jax --allow-cpu --max-minutes 20 --execute
python experiments/g1/validate_smoke.py "$RUN"
python experiments/g1/analyze_gate.py "$RUN" --out "${RUN}_analysis"
```
30 rollouts: healthy, motor .55, sensor .55; none, zero correction, full correction at onset, half-command derating, full correction 5 ticks late; 2 paired IDs. No GPU needed for the initial CPU check. Time limit is proposed, not measured; if exceeded, preserve partial output, inspect error and reapprove a new unique run. Check nonfinite, constraints and actual onset/prefix alignment; no scientific interpretation before checks pass.

## Stage 1: zero-delay screen
Only after smoke passes and practical margins are frozen by the owner. Core 65 cells / 520 episodes, or 600 with --adapted. Optional .40 stress families require separate plausibility approval; their severities are synthetic. A CPU cap must be chosen from smoke compilation and execution times. Example on an already-running authorized GPU, using JAX:
```bash
RUN=results/g1_screen_$(date -u +%Y%m%dT%H%M%SZ)
python experiments/g1/run_gate.py --upstream "$UPSTREAM" --out "$RUN" \
  --stage screen --impl jax --episodes 8 --batch 8 --adapted \
  --max-minutes 60
# Inspect plan; only after approval reissue same command with --execute.
python experiments/g1/analyze_gate.py "$RUN" --out "${RUN}_analysis"
```
The analysis command requires a completed run. Compare absolute loss/failures vs strongest fixed and causal comparators, including fault-trained/history PPO. Mode-best and episode-wise minima are selected on the same development data and therefore optimistic. Report all cells. A proposed screening loss margin is 0.01 (m/s)^2, paired extra termination as a flag; owner and Claude must freeze thresholds before the run. Offset alone is not physical damage. If no headroom or no material action swaps, stop extension.

## Stage 2: timing
Only if screen supports the problem. Same setup, --stage timing --episodes 8 --batch 8. 205 core cells / 1,640 episodes (1,720 with --adapted), includes repeat zero delay and six causal references per family. Delays 0, 40, 100, 200, 400 ms. Use measured runtime to authorize wall-clock budget; never assume the earlier estimate. No timing effect refutes the timing contribution, not necessarily all adaptation.

## Results contract
Each run: plan.json; manifest.json before physics; episodes.csv updated per batch; compressed trace files with scenario IDs, original/actual velocity and policy command, true evaluation gain and sensor scale, captured physical effort, RLS apparent estimate/covariance/age, packet capture fields, qpos/qvel, pelvis position and termination flags; completion.json and status.json. Inspect worker_error.txt when available. Analyzer writes cells.csv, headroom.json, zero-delay heatmap (full grid only), delay curves (timing only), per-cell trace PNGs. No run overwrites prior artifacts. Preserve failed runs. Do not push binary traces exceeding hosting limits; publish hashed archive references and compact raw rows/manifest after user approval. Runtime process timeout is not a RunPod billing stop: operator must stop any pod explicitly.

## Stage 3: conditional research
If screen and observable decision signal justify, define a causal selector with existing estimator, common training data and paired outcome targets, separate absolute risk from regret, compare against simple baselines. Freeze independent registration, evaluate 32–64+ paired IDs/cell across independent PPO seeds as possible. No registered independent test, critic training, calibration, actual simulation video renderer or conference result is supplied by v1; qpos/qvel traces are prepared for a later validated renderer. Preserve original coursework.

Review channel: [Issue #1](https://github.com/pchatla-arch/humanoid-adaptation-research/issues/1). 
