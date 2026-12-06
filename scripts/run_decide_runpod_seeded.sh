#!/usr/bin/env bash
# DECIDE RunPod launch wrapper. No GPU allocation, no automatic billing stop.
set -Eeuo pipefail
STAGE=${1:-smoke}
CODE_PIN=d9ba66390b0c21ca0c5ad05e0b8b2ece5ef5c900
UP_PIN=012c30810c4a5d4d062327b96c2cbea06c0a1410
PG_PIN=9de993826d1a486f18aec4e8d3179e93ff64ed41
MEN_PIN=1b86ece576591213e2b666ebf59508454200ca97
WORK=${DECIDE_ROOT:-/workspace/decide-runpod}
SETUP=${SETUP_ROOT:-/workspace}
REPO=$WORK/research
UP=$WORK/upstream
PUBLISH=${PUBLISH:-0}
EXECUTE=${EXECUTE:-0}
SETUP_MINUTES=${SETUP_MINUTES:-45}
SEED=${DECIDE_EVAL_SEED:-62050}
[[ "$SEED" == 62050 ]] || { echo "This registered replica requires seed 62050"; exit 2; }
case "$STAGE" in
  smoke) LIMIT=${MAX_MINUTES:-30}; EPISODES=2; BATCH=2;;
  screen) LIMIT=${MAX_MINUTES:-60}; EPISODES=8; BATCH=8;;
  timing) LIMIT=${MAX_MINUTES:-90}; EPISODES=8; BATCH=8;;
  -h|--help) echo 'Usage: EXECUTE=1 [PUBLISH=1] bash run_decide_runpod.sh smoke|screen|timing'; echo 'screen/timing also require SMOKE_RUN and APPROVE_SCREEN=1; timing requires SCREEN_RUN and APPROVE_TIMING=1.'; exit 0;;
  *) echo 'Unknown stage; use smoke, screen, or timing.' >&2; exit 2;;
esac
fail() { echo "ERROR: $*" >&2; exit 1; }
for v in "$LIMIT" "$SETUP_MINUTES"; do [[ $v =~ ^[1-9][0-9]*$ ]] || fail 'Time ceilings must be positive integers.'; done
[[ $PUBLISH =~ ^[01]$ && $EXECUTE =~ ^[01]$ ]] || fail 'PUBLISH and EXECUTE must be 0 or 1.'
if [[ $EXECUTE != 1 ]]; then
  echo "Plan only: stage=$STAGE, evaluation_seed=$SEED, episodes/cell=$EPISODES, experiment ceiling=${LIMIT} min, setup ceiling=${SETUP_MINUTES} min, publish=$PUBLISH."
  echo 'No checkout, installation or simulation started. Set EXECUTE=1 to run.'
  exit 0
fi
if [[ $STAGE != smoke ]]; then
  [[ ${APPROVE_SCREEN:-0} == 1 && -n ${SMOKE_RUN:-} ]] || fail 'Review and approve a completed CPU smoke before screen/timing.'
  [[ -s $SMOKE_RUN/status.json && -s $SMOKE_RUN/manifest.json ]] || fail 'Smoke files missing.'
  [[ -n ${REVIEW_NOTE:-} ]] || fail 'Set REVIEW_NOTE to the approved gate/threshold decision reference.'
fi
if [[ $STAGE == timing ]]; then
  [[ ${APPROVE_TIMING:-0} == 1 && -n ${SCREEN_RUN:-} ]] || fail 'Review completed screen and approve timing first.'
  [[ -s $SCREEN_RUN/status.json && -s $SCREEN_RUN/manifest.json ]] || fail 'Screen files missing.'
fi
for cmd in git python3 timeout nvidia-smi; do command -v "$cmd" >/dev/null || fail "Missing $cmd"; done
mkdir -p "$WORK/runs" "$WORK/logs" "$SETUP"
ID="g1_${STAGE}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
RUN=$WORK/runs/$ID
ANALYSIS=${RUN}_analysis
LOG=$WORK/logs/$ID.log
trap 'rc=$?; echo "DECIDE exit=$rc | run=$RUN | log=$LOG"; echo "STOP the pod in RunPod after preserving data. The timeout stops the experiment, not billing."' EXIT
exec > >(tee -a "$LOG") 2>&1
export GIT_TERMINAL_PROMPT=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_DEFAULT_MATMUL_PRECISION=highest
unset JAX_PLATFORMS PYTHONPATH PYTHONHOME LD_LIBRARY_PATH MUJOCO_GL
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk -F. '{if ($1+0<580) bad=1} END{exit (NR==0||bad)}' || fail 'Pinned Warp stack requires NVIDIA driver >=580.'
checkout() {
  local dir=$1 url=$2 pin=$3; shift 3
  if [[ ! -e $dir ]]; then
    mkdir -p "$dir"
    git -C "$dir" init -q
    git -C "$dir" remote add origin "$url"
    timeout 15m git -C "$dir" fetch --depth=1 --filter=blob:none origin "$pin"
    if (( $# )); then git -C "$dir" sparse-checkout set "$@"; fi
    timeout 15m git -C "$dir" checkout --detach "$pin"
  fi
  [[ $(git -C "$dir" rev-parse HEAD) == "$pin" ]] || fail "Wrong checkout: $dir (leave existing files untouched)."
  [[ $(git -C "$dir" remote get-url origin) == "$url" ]] || fail "Unexpected origin: $dir"
  [[ -z $(git -C "$dir" status --porcelain --untracked-files=no) ]] || fail "Tracked changes: $dir"
}
checkout "$REPO" https://github.com/pchatla-arch/humanoid-adaptation-research.git "$CODE_PIN"
checkout "$UP" https://github.com/pchatla-arch/anticipatory-balance.git "$UP_PIN" \
  foresight scripts checkpoints/nominal_s1 checkpoints/finetune_dr_055 checkpoints/memory_dr_055 \
  results/tune_heuristic_dev_cpu_v0 results/wm1_v0
if [[ $PUBLISH == 1 ]]; then
  git -C "$REPO" push --dry-run origin "HEAD:refs/heads/results/runpod/$ID" || fail 'GitHub write preflight failed; configure pod authentication or use PUBLISH=0. No token is requested by this script.'
fi
PG=$SETUP/mujoco_playground
VENV=$PG/rss2025/.venv
if [[ ! -x $VENV/bin/python ]]; then
  FORESIGHT_SETUP_ROOT="$SETUP" timeout --kill-after=30s "${SETUP_MINUTES}m" bash "$UP/scripts/bootstrap_fresh_pod.sh"
fi
[[ $(git -C "$PG" rev-parse HEAD) == "$PG_PIN" ]] || fail 'Playground revision differs. Use a separate SETUP_ROOT for a fresh pinned setup.'
MEN=$PG/rss2025/mujoco_playground/external_deps/mujoco_menagerie
[[ $(git -C "$MEN" rev-parse HEAD) == "$MEN_PIN" ]] || fail 'Menagerie revision differs. Use a separate SETUP_ROOT.'
for checkout_dir in "$PG" "$MEN"; do
  [[ -z $(git -C "$checkout_dir" status --porcelain --untracked-files=no) ]] || fail "Tracked changes in simulator checkout: $checkout_dir"
done
PY=$VENV/bin/python
[[ -x $PY ]] || fail 'Pinned Python missing.'
"$PY" - "$PG/rss2025" <<'PY'
from importlib import metadata
from pathlib import Path
import sys
assert sys.version_info[:2]==(3,12), sys.version
for package,expected in {'jax':'0.12.0.1','jaxlib':'0.12.0.1','brax':'0.14.2','mujoco':'3.16.0','mujoco-mjx':'3.16.0','warp-lang':'1.18.0','matplotlib':'3.11.2'}.items():
    actual=metadata.version(package)
    if actual!=expected: raise SystemExit(f'{package}: {actual} != {expected}; do not silently upgrade')
import jax, mujoco_playground
assert Path(mujoco_playground.__file__).resolve()==(Path(sys.argv[1])/'mujoco_playground/__init__.py').resolve()
print('JAX devices:',jax.devices())
if not any(d.platform=='gpu' for d in jax.devices()): raise SystemExit('JAX GPU unavailable')
PY
cd "$REPO"
"$PY" -m py_compile experiments/g1/*.py
"$PY" tests/test_analysis_fixture.py
if [[ $STAGE != smoke ]]; then
  "$PY" experiments/g1/validate_smoke.py "$SMOKE_RUN"
  "$PY" - "$SMOKE_RUN" "$CODE_PIN" "$UP_PIN" <<'PY'
import hashlib,json,sys
from pathlib import Path
m=json.loads((Path(sys.argv[1])/'manifest.json').read_text())
assert m['research_commit']==sys.argv[2] and m['source_commit']==sys.argv[3], 'smoke source mismatch'
for k,p in [('runner_sha256','experiments/g1/run_gate.py'),('bench_sha256','experiments/g1/gate_bench.py')]:
    assert m[k]==hashlib.sha256(Path(p).read_bytes()).hexdigest(), 'smoke code mismatch'
PY
fi
if [[ $STAGE == timing ]]; then
  "$PY" - "$SCREEN_RUN" "$CODE_PIN" "$UP_PIN" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);m=json.loads((r/'manifest.json').read_text());s=json.loads((r/'status.json').read_text())
assert s['complete'] and m['stage']=='screen' and m['research_commit']==sys.argv[2] and m['source_commit']==sys.argv[3], 'reviewed complete matching screen required'
PY
fi
ARGS=(--seed "$SEED" --upstream "$UP" --out "$RUN" --stage "$STAGE" --impl jax --episodes "$EPISODES" --batch "$BATCH" --max-minutes "$LIMIT")
if [[ $STAGE == smoke ]]; then
  export JAX_PLATFORMS=cpu
  ARGS+=(--allow-cpu)
else
  ARGS+=(--adapted)
fi
"$PY" experiments/g1/run_gate.py "${ARGS[@]}"
RC=0
"$PY" experiments/g1/run_gate.py "${ARGS[@]}" --execute || RC=$?
if [[ $RC == 0 && $STAGE == smoke ]]; then "$PY" experiments/g1/validate_smoke.py "$RUN" || RC=$?; fi
if [[ $RC == 0 ]]; then "$PY" experiments/g1/analyze_gate.py "$RUN" --out "$ANALYSIS" || RC=$?; fi
mkdir -p "$RUN"
printf '%s\n' "$RC" > "$RUN/launcher_exit_code.txt"
printf '%s\n' "$CODE_PIN" > "$RUN/launcher_code_pin.txt"
printf '%s\n' "${REVIEW_NOTE:-initial smoke diagnostic}" > "$RUN/operator_review_note.txt"
printf '%s\n' "$PG_PIN $MEN_PIN" > "$RUN/simulator_pins.txt"
cp "$LOG" "$RUN/launcher.log"
# Store a checksum inventory before any publication. Raw traces stay on the volume.
(cd "$RUN"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
if [[ $PUBLISH == 1 ]]; then
  DEST="results/runpod/$ID"
  WT=$WORK/publish/$ID
  mkdir -p "$WORK/publish"
  git -C "$REPO" worktree add --detach "$WT" "$CODE_PIN"
  mkdir -p "$WT/$DEST"
  cp -a "$RUN" "$WT/$DEST/run"
  [[ ! -d $ANALYSIS ]] || cp -a "$ANALYSIS" "$WT/$DEST/analysis"
  # Avoid GitHub's per-file limit; keep the complete local run if publication fails.
  [[ -z $(find "$WT/$DEST" -type f -size +90M -print -quit) ]] || fail 'Raw artifact exceeds 90 MiB; archive/download from persistent volume instead.'
  git -C "$WT" add -f -- "$DEST"
  git -C "$WT" -c user.name='DECIDE research runner' -c user.email='decide-runner@users.noreply.github.com' commit -m "DECIDE $STAGE $ID (exit $RC)"
  timeout 10m git -C "$WT" push origin "HEAD:refs/heads/results/runpod/$ID"
  LOCAL=$(git -C "$WT" rev-parse HEAD)
  REMOTE=$(git -C "$WT" ls-remote origin "refs/heads/results/runpod/$ID" | awk '{print $1}')
  [[ $LOCAL == "$REMOTE" ]] || fail 'Remote publication not verified.'
  echo "PUBLISHED: https://github.com/pchatla-arch/humanoid-adaptation-research/tree/results/runpod/$ID/$DEST"
fi
echo "RUN=$RUN"
echo "ANALYSIS=$ANALYSIS"
exit "$RC"
