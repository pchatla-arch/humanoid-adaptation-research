#!/usr/bin/env bash
set -Eeuo pipefail
CODE_PIN=${DECIDE_SHARD_PIN:?Use registered commit}
UP_PIN=012c30810c4a5d4d062327b96c2cbea06c0a1410
PG_PIN=9de993826d1a486f18aec4e8d3179e93ff64ed41
MEN_PIN=1b86ece576591213e2b666ebf59508454200ca97
ROOT=/workspace/decide-overnight
WORK=/workspace/decide-runpod
SETUP=/workspace
REPO=$WORK/research
UP=$WORK/upstream
STAGE=references
SETUP_MINUTES=35
PUBLISH=0
fail() { echo "ERROR: $*" >&2; exit 1; }
[[ "$(findmnt -n --target /workspace --output TARGET)" = /workspace ]] || fail "Persistent mount required"
[[ -n "${RUNPOD_POD_ID:-}" && "$RUNPOD_POD_ID" = "${DEDICATED_POD_ID:-}" ]] || fail "Dedicated pod ID mismatch"
deadline=${STOP_EPOCH:?Absolute stop epoch required}
now=$(date +%s)
[[ "$deadline" =~ ^[0-9]+$ ]] && (( deadline>now && deadline-now<=5400 )) || fail "Invalid deadline"
mkdir -p "$ROOT"
[[ ! -e "$ROOT/started" ]] || fail "Attempt already started"
date -u +%FT%TZ > "$ROOT/started"
printf '%s\n' "$deadline" > "$ROOT/stop_epoch"
(
  remaining=$((deadline-$(date +%s)))
  (( remaining<=0 )) || sleep "$remaining"
  echo "WATCHDOG: stop request $(date -u +%FT%TZ)"
  timeout 30s runpodctl stop pod "$RUNPOD_POD_ID" || echo "WATCHDOG stop failed; external supervisor required"
) </dev/null >> "$ROOT/watchdog.log" 2>&1 &
disown || true
exec > >(tee -a "$ROOT/chain.log") 2>&1
trap 'rc=$?; echo "$rc" > "$ROOT/exit_code"; date -u +%FT%TZ > "$ROOT/finished"; sync; echo "CHAIN FINISHED: rc=$rc"' EXIT

for cmd in git python3 timeout nvidia-smi; do command -v "$cmd" >/dev/null || fail "Missing $cmd"; done
mkdir -p "$WORK/runs" "$WORK/logs" "$SETUP"
ID="g1_${STAGE}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
RUN=$WORK/runs/$ID
ANALYSIS=${RUN}_analysis
LOG=$WORK/logs/$ID.log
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
"$PY" -m py_compile experiments/g1/run_reference_shard.py
"$PY" tests/test_analysis_fixture.py
left=$(( (deadline-$(date +%s))/60 - 8 ))
(( left>=15 )) || fail "Insufficient time before cutoff"
limit=$(( left<48 ? left : 48 ))
ARGS=(--upstream "$UP" --out "$RUN" --stage screen --impl jax --episodes 8 --batch 8 --adapted --seed 61050 --max-minutes "$limit")
"$PY" experiments/g1/run_reference_shard.py "${ARGS[@]}"
printf '%s\n' "$RUN" > "$ROOT/screen_run"
RC=0
"$PY" experiments/g1/run_reference_shard.py "${ARGS[@]}" --execute || RC=$?
if [[ "$RC" = 0 ]]; then
  "$PY" experiments/g1/analyze_gate.py "$RUN" --out "$ANALYSIS" || RC=$?
fi
mkdir -p "$RUN"
printf '%s\n' "$RC" > "$RUN/launcher_exit_code.txt"
printf '%s\n' "$CODE_PIN" > "$RUN/launcher_code_pin.txt"
printf '%s\n' "$PG_PIN $MEN_PIN" > "$RUN/simulator_pins.txt"
cp "$ROOT/chain.log" "$RUN/launcher.log"
(cd "$RUN"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "RUN=$RUN"
echo "ANALYSIS=$ANALYSIS"
exit "$RC"
