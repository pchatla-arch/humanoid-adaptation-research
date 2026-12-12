#!/usr/bin/env bash
# Dedicated, owner-authorized diagnostic only. Run on a NEW, isolated pod.
# No credentials are required: the supervisor retrieves the artifacts via the connected account.
set -Eeuo pipefail
LAUNCH_PIN=83fc2953adb1eec1d575fa62872f437a18771646
ROOT=/workspace/decide-overnight
WORK=/workspace/decide-runpod
mkdir -p "$ROOT"
[[ "$(findmnt -n --target /workspace --output TARGET)" = /workspace ]] || { echo 'No persistent /workspace mount'; exit 2; }
[[ -n "${RUNPOD_POD_ID:-}" ]] || { echo 'Missing pod ID'; exit 2; }
[[ "${DEDICATED_POD_ID:-}" = "$RUNPOD_POD_ID" ]] || { echo 'This pod is not the designated experiment pod'; exit 2; }
[[ ! -e "$ROOT/started" ]] || { echo 'Run already started; preserve outputs'; exit 3; }
date -u +%FT%TZ > "$ROOT/started"
exec > >(tee -a "$ROOT/chain.log") 2>&1
START=$(date +%s)
finish() {
  rc=$?
  printf '%s\n' "$rc" > "$ROOT/exit_code.tmp"
  mv "$ROOT/exit_code.tmp" "$ROOT/exit_code"
  date -u +%FT%TZ > "$ROOT/finished"
  sync
  echo "CHAIN FINISHED: rc=$rc; artifacts retained on /workspace"
}
trap finish EXIT
# The externally scheduled supervisor stops the dedicated pod; this is an independent backup.
# Deadline from creation is supplied by the operator. No indefinite waiting after completion.
deadline=${STOP_EPOCH:?Specify absolute stop deadline}
[[ "$deadline" =~ ^[0-9]+$ ]] && (( deadline>START && deadline-START<=7200 )) || exit 4
(
  now=$(date +%s); remaining=$((deadline-now))
  (( remaining<=0 )) || sleep "$remaining"
  echo "WATCHDOG: stop request $(date -u +%FT%TZ)" >> "$ROOT/watchdog.log"
  timeout 30s runpodctl stop pod "$RUNPOD_POD_ID" >> "$ROOT/watchdog.log" 2>&1 || echo "WATCHDOG: stop failed; external supervisor required" >> "$ROOT/watchdog.log"
) </dev/null >>"$ROOT/watchdog.log" 2>&1 &
disown || true
printf '%s\n' "$deadline" > "$ROOT/stop_epoch"
export DECIDE_ROOT="$WORK" SETUP_ROOT=/workspace PUBLISH=0 EXECUTE=1
curl --fail --silent --show-error --location --retry 2 --max-time 90 "https://raw.githubusercontent.com/pchatla-arch/humanoid-adaptation-research/$LAUNCH_PIN/scripts/run_decide_runpod.sh" -o "$ROOT/launcher.sh"
bash -n "$ROOT/launcher.sh"
# Predeclared exploratory criterion; no new learned policy or confirmatory claims.
cat > "$ROOT/protocol.txt" <<'TXT'
Primary diagnostic: matched motor vs sensor scale (0.70,0.55) plus healthy, fixed intervention bank, declared telemetry, seed 61050, 8 paired episodes per cell. All results exploratory.
First pass the actual CPU smoke: exact identities within validator tolerances, finite dynamics, scheduled correction/derating, bounded slew/offset and trace-level loss agreement.
Screen: report fixed/mode-aware headroom, task loss and terminations against the original command, and the strong causal/classical/robust PPO references. A practical development signal requires a mean capped loss advantage at least 0.01 (m/s)^2 or a paired additional termination avoided, plus meaningful action-ranking swaps; headroom alone is optimistic and does not establish causal allocation or significance. No auto timing sweep, hyperparameter tuning, external dataset or learned critic.
TXT
echo 'PHASE smoke'
MAX_MINUTES=30 SETUP_MINUTES=40 timeout --kill-after=30s 80m bash "$ROOT/launcher.sh" smoke
SMOKE_RUN=$(find "$WORK/runs" -maxdepth 1 -type d -name 'g1_smoke_*' ! -name '*_analysis' | sort | tail -1)
[[ -n "$SMOKE_RUN" && "$(cat "$SMOKE_RUN/launcher_exit_code.txt")" = 0 ]] || { echo 'Smoke incomplete; stop progression'; exit 5; }
printf '%s\n' "$SMOKE_RUN" > "$ROOT/smoke_run"
# Allow a full screen only if sufficient time remains before the billing guard.
left=$(( (deadline-$(date +%s))/60 - 10 ))
if (( left<25 )); then echo 'Smoke complete; not enough budget for screen'; exit 0; fi
limit=$(( left<55 ? left : 55 ))
echo "PHASE screen (limit=$limit min)"
MAX_MINUTES=$limit SETUP_MINUTES=5 APPROVE_SCREEN=1 SMOKE_RUN="$SMOKE_RUN" REVIEW_NOTE="Owner request in chat, 2026-12-05 PT; smoke validated; protocol.txt frozen before physics; exploratory only" timeout --kill-after=30s "$((limit+4))m" bash "$ROOT/launcher.sh" screen
SCREEN_RUN=$(find "$WORK/runs" -maxdepth 1 -type d -name 'g1_screen_*' ! -name '*_analysis' | sort | tail -1)
printf '%s\n' "$SCREEN_RUN" > "$ROOT/screen_run"
echo "SCREEN COMPLETE: $SCREEN_RUN"
