#!/usr/bin/env bash
# Full protocol run: trains every (mode, regime, train seed), then picks tau and checkpoints,
# evaluates on the test grid, aggregates, and draws every figure.
#
#   bash scripts/run_protocol.sh        # from the repo root in WSL, venv active, inside tmux
#
# Safe to rerun after a crash or Ctrl+C: finished runs are skipped, an unfinished run is moved
# to runs/_aborted/ and restarted, finished evaluation files are kept.
#
# Environment:
#   PROTOCOL     protocol file (configs/protocol.toml)
#   PARALLEL     training runs at once (2; each takes ~2.3 GB of RAM)
#   WORKERS      evaluation processes (8)
#   ALLOW_DIRTY  set to 1 to run with uncommitted changes
#
# Output:
#   runs/<hash>/<mode>_<regime>_s<seed>/   config.json, progress.csv, monitor.csv, TensorBoard events,
#                                          checkpoints/, final.zip
#   runs/<hash>/launcher/                  status.log, resources.log, jobs/*.log (PPO tables),
#                                          stage logs, environment, pip freeze, protocol copy
#   results/<hash>/                        selection.json, tune/, episodes/, summary.csv, paired.csv,
#                                          reference.csv, logs/ (dashboard), figures/, report.md
set -euo pipefail
cd "$(dirname "$0")/.."

PROTOCOL=${PROTOCOL:-configs/protocol.toml}
PARALLEL=${PARALLEL:-2}
WORKERS=${WORKERS:-8}

if [[ -n "$(git status --porcelain --untracked-files=no)" && "${ALLOW_DIRTY:-0}" != 1 ]]; then
  echo "Uncommitted changes. Commit or stash them so every run records a clean commit, or set ALLOW_DIRTY=1:" >&2
  git status --short --untracked-files=no >&2
  exit 1
fi

HASH=$(python -c "import sys; from backend.training.protocol import load_protocol; print(load_protocol(sys.argv[1]).short_hash)" "$PROTOCOL")
RUNS=runs/$HASH
LOGS=$RUNS/launcher
mkdir -p "$LOGS/jobs"
export PROTOCOL RUNS LOGS

log() { echo "$(date '+%F %T')  $*" | tee -a "$LOGS/status.log"; }

train_one() {
  local mode=$1 regime=$2 seed=$3
  local name=${mode}_${regime}_s${seed}
  local dir=$RUNS/$name
  if [[ -f $dir/final.zip ]]; then
    log "skip   $name (finished)"
    return 0
  fi
  if [[ -d $dir ]]; then
    local aborted=runs/_aborted/${RUNS#runs/}/${name}_$(date +%Y%m%d_%H%M%S)
    mkdir -p "$(dirname "$aborted")"
    mv "$dir" "$aborted"
    if [[ -f $LOGS/jobs/$name.log ]]; then mv "$LOGS/jobs/$name.log" "$aborted/stdout.log"; fi
    log "moved  unfinished $name to $aborted"
  fi
  log "start  $name"
  local started=$SECONDS
  if python -m backend.training.train --protocol "$PROTOCOL" --mode "$mode" --regime "$regime" \
    --train-seed "$seed" --runs runs > "$LOGS/jobs/$name.log" 2>&1; then
    log "done   $name in $(( (SECONDS - started) / 60 )) min"
  else
    log "FAILED $name (exit $?), see $LOGS/jobs/$name.log"
    return 1
  fi
}
export -f log train_one

# Medium first, so the regime the pilot covered finishes early; full before blind, longest first.
jobs_in_order() {
  python - "$PROTOCOL" <<'EOF'
import sys
from backend.training.protocol import load_protocol

protocol = load_protocol(sys.argv[1])
priority = {"medium": 0, "high": 1, "low": 2}
for regime in sorted(protocol.regime_names, key=lambda name: priority.get(name, len(priority))):
    for mode in ("full", "blind"):
        for seed in protocol.seeds.train:
            print(mode, regime, seed)
EOF
}

record_environment() {
  local stamp
  stamp=$(date +%Y%m%d_%H%M%S)
  {
    echo "started   $(date -Is)"
    echo "protocol  $PROTOCOL  sha256 $(sha256sum "$PROTOCOL" | cut -d' ' -f1)"
    echo "commit    $(git rev-parse HEAD)  branch $(git rev-parse --abbrev-ref HEAD)"
    echo "host      $(hostname)  cpus $(nproc)  parallel $PARALLEL  workers $WORKERS"
    python --version
    free -m
    git status --short
  } > "$LOGS/environment_$stamp.txt"
  pip freeze > "$LOGS/pip_freeze_$stamp.txt"
  cp "$PROTOCOL" "$LOGS/protocol.toml"
}

watch_resources() {
  while true; do
    { date '+%F %T'; uptime; free -m | sed -n 2p; df -h . | tail -1; echo; } >> "$LOGS/resources.log"
    sleep 300
  done
}

stage() {
  local name=$1
  shift
  log "stage  $name"
  "$@" 2>&1 | tee "$LOGS/$name.log"
}

record_environment
watch_resources &
WATCHER=$!
trap 'kill $WATCHER 2>/dev/null' EXIT

log "protocol $HASH: training $(jobs_in_order | wc -l) runs, $PARALLEL at a time"
if ! jobs_in_order | xargs -P "$PARALLEL" -L 1 bash -c 'train_one "$@"' _; then
  log "training incomplete: fix the FAILED runs above, then rerun this script"
  exit 1
fi

stage selection python -m backend.evaluation.selection --protocol "$PROTOCOL" --workers "$WORKERS"
stage evaluate python -m backend.evaluation.evaluate --protocol "$PROTOCOL" --workers "$WORKERS" --save-logs
stage aggregate python -m backend.evaluation.aggregate --protocol "$PROTOCOL"
stage figures python -m backend.evaluation.figures --protocol "$PROTOCOL"
log "finished: results/$HASH/report.md"
