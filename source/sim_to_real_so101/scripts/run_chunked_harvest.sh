#!/usr/bin/env bash
# run_chunked_harvest.sh
#
# Runs one or more cup-position harvest sweeps back-to-back, unattended.
# Lets you pick, per invocation:
#   (a) which cup position(s) to run (--cups), and
#   (b) a starting spot index (--spot-start) — e.g. to resume past a
#       crash/hang without re-harvesting spots that already succeeded.
#
# Two safety nets, same as before:
#   1. Per-episode checkpointing in create_new_episodes_with_cylinder_
#      coords.py (--checkpoint_every) — a crash or hang mid-run only costs
#      episodes since the last checkpoint, not the whole sweep.
#   2. `timeout` wraps each run as a last-resort net against a silent hang
#      (process alive, stuck forever, no further output).
#
# Usage:
#   cd ~/so101-sim-project/source/sim_to_real_so101/scripts
#   chmod +x run_chunked_harvest.sh
#
#   # Fresh full sweep of all three cups (deletes+recreates each out_id):
#   ./run_chunked_harvest.sh
#
#   # Fresh full sweep of just cup1 and cup3:
#   ./run_chunked_harvest.sh --cups cup1,cup3
#
#   # Resume cup1 only, starting at spot index 159 (right after its last
#   # confirmed checkpoint). Writes into a NEW out_id (original + suffix)
#   # so the already-checkpointed episodes are left untouched — no
#   # --overwrite is passed whenever --spot-start isn't the literal "0".
#   ./run_chunked_harvest.sh --cups cup1 --spot-start 159
#
#   # Same, but naming the coordinate instead of counting the index — the
#   # Python script resolves a "wx,wy" coordinate (the same one printed in
#   # its own [SPOT] log lines) to its matching CYLINDER_JUNCTIONS index:
#   ./run_chunked_harvest.sh --cups cup1 --spot-start 0.0200,0.1500
#
#   # Same, but control the out_id suffix used for that resume dataset:
#   ./run_chunked_harvest.sh --cups cup1 --spot-start 159 --out-suffix _resume2
#
# Flags:
#   --cups cup1,cup2,...  Comma-separated subset of the labels in RUNS
#                         below. Default: all of them.
#   --spot-start N        Where to start every selected run. Accepts either
#                         a plain 0-based CYLINDER_JUNCTIONS index ('159')
#                         or a cylinder world coordinate 'wx,wy' (e.g.
#                         '0.0200,0.0300') — passed straight through to the
#                         Python script's --spot_start, which does the
#                         index/coordinate resolution. Default: "0".
#                         Whenever this is anything other than the literal
#                         "0" (an index, OR a coordinate — even one that
#                         happens to resolve to index 0): --overwrite is
#                         NOT passed (so existing checkpointed data under
#                         the original out_id is left alone), and each
#                         selected run's out_id gets --out-suffix appended
#                         so it writes to a fresh directory instead of
#                         colliding with (or erroring against) the
#                         original. Only omitting --spot-start entirely
#                         (or passing "0") gets the normal full-fresh-sweep
#                         behavior: --overwrite passed, no suffix added.
#   --out-suffix STR      Suffix appended to out_id when --spot-start isn't
#                         "0". Default: auto-generated and unique per run
#                         ("_resume_<timestamp>", matching this run's own
#                         log folder) — so repeated resume attempts never
#                         collide with an earlier one's out_id. Pass this
#                         to pick your own name instead.

set -uo pipefail   # no -e: one bad/timed-out run should not stop the others

# ── Config — edit these if paths differ ───────────────────────────────────
ISAACLAB_SH="$HOME/so101-sim-project/../IsaacLab/isaaclab.sh"
SCRIPT="$HOME/so101-sim-project/source/sim_to_real_so101/scripts/create_new_episodes_with_cylinder_coords.py"
POLICY_PATH="$HOME/lerobot/outputs/train/local_act_Final_Sim/checkpoints/last/pretrained_model"
REAL_REPO_ID="Screener2/AnchoredCamera_Final_20261028_141938"

POST_SUCCESS_STEPS=150
NUM_ATTEMPTS=1
CHECKPOINT_EVERY=5
TIMEOUT_SECS=21600   # 6h hard ceiling per run

# label:out_id:cup_coords — all three cup positions.
RUNS=(
  "cup1:Screener2/AnchoredCamera_Final_20261028_newspots_1:0.6081,0.0828"
  "cup2:Screener2/AnchoredCamera_Final_20261028_newspots_2:0.5535,0.2056"
  "cup3:Screener2/AnchoredCamera_Final_20261028_newspots_3:0.4594,0.3232"
)
# ───────────────────────────────────────────────────────────────────────────

usage() {
  echo "Usage: $0 [--cups cup1,cup2,...] [--spot-start N] [--out-suffix STR]" >&2
  echo "  --cups        comma-separated subset of: cup1, cup2, cup3 (default: all)" >&2
  echo "  --spot-start  0-based index OR 'wx,wy' coordinate to start at (default: 0)" >&2
  echo "  --out-suffix  suffix appended to out_id when --spot-start > 0 (default: auto, unique per run)" >&2
}

# ── Parse CLI flags ─────────────────────────────────────────────────────────
CUPS_FILTER=""      # empty = run all
SPOT_START=0
OUT_SUFFIX=""       # empty = auto-generate a unique suffix below (per-run
                    # timestamp), so repeated resume attempts never collide
                    # with an earlier one's out_id; pass --out-suffix to
                    # pick your own name instead

while [ $# -gt 0 ]; do
  case "$1" in
    --cups)
      CUPS_FILTER="${2:-}"; shift 2 ;;
    --spot-start)
      SPOT_START="${2:-0}"; shift 2 ;;
    --out-suffix)
      OUT_SUFFIX="${2:-}"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1 ;;
  esac
done

if [ ! -x "$ISAACLAB_SH" ]; then
  for _cand in "$HOME/isaac-sim/isaaclab.sh" "$HOME/IsaacLab/isaaclab.sh"; do
    if [ -x "$_cand" ]; then ISAACLAB_SH="$_cand"; break; fi
  done
fi
if [ ! -x "$ISAACLAB_SH" ]; then
  echo "Can't find isaaclab.sh — set ISAACLAB_SH at the top of this script." >&2
  exit 1
fi

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$HOME/harvest_logs/${TIMESTAMP}"
mkdir -p "$LOG_DIR"
SUMMARY="$LOG_DIR/SUMMARY.txt"
: > "$SUMMARY"

# Auto-generate a unique out_id suffix per invocation (unless the user gave
# their own with --out-suffix) — ties it to this run's own log timestamp,
# so each resume attempt writes to its own dataset directory instead of
# colliding with an earlier attempt's "_resume" directory (exactly what
# just happened: two different --spot-start values both defaulting to the
# same out_id).
if [ -z "$OUT_SUFFIX" ]; then
  OUT_SUFFIX="_resume_${TIMESTAMP}"
fi

echo "Using isaaclab.sh at: $ISAACLAB_SH" | tee -a "$SUMMARY"
echo "Logs + summary: $LOG_DIR" | tee -a "$SUMMARY"
echo "Spot start: $SPOT_START" | tee -a "$SUMMARY"
if [ "$SPOT_START" != "0" ]; then
  echo "Out-id suffix: $OUT_SUFFIX" | tee -a "$SUMMARY"
fi
if [ -n "$CUPS_FILTER" ]; then
  echo "Cups: $CUPS_FILTER" | tee -a "$SUMMARY"
else
  echo "Cups: (all)" | tee -a "$SUMMARY"
fi

# Build the selected-labels lookup (comma-split; empty filter = everything).
declare -A WANTED
if [ -n "$CUPS_FILTER" ]; then
  IFS=',' read -ra _wanted_arr <<< "$CUPS_FILTER"
  for w in "${_wanted_arr[@]}"; do WANTED["$w"]=1; done
fi

ran_any=0
for run_entry in "${RUNS[@]}"; do
  IFS=":" read -r label out_id cup_coords <<< "$run_entry"

  if [ -n "$CUPS_FILTER" ] && [ -z "${WANTED[$label]+x}" ]; then
    continue   # not selected this invocation
  fi
  ran_any=1

  run_out_id="$out_id"
  extra_flags=(--overwrite)
  if [ "$SPOT_START" != "0" ]; then
    run_out_id="${out_id}${OUT_SUFFIX}"
    extra_flags=()   # resuming into a fresh dir — do NOT overwrite anything
  fi

  log_file="$LOG_DIR/${label}.log"

  echo "=== ${label}  cup_coords=${cup_coords}  spot_start=${SPOT_START} → ${run_out_id} ===" | tee -a "$SUMMARY"
  t0=$(date +%s)

  timeout --signal=KILL "${TIMEOUT_SECS}" \
    "$ISAACLAB_SH" -p "$SCRIPT" \
      --policy_path "$POLICY_PATH" \
      --out_id "$run_out_id" \
      --real_repo_id "$REAL_REPO_ID" \
      --post_success_steps "$POST_SUCCESS_STEPS" \
      --cup_coords "$cup_coords" \
      --checkpoint_every "$CHECKPOINT_EVERY" \
      --num_attempts "$NUM_ATTEMPTS" \
      --spot_start "$SPOT_START" \
      --no_debug_images --headless "${extra_flags[@]}" \
      > "$log_file" 2>&1
  status=$?
  elapsed=$(( $(date +%s) - t0 ))

  if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
    echo "  -> TIMED OUT after ${elapsed}s (limit ${TIMEOUT_SECS}s). Check the last" \
         "[CHECKPOINT] line in $log_file — everything up to it is already" \
         "safely on disk under ${run_out_id}." | tee -a "$SUMMARY"
  elif [ "$status" -ne 0 ]; then
    echo "  -> FAILED after ${elapsed}s (exit $status). Log: $log_file — data" \
         "through the last [CHECKPOINT] line is still on disk under ${run_out_id}." | tee -a "$SUMMARY"
  else
    echo "  -> OK, ${elapsed}s. Log: $log_file" | tee -a "$SUMMARY"
  fi
done

if [ "$ran_any" -eq 0 ]; then
  echo "No matching cup label(s) in --cups '$CUPS_FILTER' — nothing ran. Valid labels: cup1, cup2, cup3." | tee -a "$SUMMARY"
  exit 1
fi

echo | tee -a "$SUMMARY"
echo "Selected run(s) done. Full summary: $SUMMARY" | tee -a "$SUMMARY"