#!/bin/bash
#SBATCH --job-name=hiv5-pickcount
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --array=0-4
#SBATCH --output=slurm-%x-%A_%a.log
#
# A masked lane's picks again at a larger count, one series per array task, from
# another lane's kept score volumes: scripts/pick_count_extract.py says how and
# why. Written for gag5-bin8 against gag-bin8-nomask in Munich (23 December 2026).
# Submit from the repo root once the lane that keeps the scores has finished:
#
#   PROJECT=outputs/hiv5 CONFIG=configs/lanes/gag5-bin8.toml SCORES=bin8-nomask \
#   COUNT=10000 sbatch --dependency=afterok:<that lane's gpu job> scripts/pick_count.sbatch
#
# SERIES (space-separated) defaults to the config's [run] series; task i takes the
# i-th, and a task past the end exits. Needs PYTOMO_MP_DIR, as the lane does.
# The card is not used: pytom's extraction is numpy, but the module it loads
# imports cupy and cupyx, so it runs where the lane's extraction ran. Its
# extraction took 28 min for 3600 picks (0.47 s a pick, job 45345679), so 10,000
# take about 80 min. Nothing is registered; the files go to <project>/pick-count.

set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
[[ -f "$REPO/scripts/pick_count_extract.py" ]] || { echo "submit from the repo root" >&2; exit 1; }
cd "$REPO"
: "${PROJECT:?set PROJECT, e.g. outputs/hiv5}"
: "${CONFIG:?set CONFIG to the masked lane, e.g. configs/lanes/gag5-bin8.toml}"
: "${SCORES:?set SCORES to the label whose search kept its scores, e.g. bin8-nomask}"
: "${COUNT:?set COUNT, the number of picks to extract, e.g. 10000}"
: "${PYTOMO_MP_DIR:?set PYTOMO_MP_DIR (note the O), as for the lane}"
[[ -f "$PYTOMO_MP_DIR/pytom_extract_candidates.py" ]] \
    || { echo "missing $PYTOMO_MP_DIR/pytom_extract_candidates.py" >&2; exit 1; }

source scripts/activate_env.sh
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

if [[ -z "${SERIES:-}" ]]; then
    SERIES=$(python -c 'import sys, tomllib; print(" ".join(tomllib.load(open(sys.argv[1], "rb"))["run"]["series"]))' "$CONFIG")
fi
read -ra SERIES_LIST <<<"$SERIES"
TASK=${SLURM_ARRAY_TASK_ID:-0}
if (( TASK >= ${#SERIES_LIST[@]} )); then
    echo "task $TASK: the config has ${#SERIES_LIST[@]} series, nothing to do"
    exit 0
fi
ONE=${SERIES_LIST[$TASK]}

echo "job         ${SLURM_JOB_NAME:-pick-count} (${SLURM_ARRAY_JOB_ID:-local}_${TASK}) on $(hostname)"
echo "started     $(date -Is)"
# submit_lanes reads which project and series a job works on from these two lines,
# in lane.sbatch's form, and lets a lane on other series of the project by.
echo "project     $PROJECT   config $CONFIG"
echo "series      $ONE"
echo "scores      $SCORES   count $COUNT"
echo "tomobear      $(command -v tomobear)"
echo

python scripts/pick_count_extract.py --project "$PROJECT" --config "$CONFIG" \
    --scores-variant "$SCORES" --series "$ONE" --number-of-particles "$COUNT" \
    --executable "$PYTOMO_MP_DIR/pytom_extract_candidates.py"

echo "finished    $(date -Is)"
