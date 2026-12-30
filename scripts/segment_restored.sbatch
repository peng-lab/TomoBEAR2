#!/bin/bash
#SBATCH --job-name=segment-restored
#SBATCH --output=slurm-%x-%j.log
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#
# Does MemBrain-seg find membranes better in a tomogram IsoNet2 restored than in
# the tomogram itself? (docs/isonet2_backend.md, "Segmenting a restored
# tomogram".) For each series it segments the tomogram each model in MODELS
# restored, and the tomogram those were restored from, then draws one
# compare_segmentations.py PDF per model.
#
# Submit from the root of the clone that holds the project, with the tomobear
# env active and MEMBRAIN_EXE and MEMBRAIN_CKPT set as for the lanes:
#   TOMOBEAR_SRC=../tomobear-isonet2/src PROJECT=outputs/chlamy VARIANT=bin4 \
#   MODELS="n2n-mito-bin4 n2n-mito-bin4-masked" SERIES="<series> [<series> ...]" \
#   sbatch ../tomobear-isonet2/scripts/segment_restored.sbatch
#
# A restored tomogram is <series>:tomogram:full:isonet2:<model>:<VARIANT>, and
# its segmentation takes the label <VARIANT>-<model>. The tomogram it was
# restored from is read from its record, and its segmentation takes the label
# VARIANT, as a lane's would. A segmentation already in the registry is not made
# again; OVERWRITE=1 makes every one again. The PDFs:
# $PROJECT/reports/segmentation-<VARIANT>-vs-<model>.pdf.

# Empty arrays are expanded as ${A[@]+"${A[@]}"}: bash before 4.4 calls a
# plain "${A[@]}" of an empty array unbound under set -u.
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:?not running under Slurm}
cd "$REPO"
: "${TOMOBEAR_SRC:?name the src folder of a checkout of branch isonet2}"
: "${PROJECT:?}" "${VARIANT:?}" "${MODELS:?}" "${SERIES:?}"
TOMOBEAR_SRC=$(cd "$TOMOBEAR_SRC" && pwd)
SCRIPTS=$(dirname "$TOMOBEAR_SRC")/scripts
[[ -f "$SCRIPTS/compare_segmentations.py" ]] \
    || { echo "$SCRIPTS has no compare_segmentations.py: not a checkout of branch isonet2" >&2; exit 1; }
[[ -x "${MEMBRAIN_EXE:-}" ]] || { echo "MEMBRAIN_EXE is not an executable: '${MEMBRAIN_EXE:-}'" >&2; exit 1; }
[[ -f "${MEMBRAIN_CKPT:-}" ]] || { echo "MEMBRAIN_CKPT is not a file: '${MEMBRAIN_CKPT:-}'" >&2; exit 1; }

source "$SCRIPTS/activate_env.sh"
export PYTHONPATH="$TOMOBEAR_SRC${PYTHONPATH:+:$PYTHONPATH}"
TOMOBEAR=$(command -v tomobear)
PY=$(command -v python)
REGISTRY="$PROJECT/artifacts.json"
OVERWRITE_ARGS=(); [[ "${OVERWRITE:-0}" == 1 ]] && OVERWRITE_ARGS=(--overwrite)

echo "== environment"
echo "host:          $(hostname)   job $SLURM_JOB_ID   GPUs ${CUDA_VISIBLE_DEVICES:-none}"
echo "code:          $TOMOBEAR_SRC at $(git -C "$TOMOBEAR_SRC" log -1 --format='%h, %cd' --date=short)," \
    "$(git -C "$TOMOBEAR_SRC" status --porcelain | wc -l | tr -d ' ') files uncommitted"
echo "tomobear from: $("$PY" -c 'import tomobear; print(tomobear.__file__)')"
[[ "$("$PY" -c 'import tomobear; print(tomobear.__file__)')" == "$TOMOBEAR_SRC"/* ]] \
    || { echo "tomobear is not imported from TOMOBEAR_SRC" >&2; exit 1; }
echo "membrain:      $MEMBRAIN_EXE"
echo "checkpoint:    $MEMBRAIN_CKPT"

# What the registry records: exit 1 when the id is not in it, else print the
# record's input_tomogram_id (empty when it has none).
record() {
    "$PY" - "$REGISTRY" "$1" <<'EOF'
import sys
from pathlib import Path

from tomobear.artifacts import ArtifactRegistry

try:
    artifact = ArtifactRegistry.load(Path(sys.argv[1])).get(sys.argv[2])
except KeyError:
    sys.exit(1)
print(artifact.parameters.get("input_tomogram_id", ""))
EOF
}

segment() {  # <series> <volume id> <label>
    local series=$1 volume=$2 label=$3
    local id="$series:segmentation:full:membrain-seg:$label"
    if [[ "${OVERWRITE:-0}" != 1 ]] && record "$id" >/dev/null; then
        echo "$id is in the registry: not made again"
        return
    fi
    SECONDS=0
    "$TOMOBEAR" segment-tomogram --manifest "$PROJECT/manifests/$series.json" \
        --registry "$REGISTRY" --out "$PROJECT" --tomogram-id "$volume" --variant "$label" \
        --membrain-executable "$MEMBRAIN_EXE" --membrain-model "$MEMBRAIN_CKPT" \
        ${OVERWRITE_ARGS[@]+"${OVERWRITE_ARGS[@]}"}
    echo "$id took ${SECONDS} s"
}

echo "== segment"
for series in $SERIES; do
    source_id=""
    for model in $MODELS; do
        restored="$series:tomogram:full:isonet2:$model:$VARIANT"
        recorded=$(record "$restored") \
            || { echo "no $restored in $REGISTRY: restore-tomogram --model isonet2_model:$model first" >&2; exit 1; }
        [[ -z "$source_id" || "$recorded" == "$source_id" ]] \
            || { echo "$restored was restored from $recorded, the others from $source_id" >&2; exit 1; }
        source_id=$recorded
        segment "$series" "$restored" "$VARIANT-$model"
    done
    segment "$series" "$source_id" "$VARIANT"
done

echo "== compare"
for model in $MODELS; do
    PAIRS=()
    for series in $SERIES; do
        PAIRS+=(--pair "$series:segmentation:full:membrain-seg:$VARIANT=$series:segmentation:full:membrain-seg:$VARIANT-$model")
    done
    "$PY" "$SCRIPTS/compare_segmentations.py" --registry "$REGISTRY" "${PAIRS[@]}" \
        --left-label tomogram --right-label "$model" \
        --out "$PROJECT/reports/segmentation-$VARIANT-vs-$model.pdf"
done
