#!/usr/bin/env bash
# Run from the Oktopus repo root: bash test_udf_split.sh
# Generates full UDF config from the *same* editable common adaptation YAML.
set -euo pipefail
export PATH="$PATH:/usr/bin"
cd "$(dirname "${BASH_SOURCE[0]}")"

# ====================== EDIT THESE SETTINGS ===========================
CASE="devil_puffer"                 # e.g. biped_puffer | trex1_dress2_v2 | armadillo_boots
SDF_RUN="adapt_devil_puffer_sdf_r256"  # EXACT successful SDF run name
OUT="adapt_devil_puffer_sdf_r256_udf_direct"
RESOLUTION=128
CHECKPOINT="final"
DRY_RUN=1

# Leave blank for conventional config/config_udf_grid_b13d3_<CASE>.yaml.
UDF_MODEL=""  # auto for devil_puffer; set explicitly if model config has a different filename
MODEL_SIZE="4M"
PARTS="all"
ALLOW_UNCALIBRATED_NONBODY=1
SKIP_CONNECTED_CLEANUP=0
# ======================================================================

if [[ "${SKIP_CLUSTER_ENV:-0}" != 1 ]]; then
  if ! type module &>/dev/null; then
    [[ -f /etc/profile.d/modules.sh ]] && source /etc/profile.d/modules.sh
  fi
  if type module &>/dev/null; then
    module load cuda/12.4
    module load gcc/9
  else
    echo "WARNING: 'module' unavailable. Continuing with existing environment." >&2
  fi
  source /home/pselvaraju/miniforge3/etc/profile.d/conda.sh
  conda activate oktopus
fi

case "$CASE" in
  trex1_dress2_v2) MODEL_DEFAULT="config/config_udf_grid_b13d3_trex1_dress2_v2.yaml" ;;
  devil_puffer) MODEL_DEFAULT="config/config_udf_grid_b13d3_devil_puffer.yaml" ;;
  *) MODEL_DEFAULT="config/config_udf_grid_b13d3_${CASE}.yaml" ;;
esac
MODEL="${UDF_MODEL:-$MODEL_DEFAULT}"

# Discover shape from editable common YAML before validating against saved SDF.
info=$(python3 tools/build_split_manipulation.py --case "$CASE" --stage udf --print-info) || exit 2
IFS='|' read -r KEY SHAPE YAML FP <<< "$info"
SDF_DIR="inference/$MODEL_SIZE/$SDF_RUN/$SHAPE"
MANIFEST="$SDF_DIR/root_leaves_ownership.json"

if [[ -f "$MANIFEST" ]]; then
  # This is the critical guard: refuse an old SDF run with different adaptations.
  python3 tools/build_split_manipulation.py --case "$CASE" --stage udf --manifest "$MANIFEST" >/dev/null
elif [[ "$DRY_RUN" == 1 ]]; then
  echo "WARNING: manifest absent in dry-run; real UDF requires: $MANIFEST" >&2
else
  echo "ERROR: SDF ownership manifest missing: $MANIFEST" >&2; exit 2
fi

if [[ "$DRY_RUN" != 1 ]]; then
  [[ -f "$MODEL" ]] || { echo "Missing trained UDF model config: $MODEL" >&2; exit 2; }
  [[ -s "$SDF_DIR/riggable_fused_sdf_exterior.ply" ]] || { echo "Missing SDF fused mesh" >&2; exit 2; }
  [[ -d "$SDF_DIR/riggable_parts" ]] || { echo "Missing SDF riggable_parts/" >&2; exit 2; }
fi

echo "[UDF] case=$KEY shape=$SHAPE sdf_run=$SDF_RUN output=$OUT"
echo "[UDF] yaml=exp/train/manipulation/$YAML model=$MODEL fingerprint=$FP"
cmd=(python3 tools/udf_run_direct.py --sdf-run "$SDF_RUN"
     --out "$OUT" --shape "$SHAPE" --model-size "$MODEL_SIZE"
     --yaml "$YAML" --config "$MODEL" --resolution "$RESOLUTION"
     --ckpt "$CHECKPOINT" --parts "$PARTS")
[[ "$ALLOW_UNCALIBRATED_NONBODY" == 1 ]] && cmd+=(--allow-uncalibrated-nonbody)
[[ "$SKIP_CONNECTED_CLEANUP" == 1 ]] && cmd+=(--skip-connected-cleanup)
printf ' %q' "${cmd[@]}"; printf '\n'
[[ "$DRY_RUN" == 1 ]] && exit 0
"${cmd[@]}"
