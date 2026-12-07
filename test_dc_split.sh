#!/usr/bin/env bash
# Run from the Oktopus repo root: bash test_dc_split.sh
# Generates a full SDF config from common/<pair>.yaml + fixed/sdf.yaml,
# then calls the same test_dc.py command as your supplied test_dc_devil_puffer.sh.
set -euo pipefail
export PATH="$PATH:/usr/bin"
cd "$(dirname "${BASH_SOURCE[0]}")"

# ====================== EDIT THESE SETTINGS ===========================
CASE="devil_puffer"                 # e.g. biped_puffer | trex1_dress2_v2 | armadillo_boots
RESOLUTION=256
OUT="adapt_devil_puffer_sdf_r256"
CHECKPOINT="final"
DRY_RUN=1                          # 1 = print only; 0 = run inference
EXPECT_FUSED=1                     # UDF direct cutting needs true fused SDF exterior

# Leave blank for conventional config/config_grid_b13d3_<CASE>.yaml.
# Specify an explicit path when your model uses a different training-config name.
SDF_MODEL=""  # auto for devil_puffer; set explicitly if model config has a different filename

DCSDD_REPO="third_party/dcsdd"
SCRATCH_DIR="logs"
OUTER_ITERS=5
INNER_ITERS=3
# ======================================================================

# Skip module/conda init in an already activated environment (or when testing locally):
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
  trex1_dress2_v2) MODEL_DEFAULT="config/config_grid_b13d3_trex1_dress2_v2.yaml" ;;
  devil_puffer) MODEL_DEFAULT="config/config_grid_b13d3_devil_puffer.yaml" ;;
  *) MODEL_DEFAULT="config/config_grid_b13d3_${CASE}.yaml" ;;
esac
MODEL="${SDF_MODEL:-$MODEL_DEFAULT}"

# This creates exactly exp/train/manipulation/sdf/<date>_adapt_..._sdf_optimization.yaml
info=$(python3 tools/build_split_manipulation.py --case "$CASE" --stage sdf --print-info) || exit 2
IFS='|' read -r KEY SHAPE YAML FP <<< "$info"
YAML_PATH="exp/train/manipulation/sdf/$YAML"

if [[ "$DRY_RUN" != 1 ]]; then
  [[ -f "$MODEL" ]] || { echo "Missing trained SDF model config: $MODEL" >&2; exit 2; }
  [[ -d "$DCSDD_REPO" ]] || { echo "Missing DCSDD repo: $DCSDD_REPO" >&2; exit 2; }
fi

# Read flags from the *generated* complete SDF YAML, never from fixed files directly.
settings=$(python3 - "$YAML_PATH" "$EXPECT_FUSED" <<'PY'
import sys, yaml
p, require=sys.argv[1:]
d=yaml.safe_load(open(p))
if require == '1' and d.get('sdf_fused_exterior_0087') is not True:
    raise SystemExit('ERROR: EXPECT_FUSED=1 but this SDF case lacks sdf_fused_exterior_0087: true')
keys=('dcsdd_bounded_filtering','dcsdd_fast_bbox_marking','dcsdd_crop_grid','sdf_localize_after_gate','sdf_fused_exterior_0087')
print('|'.join('true' if d.get(k,False) else 'false' for k in keys))
PY
) || exit 2
IFS='|' read -r BOUND FAST CROP AFTER FUSED <<< "$settings"

echo "[SDF] case=$KEY shape=$SHAPE output=$OUT res=$RESOLUTION"
echo "[SDF] yaml=$YAML_PATH model=$MODEL fingerprint=$FP"
cmd=(python3 test_dc.py -c "$MODEL" -o "$OUT" -s "$SHAPE" -y "$YAML"
     -r "$RESOLUTION" -ckpt "$CHECKPOINT" -a sdf_dc
     --dcsdd-repo "$DCSDD_REPO" --dcsdd-methods ours
     --dcsdd-outer-iters "$OUTER_ITERS" --dcsdd-inner-iters "$INNER_ITERS"
     --dcsdd-mu 0.5 --dcsdd-dc-weight 0.4 --dcsdd-verbose
     --sdf-grid-memmap-dir "$SCRATCH_DIR" --surface-extraction ours
     --dcsdd-filter-batch-size 262144)
[[ "$BOUND" == true ]] && cmd+=(--dcsdd-bounded-filtering)
[[ "$FAST" == true ]] && cmd+=(--dcsdd-fast-bbox-marking)
[[ "$CROP" == true ]] && cmd+=(--dcsdd-crop-grid)
[[ "$AFTER" == true ]] && cmd+=(--sdf-localize-after-gate)
printf ' %q' "${cmd[@]}"; printf '\n'
[[ "$DRY_RUN" == 1 ]] && exit 0
"${cmd[@]}"

if [[ "$FUSED" == true ]]; then
  base="inference/4M/$OUT/$SHAPE"
  [[ -s "$base/riggable_fused_sdf_exterior.ply" ]] || {
    echo "Missing fused exterior: $base/riggable_fused_sdf_exterior.ply" >&2; exit 3;
  }
  [[ -s "$base/root_leaves_ownership.json" ]] || {
    echo "Missing ownership manifest: $base/root_leaves_ownership.json" >&2; exit 3;
  }
  echo "[SDF SUCCESS] fused exterior and ownership manifest present"
fi
