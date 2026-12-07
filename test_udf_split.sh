#!/usr/bin/env bash
# Oktopus direct UDF cutting from:
#   (1) ADAPTATIONS_YAML   <- SAME editable file as SDF (any filename)
#   (2) UDF_FIXED_YAML    <- fixed UDF settings, explicitly selected
#   (3) UDF_COMBINED_YAML <- output YAML, explicitly selected
# Separately, UDF_NETWORK_CONFIG points to the TRAINED UDF MODEL config.
# Run from your repository root: bash test_udf_split.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="$PATH:/usr/bin"

# ======================== EDIT THESE SETTINGS =========================
CASE="dec02_adapt_devil_puffer"
ADAPTATIONS_YAML="exp/train/manipulation/common/${CASE}.yaml" # SAME as SDF
UDF_FIXED_YAML="exp/train/manipulation/fixed/udf.yaml"
UDF_COMBINED_YAML="exp/train/manipulation/${CASE}_udf_optimization.yaml"
UDF_SETTINGS_KEY=""   # empty = defaults only; optionally choose a named case_overrides profile
UDF_NETWORK_CONFIG="config/config_udf_grid_b13d3_devil_puffer.yaml" # trained UDF model


RESOLUTION=256
SDF_RUN="adapt_devil_puffer_sdf_r${RESOLUTION}"   # the EXACT completed SDF output run
OUT="adapt_devil_puffer_sdf_r${RESOLUTION}_udf_mutliband" # NEW UDF output run
CHECKPOINT="final"
DRY_RUN=0                             # 1 = print command; 0 = run
MODEL_SIZE="4M"
PARTS="all"
ALLOW_UNCALIBRATED_NONBODY=1          # required when PARTS=all with 0100 runner
SKIP_CONNECTED_CLEANUP=0


CUT_MODE="multiband_support"

UDF_ONLY_ROOT="inference/4M/devil_puffer_udf_only_r256/devil_23_v1"

# Empty means generate new 0100 consistency data
REUSE_CONSISTENCY=""


# Optional overrides, so the existing r256 run can be reused without editing
# the SDF/UDF settings above. Ordinary direct mode is unchanged.
RESOLUTION="${UDF_RESOLUTION_OVERRIDE:-$RESOLUTION}"
SDF_RUN="${UDF_SDF_RUN_OVERRIDE:-$SDF_RUN}"
OUT="${UDF_OUT_OVERRIDE:-$OUT}"
# Use CUT_MODE=multiband_support to keep exactly the SDF faces supported by
# the UDF-only mesh + neighborhood growth (as validated at r256).
CUT_MODE="${CUT_MODE:-direct}"      # direct | multiband_support
# For r256: inference/4M/devil_puffer_udf_only_r256/devil_23_v1
UDF_ONLY_ROOT="${UDF_ONLY_ROOT:-}"  # REQUIRED when CUT_MODE=multiband_support
# Optional existing 0100 consistency.npz to skip model rerun in support mode:
REUSE_CONSISTENCY="${REUSE_CONSISTENCY:-}"
# ======================================================================

[[ "$DRY_RUN" == 0 || "$DRY_RUN" == 1 ]] || { echo 'DRY_RUN must be 0 or 1' >&2; exit 2; }
[[ "$ALLOW_UNCALIBRATED_NONBODY" == 0 || "$ALLOW_UNCALIBRATED_NONBODY" == 1 ]] || {
  echo 'ALLOW_UNCALIBRATED_NONBODY must be 0 or 1' >&2; exit 2;
}
for run in "$SDF_RUN" "$OUT"; do
  [[ -n "$run" && "$run" != */* && "$run" != '.' && "$run" != '..' ]] || {
    echo 'SDF_RUN and OUT must be single run names' >&2; exit 2;
  }
done
[[ "$OUT" != "$SDF_RUN" ]] || { echo 'OUT and SDF_RUN must differ' >&2; exit 2; }
# UDF's existing runner accepts only a filename from exp/train/manipulation/.
[[ "$(dirname "$UDF_COMBINED_YAML")" == "exp/train/manipulation" ]] || {
  echo 'UDF_COMBINED_YAML must be directly under exp/train/manipulation/ for udf_run_direct.py' >&2; exit 2;
}
for path in "$ADAPTATIONS_YAML" "$UDF_FIXED_YAML" "tools/build_split_manipulation.py" "tools/udf_run_direct.py" "$UDF_NETWORK_CONFIG"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done

if [[ "$DRY_RUN" == 0 && "${SKIP_CLUSTER_ENV:-0}" != 1 ]]; then
  if ! type module &>/dev/null && [[ -f /etc/profile.d/modules.sh ]]; then
    source /etc/profile.d/modules.sh
  fi
  if type module &>/dev/null; then
    module load cuda/12.4
    module load gcc/9
  else
    echo "WARNING: 'module' is unavailable; using current environment." >&2
  fi
  if [[ "${CONDA_DEFAULT_ENV:-}" != oktopus ]]; then
    CONDA_SH="/home/pselvaraju/miniforge3/etc/profile.d/conda.sh"
    [[ -f "$CONDA_SH" ]] || { echo "Conda initialization not found: $CONDA_SH" >&2; exit 2; }
    source "$CONDA_SH"
    conda activate oktopus
  fi
fi
PYTHON="$(command -v python3)" || { echo 'python3 is unavailable' >&2; exit 2; }

# Use exactly the common YAML named above, then validate against saved SDF manifest.
identity=$("$PYTHON" - "$ADAPTATIONS_YAML" <<'PY'
import sys
from pathlib import Path
from tools.build_split_manipulation import load_yaml, check_common
shape, parts, fp = check_common(load_yaml(Path(sys.argv[1])))
print(f'{shape}|{fp}')
PY
)
IFS='|' read -r SHAPE FP <<< "$identity"
SDF_DIR="inference/$MODEL_SIZE/$SDF_RUN/$SHAPE"
MANIFEST="$SDF_DIR/root_leaves_ownership.json"

# Explicit configuration filenames. Manifest validation is done BEFORE writing UDF YAML.
builder_cmd=("$PYTHON" tools/build_split_manipulation.py \
  --adaptations "$ADAPTATIONS_YAML" \
  --fixed "$UDF_FIXED_YAML" \
  --output "$UDF_COMBINED_YAML" --print-info)
[[ -n "$UDF_SETTINGS_KEY" ]] && builder_cmd+=(--settings-key "$UDF_SETTINGS_KEY")
if [[ -f "$MANIFEST" ]]; then
  builder_cmd+=(--manifest "$MANIFEST")
elif [[ "$DRY_RUN" == 1 ]]; then
  echo "WARNING: No saved SDF manifest for dry-run: $MANIFEST" >&2
else
  echo "ERROR: SDF manifest missing: $MANIFEST" >&2
  exit 2
fi
info=$("${builder_cmd[@]}")
IFS='|' read -r BUILT_SOURCE BUILT_SHAPE BUILT_FILENAME BUILT_FP <<< "$info"
[[ "$BUILT_SHAPE" == "$SHAPE" && "$BUILT_FP" == "$FP" && \
   "$BUILT_FILENAME" == "$(basename "$UDF_COMBINED_YAML")" ]] || {
  echo 'ERROR: combined UDF YAML does not match the selected adaptations' >&2; exit 2
}
[[ -f "$UDF_COMBINED_YAML" ]] || { echo "Missing combined UDF YAML: $UDF_COMBINED_YAML" >&2; exit 2; }

if [[ "$DRY_RUN" == 0 ]]; then
  [[ -s "$SDF_DIR/riggable_fused_sdf_exterior.ply" ]] || {
    echo "Missing fused SDF mesh: $SDF_DIR/riggable_fused_sdf_exterior.ply" >&2; exit 2
  }
  [[ -d "$SDF_DIR/riggable_parts" ]] || {
    echo "Missing SDF riggable_parts: $SDF_DIR/riggable_parts" >&2; exit 2
  }
  [[ ! -e "inference/$MODEL_SIZE/$OUT/$SHAPE" ]] || {
    echo "UDF output already exists: $OUT (choose a new OUT)" >&2; exit 2
  }
fi

printf '\n[UDF] Editable YAML:        %s\n' "$ADAPTATIONS_YAML"
printf '[UDF] Fixed UDF YAML:       %s\n' "$UDF_FIXED_YAML"
printf '[UDF] Combined YAML:        %s\n' "$UDF_COMBINED_YAML"
printf '[UDF] Model config:         %s\n' "$UDF_NETWORK_CONFIG"
printf '[UDF] SDF source run:       %s\n' "$SDF_DIR"
printf '[UDF] Output: %-19s Resolution: %s\n' "$OUT" "$RESOLUTION"
printf '[UDF] Fingerprint: %s\n' "$FP"
if [[ -f "$MANIFEST" ]]; then
  echo '[UDF] Saved SDF fingerprint / ownership: MATCH'
fi

cmd=("$PYTHON" tools/udf_run_direct.py --sdf-run "$SDF_RUN"
     --out "$OUT" --shape "$SHAPE" --model-size "$MODEL_SIZE"
     --yaml "$(basename "$UDF_COMBINED_YAML")" --config "$UDF_NETWORK_CONFIG"
     --resolution "$RESOLUTION" --ckpt "$CHECKPOINT" --parts "$PARTS")
[[ "$ALLOW_UNCALIBRATED_NONBODY" == 1 ]] && cmd+=(--allow-uncalibrated-nonbody)
[[ "$SKIP_CONNECTED_CLEANUP" == 1 ]] && cmd+=(--skip-connected-cleanup)
if [[ "$CUT_MODE" == "multiband_support" ]]; then
  [[ -d "$UDF_ONLY_ROOT" ]] || { echo "Missing UDF-only mesh folder: $UDF_ONLY_ROOT" >&2; exit 2; }
  cmd+=(--cut-mode multiband_support --udf-only-root "$UDF_ONLY_ROOT"
        --common-yaml "$ADAPTATIONS_YAML" --skip-connected-cleanup)
  [[ -z "$REUSE_CONSISTENCY" ]] || cmd+=(--reuse-consistency "$REUSE_CONSISTENCY")
elif [[ "$CUT_MODE" != "direct" ]]; then
  echo "CUT_MODE must be direct or multiband_support" >&2; exit 2
fi

printf '[UDF] Command:'; printf ' %q' "${cmd[@]}"; printf '\n'
if [[ "$DRY_RUN" == 1 ]]; then
  echo '[UDF] DRY_RUN=1; model inference was not started.'
  exit 0
fi
"${cmd[@]}"
