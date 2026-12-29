#!/usr/bin/env bash
# Oktopus direct UDF cutting from:
#   (1) exp/train/manipulation/common/$ADAPTATION_YAML   <- SAME editable file as SDF
#   (2) exp/train/manipulation/fixed/udf.yaml             <- fixed UDF settings
# The builder combines them into <date>_adapt_<case>_udf_optimization.yaml.
# Separately, UDF_NETWORK_CONFIG points to the TRAINED UDF MODEL config.
# Run from your repository root: bash test_udf_split.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="$PATH:/usr/bin"

# ======================== EDIT THESE SETTINGS =========================
CASE="devil_puffer"
ADAPTATION_YAML="dec02_adapt_devil_puffer.yaml"  # SAME file selected in test_dc_split.sh
UDF_NETWORK_CONFIG="config/config_udf_grid_b13d3_devil_puffer.yaml" # trained UDF model

RESOLUTION=256
SDF_RUN="adapt_devil_puffer_sdf_r${RESOLUTION}"   # the EXACT completed SDF output run
OUT="adapt_devil_puffer_sdf_r${RESOLUTION}_udf_direct" # NEW UDF output run
CHECKPOINT="final"
DRY_RUN=0                             # 1 = print command; 0 = run
MODEL_SIZE="4M"
PARTS="all"
ALLOW_UNCALIBRATED_NONBODY=1          # required when PARTS=all with 0100 runner
SKIP_CONNECTED_CLEANUP=0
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
[[ "$ADAPTATION_YAML" == *.yaml && "$ADAPTATION_YAML" != */* ]] || {
  echo 'ADAPTATION_YAML must be a .yaml filename under exp/train/manipulation/common/' >&2; exit 2;
}
KEY="${ADAPTATION_YAML%.yaml}"
[[ "$KEY" == *_adapt_* ]] || { echo 'ADAPTATION_YAML must follow <date>_adapt_<case>.yaml' >&2; exit 2; }
CASE_IN_YAML="${KEY#*_adapt_}"
[[ "$CASE" == "$CASE_IN_YAML" ]] || {
  echo "CASE '$CASE' does not match ADAPTATION_YAML '$ADAPTATION_YAML' (expected CASE='$CASE_IN_YAML')" >&2
  exit 2
}

COMMON_YAML="exp/train/manipulation/common/$ADAPTATION_YAML"
FIXED_UDF_YAML="exp/train/manipulation/fixed/udf.yaml"
UDF_YAML="exp/train/manipulation/${KEY}_udf_optimization.yaml"
for path in "$COMMON_YAML" "$FIXED_UDF_YAML" "tools/build_split_manipulation.py" "tools/udf_run_direct.py" "$UDF_NETWORK_CONFIG"; do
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
identity=$("$PYTHON" - "$COMMON_YAML" <<'PY'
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
UDF_YAML="$(mktemp "exp/train/manipulation/.udf_0117_${KEY}.XXXXXXXX.yaml")"
trap 'rm -f -- "$UDF_YAML" "$UDF_YAML.previous"' EXIT
# Preserve the legacy settings-key behavior (only use it if present).
settings_args=()
if "$PYTHON" - "$FIXED_UDF_YAML" "$KEY" <<'PY_SETTINGS'
import sys, yaml
raise SystemExit(0 if sys.argv[2] in yaml.safe_load(open(sys.argv[1])).get('case_overrides', {}) else 1)
PY_SETTINGS
then settings_args=(--settings-key "$KEY"); fi
builder_cmd=("$PYTHON" tools/build_split_manipulation.py --adaptations "$COMMON_YAML"
    --fixed "$FIXED_UDF_YAML" --output "$UDF_YAML" "${settings_args[@]}" --print-info)


if [[ -f "$MANIFEST" ]]; then
  info=$("${builder_cmd[@]}" --manifest "$MANIFEST")
elif [[ "$DRY_RUN" == 1 ]]; then
  echo "WARNING: No saved SDF manifest for dry-run: $MANIFEST" >&2
  info=$("${builder_cmd[@]}")
else
  echo "ERROR: SDF manifest missing: $MANIFEST" >&2
  exit 2
fi
IFS='|' read -r BUILT_KEY BUILT_SHAPE BUILT_FILENAME BUILT_FP <<< "$info"
[[ "$BUILT_KEY" == "$KEY" && "$BUILT_SHAPE" == "$SHAPE" && "$BUILT_FP" == "$FP" && \
   "$BUILT_FILENAME" == "$(basename "$UDF_YAML")" ]] || {
  echo 'ERROR: generated UDF YAML does not match the selected adaptation YAML' >&2; exit 2
}
[[ -f "$UDF_YAML" ]] || { echo "Missing assembled UDF YAML: $UDF_YAML" >&2; exit 2; }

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

printf '\n[UDF] Editable YAML:        %s\n' "$COMMON_YAML"
printf '[UDF] Fixed UDF YAML:       %s\n' "$FIXED_UDF_YAML"
printf '[UDF] Combined YAML:        %s\n' "$UDF_YAML"
printf '[UDF] Model config:         %s\n' "$UDF_NETWORK_CONFIG"
printf '[UDF] SDF source run:       %s\n' "$SDF_DIR"
printf '[UDF] Output: %-19s Resolution: %s\n' "$OUT" "$RESOLUTION"
printf '[UDF] Fingerprint: %s\n' "$FP"
if [[ -f "$MANIFEST" ]]; then
  echo '[UDF] Saved SDF fingerprint / ownership: MATCH'
fi

cmd=("$PYTHON" tools/udf_run_direct.py --sdf-run "$SDF_RUN"
     --out "$OUT" --shape "$SHAPE" --model-size "$MODEL_SIZE"
     --yaml "$(basename "$UDF_YAML")" --config "$UDF_NETWORK_CONFIG"
     --resolution "$RESOLUTION" --ckpt "$CHECKPOINT" --parts "$PARTS")
[[ "$ALLOW_UNCALIBRATED_NONBODY" == 1 ]] && cmd+=(--allow-uncalibrated-nonbody)
[[ "$SKIP_CONNECTED_CLEANUP" == 1 ]] && cmd+=(--skip-connected-cleanup)

printf '[UDF] Command:'; printf ' %q' "${cmd[@]}"; printf '\n'
if [[ "$DRY_RUN" == 1 ]]; then
  echo '[UDF] DRY_RUN=1; model inference was not started.'
  exit 0
fi
"${cmd[@]}"
