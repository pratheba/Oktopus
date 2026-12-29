#!/usr/bin/env bash
# Oktopus direct UDF cutting from:
#   (1) ADAPTATIONS_YAML   <- SAME editable file as SDF (any filename)
#   (2) UDF_FIXED_YAML    <- fixed UDF settings, explicitly selected
#   (3) UDF_COMBINED_YAML <- output YAML, explicitly selected
# Separately, UDF_NETWORK_CONFIG points to the TRAINED UDF MODEL config.
# Run from your repository root: bash test_udf_devil_puffer.sh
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


RESOLUTION="${UDF_RESOLUTION_OVERRIDE:-256}"
SDF_RUN="adapt_devil_puffer_sdf_r${RESOLUTION}"   # the EXACT completed SDF output run
OUT="adapt_devil_puffer_sdf_r${RESOLUTION}_udf_mutliband" # preserve the existing fused run name
CHECKPOINT="final"
DRY_RUN="${DRY_RUN:-0}"                # 1 = print command; 0 = run
MODEL_SIZE="4M"
PARTS="all"
ALLOW_UNCALIBRATED_NONBODY=1          # required when PARTS=all with 0100 runner
SKIP_CONNECTED_CLEANUP=1
# Override the completed SDF run (e.g. MC preview), or choose a fresh UDF run.
SDF_RUN="${UDF_SDF_RUN_OVERRIDE:-$SDF_RUN}"
OUT="${UDF_OUT_OVERRIDE:-$OUT}"
# Official outputs: both = existing fused UDF cut AND independent root/leaf cut.
# Either output can also be requested alone; direct is the original 0100 cutter.
CUT_MODE="${CUT_MODE:-both}" # direct | multiband_support | root_leaf_multiband | both
# Fused UDF: preserve the original surface-support rule (not cap-shape classifier).
MULTIBAND_CUT_POLICY="${MULTIBAND_CUT_POLICY:-all_unsupported}"
# Root/leaf output is always a DIFFERENT run from the fused UDF output.
# The standalone 0017 tool refuses to overwrite an existing output.
ROOTLEAF_RUN="${UDF_ROOTLEAF_RUN_OVERRIDE:-${OUT}_rootleaf}"
# UDF-only run name is inferred from this CASE + chosen RESOLUTION.
# For devil puffer r256 -> devil_puffer_udf_only_r256.
UDF_ONLY_RUN="${UDF_ONLY_RUN:-${CASE#*_adapt_}_udf_only_r${RESOLUTION}}"
UDF_ONLY_ROOT="${UDF_ONLY_ROOT:-}"  # empty = inference/$MODEL_SIZE/$UDF_ONLY_RUN/$SHAPE
AUTO_UDF_ONLY="${AUTO_UDF_ONLY:-1}" # generate missing UDF-only evidence automatically
OVERWRITE_UDF="${OVERWRITE_UDF:-1}" # replace final output; rebuild invalid local UDF-only evidence
# Optional existing 0100 consistency.npz to skip model rerun in support mode:
REUSE_CONSISTENCY="${REUSE_CONSISTENCY:-}"
# ======================================================================

[[ "$DRY_RUN" == 0 || "$DRY_RUN" == 1 ]] || { echo 'DRY_RUN must be 0 or 1' >&2; exit 2; }
[[ "$OVERWRITE_UDF" == 0 || "$OVERWRITE_UDF" == 1 ]] || { echo 'OVERWRITE_UDF must be 0 or 1' >&2; exit 2; }
[[ "$AUTO_UDF_ONLY" == 0 || "$AUTO_UDF_ONLY" == 1 ]] || { echo 'AUTO_UDF_ONLY must be 0 or 1' >&2; exit 2; }
[[ "$CUT_MODE" == direct || "$CUT_MODE" == multiband_support || \
   "$CUT_MODE" == root_leaf_multiband || "$CUT_MODE" == both ]] || {
  echo 'CUT_MODE must be direct, multiband_support, root_leaf_multiband, or both' >&2; exit 2;
}
RUN_FUSED=0
RUN_ROOTLEAF=0
case "$CUT_MODE" in
  direct|multiband_support) RUN_FUSED=1 ;;
  root_leaf_multiband) RUN_ROOTLEAF=1 ;;
  both) RUN_FUSED=1; RUN_ROOTLEAF=1 ;;
esac
[[ "$MULTIBAND_CUT_POLICY" == cap_candidates || "$MULTIBAND_CUT_POLICY" == all_unsupported ]] || {
  echo 'MULTIBAND_CUT_POLICY must be cap_candidates or all_unsupported' >&2; exit 2;
}
[[ "$ALLOW_UNCALIBRATED_NONBODY" == 0 || "$ALLOW_UNCALIBRATED_NONBODY" == 1 ]] || {
  echo 'ALLOW_UNCALIBRATED_NONBODY must be 0 or 1' >&2; exit 2;
}
for run in "$SDF_RUN" "$OUT" "$UDF_ONLY_RUN" "$ROOTLEAF_RUN"; do
  [[ -n "$run" && "$run" != */* && "$run" != '.' && "$run" != '..' ]] || {
    echo 'SDF_RUN, OUT, UDF_ONLY_RUN, and ROOTLEAF_RUN must be single run names' >&2; exit 2;
  }
done
[[ "$OUT" != "$SDF_RUN" && "$ROOTLEAF_RUN" != "$OUT" && "$ROOTLEAF_RUN" != "$SDF_RUN" ]] || {
  echo 'SDF, fused UDF, and root/leaf output run names must differ' >&2; exit 2;
}
if [[ "$CUT_MODE" != direct ]]; then
  [[ "$UDF_ONLY_RUN" != "$SDF_RUN" && "$UDF_ONLY_RUN" != "$OUT" && "$UDF_ONLY_RUN" != "$ROOTLEAF_RUN" ]] || {
    echo 'UDF_ONLY_RUN must differ from SDF_RUN, OUT and ROOTLEAF_RUN' >&2; exit 2;
  }
fi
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
# Each invocation binds a different SDF run; never overwrite another job's YAML.
UDF_COMBINED_YAML="$(mktemp "exp/train/manipulation/.udf_0117_${CASE}.XXXXXXXX.yaml")"
trap 'rm -f -- "$UDF_COMBINED_YAML" "$UDF_COMBINED_YAML.previous"' EXIT

UDF_ONLY_EXPECTED_ROOT="inference/$MODEL_SIZE/$UDF_ONLY_RUN/$SHAPE"
UDF_ONLY_ROOT="${UDF_ONLY_ROOT:-$UDF_ONLY_EXPECTED_ROOT}"
ROOTLEAF_DIR="inference/$MODEL_SIZE/$ROOTLEAF_RUN/$SHAPE/udf_root_leaf_multiband"
if [[ "$RUN_ROOTLEAF" == 1 ]]; then
  [[ -f tools/udf_root_leaf_multiband.py ]] || {
    echo 'Missing tools/udf_root_leaf_multiband.py (install patch 0017 first)' >&2; exit 2;
  }
fi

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
  if [[ "$RUN_FUSED" == 1 ]]; then
    [[ -s "$SDF_DIR/riggable_fused_sdf_exterior.ply" ]] || {
      echo "Missing fused SDF mesh: $SDF_DIR/riggable_fused_sdf_exterior.ply" >&2; exit 2
    }
  fi
  [[ -d "$SDF_DIR/riggable_parts" ]] || {
    echo "Missing SDF riggable_parts: $SDF_DIR/riggable_parts" >&2; exit 2
  }
  if [[ "$RUN_FUSED" == 1 && "$OVERWRITE_UDF" == 0 && -e "inference/$MODEL_SIZE/$OUT/$SHAPE" ]]; then
    echo "Fused UDF output already exists: $OUT (enable OVERWRITE_UDF or choose a new OUT)" >&2; exit 2
  fi
  if [[ "$RUN_ROOTLEAF" == 1 && -e "$ROOTLEAF_DIR" ]]; then
    echo "Root/leaf UDF output already exists: $ROOTLEAF_DIR" >&2
    echo 'Choose a new UDF_ROOTLEAF_RUN_OVERRIDE; root/leaf outputs are never overwritten.' >&2
    exit 2
  fi
fi

printf '\n[UDF] Editable YAML:        %s\n' "$ADAPTATIONS_YAML"
printf '[UDF] Fixed UDF YAML:       %s\n' "$UDF_FIXED_YAML"
printf '[UDF] Combined YAML:        %s\n' "$UDF_COMBINED_YAML"
printf '[UDF] Model config:         %s\n' "$UDF_NETWORK_CONFIG"
printf '[UDF] SDF source run:       %s\n' "$SDF_DIR"
printf '[UDF] Output: %-19s Resolution: %s\n' "$OUT" "$RESOLUTION"
printf '[UDF] Fingerprint: %s\n' "$FP"
printf '[UDF] Output mode: %s\n' "$CUT_MODE"
printf '[UDF] Root/leaf output: %s\n' "$ROOTLEAF_DIR"
printf '[UDF] Fused overwrite: %s; root/leaf overwrite: never\n' "$OVERWRITE_UDF"
if [[ -f "$MANIFEST" ]]; then
  echo '[UDF] Saved SDF fingerprint / ownership: MATCH'
fi

cmd=("$PYTHON" tools/udf_run_direct.py --sdf-run "$SDF_RUN"
     --out "$OUT" --shape "$SHAPE" --model-size "$MODEL_SIZE"
     --yaml "$(basename "$UDF_COMBINED_YAML")" --config "$UDF_NETWORK_CONFIG"
     --resolution "$RESOLUTION" --ckpt "$CHECKPOINT" --parts "$PARTS")
[[ "$OVERWRITE_UDF" == 1 ]] && cmd+=(--overwrite)
[[ "$ALLOW_UNCALIBRATED_NONBODY" == 1 ]] && cmd+=(--allow-uncalibrated-nonbody)
[[ "$SKIP_CONNECTED_CLEANUP" == 1 ]] && cmd+=(--skip-connected-cleanup)
if [[ "$CUT_MODE" != direct ]]; then
  # UDF-only extraction uses exactly the split-generated common adaptation YAML
  # and trained UDF network config, just as the standalone 'test.py -a udf'.
  # It outputs one <index>_direct_*.ply + 4 nested debug clouds per adaptation.
  udf_only_cmd=("$PYTHON" test.py -a udf -c "$UDF_NETWORK_CONFIG"
    -o "$UDF_ONLY_RUN" -s "$SHAPE"
    -y "$(basename "$UDF_COMBINED_YAML")" -r "$RESOLUTION"
    -ckpt "$CHECKPOINT")
  assets_cmd=("$PYTHON" tools/udf_only_assets.py
    --root "$UDF_ONLY_ROOT" --common-yaml "$ADAPTATIONS_YAML"
    --combined-yaml "$UDF_COMBINED_YAML" --config "$UDF_NETWORK_CONFIG"
    --checkpoint "$CHECKPOINT" --resolution "$RESOLUTION" --shape "$SHAPE"
    --require-provenance)
  [[ -f tools/udf_only_assets.py ]] || { echo 'Missing tools/udf_only_assets.py' >&2; exit 2; }
  if [[ "$DRY_RUN" == 1 ]]; then
    printf '[UDF-only] If missing, run:'; printf ' %q' "${udf_only_cmd[@]}"; printf '\n'
  elif "${assets_cmd[@]:0:2}" check "${assets_cmd[@]:2}"; then
    echo "[UDF-only] Reusing complete UDF-only evidence: $UDF_ONLY_ROOT"
  else
    status=$?
    if [[ "$status" != 3 && ! ( "$OVERWRITE_UDF" == 1 && ( "$status" == 4 || "$status" == 5 ) ) ]]; then
      echo "ERROR: UDF-only validation failed (status $status); enable overwrite for incomplete or mismatched local evidence." >&2
      exit 2
    fi
    [[ "$AUTO_UDF_ONLY" == 1 ]] || {
      echo 'ERROR: UDF-only assets missing and AUTO_UDF_ONLY=0' >&2; exit 2;
    }
    [[ "$UDF_ONLY_ROOT" == "$UDF_ONLY_EXPECTED_ROOT" ]] || {
      echo "ERROR: Auto-generation writes to $UDF_ONLY_EXPECTED_ROOT; custom UDF_ONLY_ROOT=$UDF_ONLY_ROOT" >&2
      echo '       Set UDF_ONLY_RUN instead to choose the generated run name.' >&2; exit 2;
    }
    if [[ "$OVERWRITE_UDF" == 1 ]]; then
      "$PYTHON" - "$UDF_ONLY_EXPECTED_ROOT" "$SDF_DIR" "inference/$MODEL_SIZE/$OUT/$SHAPE" "$REUSE_CONSISTENCY" <<'PY_CLEAN'
import sys
from tools.udf_run_direct import clean_udf_output
try:
    clean_udf_output(sys.argv[1], *(p for p in sys.argv[2:] if p))
except ValueError as exc:
    raise SystemExit(str(exc))
PY_CLEAN
    elif [[ -e "inference/$MODEL_SIZE/$UDF_ONLY_RUN" ]]; then
      echo "ERROR: UDF-only run already exists; enable OVERWRITE_UDF or choose a new UDF_ONLY_RUN" >&2
      exit 2
    fi
    printf '[UDF-only] Generating missing evidence:'; printf ' %q' "${udf_only_cmd[@]}"; printf '\n'
    "${udf_only_cmd[@]}"
    "${assets_cmd[@]:0:2}" stamp "${assets_cmd[@]:2}"
  fi
  if [[ "$RUN_FUSED" == 1 ]]; then
    cmd+=(--cut-mode multiband_support --multiband-cut-policy "$MULTIBAND_CUT_POLICY"
          --udf-only-root "$UDF_ONLY_ROOT"
          --common-yaml "$ADAPTATIONS_YAML" --skip-connected-cleanup)
    [[ -z "$REUSE_CONSISTENCY" ]] || cmd+=(--reuse-consistency "$REUSE_CONSISTENCY")
  fi
fi

rootleaf_cmd=("$PYTHON" tools/udf_root_leaf_multiband.py
  --sdf-shape "$SDF_DIR"
  --udf-only-root "$UDF_ONLY_ROOT"
  --common-yaml "$ADAPTATIONS_YAML"
  --out "$ROOTLEAF_DIR")
if [[ "$RUN_FUSED" == 1 ]]; then
  printf '[UDF fused] Command:'; printf ' %q' "${cmd[@]}"; printf '\n'
fi
if [[ "$RUN_ROOTLEAF" == 1 ]]; then
  printf '[UDF rootleaf] Command:'; printf ' %q' "${rootleaf_cmd[@]}"; printf '\n'
fi
if [[ "$DRY_RUN" == 1 ]]; then
  echo '[UDF] DRY_RUN=1; model inference was not started.'
  exit 0
fi

# Fused and independent root/leaf outputs use the SAME validated UDF-only assets.
# Neither mesh is used as input to the other. Root/leaf output is never overwritten.
if [[ "$RUN_FUSED" == 1 ]]; then
  "${cmd[@]}"
fi
if [[ "$RUN_ROOTLEAF" == 1 ]]; then
  "${rootleaf_cmd[@]}"
fi
