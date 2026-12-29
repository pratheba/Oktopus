#!/usr/bin/env bash
# Oktopus SDF inference from:
#   (1) ADAPTATIONS_YAML   <- YOU EDIT THIS FILE (any filename)
#   (2) SDF_FIXED_YAML    <- fixed settings (file selected explicitly)
#   (3) SDF_COMBINED_YAML <- output path (selected explicitly)
# Separately, SDF_NETWORK_CONFIG points to the TRAINED SDF MODEL config (-c).
# Run from your repository root: bash test_dc_split.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="$PATH:/usr/bin"

# ======================== EDIT THESE SETTINGS =========================
CASE="dec02_adapt_devil_puffer"
ADAPTATIONS_YAML="exp/train/manipulation/common/${CASE}.yaml"
SDF_FIXED_YAML="exp/train/manipulation/fixed/sdf.yaml"
SDF_COMBINED_YAML="exp/train/manipulation/sdf/${CASE}_sdf_optimization.yaml"
SDF_SETTINGS_KEY="$CASE"   # key inside fixed/sdf.yaml; independent of filenames
SDF_NETWORK_CONFIG="config/config_grid_b13d3_devil_puffer.yaml"  # trained model (-c)

RESOLUTION="${RESOLUTION:-256}"
EXTRACTOR="${EXTRACTOR:-mc}"
case "$EXTRACTOR" in
  mc)
    EXPECT_FUSED=0  # Native MC root/leaf output is separate; no 0087 global union.
    SDF_COMBINED_YAML="exp/train/manipulation/sdf/${CASE}_mc_sdf_optimization.yaml"
    OUT="adapt_devil_puffer_mc_r${RESOLUTION}"
    ;;
  ours)
    EXPECT_FUSED=1  # Keep the existing DCSDD fused-exterior diagnostics.
    OUT="adapt_devil_puffer_sdf_r${RESOLUTION}"
    ;;
  *) echo "EXTRACTOR must be mc or ours" >&2; exit 2 ;;
esac

OUT="${SDF_OUT_OVERRIDE:-$OUT}"
CHECKPOINT="final"
DRY_RUN="${DRY_RUN:-0}"  # 1 = show command and generated YAML, 0 = inference

DCSDD_REPO="third_party/dcsdd"
SCRATCH_DIR="logs"
OUTER_ITERS=5
INNER_ITERS=3
# ======================================================================

# No case matching or filename-derived configuration selection.
[[ "$DRY_RUN" == 0 || "$DRY_RUN" == 1 ]] || { echo 'DRY_RUN must be 0 or 1' >&2; exit 2; }
[[ "$EXPECT_FUSED" == 0 || "$EXPECT_FUSED" == 1 ]] || { echo 'EXPECT_FUSED must be 0 or 1' >&2; exit 2; }
[[ -n "$OUT" && "$OUT" != */* && "$OUT" != '.' && "$OUT" != '..' ]] || {
  echo 'OUT must be a single run name (not a path)' >&2; exit 2;
}
[[ "$(dirname "$SDF_COMBINED_YAML")" == "exp/train/manipulation/sdf" ]] || {
  echo 'SDF_COMBINED_YAML must be under exp/train/manipulation/sdf/ for test_dc.py' >&2; exit 2;
}
for path in "$ADAPTATIONS_YAML" "$SDF_FIXED_YAML" "tools/build_split_manipulation.py" "$SDF_NETWORK_CONFIG"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done

# For actual GPU runs, initialize the same cluster environment as your original script.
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

# Explicit paths are the entire contract. No --case and no --stage.
info=$("$PYTHON" tools/build_split_manipulation.py \
  --adaptations "$ADAPTATIONS_YAML" \
  --fixed "$SDF_FIXED_YAML" \
  --output "$SDF_COMBINED_YAML" \
  --settings-key "$SDF_SETTINGS_KEY" --print-info)
IFS='|' read -r BUILT_SOURCE SHAPE BUILT_FILENAME FP <<< "$info"
[[ "$BUILT_FILENAME" == "$(basename "$SDF_COMBINED_YAML")" && -n "$SHAPE" && -n "$FP" ]] || {
  echo 'ERROR: combined YAML generator returned unexpected output' >&2; exit 2
}
[[ -f "$SDF_COMBINED_YAML" ]] || { echo "Missing combined SDF YAML: $SDF_COMBINED_YAML" >&2; exit 2; }

# Inspect the stage-specific options from the assembled SDF YAML.
settings=$("$PYTHON" - "$SDF_COMBINED_YAML" "$EXPECT_FUSED" <<'PY'
import sys, yaml
filename, expect = sys.argv[1:]
with open(filename, encoding='utf-8') as f:
    data = yaml.safe_load(f)
if expect == '1' and data.get('sdf_fused_exterior_0087') is not True:
    raise SystemExit('ERROR: EXPECT_FUSED=1 requires sdf_fused_exterior_0087: true in fixed SDF settings')
keys = ('dcsdd_bounded_filtering', 'dcsdd_fast_bbox_marking',
        'dcsdd_crop_grid', 'sdf_localize_after_gate', 'sdf_fused_exterior_0087')
print('|'.join('true' if data.get(key, False) else 'false' for key in keys))
PY
)
IFS='|' read -r BOUND FAST CROP AFTER FUSED <<< "$settings"

printf '\n[SDF] Editable YAML:       %s\n' "$ADAPTATIONS_YAML"
printf '[SDF] Fixed SDF YAML:      %s (profile %s)\n' "$SDF_FIXED_YAML" "$SDF_SETTINGS_KEY"
printf '[SDF] Combined YAML (-y):  %s\n' "$SDF_COMBINED_YAML"
printf '[SDF] Model config (-c):   %s\n' "$SDF_NETWORK_CONFIG"
printf '[SDF] Shape: %-19s Output: %s  Resolution: %s\n' "$SHAPE" "$OUT" "$RESOLUTION"
printf '[SDF] Fingerprint: %s\n' "$FP"

cmd=("$PYTHON" test_dc.py -c "$SDF_NETWORK_CONFIG" -o "$OUT"
     -s "$SHAPE" -y "${SDF_COMBINED_YAML#exp/train/manipulation/}" -r "$RESOLUTION"
     -ckpt "$CHECKPOINT" -a sdf_dc
     --dcsdd-repo "$DCSDD_REPO" --dcsdd-methods ours
     --dcsdd-outer-iters "$OUTER_ITERS" --dcsdd-inner-iters "$INNER_ITERS"
     --dcsdd-mu 0.5 --dcsdd-dc-weight 0.4 --dcsdd-verbose
     --sdf-grid-memmap-dir "$SCRATCH_DIR" --surface-extraction ours
     --dcsdd-filter-batch-size 262144)
[[ "$BOUND" == true ]] && cmd+=(--dcsdd-bounded-filtering)
[[ "$FAST" == true ]] && cmd+=(--dcsdd-fast-bbox-marking)
[[ "$CROP" == true ]] && cmd+=(--dcsdd-crop-grid)
[[ "$AFTER" == true ]] && cmd+=(--sdf-localize-after-gate)

printf '[SDF] Command:'; printf ' %q' "${cmd[@]}"; printf '\n'
if [[ "$DRY_RUN" == 1 ]]; then
  echo '[SDF] DRY_RUN=1; model inference was not started.'
  exit 0
fi
[[ -d "$DCSDD_REPO" ]] || { echo "DCSDD repo missing: $DCSDD_REPO" >&2; exit 2; }
mkdir -p "$SCRATCH_DIR"
"${cmd[@]}"

if [[ "$FUSED" == true ]]; then
  base="inference/4M/$OUT/$SHAPE"
  [[ -s "$base/riggable_fused_sdf_exterior.ply" ]] || {
    echo "Fused SDF mesh missing: $base/riggable_fused_sdf_exterior.ply" >&2; exit 3;
  }
  [[ -s "$base/root_leaves_ownership.json" ]] || {
    echo "Ownership manifest missing: $base/root_leaves_ownership.json" >&2; exit 3;
  }
  [[ -d "$base/riggable_parts" ]] || {
    echo "Riggable parts missing: $base/riggable_parts" >&2; exit 3;
  }
  echo "[SDF SUCCESS] Fused output: $base"
fi
