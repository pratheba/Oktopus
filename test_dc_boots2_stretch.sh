#!/usr/bin/env bash
# Oktopus: transform one learned accessory shape (axial stretch/shrink + detail tiling).
# This is NOT avatar adaptation; do not merge common/fixed YAMLs or require fused meshes.
# Run from anywhere: bash test_dc_boots2_stretch.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="$PATH:/usr/bin"

# ========================== EDIT THESE SETTINGS =============================
SDF_NETWORK_CONFIG="config/config_grid_b13d3_boots2.yaml"  # trained SDF checkpoint config
TRANSFORMATION_YAML="exp/train/manipulation/dec11_transform_boots2_stretch_sdf_optimization.yaml"

# Set to the exact shape name from the model's dataset list, e.g. boots_2_v1.
# "auto" works only if that list contains one unique shape.
SHAPE_NAME="${SHAPE_NAME:-auto}"

# MC preview shares the SAME shape-transform YAML; never merge it with common/fixed.
EXTRACTOR="${EXTRACTOR:-mc}"
case "$EXTRACTOR" in
  mc) DEFAULT_RESOLUTION=128; OUTPUT_SUFFIX=_mc ;;
  ours) DEFAULT_RESOLUTION=2048; OUTPUT_SUFFIX= ;;
  *) echo "EXTRACTOR must be mc or ours" >&2; exit 2 ;;
esac
RESOLUTION="${RESOLUTION:-$DEFAULT_RESOLUTION}"
GRID_SIZE="${GRID_SIZE:-3.0}"                 # extraction cube HALF extent: [-GRID_SIZE, GRID_SIZE]^3
OUT="${OUT:-transform_boots2_stretch${OUTPUT_SUFFIX}_r${RESOLUTION}}"
CHECKPOINT="${CHECKPOINT:-final}"
DRY_RUN="${DRY_RUN:-0}"                        # 1: show command without GPU inference
# MC uses native dense extraction; DCSDD uses cropped streaming.
AGENT=sdf_dc
SURFACE_EXTRACTION="$EXTRACTOR"
DCSDD_REPO="${DCSDD_REPO:-third_party/dcsdd}"
SCRATCH_DIR="${SCRATCH_DIR:-logs}"
FILTER_BATCH_SIZE="${FILTER_BATCH_SIZE:-262144}"
MAX_CROP_GIB="${MAX_CROP_GIB:-64}"
# Same DCSDD settings as test_dc_split.sh.
OUTER_ITERS=5
INNER_ITERS=3
MU=0.5
DC_WEIGHT=0.4
# =============================================================================

[[ "$DRY_RUN" == 0 || "$DRY_RUN" == 1 ]] || { echo 'DRY_RUN must be 0 or 1' >&2; exit 2; }
[[ -n "$OUT" && "$OUT" != */* && "$OUT" != '.' && "$OUT" != '..' ]] || {
  echo 'OUT must be a single run name, not a path' >&2; exit 2;
}
[[ "$RESOLUTION" =~ ^[0-9]+$ && "$RESOLUTION" -ge 2 ]] || { echo 'RESOLUTION must be >= 2' >&2; exit 2; }

for path in "$SDF_NETWORK_CONFIG" "$TRANSFORMATION_YAML" test_dc.py; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done

# Require the rebased streaming implementation rather than falling back to a dense grid.
if [[ "$EXTRACTOR" == ours ]] && { [[ ! -f src/app/shape_transform_stream.py ]] || ! grep -q -- '--shape-transform-stream' test_dc.py; }; then
  echo 'Missing streaming transform implementation. Apply oktopus_shape_transform_stream_rebased.patch first.' >&2
  exit 2
fi
if [[ "$DRY_RUN" == 0 ]]; then
  [[ "$EXTRACTOR" != ours || -d "$DCSDD_REPO" ]] || { echo "Missing DCSDD repository: $DCSDD_REPO" >&2; exit 2; }
  mkdir -p "$SCRATCH_DIR"
fi

# Initialize the cluster's CUDA/Conda environment only for a real run.
if [[ "$DRY_RUN" == 0 && "${SKIP_CLUSTER_ENV:-0}" != 1 ]]; then
  if ! type module &>/dev/null && [[ -f /etc/profile.d/modules.sh ]]; then
    source /etc/profile.d/modules.sh
  fi
  if type module &>/dev/null; then
    module load cuda/12.4
    module load gcc/9
  else
    echo "WARNING: 'module' unavailable; using current environment." >&2
  fi
  if [[ "${CONDA_DEFAULT_ENV:-}" != oktopus ]]; then
    CONDA_SH="/home/pselvaraju/miniforge3/etc/profile.d/conda.sh"
    [[ -f "$CONDA_SH" ]] || { echo "Conda initialization not found: $CONDA_SH" >&2; exit 2; }
    source "$CONDA_SH"
    conda activate oktopus
  fi
fi

# Select a single shape from the trained model's data list, or validate SHAPE_NAME.
# Supports both Pack3MDataset/SDF/<list> and Pack3MDataset/<list>.
# Avoid relying on shape names or counts (boots can contain 1, 2, or 3 curves).
PYTHON="$(command -v python3)" || { echo 'python3 is unavailable' >&2; exit 2; }
SHAPE_NAME="$("$PYTHON" - "$SDF_NETWORK_CONFIG" "$SHAPE_NAME" <<'PY'
import sys
from pathlib import Path
import yaml

config_file, requested = sys.argv[1:]
with open(config_file, encoding='utf-8') as fp:
    cfg = yaml.safe_load(fp)
ds = cfg['dataset']
root = Path(ds['root']).expanduser()
if not root.is_absolute():
    root = Path.cwd() / root
p = Path(ds['data_path']).expanduser()
candidates = [p] if p.is_absolute() else [root / p, root.parent / p]
found = next((candidate for candidate in candidates if candidate.is_file()), None)
if found is None:
    raise SystemExit('Model list not found. Checked: ' + ', '.join(map(str, candidates)) +
                     '\nUpdate dataset.root / dataset.data_path in ' + config_file)
shapes = []
for line in found.read_text(encoding='utf-8').splitlines():
    line = line.split('#', 1)[0].strip()
    if line:
        name = line.split()[0].split('|', 1)[0]
        if name not in shapes:
            shapes.append(name)
if not shapes:
    raise SystemExit('No shapes found in model list: ' + str(found))
if requested == 'auto':
    if len(shapes) != 1:
        raise SystemExit('Model list has multiple shapes: ' + ', '.join(shapes) +
                         '\nSet SHAPE_NAME=<exact_name> before running this script.')
    requested = shapes[0]
if requested not in shapes:
    raise SystemExit('SHAPE_NAME=' + repr(requested) + ' not found in ' + str(found) +
                     '\nAvailable shapes: ' + ', '.join(shapes))
print(requested)
PY
)"

# test_dc.py resolves -y relative to exp/train/manipulation/.
TRANSFORM_RELATIVE="${TRANSFORMATION_YAML#exp/train/manipulation/}"
[[ "$TRANSFORM_RELATIVE" != "$TRANSFORMATION_YAML" ]] || {
  echo 'TRANSFORMATION_YAML must be under exp/train/manipulation/' >&2; exit 2;
}

cmd=("$PYTHON" -u test_dc.py
  -a "$AGENT"
  -c "$SDF_NETWORK_CONFIG"
  -o "$OUT"
  -s "$SHAPE_NAME"
  -y "$TRANSFORM_RELATIVE"
  -r "$RESOLUTION"
  -ckpt "$CHECKPOINT"
  --operation shape_transform
  --surface-extraction "$SURFACE_EXTRACTION"
  --grid-size "$GRID_SIZE"
  --dcsdd-repo "$DCSDD_REPO"
  --dcsdd-methods ours
  --dcsdd-outer-iters "$OUTER_ITERS"
  --dcsdd-inner-iters "$INNER_ITERS"
  --dcsdd-mu "$MU"
  --dcsdd-dc-weight "$DC_WEIGHT"
  --dcsdd-verbose
  --shape-transform-stream
  --dcsdd-filter-batch-size "$FILTER_BATCH_SIZE"
  --sdf-grid-memmap-dir "$SCRATCH_DIR"
  --shape-transform-max-crop-gib "$MAX_CROP_GIB"

)
# MC is dense/native at low resolution. Do not send it through DCSDD streaming.
if [[ "$EXTRACTOR" == mc ]]; then
  cmd=("$PYTHON" -u test_dc.py
    -a sdf_dc -c "$SDF_NETWORK_CONFIG" -o "$OUT"
    -s "$SHAPE_NAME" -y "$TRANSFORM_RELATIVE"
    -r "$RESOLUTION" -ckpt "$CHECKPOINT"
    --operation shape_transform --surface-extraction mc
    --shape-transform-dense --grid-size "$GRID_SIZE")
fi

printf '[STRETCH] Shape:       %s\n' "$SHAPE_NAME"
printf '[STRETCH] Model config:%s\n' " $SDF_NETWORK_CONFIG"
printf '[STRETCH] YAML:        %s\n' "$TRANSFORMATION_YAML"
printf '[STRETCH] Resolution:  %s  Grid size: %s\n' "$RESOLUTION" "$GRID_SIZE"
printf '[STRETCH] Backend:     %s\n' "$EXTRACTOR"
printf '[STRETCH] Command:'; printf ' %q' "${cmd[@]}"; printf '\n'

if [[ "$DRY_RUN" == 1 ]]; then
  echo '[STRETCH] DRY_RUN=1; model inference was not started.'
  exit 0
fi
"${cmd[@]}"

result="inference/4M/$OUT/$SHAPE_NAME/adapt_${SHAPE_NAME}.ply"
if [[ "$EXTRACTOR" == mc ]]; then
  [[ -s "$result" ]] || { echo "[STRETCH ERROR] MC mesh missing: $result" >&2; exit 3; }
  printf '[STRETCH SUCCESS] MC mesh: %s\n' "$result"
  exit 0
fi
ours_result="inference/4M/$OUT/$SHAPE_NAME/shape_transform/shape_transform_ours_${CHECKPOINT}_mesh${RESOLUTION}.ply"
if [[ ! -s "$result" || ! -s "$ours_result" ]]; then
  echo "[STRETCH ERROR] Expected DCSDD mesh outputs not found:" >&2
  printf '  %s\n' "$result" "$ours_result" >&2
  exit 3
fi
printf '[STRETCH SUCCESS] DCSDD diagnostic mesh: %s\n' "$ours_result"
printf '[STRETCH SUCCESS] Final transformed SDF mesh: %s\n' "$result"
