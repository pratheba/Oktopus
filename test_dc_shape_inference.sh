#!/usr/bin/env bash
# Oktopus: baseline reconstruction of a SINGLE trained SDF shape.
# Same model/MC pipeline as `shape_transform`, but identity YAML means
# absolutely no skeleton deformation, avatar adaptation, or detail tiling.
#
# Boots2 example:
#   SHAPE_NAME=boots_2_v1 bash test_dc_shape_inference.sh
# Any other avatar/accessory:
#   MODEL_CONFIG=config/<your-trained-config>.yaml SHAPE_NAME=<model> bash test_dc_shape_inference.sh
# Compare against stretch using the SAME GRID_SIZE, RESOLUTION, and checkpoint.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="$PATH:/usr/bin"

MODEL_CONFIG="${MODEL_CONFIG:-config/config_grid_b13d3_boots2.yaml}"
IDENTITY_YAML="${IDENTITY_YAML:-exp/train/manipulation/shape_inference_identity.yaml}"
SHAPE_NAME="${SHAPE_NAME:-auto}"
RESOLUTION="${RESOLUTION:-128}"
GRID_SIZE="${GRID_SIZE:-3.0}"
OUT="${OUT:-shape_baseline_r${RESOLUTION}}"
CHECKPOINT="${CHECKPOINT:-final}"
AGENT="${AGENT:-sdf}"
DRY_RUN="${DRY_RUN:-0}"

[[ "$DRY_RUN" == 0 || "$DRY_RUN" == 1 ]] || { echo 'DRY_RUN must be 0 or 1' >&2; exit 2; }
[[ "$AGENT" == sdf || "$AGENT" == sdf_dc ]] || { echo 'AGENT must be sdf or sdf_dc' >&2; exit 2; }
[[ "$RESOLUTION" =~ ^[0-9]+$ && "$RESOLUTION" -ge 2 ]] || { echo 'RESOLUTION must be >= 2' >&2; exit 2; }
[[ -n "$OUT" && "$OUT" != */* && "$OUT" != '.' && "$OUT" != '..' ]] || { echo 'OUT must be a simple run name' >&2; exit 2; }
for file in "$MODEL_CONFIG" "$IDENTITY_YAML" test_dc.py; do
  [[ -f "$file" ]] || { echo "Missing required file: $file" >&2; exit 2; }
done
[[ "$IDENTITY_YAML" == exp/train/manipulation/* ]] || {
  echo 'IDENTITY_YAML must be under exp/train/manipulation/' >&2; exit 2;
}
PYTHON="$(command -v python3)" || { echo 'python3 is not installed' >&2; exit 2; }

# Validate identity semantics so this script cannot silently stretch the shape.
"$PYTHON" - "$IDENTITY_YAML" <<'PY'
import sys, yaml
with open(sys.argv[1], encoding='utf-8') as fp:
    cfg = yaml.safe_load(fp)
if cfg != {}:
    raise SystemExit('ERROR: baseline YAML must contain only {} (no transforms)')
PY

# Read the model's training dataset list, supporting the new Pack3MDataset layout.
SHAPE_NAME="$("$PYTHON" - "$MODEL_CONFIG" "$SHAPE_NAME" <<'PY'
import sys
from pathlib import Path
import yaml
model_config, selected = sys.argv[1:]
with open(model_config, encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
ds = cfg['dataset']
root = Path(ds['root']).expanduser()
if not root.is_absolute():
    root = Path.cwd() / root
list_file = Path(ds['data_path']).expanduser()
if list_file.is_absolute():
    candidates = [list_file]
else:
    candidates = [root / list_file, root.parent / list_file]
source = next((p for p in candidates if p.is_file()), None)
if source is None:
    raise SystemExit('Cannot find dataset model list; checked: ' + ', '.join(map(str, candidates)))
names = []
for line in source.read_text(encoding='utf-8').splitlines():
    line = line.split('#', 1)[0].strip()
    if not line:
        continue
    name = line.split()[0].split('|', 1)[0]
    if name not in names:
        names.append(name)
if selected == 'auto':
    if len(names) != 1:
        raise SystemExit('Dataset list contains multiple shapes: ' + ', '.join(names) +
                         '; set SHAPE_NAME=<exact_name>')
    selected = names[0]
if selected not in names:
    raise SystemExit(f'Shape {selected!r} is absent from {source}; available: {names}')
print(selected)
PY
)"

if [[ "$DRY_RUN" == 0 && "${SKIP_CLUSTER_ENV:-0}" != 1 ]]; then
  if ! type module &>/dev/null && [[ -f /etc/profile.d/modules.sh ]]; then
    source /etc/profile.d/modules.sh
  fi
  if type module &>/dev/null; then
    module load cuda/12.4
    module load gcc/9
  else
    echo "WARNING: module not available; using current environment." >&2
  fi
  if [[ "${CONDA_DEFAULT_ENV:-}" != oktopus ]]; then
    CONDA_SH="/home/pselvaraju/miniforge3/etc/profile.d/conda.sh"
    [[ -f "$CONDA_SH" ]] || { echo "Conda setup not found: $CONDA_SH" >&2; exit 2; }
    source "$CONDA_SH"
    conda activate oktopus
  fi
fi
PYTHON="$(command -v python3)"
REL_YAML="${IDENTITY_YAML#exp/train/manipulation/}"

cmd=("$PYTHON" test_dc.py
  -a "$AGENT" -c "$MODEL_CONFIG" -o "$OUT"
  -s "$SHAPE_NAME" -y "$REL_YAML" -r "$RESOLUTION"
  -ckpt "$CHECKPOINT"
  --operation shape_transform
  --surface-extraction mc
  --grid-size "$GRID_SIZE"
)

printf '[BASELINE] Shape: %s\n' "$SHAPE_NAME"
printf '[BASELINE] Model: %s\n' "$MODEL_CONFIG"
printf '[BASELINE] YAML: %s (identity)\n' "$IDENTITY_YAML"
printf '[BASELINE] Resolution: %s | Grid size: %s | Checkpoint: %s\n' "$RESOLUTION" "$GRID_SIZE" "$CHECKPOINT"
printf '[BASELINE] Command:'; printf ' %q' "${cmd[@]}"; printf '\n'
if [[ "$DRY_RUN" == 1 ]]; then
  echo '[BASELINE] DRY_RUN=1; not starting GPU inference.'
  exit 0
fi
"${cmd[@]}"

mesh="inference/4M/$OUT/$SHAPE_NAME/adapt_${SHAPE_NAME}.ply"
[[ -f "$mesh" ]] || { echo "ERROR: baseline mesh was not written: $mesh" >&2; exit 3; }
"$PYTHON" - "$mesh" <<'PY'
import sys
from pathlib import Path
import trimesh
p = Path(sys.argv[1])
mesh = trimesh.load(str(p), force='mesh', process=False)
nv = len(mesh.vertices)
nf = len(mesh.faces)
print(f'[BASELINE] PLY: {p}\n[BASELINE] vertices={nv}, faces={nf}')
if nf == 0 or nv == 0:
    raise SystemExit('ERROR: PLY exists but is EMPTY. Normal inference failed to extract a surface.')
print(f'[BASELINE] bounds={mesh.bounds.tolist()}')
print('[BASELINE SUCCESS] Nonempty original-shape mesh generated.')
PY
