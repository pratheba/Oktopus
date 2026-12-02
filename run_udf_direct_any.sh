#!/usr/bin/env bash
# Run Oktopus 0107-style direct UDF cutting on an existing SDF adaptation.
#
# Usage example (from the Oktopus repository root):
#   bash run_udf_direct_any.sh --case trex_puffer \
#     --sdf-run adapt_trex1_puffer_sdf_r128 \
#     --config config/config_udf_grid_b13d3_trex1_puffer.yaml \
#     --resolution 128 --allow-uncalibrated-nonbody
#
# This does NOT train or run independent UDF mesh inference. It loads the
# already-trained joint UDF checkpoint using --config and --ckpt.
set -euo pipefail

usage() {
  cat <<'HELP'
Usage:
  bash run_udf_direct_any.sh --case CASE --sdf-run RUN --config CONFIG [options]

Cases:
  oktopus_puffer
  trex_dress       trex_puffer       trex_boots
  armadillo_dress  armadillo_puffer  armadillo_boots
  devil_puffer     devil_boots
  custom           (requires --shape SHAPE and --yaml FILE)

Required:
  --case CASE             Avatar/accessory combination, or custom
  --sdf-run RUN           Exact existing SDF inference run name (not a path)
  --config CONFIG         Joint UDF training YAML, relative to repository root

Options:
  --out NAME              New output run (default: RUN_udf_direct)
  --resolution N          Same resolution as SDF inference (default: 128)
  --model-size NAME       Inference directory, e.g. 4M (default: 4M)
  --ckpt NAME             Trained UDF checkpoint tag (default: final)
  --parts PARTS           all or comma-separated part names (default: all)
  --face-batch-size N     Direct UDF face batch size (default: 16384)
  --allow-uncalibrated-nonbody
                          Required by the Python runner for --parts all/non-body
                          (experimental; thresholds were body-calibrated)
  --skip-connected-cleanup
  --dry-run               Show runner command without launching UDF inference
  --shape SHAPE           Avatar dataset shape; use with --case custom
  --yaml FILE             Direct-cutting YAML file; overrides case default
                          Can be a basename or sdf_udf/FILE
  --repo-root PATH        Repository root (default: directory containing this script)
  -h, --help              Show this help

Important:
  * Requires SDF output: riggable_fused_sdf_exterior.ply,
    root_leaves_ownership.json, and riggable_parts/.
  * --config must point to the TRAINED joint avatar+accessory UDF model's YAML.
  * The runner only accepts YAML basenames at exp/train/manipulation/.
    This wrapper creates a persistent symlink to a YAML in sdf_udf/ when needed.
  * Run with BASH, not `sh`.
HELP
}

CASE=''
SDF_RUN=''
CONFIG=''
OUT=''
RESOLUTION=128
MODEL_SIZE=4M
CKPT=final
PARTS=all
FACE_BATCH_SIZE=16384
ALLOW_NONBODY=0
DRY_RUN=0
SKIP_CLEANUP=0
OVERRIDE_SHAPE=''
OVERRIDE_YAML=''
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

require_arg() {
  if [[ $# -lt 2 || -z ${2:-} ]]; then
    echo "ERROR: Missing value after $1" >&2
    exit 2
  fi
}
while (($#)); do
  case "$1" in
    --case|--sdf-run|--config|--out|--resolution|--model-size|--ckpt|--parts|--face-batch-size|--shape|--yaml|--repo-root)
      require_arg "$@"
      key=$1; val=$2; shift 2
      case "$key" in
        --case) CASE=$val;;
        --sdf-run) SDF_RUN=$val;;
        --config) CONFIG=$val;;
        --out) OUT=$val;;
        --resolution) RESOLUTION=$val;;
        --model-size) MODEL_SIZE=$val;;
        --ckpt) CKPT=$val;;
        --parts) PARTS=$val;;
        --face-batch-size) FACE_BATCH_SIZE=$val;;
        --shape) OVERRIDE_SHAPE=$val;;
        --yaml) OVERRIDE_YAML=$val;;
        --repo-root) REPO_ROOT=$val;;
      esac
      ;;
    --allow-uncalibrated-nonbody) ALLOW_NONBODY=1; shift;;
    --dry-run) DRY_RUN=1; shift;;
    --skip-connected-cleanup) SKIP_CLEANUP=1; shift;;
    -h|--help) usage; exit 0;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2;;
  esac
done

[[ -n $CASE && -n $SDF_RUN && -n $CONFIG ]] || {
  echo 'ERROR: --case, --sdf-run and --config are required.' >&2
  usage >&2; exit 2
}

case "$CASE" in
  oktopus_puffer) SHAPE=oktopus_9_v1; YAML=oct22_adapt_oktopus_puffer_full_udf_fused_0092.yaml;;
  trex_dress) SHAPE=trex_9_v1; YAML=nov25_trex_dress_sdf_udf.yaml;;
  trex_puffer) SHAPE=trex_9_v1; YAML=nov25_trex_puffer_sdf_udf.yaml;;
  trex_boots) SHAPE=trex_9_v1; YAML=nov25_trex_boots_sdf_udf.yaml;;
  armadillo_dress) SHAPE=armadillo_13_v1; YAML=nov25_armadillo_dress_sdf_udf.yaml;;
  armadillo_puffer) SHAPE=armadillo_13_v1; YAML=nov25_armadillo_puffer_sdf_udf.yaml;;
  armadillo_boots) SHAPE=armadillo_13_v1; YAML=nov25_armadillo_boots_sdf_udf.yaml;;
  devil_puffer) SHAPE=devil_23_v1; YAML=dec02_devil_puffer_sdf_udf.yaml;;
  devil_boots) SHAPE=devil_23_v1; YAML=dec02_devil_boots_sdf_udf.yaml;;
  custom) SHAPE=''; YAML='';;
  *) echo "ERROR: Unknown --case: $CASE" >&2; exit 2;;
esac
[[ -z $OVERRIDE_SHAPE ]] || SHAPE=$OVERRIDE_SHAPE
[[ -z $OVERRIDE_YAML ]] || YAML=$OVERRIDE_YAML
[[ -n $SHAPE && -n $YAML ]] || { echo 'ERROR: --case custom requires --shape and --yaml.' >&2; exit 2; }
OUT=${OUT:-${SDF_RUN}_udf_direct}

# The Python runner requires single directory names for --sdf-run/--out/--shape.
for value in "$SDF_RUN" "$OUT" "$SHAPE" "$MODEL_SIZE"; do
  [[ $value != '.' && $value != '..' && $value != */* && -n $value ]] || {
    echo "ERROR: Invalid directory name: $value" >&2; exit 2;
  }
done
[[ $RESOLUTION =~ ^[0-9]+$ && $RESOLUTION -gt 0 ]] || { echo 'ERROR: --resolution must be positive.' >&2; exit 2; }
[[ $FACE_BATCH_SIZE =~ ^[0-9]+$ && $FACE_BATCH_SIZE -gt 0 ]] || { echo 'ERROR: --face-batch-size must be positive.' >&2; exit 2; }

if [[ $PARTS == all || $PARTS == *,* || $PARTS != body ]]; then
  if (( ! ALLOW_NONBODY )); then
    echo 'ERROR: --parts all/non-body needs --allow-uncalibrated-nonbody (experimental thresholds).' >&2
    exit 2
  fi
fi

REPO_ROOT="$(cd -- "$REPO_ROOT" && pwd)"
YAML_DIR="$REPO_ROOT/exp/train/manipulation"
if [[ -f "$REPO_ROOT/tools/udf_run_direct.py" ]]; then
  RUNNER="$REPO_ROOT/tools/udf_run_direct.py"
elif [[ -f "$REPO_ROOT/tools/udf_0100_run_direct.py" ]]; then
  RUNNER="$REPO_ROOT/tools/udf_0100_run_direct.py"
else
  echo "ERROR: Expected tools/udf_run_direct.py or tools/udf_0100_run_direct.py in $REPO_ROOT" >&2
  exit 2
fi

# The existing Python runner rejects nested --yaml paths. Resolve a YAML from
# sdf_udf/ and keep a stable root-level symlink, without overwriting anything.
YAML_BASE="$(basename -- "$YAML")"
case "$YAML" in
  "$YAML_BASE")
    if [[ -f "$YAML_DIR/$YAML_BASE" ]]; then
      YAML_SOURCE="$YAML_DIR/$YAML_BASE"
    else
      YAML_SOURCE="$YAML_DIR/sdf_udf/$YAML_BASE"
    fi
    ;;
  sdf_udf/*)
    [[ "$YAML" == "sdf_udf/$YAML_BASE" ]] || { echo "ERROR: --yaml must be a basename or sdf_udf/BASENAME" >&2; exit 2; }
    YAML_SOURCE="$YAML_DIR/$YAML"
    ;;
  *) echo "ERROR: --yaml must be a basename or sdf_udf/BASENAME" >&2; exit 2;;
esac
[[ -f $YAML_SOURCE ]] || { echo "ERROR: Direct-UDF YAML not found: $YAML_SOURCE" >&2; exit 2; }
if [[ ! -e "$YAML_DIR/$YAML_BASE" && ! -L "$YAML_DIR/$YAML_BASE" ]]; then
  ln -s "sdf_udf/$YAML_BASE" "$YAML_DIR/$YAML_BASE"
  echo "Created YAML alias: exp/train/manipulation/$YAML_BASE -> sdf_udf/$YAML_BASE"
elif [[ "$YAML_SOURCE" != "$YAML_DIR/$YAML_BASE" && ! "$YAML_DIR/$YAML_BASE" -ef "$YAML_SOURCE" ]]; then
  echo "ERROR: A different flat YAML already exists at $YAML_DIR/$YAML_BASE" >&2
  echo 'Resolve this name collision manually; no files were overwritten.' >&2
  exit 2
fi

[[ $CONFIG != /* ]] || { echo 'ERROR: --config must be repository-relative, e.g. config/config_udf_....yaml' >&2; exit 2; }
[[ -f "$REPO_ROOT/$CONFIG" ]] || { echo "ERROR: UDF training YAML missing: $REPO_ROOT/$CONFIG" >&2; exit 2; }
PYTHON=${PYTHON:-python3}
command -v "$PYTHON" >/dev/null || { echo "ERROR: Python interpreter unavailable: $PYTHON" >&2; exit 2; }

# Validate shape correspondence in YAML before costly model inference.
"$PYTHON" - "$YAML_DIR/$YAML_BASE" "$SHAPE" <<'PY'
import sys
import yaml
path, shape = sys.argv[1:]
with open(path, encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
if not isinstance(cfg, dict) or not cfg.get('adaptations'):
    raise SystemExit(f'ERROR: {path} has no adaptation list')
for i, ad in enumerate(cfg['adaptations']):
    if not isinstance(ad, dict) or not str(ad.get('target_key', '')).startswith(shape + '|'):
        raise SystemExit(f'ERROR: adaptation[{i}] target_key does not match --shape {shape!r}')
if not isinstance(cfg.get('root_leaves'), dict):
    raise SystemExit(f'ERROR: {path} lacks root_leaves ownership configuration')
print(f'Validated direct-UDF YAML: {len(cfg["adaptations"])} adaptations, shape={shape}')
PY

SDF_DIR="$REPO_ROOT/inference/$MODEL_SIZE/$SDF_RUN/$SHAPE"
DEST_DIR="$REPO_ROOT/inference/$MODEL_SIZE/$OUT/$SHAPE"
if (( ! DRY_RUN )); then
  for required in riggable_fused_sdf_exterior.ply root_leaves_ownership.json; do
    [[ -f "$SDF_DIR/$required" ]] || { echo "ERROR: Missing SDF asset: $SDF_DIR/$required" >&2; exit 2; }
  done
  [[ -d "$SDF_DIR/riggable_parts" ]] || { echo "ERROR: Missing SDF parts folder: $SDF_DIR/riggable_parts" >&2; exit 2; }
  [[ ! -e "$DEST_DIR" ]] || { echo "ERROR: Output already exists: $DEST_DIR. Use --out with a new name." >&2; exit 2; }
fi

printf '\nCASE=%s  SHAPE=%s  RES=%s  MODEL=%s\n' "$CASE" "$SHAPE" "$RESOLUTION" "$MODEL_SIZE"
printf 'SDF input  : %s\n' "$SDF_DIR"
printf 'UDF YAML   : %s\n' "$YAML_BASE"
printf 'UDF config : %s\n' "$CONFIG"
printf 'UDF ckpt   : %s\n' "$CKPT"
printf 'Output     : %s\n\n' "$DEST_DIR"

cmd=("$PYTHON" "$RUNNER"
  --sdf-run "$SDF_RUN" --out "$OUT" --shape "$SHAPE"
  --model-size "$MODEL_SIZE" --resolution "$RESOLUTION"
  --yaml "$YAML_BASE" --config "$CONFIG"
  --parts "$PARTS" --ckpt "$CKPT"
  --face-batch-size "$FACE_BATCH_SIZE")
(( ALLOW_NONBODY )) && cmd+=(--allow-uncalibrated-nonbody)
(( SKIP_CLEANUP )) && cmd+=(--skip-connected-cleanup)
(( DRY_RUN )) && cmd+=(--dry-run)
cd -- "$REPO_ROOT"
"${cmd[@]}"
