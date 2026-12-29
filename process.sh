#!/usr/bin/env bash
# SDF preprocessing on the reorganized Pack3MDataset layout.
set -euo pipefail
export PATH="$PATH:/usr/bin"
cd "$(dirname "${BASH_SOURCE[0]}")"

module load cuda/12.4
module load gcc/9
source /home/pselvaraju/miniforge3/etc/profile.d/conda.sh
conda activate oktopus

DATASET_ROOT="${DATASET_ROOT:-Pack3MDataset}"
DATA_LIST="${DATA_LIST:-data_armadillo3.txt}"
PYTHON="${CONDA_PREFIX}/bin/python"

echo "[SDF preprocess] dataset=$DATASET_ROOT list=$DATA_LIST"
"$PYTHON" -c 'import sys, shapely; print(sys.executable, shapely.__version__)'

# Read shared mesh/ and parts/ geometry, write ONLY into SDF/<model>/.
# --use_existing_closed_meshes means do not alter the shared closed meshes.
/usr/bin/time -v "$PYTHON" SDF/preprocess/process_data_3dvec_closed_v2.py \
  -r "$DATASET_ROOT/SDF" \
  --dataset_root "$DATASET_ROOT" \
  -d "$DATA_LIST" \
  -ns "[0.04, 0.08, 0.1, 0.3]" \
  -ss 3000000 \
  -sv 400000 \
  -k 12 \
  -w \
  --sdf_chunk_size 10000 \
  --use_existing_closed_meshes
