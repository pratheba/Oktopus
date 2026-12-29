#!/usr/bin/env bash
# UDF preprocessing on the reorganized Pack3MDataset layout.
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

echo "[UDF preprocess] dataset=$DATASET_ROOT list=$DATA_LIST"
"$PYTHON" -c 'import sys, shapely; print(sys.executable, shapely.__version__)'

# Use original OPEN parts/ triangles; no SDF caps or mesh closure.
# Write ONLY into UDF/<model>/.
/usr/bin/time -v "$PYTHON" UDF/preprocess/process_data_3dvec_udf_keep_cylinder.py \
  -r "$DATASET_ROOT/UDF" \
  --dataset_root "$DATASET_ROOT" \
  -d "$DATA_LIST" \
  -ns "[0.04, 0.08, 0.1, 0.3]" \
  -ss 3000000 \
  -sv 400000 \
  -k 12 \
  -w \
  --udf_truncation 0.1
