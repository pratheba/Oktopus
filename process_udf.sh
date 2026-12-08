#!/bin/bash
#export PATH="$PATH:/usr/bin"
#set -euo pipefail

#module load cuda/12.9
#module load gcc/9
#source /home/pselvaraju/miniforge3/etc/profile.d/conda.sh
#conda activate Oktopus

#echo "CONDA_DEFAULT_ENV=$CONDA_DEFAULT_ENV"
#echo "CONDA_PREFIX=$CONDA_PREFIX"
#echo "Python=$CONDA_PREFIX/bin/python"

export PATH="$PATH:/usr/bin"

module load cuda/12.4
module load gcc/9
source /home/pselvaraju/miniforge3/etc/profile.d/conda.sh
conda activate oktopus
#set -euo pipefail
#cd "$(dirname "$0")"

echo "===== CONDOR ENVIRONMENT ====="
hostname
echo "CONDA_PREFIX=$CONDA_PREFIX"
echo "CONDA_DEFAULT_ENV=$CONDA_DEFAULT_ENV"
which python3

"$CONDA_PREFIX/bin/python" -c \
  "import sys, shapely; print(sys.executable); print(shapely.__version__); print(shapely.__file__)"

python3 UDF/preprocess/process_data_3dvec_udf_keep_cylinder.py -r 'Pack3MDataset/UDF' \
  -d 'data_boots2.txt' \
  -ns "[0.04, 0.08, 0.1, 0.3]" \
  -ss 3000000 -sv 400000 -k 12   -w \
  --udf_truncation 0.1


#/usr/bin/time -v "$CONDA_PREFIX/bin/python" SDF/preprocess/process_data_3dvec_closed_v2.py \
#  -r 'Pack3MDataset/' \
#  -d 'data_trex1.txt' \
#  -ns "[0.04, 0.08, 0.1, 0.3]" \
#  -ss 3000000 \
#  -sv 400000 \
#  -k 12 \
#  -w \
#  --closed_mesh_dir closed_sdf_meshes \
#  --use_existing_closed_meshes
