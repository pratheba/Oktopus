#!/bin/bash
export PATH="$PATH:/usr/bin"

module load cuda/12.9
module load gcc/9
source /home/pselvaraju/miniforge3/etc/profile.d/conda.sh
conda activate Oktopus

adaptation=dec02_adapt_devil_puffer

python3 tools/build_split_manipulation.py \
  --adaptations exp/train/manipulation/common/${adaptation}.yaml \
  --fixed exp/train/manipulation/fixed/sdf.yaml \
  --output exp/train/manipulation/sdf/${adaptation}_sdf_optimization.yaml

python3 tools/build_split_manipulation.py \
  --adaptations exp/train/manipulation/common/${adaptation}.yaml \
  --fixed exp/train/manipulation/fixed/udf.yaml \
  --output exp/train/manipulation/${adaptation}_udf_optimization.yaml
