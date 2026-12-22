#!/bin/bash
export PATH="$PATH:/usr/bin"

module load cuda/12.1
module load gcc/9
source /home/pselvaraju/miniforge3/etc/profile.d/conda.sh
conda activate Oktopus

#python3 inference_3dvec.py -ck 'checkpoints' -ckpt 'train' -c 'config/config_grid_b3d3_32x32x32_64x64x256_reducedim_base2000.yaml' -o 'inference_b3d3_32x32x32_64x64x256_reducedim_base2000'
python3 inference_3dvec_dc.py   -c config/config_grid_b13d3_boots2.yaml   -ckpt final   -y dec11_transform_boots2_sdf_optimization.yaml   -s boots_2_v1   -o inference_dc_boots2_128   -r 128 \
    --surface-extraction run_ours \
    --dcsdd-methods ours \
    --dcsdd-repo third_party/dcsdd \
    --level 0.0 \
    --dcsdd-verbose

#python3 inference_3dvec_nsdudf.py   -c config/config_udf_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y udf_adapt_oktopus_puffer_body.yaml   -s oktopus_9_v1   -o inference_nsdudf_okto_puffer_64   -r 128     --nsdudf-grid 65  --nsdudf-gradient-mode finite_difference    --nsdudf-oracle-chunk-size 16384     --udf-batch-size 32768 --nsdudf-repo third_party/nsdudf/ --udf-cleanup
