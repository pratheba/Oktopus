#!/bin/bash
export PATH="$PATH:/usr/bin"

module load cuda/12.4
module load gcc/9
source /home/pselvaraju/miniforge3/etc/profile.d/conda.sh
conda activate Oktopus


#python test_dc.py     -c config/config_grid_b13d3_oktopus_puffer.yaml     -o test_adapt_oktopus_puffer_t1_dcsdd_r512     -s oktopus_9_v1     -y adapt_oktopus_puffer_t1.yaml     -r 512     -ckpt final     --dcsdd-repo /fast/pselvaraju/Oktopus_now/third_party/dcsdd     --dcsdd-methods dc,ours     --dcsdd-outer-iters 10 --dcsdd-mu 0.5   --dcsdd-dc-weight 0.4 --dcsdd-inner-iters 10     --dcsdd-verbose



python test_dc.py \
    -c config/config_grid_b13d3_oktopus_puffer.yaml \
    -s oktopus_9_v1 \
    -y adapt_oktopus_puffer_full_0067_sdf_safe.yaml \
    -o adapt_oktopus_puffer_optim_r2048 \
    -r 2048 \
    -ckpt final \
    -a sdf_dc \
    --dcsdd-repo /fast/pselvaraju/Oktopus_now/third_party/dcsdd \
    --dcsdd-methods ours \
    --dcsdd-outer-iters 5 \
    --dcsdd-inner-iters 3 \
    --dcsdd-mu 0.5 \
    --dcsdd-dc-weight 0.4 \
    --dcsdd-verbose \
    --sdf-grid-memmap-dir /fast/pselvaraju/Oktopus_now/logs \
    --dcsdd-crop-grid \
    --dcsdd-fast-bbox-marking \
    --dcsdd-bounded-filtering \
    --dcsdd-filter-batch-size 262144 \
    --sdf-localize-after-gate \
    --surface-extraction ours

#bash test_dc_oct22.sh \
#  --case oktopus_cone \
#  --yaml oct22_adapt_oktopus_cone_post_sdf_sdf_optimization.yaml \ 
#  --config config/config_grid_b13d3_oktopus_cone.yaml \
#  --shape oktopus_9_v1 \
#  --resolution 128 \
#  --require-fused \
#  --out adapt_oktopus_cone_r128
#
