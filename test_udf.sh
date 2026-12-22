#!/bin/bash
export PATH="$PATH:/usr/bin"

module load cuda/12.9
module load gcc/9
source /home/pselvaraju/miniforge3/etc/profile.d/conda.sh
conda activate Oktopus

#python3 test.py   -c config/config_udf_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y udf_adapt_oktopus_puffer_t1.yaml   -s oktopus_9_v1   -o test_udf_grid_256   -r 256  -a udf
#python3 test.py   -c config/config_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y adapt_oktopus_puffer_t1.yaml   -s oktopus_9_v1   -o adapt_oktopus_puffer_t1 -r 256  -a sdf &
#python3 test.py   -c config/config_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y adapt_oktopus_puffer_t2.yaml   -s oktopus_9_v1   -o adapt_oktopus_puffer_t2 -r 256  -a sdf &
#python3 test.py   -c config/config_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y adapt_oktopus_puffer_t3.yaml   -s oktopus_9_v1   -o adapt_oktopus_puffer_t3 -r 256  -a sdf &
#python3 test.py   -c config/config_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y adapt_oktopus_puffer_t4.yaml   -s oktopus_9_v1   -o adapt_oktopus_puffer_t4 -r 256  -a sdf &
#python3 test.py   -c config/config_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y adapt_oktopus_puffer_t5.yaml   -s oktopus_9_v1   -o adapt_oktopus_puffer_t5 -r 256  -a sdf &
#python3 test.py   -c config/config_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y adapt_oktopus_puffer_t6.yaml   -s oktopus_9_v1   -o adapt_oktopus_puffer_t6 -r 256  -a sdf &
#python3 test.py   -c config/config_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y adapt_oktopus_puffer_t7.yaml   -s oktopus_9_v1   -o adapt_oktopus_puffer_t7 -r 256  -a sdf &
#python3 test.py   -c config/config_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y adapt_oktopus_puffer_t8.yaml   -s oktopus_9_v1   -o adapt_oktopus_puffer_t8 -r 256  -a sdf
#python test_nsdudf.py \
#    -c config/config_udf_grid_b13d3_oktopus_puffer.yaml \
#    -o adapt_nsdudf_okto_puffer_64 \
#    -s oktopus_9_v1 \
#    -y udf_adapt_oktopus_puffer_body.yaml \
#    -ckpt final \
#    -r 256 \
#    --nsdudf-repo third_party/nsdudf \
#    --nsdudf-grid 65 \
#    --nsdudf-gradient-mode finite_difference \
#    --nsdudf-mesher marching_cubes \
#    --nsdudf-oracle-chunk-size 8192 \
#    --nsdudf-offset-world 0.1 \
#    --udf-batch-size 32768 \
#    --udf-cleanup



resolution=256

#for tag in t1 t2 t3 t4 t5 t6 t7 t8 body; do
#    yaml="udf_adapt_oktopus_puffer_${tag}.yaml"
for tag in all; do
    yaml="udf_adapt_oktopus_puffer.yaml"
    output="test_udf_adapt_oktopus_puffer_${tag}"
    logfile="logs/${tag}_r${resolution}.log"

    python3 -u test_nsdudf.py \
        -c config/config_udf_grid_b13d3_oktopus_puffer.yaml \
        -ckpt final \
        -y "${yaml}" \
        -s oktopus_9_v1 \
        -o "${output}" \
        -r "${resolution}" \
        --nsdudf-repo third_party/nsdudf \
        --nsdudf-grid 65 \
        --nsdudf-gradient-mode finite_difference \
        --nsdudf-mesher marching_cubes \
        --nsdudf-oracle-chunk-size 8192 \
        --nsdudf-offset-world 0.1 \
        --udf-batch-size 32768 \
        --udf-cleanup
        > "${logfile}" 2>&1

    status=$?
    echo "[$(date)] ${tag} resolution=${resolution} exit code: ${status}" \
        | tee -a logs/run_status.log
done
