#!/bin/bash
export PATH="$PATH:/usr/bin"

module load cuda/12.9
module load gcc/9
source /home/pselvaraju/miniforge3/etc/profile.d/conda.sh
conda activate Oktopus


resolution=128

for tag in t1 t2 t3 t4 t5 t6 t7 t8 body; do
    yaml="adapt_oktopus_boots_${tag}.yaml"
    output="test_adapt_oktopus_boots_${tag}"
    logfile="logs/${tag}_r${resolution}.log"

    python3 -u test.py \
        -c config/config_grid_b13d3_oktopus_boots1.yaml \
        -ckpt final \
        -y "${yaml}" \
        -s oktopus_9_v1 \
        -o "${output}" \
        -r "${resolution}" \
        -a sdf \
        > "${logfile}" 2>&1

    status=$?
    echo "[$(date)] ${tag} resolution=${resolution} exit code: ${status}" \
        | tee -a logs/run_status.log
done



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
#    --nsdudf-offset-world 0.01
#    --udf-batch-size 32768 \
#    --udf-cleanup
