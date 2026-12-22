#!/bin/bash
export PATH="$PATH:/usr/bin"

module load cuda/12.4
module load gcc/9
source /home/pselvaraju/miniforge3/etc/profile.d/conda.sh
conda activate Oktopus

#python3 test.py -ckpt 'final' -c 'config/config_grid_b13d3_trex2_dress2.yaml' -r 512 -s 'trex_9_v2' -y 'adapt_trex2_dress_top.yaml' -o 'test_adapt_trex2_dress'
#python3 test.py -ckpt 'final' -c 'config/config_grid_b13d3_trex2_dress2.yaml' -r 256 -s 'trex_9_v2' -y 'adapt_trex2_dress_bottom.yaml' -o 'test_adapt_trex2_dress'
#python3 test.py -ckpt 'final' -c 'config/config_grid_b13d3_trex1_dress2.yaml' -r 256 -s 'trex_9_v1' -y 'adapt_trex1_dress.yaml' -o 'test_adapt_trex1_dress'
#python3 test.py -ckpt 'final' -c 'config/config_grid_b13d3_oktopus_cone.yaml' -r 512 -s 'oktopus_9_v1' -y 'adapt_oktopus_cone.yaml' -o 'test_adapt_oktopus_cone'
#python3 test.py -ckpt 'final' -c 'config/config_grid_b13d3_armadillo_boots2.yaml' -r 512 -s 'armadillo_13_v1' -y 'adapt_armadillo_boots2.yaml' -o 'test_adapt_armadillo_boots'
#python3 test.py -ckpt 'final' -c 'config/config_grid_b13d3_oktopus_boots1.yaml' -r 512 -s 'oktopus_9_v1' -y 'adapt_oktopus_boots.yaml' -o 'test_adapt_oktopus_boots'
#python3 test.py -c config/config_grid_b13d3_oktopus_puffer.yaml -ckpt 'final' -y 'adapt_oktopus_puffer_t1_detail.yaml' -s 'oktopus_9_v1' -o 'test_adapt_oktopus_puffer_t1_detail' -r 256
#python3 test.py -c config/config_grid_b13d3_oktopus_puffer.yaml -ckpt 'final' -y 'adapt_oktopus_puffer_t1.yaml' -s 'oktopus_9_v1' -o 'test_adapt_oktopus_puffer_t1' -r 256
#python3 test.py -c config/config_grid_b13d3_oktopus_cone.yaml -ckpt 'final' -y 'adapt_oktopus_cone.yaml' -s 'oktopus_9_v1' -o 'test_adapt_oktopus_cone' -r 512
#python3 test.py -c config/config_grid_b13d3_devil_puffer.yaml -ckpt 'final' -y 'adapt_devil_puffer.yaml' -s 'devil_23_v1' -o 'test_adapt_devil_puffer' -r 512
#python3 test.py   -c config/config_udf_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y udf_adapt_oktopus_puffer_t1.yaml   -s oktopus_9_v1   -o test_udf_grid_256   -r 256  -a udf
#cd /lustre/fast/fast/pselvaraju/Oktopus_now || exit 1


#python3 test.py   -c config/config_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y adapt_oktopus_puffer.yaml   -s oktopus_9_v1   -o adapt_oktopus_puffer -r 512  -a sdf
#python3 test.py   -c config/config_grid_b13d3_oktopus_boots1.yaml   -ckpt final -y adapt_oktopus_boots_t7.yaml   -s oktopus_9_v1   -o adapt_oktopus_boots_t7 -r 1024  -a sdf
python3 test.py   -c config/config_grid_b13d3_oktopus_puffer.yaml   -ckpt final   -y adapt_oktopus_puffer_full_0066_sdf_final_only.yaml   -s oktopus_9_v1   -o adapt_oktopus_puffer_optim_1024 -r 1024  -a sdf

#resolution=128
#for tag in t1 t2 t3 t4 t5 t6 t7 t8 body; do
#    yaml="adapt_oktopus_puffer_${tag}.yaml"
#    output="test_adapt_oktopus_puffer_${tag}"
#    logfile="logs/${tag}_r${resolution}.log"
#
#    python3 -u test.py \
#        -c config/config_grid_b13d3_oktopus_puffer.yaml \
#        -ckpt final \
#        -y "${yaml}" \
#        -s oktopus_9_v1 \
#        -o "${output}" \
#        -r "${resolution}" \
#        -a sdf \
#        > "${logfile}" 2>&1
#
#    status=$?
#    echo "[$(date)] ${tag} resolution=${resolution} exit code: ${status}" \
#        | tee -a logs/run_status.log
#done



