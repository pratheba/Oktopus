#!/usr/bin/env bash
# 0092: one editable script to reuse SUCCESSFUL SDF and UDF evidence (NO GPU).
set -euo pipefail
cd "$(dirname "$0")"
# ----------------- EDIT HERE -------------------------------------------
SDF_RUN="adapt_oktopus_puffer_sdf_r2048" 
OUT_RUN="adapt_oktopus_puffer_udf_r2048" 
RESOLUTION=2048
SHAPE="oktopus_9_v1"
# -------------- UDF ------------------------------------------
python tools/udf_run_direct.py \ 
   --sdf-run "inference/4M/$SDF_RUN/$SHAPE" \
   --out "inference/4M/$UDF_RUN/$SHAPE" \
   --resolution "$RESOLUTION" \
   --parts all \
   --allow-uncalibrated-nonbody \
   --ckpt final
