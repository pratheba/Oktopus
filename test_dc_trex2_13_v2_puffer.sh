#!/usr/bin/env bash
# Oktopus MC preview / DCSDD final runner. Migrated from test_dc_trex2_13_v2_puffer.sh.
# Edit only common/dec20_adapt_trex2_13_v2_puffer.yaml for geometry; this launcher regenerates flat YAMLs.
# Default: MC preview at r128. Final: EXTRACTOR=ours bash test_dc_trex2_13_v2_puffer.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="$PATH:/usr/bin"

# ======================== EDIT THESE SETTINGS =========================
CASE="dec20_adapt_trex2_13_v2_puffer"
ADAPTATIONS_YAML="exp/train/manipulation/common/${CASE}.yaml"
SDF_FIXED_YAML="exp/train/manipulation/fixed/sdf.yaml"
SDF_COMBINED_YAML="exp/train/manipulation/sdf/${CASE}_sdf_optimization.yaml"
SDF_SETTINGS_KEY="$CASE"
SDF_NETWORK_CONFIG="config/config_grid_b13d3_trex2_13_v2_puffer.yaml"

export PYTHONFAULTHANDLER=1
export PYTHONUNBUFFERED=1
EXTRACTOR="${EXTRACTOR:-ours}"
case "$EXTRACTOR" in
  mc)
    RESOLUTION="${RESOLUTION:-128}"
    EXPECT_FUSED=1
    SDF_COMBINED_YAML="exp/train/manipulation/sdf/${CASE}_mc_sdf_optimization.yaml"
    OUT="adapt_trex2_13_v2_puffer_mc_r${RESOLUTION}"
    ;;
  ours)
    export SDF_CHECKPOINT_FUSION_0114="${SDF_CHECKPOINT_FUSION_0114:-1}"
    RESOLUTION="${RESOLUTION:-2048}"
    EXPECT_FUSED=1
    OUT="adapt_trex2_13_v2_puffer_sdf_r${RESOLUTION}"
    ;;
  *) echo "EXTRACTOR must be mc or ours" >&2; exit 2 ;;
esac
OUT="${SDF_OUT_OVERRIDE:-$OUT}"
CHECKPOINT="${CHECKPOINT:-final}"
DRY_RUN="${DRY_RUN:-0}"
DCSDD_REPO="${DCSDD_REPO:-third_party/dcsdd}"
SCRATCH_DIR="${SCRATCH_DIR:-logs}"
OUTER_ITERS="${OUTER_ITERS:-5}"
INNER_ITERS="${INNER_ITERS:-3}"
# ======================================================================

source tools/run_sdf_part_adapt_toggle.sh
