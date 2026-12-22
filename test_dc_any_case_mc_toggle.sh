#!/usr/bin/env bash
# Generic common/fixed SDF launcher: works for any common case with a trained model.
# Example:
# CASE=nov25_adapt_armadillo_boots SDF_NETWORK_CONFIG=config/config_grid_b13d3_armadillo_boots2.yaml bash test_dc_any_case_mc_toggle.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
CASE="${CASE:-dec02_adapt_devil_puffer}"
SDF_NETWORK_CONFIG="${SDF_NETWORK_CONFIG:-config/config_grid_b13d3_devil_puffer.yaml}"
ADAPTATIONS_YAML="exp/train/manipulation/common/${CASE}.yaml"
SDF_FIXED_YAML="exp/train/manipulation/fixed/sdf.yaml"
SDF_SETTINGS_KEY="$CASE"
EXTRACTOR="${EXTRACTOR:-mc}"
case "$EXTRACTOR" in
  mc) RESOLUTION="${RESOLUTION:-128}"; EXPECT_FUSED=1; SDF_COMBINED_YAML="exp/train/manipulation/sdf/${CASE}_mc_sdf_optimization.yaml"; OUT="${CASE}_mc_r${RESOLUTION}" ;;
  ours) RESOLUTION="${RESOLUTION:-256}"; EXPECT_FUSED="${EXPECT_FUSED:-1}"; SDF_COMBINED_YAML="exp/train/manipulation/sdf/${CASE}_sdf_optimization.yaml"; OUT="${CASE}_sdf_r${RESOLUTION}" ;;
  *) echo "EXTRACTOR must be mc or ours" >&2; exit 2 ;;
esac
OUT="${SDF_OUT_OVERRIDE:-$OUT}"
CHECKPOINT="${CHECKPOINT:-final}"
DRY_RUN="${DRY_RUN:-0}"
DCSDD_REPO="${DCSDD_REPO:-third_party/dcsdd}"
SCRATCH_DIR="${SCRATCH_DIR:-logs}"
OUTER_ITERS="${OUTER_ITERS:-5}"
INNER_ITERS="${INNER_ITERS:-3}"
source tools/run_sdf_part_adapt_toggle.sh
