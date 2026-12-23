#!/usr/bin/env bash
# Shared execution backend for Oktopus common/fixed SDF case runners.
# Called via 'source tools/run_sdf_part_adapt_toggle.sh' from a per-case launcher.
# EDIT ONLY the case launchers' settings; this file is shared by all cases.
set -euo pipefail

[[ "$EXTRACTOR" == mc || "$EXTRACTOR" == ours ]] || {
  echo 'EXTRACTOR must be mc or ours' >&2; exit 2;
}
[[ "$DRY_RUN" == 0 || "$DRY_RUN" == 1 ]] || {
  echo 'DRY_RUN must be 0 or 1' >&2; exit 2;
}
[[ "$RESOLUTION" =~ ^[0-9]+$ && "$RESOLUTION" -ge 2 ]] || {
  echo 'RESOLUTION must be a positive integer >= 2' >&2; exit 2;
}
[[ -n "$OUT" && "$OUT" != */* && "$OUT" != '.' && "$OUT" != '..' ]] || {
  echo 'OUT must be a single run name, not a path' >&2; exit 2;
}
[[ "$(dirname "$SDF_COMBINED_YAML")" == exp/train/manipulation/sdf ]] || {
  echo 'SDF_COMBINED_YAML must be under exp/train/manipulation/sdf' >&2; exit 2;
}
for path in "$ADAPTATIONS_YAML" "$SDF_FIXED_YAML" tools/build_split_manipulation.py test_dc.py; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done
# It is common for shared source archives to omit HPC-only checkpoint configs.
if [[ ! -f "$SDF_NETWORK_CONFIG" ]]; then
  if [[ "$DRY_RUN" == 0 ]]; then
    echo "Missing trained model configuration: $SDF_NETWORK_CONFIG" >&2; exit 2
  fi
  echo "[SDF DRY_RUN] WARNING: model configuration unavailable: $SDF_NETWORK_CONFIG" >&2
fi

if [[ "$DRY_RUN" == 0 && "${SKIP_CLUSTER_ENV:-0}" != 1 ]]; then
  if ! type module &>/dev/null && [[ -f /etc/profile.d/modules.sh ]]; then
    source /etc/profile.d/modules.sh
  fi
  if type module &>/dev/null; then
    module load cuda/12.4
    module load gcc/9
  fi
  if [[ "${CONDA_DEFAULT_ENV:-}" != oktopus ]]; then
    CONDA_SH="/home/pselvaraju/miniforge3/etc/profile.d/conda.sh"
    [[ -f "$CONDA_SH" ]] || { echo "Conda initialization unavailable: $CONDA_SH" >&2; exit 2; }
    source "$CONDA_SH"
    conda activate oktopus
  fi
fi
PYTHON="$(command -v python3)" || { echo 'python3 unavailable' >&2; exit 2; }

# Both extractors must produce BOTH: an unstitched root/leaf assembly and
# a true scalar SDF min-union. EXPECT_FUSED in older per-case launchers was
# set to 0 for MC; normalize here so those launchers remain safe to use.
EXPECT_FUSED=1

# Generate separate ephemeral fixed settings for MC. The canonical fixed/sdf.yaml
# and the common adaptation YAML are NEVER modified. The MC combined YAML is
# generated beside, not over, the DCSDD combined YAML.
SDF_FIXED_EFFECTIVE="$SDF_FIXED_YAML"
TEMP_FIXED=""
if [[ "$EXTRACTOR" == mc ]]; then
  mkdir -p "$SCRATCH_DIR"
  TEMP_FIXED="$(mktemp "${SCRATCH_DIR%/}/${CASE}_mc_fixed_XXXXXXXX.yaml")"
  trap '[[ -z "$TEMP_FIXED" ]] || rm -f -- "$TEMP_FIXED"' EXIT
  "$PYTHON" - "$SDF_FIXED_YAML" "$TEMP_FIXED" "$SDF_SETTINGS_KEY" <<'PY'
import sys, yaml
src, dst, case = sys.argv[1:]
with open(src, encoding='utf-8') as fp:
    data = yaml.safe_load(fp)
if not isinstance(data, dict):
    raise SystemExit('fixed/sdf.yaml is not a map')
overrides = data.setdefault('case_overrides', {})
if case not in overrides:
    raise SystemExit(f'Missing SDF fixed profile {case!r}; apply your all-case DCSDD profiles first.')
profile = overrides[case]
# Common flags may come from defaults, not just this case's overrides.
# MC remains the original non-bounded preview; do not activate 0094/0110.
profile.update(sdf_candidate_safe_prune_0094=False,
               sdf_candidate_safe_audit_0094=False,
               sdf_snug_replay_0110=False,
               sdf_snug_replay_audit_0110=False,
               sdf_vectorize_wrap_audit_0061=False)
# Preserve the old Oktopus-specific vectorized wrap setting, but do not
# turn on this new inherited default for previously unoptimized MC cases.
profile.setdefault('sdf_vectorize_wrap_0061', False)
profile.update({
    'surface_extraction': 'mc',
    'dcsdd_methods': [],
    'dcsdd_crop_grid': False,
    'dcsdd_bounded_filtering': False,
    'dcsdd_fast_bbox_marking': False,
    'dcsdd_compact_staging': False,
    'sdf_fused_exterior_0087': True,
    'sdf_puffer_sparse_groups': False,
    'sdf_puffer_minimal_staging': False,
    'sdf_puffer_direct_predictions_0053': False,
    'sdf_stream_combined_wrap': False,
    'sdf_candidate_interval_prune': False,
    'sdf_candidate_interval_audit': False,
    'sdf_candidate_piecewise_0057': False,
    'sdf_localize_sphere_0058': False,
    'sdf_localize_sphere_audit_0058': False,
    'sdf_localize_reuse_0059': False,
    'sdf_localize_reuse_audit_0059': False,
    'sdf_projection_grid_0062': False,
    'sdf_projection_grid_audit_0062': False,
    'sdf_projection_bound_query_0062': False,
})
with open(dst, 'w', encoding='utf-8') as fp:
    yaml.safe_dump(data, fp, sort_keys=False)
PY
  SDF_FIXED_EFFECTIVE="$TEMP_FIXED"
fi

if [[ "${SDF_LOCALIZATION_AUDIT:-0}" == 1 ]]; then
  [[ "$EXTRACTOR" == ours && "$RESOLUTION" -le 256 ]] || {
    echo 'Localization audit requires EXTRACTOR=ours and RESOLUTION<=256' >&2; exit 2;
  }
  mkdir -p "$SCRATCH_DIR"
  TEMP_FIXED="$(mktemp "${SCRATCH_DIR%/}/${CASE}_audit_fixed_XXXXXXXX.yaml")"
  trap '[[ -z "$TEMP_FIXED" ]] || rm -f -- "$TEMP_FIXED"' EXIT
  "$PYTHON" - "$SDF_FIXED_YAML" "$TEMP_FIXED" "$SDF_SETTINGS_KEY" <<'PY_AUDIT'
import sys, yaml
src, dst, case = sys.argv[1:]
with open(src) as fp:
    data = yaml.safe_load(fp)
profile = data['case_overrides'][case]
effective = {**data.get('defaults', {}), **profile}
for flag, audit in (
        ('sdf_candidate_safe_prune_0094', 'sdf_candidate_safe_audit_0094'),
        ('sdf_vectorize_wrap_0061', 'sdf_vectorize_wrap_audit_0061'),
        ('sdf_snug_replay_0110', 'sdf_snug_replay_audit_0110')):
    profile[audit] = bool(effective.get(flag, False))
    if not profile[audit]:
        print('[SDF localization audit] skipped disabled ' + flag, file=sys.stderr)
with open(dst, 'w') as fp:
    yaml.safe_dump(data, fp, sort_keys=False)
PY_AUDIT
  SDF_FIXED_EFFECTIVE="$TEMP_FIXED"
  # Keep audit-generated YAML separate from normal production YAML.
  SDF_COMBINED_YAML="${SDF_COMBINED_YAML%.yaml}_audit.yaml"
  OUT="${OUT}_localization_audit"
fi

info=$("$PYTHON" tools/build_split_manipulation.py \
  --adaptations "$ADAPTATIONS_YAML" \
  --fixed "$SDF_FIXED_EFFECTIVE" \
  --output "$SDF_COMBINED_YAML" \
  --settings-key "$SDF_SETTINGS_KEY" --print-info)
IFS='|' read -r BUILT_SOURCE SHAPE BUILT_FILENAME FP <<< "$info"
[[ "$BUILT_FILENAME" == "$(basename "$SDF_COMBINED_YAML")" && -n "$SHAPE" && -n "$FP" ]] || {
  echo 'Builder returned an unexpected result' >&2; exit 2;
}

settings=$("$PYTHON" - "$ADAPTATIONS_YAML" "$SDF_COMBINED_YAML" "$EXTRACTOR" "$EXPECT_FUSED" <<'PY'
import sys, yaml
common_file, combined_file, extractor, expect_fused = sys.argv[1:]
with open(common_file, encoding='utf-8') as fp:
    common = yaml.safe_load(fp)
with open(combined_file, encoding='utf-8') as fp:
    combined = yaml.safe_load(fp)
for key in ('adaptations', 'root_leaves', 'blend_groups'):
    if common.get(key) != combined.get(key):
        raise SystemExit(f'ERROR: {key} mismatch between common and generated SDF YAML')
actual_extractor = combined.get('surface_extraction')
if actual_extractor not in (None, extractor):
    raise SystemExit(f'ERROR: YAML extractor {actual_extractor!r} != {extractor!r}')
if expect_fused == '1' and combined.get('sdf_fused_exterior_0087') is not True:
    raise SystemExit('ERROR: expected fused SDF output but fixed profile disables it')
if extractor == 'mc':
    for key in ('sdf_puffer_sparse_groups', 'sdf_stream_combined_wrap'):
        if combined.get(key):
            raise SystemExit(f'ERROR: DCSDD-only feature {key} still enabled for MC')
flags = ('dcsdd_bounded_filtering','dcsdd_fast_bbox_marking',
         'dcsdd_crop_grid','sdf_localize_after_gate','sdf_fused_exterior_0087',
         'root_leaves')
print('|'.join(str(bool(combined.get(k,False))).lower() for k in flags))
PY
)
IFS='|' read -r BOUND FAST CROP AFTER FUSED HAS_ROOT_LEAVES <<< "$settings"

printf '\n[SDF] Case: %s    shape: %s\n' "$CASE" "$SHAPE"
printf '[SDF] Extractor: %s   resolution: %s\n' "$EXTRACTOR" "$RESOLUTION"
printf '[SDF] Editable common YAML: %s\n' "$ADAPTATIONS_YAML"
printf '[SDF] Fixed YAML: %s%s\n' "$SDF_FIXED_YAML" "${TEMP_FIXED:+ (temporary execution overlay)}"
printf '[SDF] Generated YAML: %s\n' "$SDF_COMBINED_YAML"
printf '[SDF] Trained model: %s\n' "$SDF_NETWORK_CONFIG"
printf '[SDF] Output: inference/4M/%s/%s/\n' "$OUT" "$SHAPE"
printf '[SDF] Adaptation fingerprint: %s\n' "$FP"

cmd=("$PYTHON" test_dc.py \
  -c "$SDF_NETWORK_CONFIG" -o "$OUT" -s "$SHAPE" \
  -y "${SDF_COMBINED_YAML#exp/train/manipulation/}" \
  -r "$RESOLUTION" -ckpt "$CHECKPOINT" \
  -a sdf_dc --operation part_adapt --surface-extraction "$EXTRACTOR" \
  --sdf-grid-memmap-dir "$SCRATCH_DIR")
if [[ "$EXTRACTOR" == ours ]]; then
  cmd+=(--dcsdd-repo "$DCSDD_REPO" --dcsdd-methods ours
    --dcsdd-outer-iters "$OUTER_ITERS" --dcsdd-inner-iters "$INNER_ITERS"
    --dcsdd-mu 0.5 --dcsdd-dc-weight 0.4 --dcsdd-verbose
    --dcsdd-filter-batch-size 262144)
  [[ "$BOUND" == true ]] && cmd+=(--dcsdd-bounded-filtering)
  [[ "$FAST" == true ]] && cmd+=(--dcsdd-fast-bbox-marking)
  [[ "$CROP" == true ]] && cmd+=(--dcsdd-crop-grid)
fi
[[ "$AFTER" == true ]] && cmd+=(--sdf-localize-after-gate)

printf '[SDF] Command:'; printf ' %q' "${cmd[@]}"; printf '\n'
if [[ "$DRY_RUN" == 1 ]]; then
  echo '[SDF] DRY_RUN=1: YAML built; no inference started.'
  exit 0
fi
[[ "$EXTRACTOR" != ours || -d "$DCSDD_REPO" ]] || {
  echo "DCSDD repo missing: $DCSDD_REPO" >&2; exit 2;
}
mkdir -p "$SCRATCH_DIR"
"${cmd[@]}"

if [[ "$FUSED" == true ]]; then
  base="inference/4M/$OUT/$SHAPE"
  [[ -s "$base/riggable_fused_sdf_exterior.ply" ]] || {
    echo "Expected fused mesh missing: $base/riggable_fused_sdf_exterior.ply" >&2; exit 3;
  }
  if [[ "$HAS_ROOT_LEAVES" == true ]]; then
    [[ -s "$base/root_leaves_ownership.json" ]] || {
      echo "Expected ownership manifest missing: $base/root_leaves_ownership.json" >&2; exit 3;
    }
    shopt -s nullglob
    unstitched=("$base"/*_UNSTITCHED_parts.ply)
    assembled=("$base"/*_riggable.glb)
    shopt -u nullglob
    [[ ${#unstitched[@]} -gt 0 && -s "${unstitched[0]}" ]] || {
      echo "Expected unstitched assembly PLY missing in $base" >&2; exit 3;
    }
    [[ ${#assembled[@]} -gt 0 && -s "${assembled[0]}" ]] || {
      echo "Expected assembled GLB missing in $base" >&2; exit 3;
    }
  fi
fi
printf '[SDF SUCCESS] %s: %s\n' "$EXTRACTOR" "$OUT"
