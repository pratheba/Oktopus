# Devil puffer: UDF-only debug-band consensus against the existing fused SDF

This experiment follows the actual workflow: `test_dc_split.sh` -> `test_udf_split.sh`.
It does NOT modify either runner, their shared common YAML, the neural model, or
`src/app/agent_3dvec_udf_cut.py`. The script is an optional preview, intended
for inspection BEFORE any modification to 0100.

## Why this script differs from the earlier multiscale preview

`agent_3dvec_udf.py::_export_prepass_and_choose_domain` writes four *nested
point-cloud* PLYs from the regular-grid UDF prepass, for UDF values below
`0.010/0.020/0.030/0.050`. These are not four independently reconstructed
surfaces. The user-provided UDF-only ZIP has only ONE direct extracted mesh per
adaptation (five meshes total), plus 20 debug point-cloud files.

The 0100 cutter instead queries the learned UDF at SDF face locations and uses
`grow=.01`, `seed=.02`, `far=.1`, and validity/owner voting. It does NOT consult
the UDF-only direct meshes or their debug near-point exports. A face with invalid
localization remains unknown, even when the UDF-only surface is absent.

This diagnostic uses the actually supplied UDF-only data:
- Per-adaptation UDF extracted mesh: primary, **normal-aware** SDF face support
- The four UDF-only debug bands: nested spatial coverage diagnostics and a
  **conservative veto** against cap removal, never treated as four votes
- SDF 0100 part_index: only compare an SDF part against its own UDF adaptation(s)
- A small smooth-neighbor support fill: suppress sporadic UDF holes
- Coherent planar unsupported SDF components: *candidate* cap regions
- Body/sleeve ownership boundaries: protected from cutting

The script deliberately does NOT conclude that a low-density near-point cloud
proves absence by itself. A plateau, invalid localization, or cross-model
placement disagreement could produce gaps without a physical opening.

## Install

Copy `tools/udf_debug_band_consensus_preview.py` into `Oktopus/tools/`.
The script requires `numpy`, `scipy`, `trimesh`, `PyYAML` and works on CPU.

## Inputs from YOUR actual runners

Use the exact SDF run that `test_dc_split.sh` generated:

```
inference/4M/adapt_devil_puffer_sdf_r128/devil_23_v1/riggable_fused_sdf_exterior.ply
```

Use the 0100 consistency NPZ from `test_udf_split.sh` for the SAME SDF run:

```
inference/4M/adapt_devil_puffer_sdf_r128_udf_direct/devil_23_v1/udf_direct_fused_0100/consistency.npz
```

Use your UDF-only debug folder, which contains `0_direct_...ply` through
`4_direct_...ply` and `udf_debug/0_..._near_0.010.ply` etc.:

```
/path/to/devil_puffer_udf_only_r128/devil_23_v1
```

The common YAML is the **same** file for both SDF and UDF:

```
exp/train/manipulation/common/dec02_adapt_devil_puffer.yaml
```

## Run (from Oktopus repo root)

```bash
python tools/udf_debug_band_consensus_preview.py \
  --sdf inference/4M/adapt_devil_puffer_sdf_r128/devil_23_v1/riggable_fused_sdf_exterior.ply \
  --ownership-npz inference/4M/adapt_devil_puffer_sdf_r128_udf_direct/devil_23_v1/udf_direct_fused_0100/consistency.npz \
  --common-yaml exp/train/manipulation/common/dec02_adapt_devil_puffer.yaml \
  --udf-root /path/to/devil_puffer_udf_only_r128/devil_23_v1 \
  --out /path/to/devil_consensus_preview
```

The default search radius is `.025` in adapted world coordinates for both UDF
mesh proximity and debug cloud proximity. It is an initial diagnostic value,
NOT a learned or physically calibrated constant. Check `report.json` for each
part's `mesh_supported_fraction` and nested `debug_near_fraction_by_band`.
If a sleeve has very low support, **do not infer the sleeve is absent**: the
UDF-only code explicitly disables SDF-only automatic snug and tiled detail,
so geometry can be displaced even with identical common YAML.

When rerunning `test_udf_split.sh` for this investigation, set
`SKIP_CONNECTED_CLEANUP=1` to avoid its default 0103 cleanup. If you already
have the correct `consistency.npz`, do not rerun inference just for this preview.

## Outputs

- `supported.ply` -- SDF triangles supported by a nearby UDF mesh with a
  compatible normal, plus a small face-adjacency fill for random holes.
- `unsupported_raw.ply` -- all SDF triangles not covered by the surface mesh.
- `geometry_cap_like.ply` -- substantial flat unsupported regions, without
  the debug cloud veto, to diagnose if the 0.05 cloud is overly conservative.
- `unsupported_candidate.ply` -- flat regions without strong spatial evidence
  in the widest debug cloud; still *preview only*.
- `uncertain.ply` -- unsupported but not sufficiently confident to remove.
- `preview_kept.ply` -- exact SDF triangle subset excluding the candidates,
  for inspection; **never overwrites the SDF**.
- `consensus.npz` and `report.json` -- masks and per-part/per-band evidence.

No mesh reconstruction, no triangulation, no connected-component cleanup 0103,
and no automatic write-back into the current 0100 cutter.

## Verification performed

1. Synthetic watertight cylinder SDF; incomplete UDF side surface; four nested
   near-point-cloud bands. Test passes: caps marked as candidate, wall kept.
2. Input-format smoke test using the real uploaded UDF-only body mesh *as a
   synthetic SDF proxy*, so it is only a parser/alignment sanity check, NOT a
   claim about collar-cap removal. Most proxy faces are supported, as expected.
3. Cannot evaluate the real SDF cap on the user's actual run because the upload
   contains no `riggable_fused_sdf_exterior.ply` or matching `consistency.npz`.

## Run test

```bash
python -m pytest -q tests/test_udf_debug_band_consensus_preview.py
```
