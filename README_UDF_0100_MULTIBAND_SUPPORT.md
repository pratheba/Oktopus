# UDF-only consensus -> SDF cutter: `multiband_support` (experimental)

This mode keeps **exactly the SDF faces from `supported.ply`** as selected by
`tools/udf_debug_band_consensus_preview.py`. It does not remesh with UDF, does
not change source SDF geometry, and **never invokes 0103 cleanup**. The
pre-existing direct 0100 classifier stays available as `CUT_MODE=direct`.

This intentionally uses **the already validated 256 preview logic**:
per-part extracted UDF mesh nearest-surface support (distance + normals),
followed by same-part face-adjacency growth (default two hops). The debug
near_0.010/0.020/0.030/0.050 point sets remain nested diagnostics and do NOT
vote independently on the `supported` cut mask. Geometry-cap veto/candidate
logic is NOT used when cutting. No assumptions about missing points being empty
are added. A mesh with scattered surface holes can still result; visually
inspect before downstream use.

## Reuse the already computed 256 0100 ownership (no model rerun)

Run from the repo root, with the original 256 SDF run + 256 UDF-only output:

```bash
CUT_MODE=multiband_support \
UDF_RESOLUTION_OVERRIDE=256 \
UDF_SDF_RUN_OVERRIDE=adapt_devil_puffer_sdf_r256 \
UDF_OUT_OVERRIDE=adapt_devil_puffer_sdf_r256_udf_multiband_01 \
UDF_ONLY_ROOT=inference/4M/devil_puffer_udf_only_r256/devil_23_v1 \
REUSE_CONSISTENCY=inference/4M/adapt_devil_puffer_sdf_r256_udf_direct/devil_23_v1/udf_direct_fused_0100/consistency.npz \
bash test_udf_split.sh
```

This still checks that the common adaptations YAML has the SDF manifest's
fingerprint; it **does not** change `cut_avatar` or other settings.
The report accompanying reused `consistency.npz` must point to the exact
specified source SDF. All part-index arrays must match face count and common
YAML part ordering. Choose a **new** `OUT` each time. The recorded 256
experiment kept 52,750 of 60,348 SDF faces, and cut 7,598.

## Run new 0100 inference and then apply the supported mask

Set `REUSE_CONSISTENCY` to empty, select a new `OUT`, and invoke the same
command. New direct 0100 output will be generated before the supported-face
cut. The input SDF and UDF-only data must still be from matching geometry.

## Output

```
inference/4M/<OUT>/devil_23_v1/udf_direct_fused_0100/multiband_support/
    fused_multiband_support_kept.ply      # EXACT supported SDF faces
    fused_multiband_support_removed.ply   # complementary SDF faces
    supported.ply                         # same as kept, preview name
    unsupported_raw.ply                   # same as removed
    uncertain.ply                         # old cap-veto classifier's unknown
    preview_kept.ply                      # old cap-veto preview; not the new cut
    geometry_cap_like.ply
    consensus.npz
    report.json
```

`fused_multiband_support_kept.ply` is the output to inspect. In particular,
check the collar, bottom and cuffs, and any small unintended fabric holes.
The original SDF mesh and existing `udf_direct_fused_0100/fused_direct_kept.ply`
remain unchanged. In a reuse run, no model query is made and no direct kept
mesh is generated in the **new** output directory.

Default `CUT_MODE=direct` retains the previous `test_udf_split.sh` behavior.
