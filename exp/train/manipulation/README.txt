Standalone dress profile and axial-length experiments (SDF)
Reference: Oktopus December 29, 2026 archive.

1. Extract this bundle in the repository root (or pass --repo PATH).
2. git apply --check dress-radial-profile.patch
   git apply dress-radial-profile.patch
   The patch is only required for radial profiles; existing shape_transform
   behavior is unchanged when radial_scaling is absent. No existing shell or
   model configuration needs editing.
3. Activate the existing Oktopus inference environment.
4. Check which trained config actually contains dress_2_v2 and its original
   dataset list. The supplied default model config is present in the archive,
   but the trained weights and dataset list are not. Override --model if needed.
   Do NOT remove other shapes from a trained model's data list: curve IDs can shift.
5. Check the original dress curve directions: bottom s=0 waist, s=1 hem, top
   s=1 waist assumed. If different, reverse radial profiles and/or change top
   anchor to start. Uniform top stretch keeps the selected endpoint fixed;
   curved shapes can still move at the seam outside that endpoint.
6. Preview:
   python run_dress_variations.py dress_profile_variations.yaml --only original aline_mild --dry-run
   python run_dress_variations.py dress_profile_variations.yaml --only original aline_mild
   python run_dress_variations.py dress_top_length_variations.yaml --only original long_no_tile long_tile
7. Run all variants by omitting --only. Each uses a fresh process and output
   directory, preventing cumulative transforms. Use --prefix for new runs.
   Choose --extractor ours --resolution 512 for DCSDD (requires built backend).
   Grid half extent defaults to 1.8 for comparable samples. If the transformed
   support bbox exceeds the cube, increase --grid-size for all compared runs.

Radial profiles are piecewise-linear world radial factors. Query UV and rho
are divided by that factor; original training radius, angle, axial coordinate
and learned IDs stay unchanged. Search support is expanded conservatively;
queries are filtered using the inverse mapped canonical cylinder gate. This
is a zero-set deformation, not reinitialization of exact metric SDF distances.
No radial profile combined with pose, tilt or axial scaling in this patch.
Top-length variants use the original shape_transform path; auto tiling on
shrinking uses a fractional tile count rather than repeating complete motifs.
SDF only; no automatic UDF transfer for this standalone operation.
CPU synthetic checks and git apply --check passed; actual model inference
and dress seam/shape quality not yet tested.
