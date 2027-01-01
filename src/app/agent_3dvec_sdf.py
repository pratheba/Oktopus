import os, pickle, json
import os.path as op
import numpy as np
import trimesh
import torch
from time import time
from copy import copy
from tqdm.autonotebook import tqdm

#import app_utils as utils
import app_utils_3dvec as utils

from shared_deformation_0117 import SDFDeformationJournal, enabled as shared_deformation_enabled
from snug_field_io import (
    resolve_shared_snug_field_path,
    save_shared_snug_field,
    snug_field_stats,
)
from agent_3dvec_base import AgentBase
from seam_optimization import build_seam_plan, warp_accessory_queries
from root_leaf_combination import build_root_leaf_plan, export_root_leaf_scene
from post_sdf_seam_blend import (
    build_post_sdf_seam_plan, overlap_crossfade_sdf, overlap_crossfade_weights,
)

class AgentSDF(AgentBase):
    """Signed-distance agent: marching cubes, RFTA, sign conversion,
    boolean carve / snug / base+signed-detail recomposition."""

    def __init__(self):
        # TEMPORARY compatibility for the currently trained checkpoint.
        #
        # That checkpoint was trained with Trimesh's convention:
        #     positive = inside
        #     negative = outside
        #
        # The rest of this inference/adaptation pipeline expects:
        #     negative = inside
        #     positive = outside
        #
        # Keep this True only for the current checkpoint. Set it to False
        # after regenerating the training SDFs with the corrected sign and
        # retraining the model.
        self.invert_trained_sdf_sign = False #True

    def _convert_sdf_pair_sign(self, vals, vals_base):
        """Convert normal inference outputs to the pipeline SDF convention."""
        if not self.invert_trained_sdf_sign:
            return vals, vals_base

        return -np.asarray(vals), -np.asarray(vals_base)

    def _convert_full_output_sign(self, out):
        """
        Convert inference_full outputs to the pipeline SDF convention.

        sdf_detail is also sign-dependent because it is a signed residual:

            sdf_detail = sdf - sdf_base

        Negating both sdf and sdf_base therefore also negates sdf_detail.
        """
        if not self.invert_trained_sdf_sign:
            return out

        result = dict(out)
        sign_dependent_keys = {
            'dist',
            'dist_base',
            'dist_detail',
            'dist_res',
            'residual_sdf',
        }

        for key in sign_dependent_keys:
            value = result.get(key, None)
            if value is not None:
                result[key] = -np.asarray(value)

        return result

    @staticmethod
    def _subsample_rfta_rows(sdf_values, max_samples, near_surface_fraction, rng_seed):
        """
        Select SDF rows for Reach for the Arcs.

        Most rows are chosen by smallest |SDF| so thin/high-frequency surface
        features survive. The remaining budget is sampled from the full active
        support, which still gives the method larger-radius inside/outside
        spheres. Selection is deterministic for a fixed seed.
        """
        sdf_values = np.asarray(sdf_values).reshape(-1)
        n = int(sdf_values.shape[0])

        if max_samples is None or int(max_samples) <= 0 or n <= int(max_samples):
            return np.arange(n, dtype=np.int64)

        max_samples = max(2, min(int(max_samples), n))
        near_surface_fraction = float(np.clip(near_surface_fraction, 0.0, 1.0))
        near_count = int(round(max_samples * near_surface_fraction))
        near_count = min(max(2, near_count), max_samples)

        abs_sdf = np.abs(sdf_values)
        if near_count == n:
            near_rows = np.arange(n, dtype=np.int64)
        else:
            near_rows = np.argpartition(abs_sdf, near_count - 1)[:near_count]

        selected = np.zeros(n, dtype=bool)
        selected[near_rows] = True

        remaining_count = max_samples - int(np.sum(selected))
        if remaining_count > 0:
            remaining_rows = np.flatnonzero(~selected)
            rng = np.random.default_rng(int(rng_seed))
            random_rows = rng.choice(
                remaining_rows,
                size=min(remaining_count, remaining_rows.shape[0]),
                replace=False,
            )
            selected[random_rows] = True

        rows = np.flatnonzero(selected)

        # Reach for the Arcs should see both sides of the zero set. If the
        # near-surface/random selection accidentally omitted one sign, replace
        # a farthest selected row with the closest available row of that sign.
        for want_positive in (False, True):
            sign_all = sdf_values > 0.0 if want_positive else sdf_values < 0.0
            sign_selected = sign_all[rows]
            if np.any(sign_all) and not np.any(sign_selected):
                missing_candidates = np.flatnonzero(sign_all)
                missing_row = missing_candidates[
                    np.argmin(abs_sdf[missing_candidates])
                ]
                replace_pos = int(np.argmax(abs_sdf[rows]))
                rows[replace_pos] = missing_row

        return np.unique(rows).astype(np.int64, copy=False)

    def _extract_mesh_reach_for_the_arcs(self, sdf_grid, config, options):
        """Extract a triangle mesh from active grid SDF samples using RFTA."""
        try:
            from gpytoolbox import reach_for_the_arcs
        except ImportError as exc:
            raise ImportError(
                "Reach for the Arcs requires gpytoolbox. Install it with "
                "`uv add gpytoolbox` (or `python -m pip install gpytoolbox`)."
            ) from exc

        values_full = np.asarray(sdf_grid.val_grid).reshape(-1)

        if hasattr(sdf_grid, 'empty_marks'):
            empty_marks = np.asarray(sdf_grid.empty_marks).reshape(-1)
            if empty_marks.shape[0] != values_full.shape[0]:
                raise ValueError(
                    "grid empty_marks and val_grid have different sizes: "
                    f"{empty_marks.shape[0]} vs {values_full.shape[0]}"
                )
            active = ~empty_marks
        else:
            active = np.ones(values_full.shape[0], dtype=bool)

        active &= np.isfinite(values_full)
        grid_rows = np.flatnonzero(active)

        min_samples = int(options.get('min_samples', 128))
        if grid_rows.shape[0] < min_samples:
            raise RuntimeError(
                "Too few active finite SDF samples for Reach for the Arcs: "
                f"{grid_rows.shape[0]} < {min_samples}"
            )

        level = float(options.get('level', 0.0))
        sdf_scale = float(options.get('sdf_scale', 1.0))
        if not np.isfinite(sdf_scale) or sdf_scale <= 0.0:
            raise ValueError(
                f"rfta sdf_scale must be finite and positive, got {sdf_scale}"
            )

        # Reach for the Arcs interprets |S| as a geometric sphere radius, so
        # S must use the same spatial units as idx2pts(). Use sdf_scale when
        # the network predicts normalized rather than world-unit distances.
        sdf_values = (
            values_full[grid_rows].astype(np.float64, copy=False) - level
        ) * sdf_scale

        # Optional metric-band filtering for RFTA. This is important for this
        # pipeline because support clamping may write artificial outside values
        # such as +1.0. Marching Cubes can treat those as generic outside
        # markers, but RFTA would interpret |1.0| as a real sphere radius.
        max_abs_sdf = options.get('max_abs_sdf', np.inf)
        if max_abs_sdf is None:
            max_abs_sdf = np.inf
        max_abs_sdf = float(max_abs_sdf)
        if np.isfinite(max_abs_sdf):
            if max_abs_sdf <= 0.0:
                raise ValueError(
                    f"rfta max_abs_sdf must be positive, got {max_abs_sdf}"
                )
            metric_keep = np.abs(sdf_values) <= max_abs_sdf
            removed_metric = int(np.sum(~metric_keep))
            grid_rows = grid_rows[metric_keep]
            sdf_values = sdf_values[metric_keep]
        else:
            removed_metric = 0

        if grid_rows.shape[0] < min_samples:
            raise RuntimeError(
                "Too few RFTA samples remain after max_abs_sdf filtering: "
                f"{grid_rows.shape[0]} < {min_samples}; "
                f"max_abs_sdf={max_abs_sdf}"
            )

        has_negative = bool(np.any(sdf_values < 0.0))
        has_positive = bool(np.any(sdf_values > 0.0))
        if not (has_negative and has_positive):
            raise RuntimeError(
                "Reach for the Arcs needs active SDF samples on both sides of "
                f"the extraction level {level}. "
                f"negative={has_negative}, positive={has_positive}"
            )

        rng_seed = int(options.get('rng_seed', 3452))
        sample_rows = self._subsample_rfta_rows(
            sdf_values=sdf_values,
            max_samples=options.get('max_samples', 150000),
            near_surface_fraction=options.get('near_surface_fraction', 0.75),
            rng_seed=rng_seed,
        )

        selected_grid_rows = grid_rows[sample_rows]
        selected_sdf = sdf_values[sample_rows]
        sample_points = np.asarray(
            sdf_grid.idx2pts(selected_grid_rows),
            dtype=np.float64,
        )

        if sample_points.ndim != 2 or sample_points.shape[1] != 3:
            raise ValueError(
                "idx2pts must return an (N, 3) array for 3D extraction, got "
                f"{sample_points.shape}"
            )
        if sample_points.shape[0] != selected_sdf.shape[0]:
            raise ValueError(
                "idx2pts and selected SDF lengths differ: "
                f"{sample_points.shape[0]} vs {selected_sdf.shape[0]}"
            )

        clamp_value = options.get('clamp_value', np.inf)
        if clamp_value is None:
            clamp_value = np.inf
        clamp_value = float(clamp_value)
        if np.isfinite(clamp_value) and clamp_value <= 0.0:
            raise ValueError(
                f"rfta clamp_value must be positive, got {clamp_value}"
            )

        rasterization_resolution = options.get('rasterization_resolution', None)
        if rasterization_resolution is not None:
            rasterization_resolution = int(rasterization_resolution)

        n_local_searches = options.get('n_local_searches', None)
        if n_local_searches is not None:
            n_local_searches = int(n_local_searches)

        verbose = bool(options.get('verbose', True))
        if verbose:
            bbox_extent = np.ptp(sample_points, axis=0)
            abs_selected = np.abs(selected_sdf)
            pct = np.percentile(abs_selected, [0, 25, 50, 75, 90, 95, 99, 100])
            print(
                "[surface_extraction:rfta]",
                f"active_after_filter={grid_rows.shape[0]}",
                f"removed_by_max_abs_sdf={removed_metric}",
                f"used={selected_grid_rows.shape[0]}",
                f"negative={int(np.sum(selected_sdf < 0.0))}",
                f"positive={int(np.sum(selected_sdf > 0.0))}",
                f"sdf=[{selected_sdf.min():.6g}, {selected_sdf.max():.6g}]",
                f"max_abs_sdf={max_abs_sdf}",
                f"level={level:.6g}",
                f"sdf_scale={sdf_scale:.6g}",
                f"clamp={clamp_value}",
            )
            print(
                "[surface_extraction:rfta]",
                "bbox_extent=", bbox_extent.tolist(),
                "|sdf| percentiles[0,25,50,75,90,95,99,100]=",
                pct.tolist(),
            )

        result = reach_for_the_arcs(
            sample_points,
            selected_sdf,
            rng_seed=rng_seed,
            return_point_cloud=False,
            fine_tune_iters=int(options.get('fine_tune_iters', 3)),
            batch_size=int(options.get('batch_size', 10000)),
            num_rasterization_spheres=int(
                options.get('num_rasterization_spheres', 0)
            ),
            screening_weight=float(options.get('screening_weight', 10.0)),
            rasterization_resolution=rasterization_resolution,
            max_points_per_sphere=int(options.get('max_points_per_sphere', 3)),
            n_local_searches=n_local_searches,
            local_search_iters=int(options.get('local_search_iters', 20)),
            local_search_t=float(options.get('local_search_t', 0.01)),
            tol=float(options.get('tol', 1e-4)),
            clamp_value=clamp_value,
            force_cpu=bool(options.get('force_cpu', False)),
            parallel=bool(options.get('parallel', False)),
            verbose=verbose,
        )

        vertices, faces = result[:2]
        if vertices is None or faces is None:
            raise RuntimeError(
                "Reach for the Arcs returned no mesh (vertices/faces is None)."
            )

        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        if vertices.size == 0 or faces.size == 0:
            raise RuntimeError(
                "Reach for the Arcs returned an empty mesh."
            )

        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            process=bool(options.get('process_mesh', False)),
        )

        if bool(options.get('fix_normals', False)):
            mesh.fix_normals()

        return mesh

    def extract_surface_mesh(
        self,
        sdf_grid,
        config=None,
        mc_method='extract_mesh',
        context='',
    ):
        """
        Extract a mesh using Marching Cubes or Reach for the Arcs.

        Backward-compatible flat configuration::

            surface_extraction: reach_for_the_arcs
            rfta_max_samples: 150000
            rfta_sdf_scale: 1.0
            rfta_clamp_value: 0.05

        Equivalent nested configuration::

            surface_extraction:
              method: reach_for_the_arcs
              max_samples: 150000
              sdf_scale: 1.0
              clamp_value: 0.05

        Marching Cubes remains the default. If RFTA raises and
        fallback_to_marching_cubes is true (default), extraction continues with
        the original grid extractor.
        """
        config = {} if config is None else config
        spec = config.get(
            'surface_extraction',
            config.get('mesh_extractor', 'marching_cubes'),
        )

        nested_options = {}
        if isinstance(spec, dict):
            nested_options = dict(spec)
            method = nested_options.pop(
                'method',
                nested_options.pop('backend', 'marching_cubes'),
            )
        else:
            method = spec

        method = self._normalize_surface_extraction_method(method)

        if method == 'marching_cubes':
            return getattr(sdf_grid, mc_method)()

        if method != 'reach_for_the_arcs':
            raise ValueError(
                f"Unknown surface extraction method: {method!r}. "
                "Expected 'marching_cubes' or 'reach_for_the_arcs'."
            )

        option_defaults = {
            'max_samples': 150000,
            'near_surface_fraction': 0.75,
            'max_abs_sdf': np.inf,
            'sdf_scale': 1.0,
            'rng_seed': 3452,
            'fine_tune_iters': 3,
            'batch_size': 10000,
            'num_rasterization_spheres': 0,
            'screening_weight': 10.0,
            'rasterization_resolution': None,
            'max_points_per_sphere': 3,
            'n_local_searches': None,
            'local_search_iters': 20,
            'local_search_t': 0.01,
            'tol': 1e-4,
            'clamp_value': np.inf,
            'force_cpu': False,
            'parallel': False,
            'verbose': True,
            'process_mesh': False,
            'fix_normals': False,
            'min_samples': 128,
            'level': 0.0,
        }

        options = {}
        for name, default in option_defaults.items():
            options[name] = nested_options.get(
                name,
                config.get(f'rfta_{name}', default),
            )

        fallback = nested_options.get(
            'fallback_to_marching_cubes',
            config.get('rfta_fallback_to_marching_cubes', True),
        )

        try:
            return self._extract_mesh_reach_for_the_arcs(
                sdf_grid=sdf_grid,
                config=config,
                options=options,
            )
        except Exception as exc:
            label = f" ({context})" if context else ''
            if not bool(fallback):
                raise
            print(
                f"[surface_extraction:rfta]{label} failed: {exc}. "
                f"Falling back to {mc_method}()."
            )
            return getattr(sdf_grid, mc_method)()


    @torch.no_grad()        
    def action_deepsdf_inference(self, arg):
        data_root = arg['data_root']
        mc_grid = arg['mc_grid']
        output_folder = arg['output_folder']

        shapes = np.loadtxt(op.join(data_root, 'data.txt'), dtype=str)
        num_shapes = len(shapes)
        batch_size = 32**3
        num_samples = mc_grid.val_grid.shape[0]
        N = num_samples // batch_size + 1
        kidx_batch = np.array_split(np.arange(num_samples), N)
        with tqdm(total=num_shapes) as pbar:
            for idx in range(num_shapes):
                temp_grid = utils.create_grid_like(mc_grid)
                shape_name = shapes[idx]
                for kidx in kidx_batch:
                    samples = mc_grid.idx2pts(kidx)
                    data = {
                        'samples': torch.from_numpy(samples).float().to(self.device).unsqueeze(0),
                        'idx': torch.LongTensor([idx]).to(self.device)
                    }
                    vals = self.model.inference(data)
                    vals = vals.detach().cpu().numpy()
                    temp_grid.update_grid(vals, kidx)
                
                mesh = self.extract_surface_mesh(
                    temp_grid, arg, context=f"deepsdf:{shape_name}"
                )
                mesh_file = op.join(output_folder, shape_name, f'mesh.ply')
                os.makedirs(op.dirname(mesh_file), exist_ok=True)
                mesh.export(mesh_file)
                temp_grid = None

                pbar.update(1)

    @staticmethod
    def _shape_scaling_intervals(spec, atol=1e-8):
        """Connected ORIGINAL-coordinate bands whose axial scale differs from 1.

        Piecewise-linear scaling is nonidentity on an interval whenever at
        least one of its endpoint control factors is not 1. Adjacent active
        intervals are merged, preserving independently stretched regions.
        """
        knots = np.asarray(spec['coords'], dtype=np.float64)
        scales = np.asarray(spec['scales'], dtype=np.float64)
        if knots.ndim != 1 or scales.shape != knots.shape or knots.size < 2:
            raise ValueError('scaling coords/scales must be matching arrays')
        if not (np.all(np.isfinite(knots)) and np.all(np.isfinite(scales))
                and np.all(np.diff(knots) > 0) and np.all(scales > 0)
                and knots[0] >= 0 and knots[-1] <= 1):
            raise ValueError('invalid axial scaling coords/scales')
        active = ((np.abs(scales[:-1] - 1) > atol) |
                  (np.abs(scales[1:] - 1) > atol))
        regions = []
        for i in np.flatnonzero(active):
            lo, hi = float(knots[i]), float(knots[i + 1])
            if regions and np.isclose(regions[-1][1], lo, atol=1e-12):
                regions[-1] = (regions[-1][0], hi)
            else:
                regions.append((lo, hi))
        return regions

    @staticmethod
    def _transform_tile_detail(curve_data, scaling_config, ratio, curve=None):
        """Change only detail coords; keep base geometry/model inputs intact.

        Legacy (detail_tile_region omitted): explicit tile_start/end are in
        TRANSFORMED normalized coordinates, as in the original patch.

        detail_tile_region: auto: find the nonidentity ORIGINAL scaling bands,
        map each to the transformed arc-length domain, and repeat details with
        the actual *local* new/original arc-length ratio. Outside the bands,
        invert the material-coordinate mapping so detail stays attached to the
        original curve rather than sliding when the overall length changes.
        """
        spec = scaling_config.get('detail_tiles', 'auto')
        s = np.asarray(curve_data['coords'], dtype=np.float64)
        detail = s.copy()
        region_mode = scaling_config.get('detail_tile_region', None)

        if region_mode is not None:
            if curve is None or not hasattr(curve, 'transform_original_ts'):
                raise ValueError('detail_tile_region requires a scaled CurveHandle')
            if ('detail_tile_start' in scaling_config or
                    'detail_tile_end' in scaling_config):
                raise ValueError('detail_tile_region cannot be combined with '
                                 'detail_tile_start/detail_tile_end; remove those '
                                 'legacy transformed-coordinate settings')

            old_ts = np.asarray(curve.transform_original_ts, dtype=np.float64)
            new_ts = np.asarray(curve.transform_new_ts, dtype=np.float64)
            orig_len = float(curve.transform_original_length)
            new_len = float(curve.transform_new_length)
            if old_ts.shape != new_ts.shape or orig_len <= 0 or new_len <= 0:
                raise ValueError('invalid stored curve stretch mapping')
            # Preserve the ORIGINAL material coords outside the tiled bands.
            detail = np.interp(s, new_ts, old_ts)

            if region_mode == 'auto':
                regions = AgentSDF._shape_scaling_intervals(scaling_config)
            elif (isinstance(region_mode, (tuple, list))
                  and len(region_mode) == 2):
                regions = [(float(region_mode[0]), float(region_mode[1]))]
            else:
                raise ValueError('detail_tile_region must be auto or [start,end] '
                                 'in original normalized coordinates')

            for original_start, original_end in regions:
                if not (0 <= original_start < original_end <= 1):
                    raise ValueError('detail_tile_region endpoints must be in [0,1]')
                start = float(np.interp(original_start, old_ts, new_ts))
                end = float(np.interp(original_end, old_ts, new_ts))
                if end <= start:
                    raise ValueError('scaled detail interval has zero length')
                # Normalized arc lengths -> actual lengths. This measures the
                # effective deformation of the discrete skeleton, including
                # partially sampled bands, not the theoretical continuous one.
                local_ratio = ((end - start) * new_len /
                               ((original_end - original_start) * orig_len))
                tiles = float(local_ratio if spec == 'auto' else spec)
                if not np.isfinite(tiles) or tiles <= 0:
                    raise ValueError(f'detail_tiles must be positive, got {spec!r}')
                # End is excluded: it follows original coordinates. Tile phase
                # restarts at each connected altered band, not for whole shaft.
                active = (s >= start) & (s < end)
                u = (s[active] - start) / (end - start)
                detail[active] = (original_start +
                                  np.mod(u * tiles, 1.0) *
                                  (original_end - original_start))
                print(f'[shape detail tile local] curve={curve.name} '
                      f'original=({original_start:.4f},{original_end:.4f}) '
                      f'transformed=({start:.4f},{end:.4f}) '
                      f'tiles={tiles:.4f} active={int(active.sum())}/{len(s)}')
            if not regions:
                print(f'[shape detail tile local] curve={curve.name}: '
                      'no scaled intervals; detail coordinates unchanged')
        else:
            # Fully backward compatible with the December 11/12 global tiler.
            tiles = float(ratio if spec == 'auto' else spec)
            if not np.isfinite(tiles) or tiles <= 0.0:
                raise ValueError(f'detail_tiles must be positive, got {spec!r}')
            start = float(scaling_config.get('detail_tile_start', 0.0))
            end = float(scaling_config.get('detail_tile_end', 1.0))
            if not (0.0 <= start < end <= 1.0):
                raise ValueError('detail tile interval must satisfy 0 <= start < end <= 1')
            active = (s >= start) & (s <= end)
            u = (s[active] - start) / (end - start)
            detail[active] = start + np.mod(u * tiles, 1.0) * (end - start)
            print(f'[shape detail tile] tiles={tiles:.4f} '
                  f'interval=({start:g},{end:g}) active={int(active.sum())}/{len(s)}')

        curve_data['coords_detail'] = detail
        curve_data['samples_detail'] = np.asarray(curve_data['samples_local']).copy()

        # Opt-in: use inverse material coordinates for the coarse SDF and
        # periodicize the *residual output*, not just its modulo coordinates.
        # The model evaluates native, tiled and (near seams) shifted detail.
        if bool(scaling_config.get('inverse_stretch_base', False)):
            if curve is None or not hasattr(curve, 'transform_original_ts'):
                raise ValueError('inverse_stretch_base requires a scaled curve')
            curve_data['coords_base'] = np.interp(
                s, curve.transform_new_ts, curve.transform_original_ts
            )

        if bool(scaling_config.get('detail_seam_match', False)):
            if region_mode is None:
                raise ValueError('detail_seam_match requires detail_tile_region')
            if not bool(scaling_config.get('inverse_stretch_base', False)):
                raise ValueError('detail_seam_match requires inverse_stretch_base: true')
            seam_width = float(scaling_config.get('detail_seam_width', 0.08))
            boundary_blend = float(scaling_config.get('detail_boundary_blend', 0.15))
            if not (0.0 < seam_width < 0.25):
                raise ValueError('detail_seam_width must be between 0 and 0.25 tile')
            if not (0.0 < boundary_blend <= 0.5):
                raise ValueError('detail_boundary_blend must be in (0, 0.5] tile')

            def smoothstep(x):
                x = np.clip(x, 0.0, 1.0)
                return x * x * (3.0 - 2.0 * x)

            native = np.asarray(curve_data['coords_base'], dtype=np.float64)
            alt = native.copy()
            tile_weight = np.zeros_like(s, dtype=np.float64)
            seam_primary_weight = np.ones_like(s, dtype=np.float64)

            # The regions were computed above in ORIGINAL material coords.
            for original_start, original_end in regions:
                start = float(np.interp(original_start, old_ts, new_ts))
                end = float(np.interp(original_end, old_ts, new_ts))
                local_ratio = ((end - start) * new_len /
                               ((original_end - original_start) * orig_len))
                tiles = float(local_ratio if spec == 'auto' else spec)
                active = (s >= start) & (s < end)
                if not np.any(active):
                    continue
                u = (s[active] - start) / (end - start)
                phase = np.mod(tiles * u, 1.0)

                # The shifted source is continuous across the primary modulo
                # reset at phase 0. Its OWN reset at 1-seam_width has zero
                # contribution (and zero weight derivative) at that position.
                shifted_phase = np.mod(phase + seam_width, 1.0)
                alt[active] = (original_start + shifted_phase *
                               (original_end - original_start))
                d = np.minimum(phase, 1.0 - phase)
                seam_primary_weight[active] = smoothstep(d / seam_width)

                # Match original (untiled) detail at BOTH boundaries, even if
                # the number of tiles is noninteger. Express the fade as a
                # fraction of a single tile, not of the entire shaft.
                fade_u = min(0.5, boundary_blend / tiles)
                tile_weight[active] = (smoothstep(u / fade_u) *
                                       smoothstep((1.0 - u) / fade_u))

            curve_data['coords_detail_alt'] = alt
            curve_data['detail_tile_weight'] = tile_weight
            curve_data['detail_seam_primary_weight'] = seam_primary_weight
            print(f'[shape seam match] curve={curve.name} '
                  f'active={int(np.count_nonzero(tile_weight))}/{len(s)} '
                  f'seam_width={seam_width:g} boundary_blend={boundary_blend:g}')
        return curve_data

    @torch.no_grad()
    def action_shape_transform(self, arg):
        output_folder = arg['output_folder']
        os.makedirs(output_folder, exist_ok=True)
        mc_grid = arg['mc_grid']
        shape_name = arg['shape']
        # test_dc.py calls load_data() first: reuse that exact handle and its
        # learned global curve-ID mapping. The old load_shape_handle() call
        # omitted the required shape_type argument.
        if shape_name not in self.handles:
            raise KeyError(f'Shape {shape_name!r} is not in the loaded dataset')
        handle = self.handles[shape_name]
        config = utils.load_yaml_file(arg['transform_file'])
        if not isinstance(config, dict):
            raise TypeError('Shape transform YAML must contain a mapping')
        config['handle'] = handle
        self.apply_transform(config)

        radial_profiles = {}
        if config.get('radial_scaling'):
            if config.get('scaling') or config.get('pose') or config.get('tilt'):
                raise ValueError('Standalone radial_scaling cannot yet be combined with axial scaling, pose or tilt')
            from dress_radial_profile import prepare_radial_profiles, radial_queries
            radial_profiles = prepare_radial_profiles(handle, config['radial_scaling'])

        # Diagnose clipping: large factors such as 5x may exceed a 1.2 unit grid.
        grid = mc_grid.grid_config
        origin = np.asarray(grid['origin'], dtype=np.float64).reshape(3)
        hi = origin + float(grid['step']) * int(mc_grid.reso)
        for curve in handle.curves:
            bmax, bmin = curve.cyl_mesh.calc_bbox()
            if np.any(np.asarray(bmin) < origin) or np.any(np.asarray(bmax) > hi):
                print(f'[shape transform WARNING] curve {curve.name}: transformed '
                      f'support bbox {bmin}..{bmax} exceeds grid {origin}..{hi}; '
                      'increase --grid-size or the surface may be clipped.')

        # Same per-curve mapping used by Handle.apply_scaling; do not rely on
        # YAML keys matching curve.name exactly for detail tiling.
        scaling_specs = handle.resolve_scaling_specs(config.get('scaling', {}))
        batch_size = 32**3

        def predict(curve, curve_data):
            key = self.encode_key(shape_name, curve.name)
            spec = scaling_specs.get(str(curve.name), {})
            if bool(spec.get('use_tiled_detail', config.get('use_tiled_detail', False))):
                curve_data = self._transform_tile_detail(
                    curve_data, spec, getattr(curve, 'transform_length_ratio', 1.0),
                    curve=curve
                )
                vals, _ = self._inference_vals(
                    curve_data, key, batch_size=batch_size, transform='stretch'
                )
            else:
                vals, _ = self._inference_vals(curve_data, key, batch_size=batch_size)
            return np.asarray(vals).reshape(-1)

        extraction_grid = mc_grid
        extraction_config = arg
        # A shape may contain several separate curves (e.g. two wings).
        # Native MC's default keep_largest=True silently drops all but one
        # disconnected component. Preserve all components only in this mode.
        mc_grid._shape_transform_keep_all_components = True
        if arg.get('shape_transform_stream', False):
            from shape_transform_stream import iter_localized_curve, compose_transform_crop
            if not hasattr(self, '_crop_cube_bounds') or not hasattr(self, '_dcsdd_band'):
                raise ValueError('Streaming shape transform requires AgentSDFDC')
            # A bounded CPU batch also bounds the feature/tile arrays. Keep
            # the original 32^3 GPU inference limit inside predict().
            local_batch = int(arg.get('dcsdd_filter_batch_size', 262144))
            if local_batch < 1:
                raise ValueError('dcsdd_filter_batch_size must be positive')

            def chunks():
                for curve in handle.curves:
                    accepted = 0
                    print(f'[shape stream] curve={curve.name}', flush=True)
                    for data, idx in iter_localized_curve(curve, mc_grid, local_batch):
                        if str(curve.name) in radial_profiles:
                            data, idx = radial_queries(data, idx, radial_profiles[str(curve.name)])
                            if not len(idx):
                                continue
                        vals = predict(curve, data)
                        accepted += len(idx)
                        yield idx, vals
                    print(f'[shape stream] curve={curve.name} accepted={accepted}', flush=True)

            level = float(arg.get('level', 0.0))
            extraction_grid = compose_transform_crop(
                mc_grid, chunks(), crop_bounds=self._crop_cube_bounds,
                band=self._dcsdd_band(float(grid['step']), arg), level=level,
                replay_batch_size=local_batch,
                max_crop_gib=float(arg.get('shape_transform_max_crop_gib', 64.0)),
            )
            extraction_config = dict(arg, dcsdd_crop_grid=False,
                                     dcsdd_report_resolution=int(mc_grid.reso))
            # Already cropped from the global negative bbox; do not recrop or
            # scan a full-domain mask again in _grid_to_S_U.
        else:
            for curve in handle.curves:
                curve_data, kidx = curve.filter_grid(mc_grid)
                if str(curve.name) in radial_profiles:
                    curve_data, kidx = radial_queries(curve_data, kidx, radial_profiles[str(curve.name)])
                if len(kidx) == 0:
                    print(f'[shape transform WARNING] no grid samples for curve {curve.name}')
                    continue
                vals = predict(curve, curve_data)
                print(f'[shape transform curve] {curve.name}: '
                      f'accepted={len(kidx)} '
                      f'negative={int(np.count_nonzero(vals < 0))} '
                      f'positive={int(np.count_nonzero(vals > 0))}')
                # DCSDD relies on the validity mask when constructing S_dc.
                mc_grid.update_grid(vals, kidx, mode='minimum', mark=True)

        mesh = self.extract_surface_mesh(extraction_grid, extraction_config,
                                         context='shape_transform')
        if arg.get('shape_transform_stream', False) and len(mesh.faces) == 0:
            raise RuntimeError('DCSDD shape transform returned an empty mesh')
        mesh_file = op.join(output_folder, f"{arg['exp_name']}_{shape_name}.ply")
        mesh.export(mesh_file)
        print(f'[shape transform] exported {mesh_file}')

    @torch.no_grad()
    def action_shape_stretch(self, arg):
        output_folder = arg['output_folder']
        exp_name = arg['exp_name']
        mc_grid = arg['mc_grid']
        shape_name = arg['shape']
        config = utils.load_yaml_file(arg['stretch_file'])

        data_root = arg['data_root']
        handle = self.load_shape_handle(data_root, shape_name)
        # out_name = exp_name
        out_name = f'{exp_name}_{shape_name}'

        batch_size = 64**3
        for curve in handle.curves:
            key = self.encode_key(shape_name, curve.name)
            print("key = ", key)
            if key in config:
                print("stretching curve")
                stretch_config = config[key]
                new_key = stretch_config['new_key']

                if new_key == 'None':
                    continue
                
                #func = utils.define_stretch_func(stretch_config)
                stretch_arg = {
                    'curve_handle': self.curve_from_key(new_key),
                    'device': self.device,
                    #'length': stretch_config.get('length', 1.0),   # backward compatible
                    #'stretch_scale': stretch_config.get('stretch_scale', 1.0),
                    #'detail_tiles': stretch_config.get('detail_tiles', stretch_config.get('length', 1.0)),
                    #'anchor': stretch_config.get('anchor', 'coord'),
                    #'anchor_coord': stretch_config.get('anchor_coord', stretch_config['t0']),
                    'curve_idx': self.feat_dict[key],
                    'new_idx': self.feat_dict[new_key],
                    #'t0': stretch_config['t0'],
                    #'t1': stretch_config['t1'],
                    #'eps_region': stretch_config.get('eps_region', 0.03),
                    #'eps_seam': stretch_config.get('eps_seam', 0.05),
                }
                stretch_arg.update(stretch_config)

#                stretch_arg = {
#                    'curve_handle': self.curve_from_key(new_key),
#                    #'stretch_func': func,
#                    'device': self.device,
#                    'length': stretch_config['length'],
#                    'anchor': stretch_config['anchor'],
#                    'curve_idx': self.feat_dict[key],
#                    'new_idx': self.feat_dict[new_key],
#                    't0': stretch_config['t0'],
#                    't1': stretch_config['t1'],
#                    'eps_region': stretch_config['eps_region'],
#                    'eps_seam': stretch_config['eps_seam'],
#                }

                curve_data, kidx = curve.filter_grid_stretch(mc_grid, stretch_arg)
                vals, vals_base = self._inference_vals(curve_data, key, batch_size, transform='stretch')
                #vals = self._mix_inference(curve_data, stretch_arg, batch_size)
                #curve_data, kidx = curve.filter_grid_mix(mc_grid, stretch_arg)
                #vals = self._mix_inference(curve_data, stretch_arg, batch_size)
            else:
                print("normal without stretch")
                curve_data, kidx = curve.filter_grid(mc_grid)
                vals, vals_base = self._inference_vals(curve_data, key, batch_size)

            mc_grid.update_grid(vals, kidx, mode='minimum')

        print(mc_grid.grid_config)
        mesh = self.extract_surface_mesh(
            mc_grid, arg, mc_method="extract_mesh1", context="shape_stretch"
        )
        mesh_file = op.join(output_folder, f'{out_name}.ply')
        os.makedirs(op.dirname(mesh_file), exist_ok=True)
        mesh.export(mesh_file)

    @staticmethod
    def _fill_invalid_periodic_theta_field(field):
        field = np.asarray(field, dtype=np.float64).copy()
        K, T = field.shape
        x = np.arange(T)

        for i in range(K):
            row = field[i]
            valid = np.isfinite(row)
            if not np.any(valid):
                continue

            xv = x[valid]
            yv = row[valid]
            xv_ext = np.concatenate([xv - T, xv, xv + T])
            yv_ext = np.concatenate([yv, yv, yv])
            field[i] = np.interp(x, xv_ext, yv_ext)

        return field

    @staticmethod
    def _fill_invalid_s_field(field, fallback_value):
        field = np.asarray(field, dtype=np.float64).copy()
        K, T = field.shape
        x = np.arange(K)

        for j in range(T):
            col = field[:, j]
            valid = np.isfinite(col)
            if np.any(valid):
                field[:, j] = np.interp(x, x[valid], col[valid])
            else:
                field[:, j] = fallback_value

        return field

    @staticmethod
    def _smooth_periodic_theta_field(field, sigma):
        from scipy.ndimage import gaussian_filter1d

        field = np.asarray(field, dtype=np.float64)

        if sigma is None or sigma <= 0:
            return field.copy()

        T = field.shape[1]
        ext = np.concatenate([field, field, field], axis=1)
        ext = gaussian_filter1d(ext, sigma=float(sigma), axis=1, mode="nearest")
        return ext[:, T:2 * T]

    @staticmethod
    def smooth_union_sdf(a, b, k):
        # polynomial smooth min, k = blend width in SDF units
        h = np.clip(0.5 + 0.5 * (b - a) / (k + 1e-12), 0.0, 1.0)
        return b * (1.0 - h) + a * h - k * h * (1.0 - h)

    @staticmethod
    def build_avatar_snug_scale_field(
        acc_sdf,
        avatar_sdf,
        avatar_coords,
        avatar_theta,
        n_s=48,
        n_theta=64,
        surface_band=0.015,
        target_gap=0.001,
        gain=12.0,
        min_scale=0.85,
        max_scale=1.15,
        min_count=5,
        smooth_s=2.0,
        smooth_theta=1.0,
        delta_in_max=None,
        delta_out_max=None,
        debug=False,
    ):
        """
        Build local correction scale field from first-pass adaptation.

        Uses near accessory-surface samples:
            abs(acc_sdf) < surface_band

        Measures:
            gap = avatar_sdf

        Desired:
            gap ~= target_gap

        Correction:
            gap > target_gap  -> accessory too loose -> scale < 1
            gap < target_gap  -> too close/inside    -> scale > 1

        Returned field is used as:
            r_src = r_src * scale(s, theta)
        """
        from scipy.ndimage import gaussian_filter1d

        acc_sdf = np.asarray(acc_sdf).reshape(-1)
        avatar_sdf = np.asarray(avatar_sdf).reshape(-1)
        avatar_coords = np.asarray(avatar_coords).reshape(-1)
        avatar_theta = np.asarray(avatar_theta).reshape(-1)

        if not (
            acc_sdf.shape[0]
            == avatar_sdf.shape[0]
            == avatar_coords.shape[0]
            == avatar_theta.shape[0]
        ):
            raise ValueError(
                "[snug_field] length mismatch: "
                f"acc={acc_sdf.shape[0]} avatar={avatar_sdf.shape[0]} "
                f"coords={avatar_coords.shape[0]} theta={avatar_theta.shape[0]}"
            )

        surf = np.abs(acc_sdf) < float(surface_band)

        if np.sum(surf) < max(32, min_count):
            print(
                "[snug_field] too few near-surface samples:",
                int(np.sum(surf)),
                "surface_band=",
                surface_band,
            )
            return None

        s = np.clip(avatar_coords[surf], 0.0, 1.0)
        th = avatar_theta[surf]
        gap = avatar_sdf[surf]

        s_bins = np.linspace(0.0, 1.0, int(n_s))
        theta_bins = np.linspace(-np.pi, np.pi, int(n_theta), endpoint=False)

        # s bin ids
        si = np.searchsorted(s_bins, s, side="right") - 1
        si = np.clip(si, 0, int(n_s) - 1)

        # theta bin ids
        theta0 = theta_bins[0]
        period = 2.0 * np.pi
        dtheta = period / float(n_theta)
        th_wrap = ((th - theta0) % period) + theta0
        ti = np.floor((th_wrap - theta0) / dtheta).astype(np.int64) % int(n_theta)

        gap_field = np.full((int(n_s), int(n_theta)), np.nan, dtype=np.float64)
        count = np.zeros((int(n_s), int(n_theta)), dtype=np.int32)

        # Median gap per (s, theta) band
        for i in range(int(n_s)):
            mi = si == i
            if not np.any(mi):
                continue

            for j in range(int(n_theta)):
                m = mi & (ti == j)
                count[i, j] = int(np.sum(m))
                if count[i, j] >= int(min_count):
                    gap_field[i, j] = np.median(gap[m])

        # Fill missing bins
        gap_field = Agent._fill_invalid_periodic_theta_field(gap_field)
        gap_field = Agent._fill_invalid_s_field(gap_field, fallback_value=float(target_gap))
        gap_field = np.where(np.isfinite(gap_field), gap_field, float(target_gap))

        # Convert gap error to source-wrap scale.
        # gap > target => too loose => scale < 1
        # gap < target => too close => scale > 1
        error = gap_field - float(target_gap)
        scale = 1.0 - float(gain) * error
        scale = np.clip(scale, float(min_scale), float(max_scale))

        # Smooth correction field
        if smooth_theta and smooth_theta > 0:
            scale = Agent._smooth_periodic_theta_field(scale, sigma=float(smooth_theta))

        if smooth_s and smooth_s > 0:
            scale = gaussian_filter1d(scale, sigma=float(smooth_s), axis=0, mode="nearest")

        scale = np.clip(scale, float(min_scale), float(max_scale))

        # ------------------------------------------------------------
        # Additive (signed SDF offset) field, parallel to the
        # multiplicative scale field. Same (s, theta) bins.
        #
        # delta = target_gap - measured_gap, clipped.
        #   delta > 0  -> avatar is closer than target (penetrate / tight)
        #                 -> push accessory OUTWARD: vals_final -= delta
        #                    (subtracting positive shifts iso-surface OUTWARD
        #                     by ~delta along the accessory normal).
        #   delta < 0  -> avatar is farther than target (loose)
        #                 -> pull accessory INWARD.
        #
        # This is locally additive in SDF units, so it does NOT inflate the
        # whole bin's volume the way r_src *= scale does. Two-sided.
        #
        # Application site: agent_3dvec.action_part_adapt, after detail
        # reconstruction:
        #     vals_final = vals_final - interp(delta_field, s, theta)
        # ------------------------------------------------------------
        if delta_in_max is None:
            delta_in_max = float(target_gap) * 1.5
        if delta_out_max is None:
            delta_out_max = float(target_gap) * 1.5

        delta_field = float(target_gap) - gap_field
        delta_field = np.clip(delta_field, -float(delta_in_max), float(delta_out_max))

        if smooth_theta and smooth_theta > 0:
            delta_field = Agent._smooth_periodic_theta_field(
                delta_field, sigma=float(smooth_theta)
            )

        if smooth_s and smooth_s > 0:
            delta_field = gaussian_filter1d(
                delta_field, sigma=float(smooth_s), axis=0, mode="nearest"
            )

        delta_field = np.clip(delta_field, -float(delta_in_max), float(delta_out_max))

        if debug:
            active = count >= int(min_count)
            print(
                "[snug_field]",
                "surf=", int(np.sum(surf)),
                "active_bins=", int(np.sum(active)), "/", int(active.size),
                "gap[min/mean/max]=",
                float(np.nanmin(gap_field)),
                float(np.nanmean(gap_field)),
                float(np.nanmax(gap_field)),
                "scale[min/mean/max]=",
                float(np.min(scale)),
                float(np.mean(scale)),
                float(np.max(scale)),
                "delta[min/mean/max]=",
                float(np.min(delta_field)),
                float(np.mean(delta_field)),
                float(np.max(delta_field)),
            )

        return {
            "scale": scale,
            "delta": delta_field,
            "s_bins": s_bins,
            "theta_bins": theta_bins,
            "gap_field": gap_field,
            "count": count,
        }

    @staticmethod
    def apply_accessory_avatar_offset(vals_final, adapt_arg, avatar_sdf=None):
        """
        Post-process accessory SDF.

        Modes:
            accessory_offset_mode = "none"
            accessory_offset_mode = "global"
            accessory_offset_mode = "local"
            accessory_offset_mode = "both"

        SDF convention assumed:
            sdf < 0 : inside object
            sdf = 0 : surface
            sdf > 0 : outside object

        vals_final:
            accessory SDF evaluated on active grid/sample points

        avatar_sdf:
            avatar SDF evaluated on the SAME active grid/sample points
        """

        mode = adapt_arg.get("accessory_offset_mode", None)

        # Backward compatibility:
        # if old accessory_offset exists and no explicit mode is given, use global.
        if mode is None:
            if float(adapt_arg.get("accessory_offset", 0.0)) != 0.0:
                mode = "global"
            else:
                mode = "none"

        mode = str(mode).lower()

        if mode in ["none", "off", "false"]:
            return vals_final

        #is_torch = hasattr(vals_final, "device") and hasattr(vals_final, "dtype")
        is_torch = torch.is_tensor(vals_final)

        def _clip(x, lo, hi):
            if is_torch:
                import torch
                return torch.clamp(x, min=lo, max=hi)
            return np.clip(x, lo, hi)

        def _exp(x):
            if is_torch:
                import torch
                return torch.exp(x)
            return np.exp(x)

        def _maximum(a, b):
            if is_torch:
                import torch
                return torch.maximum(a, b)
            return np.maximum(a, b)

        # ------------------------------------------------------------
        # 1. Global offset
        # Positive accessory_offset expands/thickens the accessory because:
        # vals_final = vals_final - offset
        # ------------------------------------------------------------
        if mode in ["global", "both"]:
            accessory_offset = float(adapt_arg.get("accessory_offset", 0.0))
            if accessory_offset != 0.0:
                vals_final = vals_final - accessory_offset

        # ------------------------------------------------------------
        # 2. Local avatar-aware correction
        # ------------------------------------------------------------
        if mode in ["local", "both"]:
            if avatar_sdf is None:
                print("[offset] accessory_offset_mode is local/both, but avatar_sdf is None. Skipping local offset.")
                return vals_final

            target_gap = float(adapt_arg.get("target_gap", 0.003))
            local_strength = float(adapt_arg.get("local_offset_strength", 0.75))
            local_band = float(adapt_arg.get("local_offset_band", 0.015))
            local_gate_sigma = float(adapt_arg.get("local_offset_gate_sigma", 0.01))

            use_soft_snug = bool(adapt_arg.get("use_soft_snug", True))
            use_hard_clamp = bool(adapt_arg.get("use_hard_avatar_clamp", True))
            hard_clearance = float(adapt_arg.get("hard_clearance", target_gap))

            if use_soft_snug and local_strength != 0.0:
                # delta < 0 where accessory is too close/intersecting avatar
                # delta > 0 where accessory is too far from avatar
                delta = avatar_sdf - target_gap
                delta = _clip(delta, -local_band, local_band)

                # only modify near accessory surface
                sigma2 = 2.0 * local_gate_sigma * local_gate_sigma + 1e-12
                gate = _exp(-(vals_final * vals_final) / sigma2)

                vals_final = vals_final + local_strength * gate * delta

            if use_hard_clamp:
                # Remove accessory material inside forbidden avatar clearance band.
                #
                # If avatar_sdf < hard_clearance:
                #   hard_clearance - avatar_sdf > 0
                #   vals_final becomes positive there
                #   => accessory cannot exist there.
                forbidden = hard_clearance - avatar_sdf
                vals_final = _maximum(vals_final, forbidden)

        return vals_final

    def apply_adaptive_shell_thinning(
        self,
        vals_base,
        adapt_arg,
        avatar_sdf=None,
    ):
        """
        Base-only adaptive inner-shell thinning.

        Purpose:
            Preserve the outer visible garment surface as much as possible,
            but remove excessive inner volume near the avatar.

        SDF convention:
            vals_base < 0  : inside accessory solid
            vals_base = 0  : accessory surface
            vals_base > 0  : outside accessory

            avatar_sdf < 0 : inside avatar
            avatar_sdf = 0 : avatar surface
            avatar_sdf > 0 : outside avatar

        Hard inner carve equivalent:
            accessory \\ inflated_avatar

            vals_new = max(vals_base, -avatar_sdf + clearance)

        This function provides a soft version:
            vals_new = vals_base + strength * relu(forbidden - vals_base)

        where:
            forbidden = -avatar_sdf + clearance

        If strength=1.0, it becomes close to the hard max operation.
        If strength<1.0, it is a gentler thinning correction.
        """

        if not bool(adapt_arg.get("use_adaptive_shell_thinning", False)):
            return vals_base

        if avatar_sdf is None:
            return vals_base

        vals_base = np.asarray(vals_base, dtype=np.float64)
        avatar_sdf = np.asarray(avatar_sdf, dtype=np.float64)

        if vals_base.shape[0] != avatar_sdf.shape[0]:
            raise ValueError(
                f"adaptive shell thinning shape mismatch: "
                f"base={vals_base.shape[0]}, avatar={avatar_sdf.shape[0]}"
            )

        clearance = float(adapt_arg.get("shell_inner_clearance", 0.0015))
        strength = float(adapt_arg.get("shell_thin_strength", 0.35))

        # Optional: avoid affecting points very far from avatar.
        # This is only a locality gate; the real operation is still the max-like carve.
        avatar_band = float(adapt_arg.get("shell_avatar_band", 0.02))

        # Optional: restrict correction to accessory SDF band.
        # Usually keep this <= 0 or absent for correct SDF carving.
        sdf_band = float(adapt_arg.get("shell_sdf_band", -1.0))

        mode = adapt_arg.get("shell_thin_mode", "soft")

        # Inflated-avatar forbidden field.
        # The accessory SDF should not be below this near the avatar.
        forbidden = -avatar_sdf + clearance

        if mode == "hard":
            vals_new = np.maximum(vals_base, forbidden)

            if adapt_arg.get("shell_thin_debug", False):
                changed = vals_new > vals_base
                print(
                    "[adaptive_shell_thin hard]",
                    "clearance=", clearance,
                    "changed=", int(np.sum(changed)), "/", int(vals_base.shape[0]),
                    "delta max/mean=",
                    float(np.max(vals_new - vals_base)),
                    float(np.mean(vals_new - vals_base)),
                )

            return vals_new

        # Soft max-like correction.
        delta = np.maximum(forbidden - vals_base, 0.0)

        gate = np.ones_like(vals_base, dtype=np.float64)

        # Avatar locality gate:
        # Full effect near/inside avatar clearance, fades out by clearance + avatar_band.
        if avatar_band > 0:
            x = (avatar_sdf - clearance) / (avatar_band + 1e-12)
            x = np.clip(x, 0.0, 1.0)
            smooth = x * x * (3.0 - 2.0 * x)
            avatar_gate = 1.0 - smooth
            gate *= avatar_gate

        # Optional accessory SDF band gate.
        # Use only if the correction is too volumetric.
        # If enabled, it mostly affects values near the current accessory surface.
        if sdf_band is not None and sdf_band > 0:
            sdf_gate = np.exp(
                -(vals_base * vals_base)
                / (2.0 * sdf_band * sdf_band + 1e-12)
            )
            gate *= sdf_gate

        vals_new = vals_base + strength * gate * delta

        if adapt_arg.get("shell_thin_debug", False):
            changed = delta > 0
            print(
                "[adaptive_shell_thin soft]",
                "clearance=", clearance,
                "strength=", strength,
                "avatar_band=", avatar_band,
                "sdf_band=", sdf_band,
                "changed=", int(np.sum(changed)), "/", int(vals_base.shape[0]),
                "gate min/mean/max=",
                float(np.min(gate)),
                float(np.mean(gate)),
                float(np.max(gate)),
                "delta min/mean/max=",
                float(np.min(delta)),
                float(np.mean(delta)),
                float(np.max(delta)),
                "applied min/mean/max=",
                float(np.min(strength * gate * delta)),
                float(np.mean(strength * gate * delta)),
                float(np.max(strength * gate * delta)),
            )

        return vals_new

    def add_tiled_detail_coords_for_adapt(self, accessory_data, adapt_arg):
        s = np.asarray(accessory_data["coords"], dtype=np.float64)

        tgt_0 = float(adapt_arg["tgt_0"])   # accessory interval start
        tgt_1 = float(adapt_arg["tgt_1"])   # accessory interval end
        src_0 = float(adapt_arg["src_0"])   # avatar interval start
        src_1 = float(adapt_arg["src_1"])   # avatar interval end

        tlo, thi = min(tgt_0, tgt_1), max(tgt_0, tgt_1)
        slo, shi = min(src_0, src_1), max(src_0, src_1)

        # auto tile count from normalized skeleton interval ratio
        auto_tiles = abs(shi - slo) / (abs(thi - tlo) + 1e-12)
        tiles = float(adapt_arg.get("detail_tiles", auto_tiles))

        tile_start = float(adapt_arg.get("detail_tile_start", tlo))
        tile_end   = float(adapt_arg.get("detail_tile_end", thi))

        out = s.copy()

        m = (s >= min(tile_start, tile_end)) & (s <= max(tile_start, tile_end))

        u = (s[m] - tile_start) / (tile_end - tile_start + 1e-12)
        u_tile = np.mod(u * tiles, 1.0)

        out[m] = tile_start + u_tile * (tile_end - tile_start)

        # Outside [tile_start, tile_end], keep original coords.
        # So only the stretched interval gets tiled details.
        accessory_data["coords_detail"] = out
        accessory_data["samples_detail"] = accessory_data["samples_local"].copy()

        if adapt_arg.get("tiled_detail_debug", False):
            print(
                "[tiled_detail]",
                "src=", (src_0, src_1),
                "tgt=", (tgt_0, tgt_1),
                "tile_range=", (tile_start, tile_end),
                "auto_tiles=", auto_tiles,
                "used_tiles=", tiles,
                "active=", int(m.sum()), "/", int(s.shape[0]),
            )

        return accessory_data

    @torch.no_grad()
    def _stream_individual_rigid_boot(self, curve, mc_grid, adapt_arg,
                                      accessory_key, extraction_config,
                                      item_index, mode, batch_size,
                                      output_folder):
        """0036: direct inference into compact prediction buffer, then SDF grid.

        Exact per-bin global rho quantiles require knowing *all* network
        predictions before the support clamp. We retain only 3 scalar network
        outputs (no localized coordinate arrays) and re-run *localization only*
        to apply the global profile. The original model batch partition is
        preserved to avoid silently changing model evaluation semantics.
        """
        import tempfile
        import shutil
        from app.dcsdd_stream_boot import (
            INFERENCE_KEYS, PartitionedPredictionWriter,
            compose_boot_chunk,
        )
        replay_requested = bool(extraction_config.get('dcsdd_stream_replay_metadata', False))
        one_pass = bool(extraction_config.get('dcsdd_stream_one_pass', False))
        if one_pass and not replay_requested:
            raise ValueError('0040 one-pass requires --dcsdd-stream-replay-metadata')
        if one_pass and extraction_config.get('dcsdd_stream_accepted_count') is not None:
            raise ValueError('0040 one-pass does not accept an explicit sample count')
        if replay_requested and not extraction_config.get('dcsdd_stream_crop_first', False):
            raise ValueError('0038 replay metadata requires crop-first streaming')
        if replay_requested and not adapt_arg.get('use_accessory_support_clamp', False):
            raise ValueError('0038 replay metadata requires global accessory support clamp')
        if replay_requested:
            from app.dcsdd_stream_replay import BootReplayMetadata, compose_replay_chunk

        scratch_dir = getattr(mc_grid, 'memmap_dir', None)
        if not scratch_dir:
            raise ValueError('--dcsdd-stream-inference requires --sdf-grid-memmap-dir')
        t0 = time()
        streaming_arg = dict(adapt_arg)
        streaming_arg['adapt_debug_counts'] = False
        # 0039: the original inference uses np.array_split with a number of
        # partitions derived from the FINAL accepted count. An independently
        # verified exact count lets us preserve those partitions without
        # localizing every broad candidate once just to count them.
        expected_count = extraction_config.get('dcsdd_stream_accepted_count')
        if one_pass:
            count = None  # Determined after the only localization/inference traversal.
            candidates = None
            count_s = 0.0
            print('[part_adapt stream] count_source=one_pass_auto', flush=True)
        elif expected_count is not None:
            if not replay_requested or not extraction_config.get('dcsdd_stream_crop_first', False):
                raise ValueError('0039 accepted-count hint requires crop-first replay metadata')
            if isinstance(expected_count, (bool, float)):
                raise ValueError('0039 accepted-count hint must be a positive integer')
            count = int(expected_count)
            if count <= 0 or count > (int(mc_grid.reso) + 1)**3:
                raise ValueError('0039 accepted-count hint is outside the valid voxel range')
            candidates = None  # Discovered and reported by the inference pass.
            count_s = 0.0
            print('[part_adapt stream] accepted-count hint=', count,
                  'count_source=explicit_verified_previous_run', flush=True)
        else:
            # Original safe behavior for unknown count / changed YAML.
            accepted = [0]
            def count_chunk(_acc, idx):
                accepted[0] += len(idx)
            streaming_arg['_dcsdd_stream_callback'] = count_chunk
            candidates, count, _ = curve.filter_grid_adapt(mc_grid, streaming_arg)
            if count != accepted[0]:
                raise AssertionError('Stream candidate/accepted count mismatch')
            if not count:
                raise RuntimeError('No SDF samples accepted for independent boot')
            count_s = time() - t0
        if not one_pass:
            print('[part_adapt stream] candidates=', candidates if candidates is not None else 'pending',
                  'accepted=', count, 'count_s=', f'{count_s:.3f}',
                  'inference_batch_size=', batch_size, flush=True)

        prediction_dir = (extraction_config.get('dcsdd_stream_replay_dir')
                          if replay_requested else None) or scratch_dir
        if replay_requested:
            if not op.isdir(prediction_dir):
                raise ValueError('Replay scratch directory does not exist: ' + str(prediction_dir))
            # Conservative float64 allowance for 3 prediction arrays, plus
            # the 24-byte replay record. Never silently overfill tmpfs.
            if one_pass:
                print('[part_adapt stream replay] scratch=', prediction_dir,
                      'accepted count unknown: appending regular files (not memmap writes)',
                      flush=True)
            else:
                required = int(count * (24 + 3 * 8) * 1.05)
                free = shutil.disk_usage(prediction_dir).free
                if free < required:
                    raise RuntimeError(f'Replay scratch needs at least {required/1e9:.2f} GB; '
                                       f'only {free/1e9:.2f} GB free in {prediction_dir}')
                print('[part_adapt stream replay] scratch=', prediction_dir,
                      'estimated_required_GB=', f'{required/1e9:.3f}', flush=True)
        with tempfile.TemporaryDirectory(prefix='oktopus-predictions-', dir=prediction_dir) as stage:
            if one_pass:
                from app.sdf_stream_evaluator import SDFStreamPiece
                stream_piece = SDFStreamPiece(
                    batch_size=batch_size, outdir=stage,
                    inference=lambda data: self._inference_full_vals(data, accessory_key),
                )
                writer = stream_piece.writer
                replay = stream_piece.replay
            else:
                writer = PartitionedPredictionWriter(
                    n=count, batch_size=batch_size, outdir=stage,
                    inference=lambda data: self._inference_full_vals(data, accessory_key),
                )
                replay = BootReplayMetadata(n=count, outdir=stage) if replay_requested else None
            t1 = time()
            def write_predictions(acc, idx):
                if one_pass:
                    stream_piece.push(acc, idx)
                else:
                    if replay is not None:
                        replay.push(acc, idx)
                    writer.push({k: acc[k] for k in INFERENCE_KEYS})
            streaming_arg['_dcsdd_stream_callback'] = write_predictions
            candidates2, counted2, _ = curve.filter_grid_adapt(mc_grid, streaming_arg)
            if one_pass:
                count = counted2
                if count <= 0 or writer.accepted != count:
                    raise RuntimeError('0040 one-pass accepted count mismatch or empty stream')
                print('[part_adapt stream] candidates=', candidates2,
                      'accepted=', count, 'count_s= 0.000',
                      'inference_batch_size=', batch_size,
                      'partition=fixed_accepted_batch', flush=True)
            elif counted2 != count:
                raise RuntimeError(
                    f'0039 accepted-count mismatch: expected {count}, actual {counted2}. '
                    'Do not reuse a count hint after changing geometry, filtering or resolution.')
            if expected_count is not None:
                print('[part_adapt stream] accepted-count verified=', counted2,
                      'candidate_samples=', candidates2,
                      'saved_count_pass=True', flush=True)
            if one_pass:
                profiles = stream_piece.finish(
                    expected_accepted=count,
                    fallback=float(adapt_arg.get('support_rho_limit', 1.35)))
            else:
                profiles = writer.finish(fallback=float(adapt_arg.get('support_rho_limit', 1.35)))
                if replay is not None:
                    replay.finish()
            if replay is not None:
                print('[part_adapt stream replay] metadata_GB=', f'{replay.bytes/1e9:.3f}',
                      'metadata_write_s=', f'{replay.write_s:.3f}', flush=True)
            infer_s = time() - t1
            print('[part_adapt stream] prediction_bytes=', writer.prediction_bytes,
                  'near_surface_calibration=', {k: v.count for k,v in writer.cal.items()},
                  'inference_calls=', writer.n_inference_calls,
                  'model_s=', f'{writer.inference_compute_s:.3f}',
                  'prediction_write_and_calibration_s=', f'{writer.prediction_write_s:.3f}',
                  'prediction_pass_s=', f'{infer_s:.3f}')

            # 0037: under --dcsdd-stream-crop-first, avoid constructing,
            # clearing and scanning a 1025^3 / 2049^3 grid on Lustre.
            # We need the GLOBAL support profile before knowing which *final*
            # values are negative. Re-localize once to determine their bbox,
            # then re-localize once more to write only its exact padded cube.
            crop_first = bool(extraction_config.get('dcsdd_stream_crop_first', False))
            sigma_detail = float(self.model.detail_model.sigma)
            support = bool(adapt_arg.get('use_accessory_support_clamp', False))
            rho_limit = float(adapt_arg.get('support_rho_limit', 1.35))
            positive_value = float(adapt_arg.get('support_positive_value', 1.0))
            state = {'offset': 0, 'bad': 0, 'rho_min': np.inf, 'rho_max': -np.inf}

            def composed_chunk(acc, idx):
                start = state['offset']
                n = len(idx)
                end = start + n
                raw = {k: v[start:end] for k, v in writer.raw.items()}
                vals_final, bad, (rmin, rmax) = compose_boot_chunk(
                    raw, acc, profiles, rho_limit=rho_limit,
                    positive_value=positive_value, sigma=sigma_detail,
                    support=support,
                )
                state['offset'] = end
                state['bad'] += bad
                state['rho_min'] = min(state['rho_min'],rmin)
                state['rho_max'] = max(state['rho_max'],rmax)
                return vals_final

            if crop_first:
                from app.dcsdd_stream_crop import (
                    NegativeVoxelBounds, make_crop_grid, write_global_chunk_to_crop)
                if not hasattr(self, '_crop_cube_bounds') or not hasattr(self, '_dcsdd_band'):
                    raise ValueError('0037 crop-first requires AgentSDFDC')
                full_n1 = int(mc_grid.reso) + 1
                level = float(extraction_config.get('level', 0.0))
                bounds = NegativeVoxelBounds(full_n1, level)
                bounds_t0 = time()
                calls = [0]
                if replay is not None:
                    def replay_composed(start, end, records):
                        raw = {k: v[start:end] for k, v in writer.raw.items()}
                        if one_pass:
                            vals, bad, (rmin, rmax) = stream_piece.compose_chunk(
                                start, end, records, rho_limit=rho_limit,
                                positive_value=positive_value, sigma=sigma_detail)
                        else:
                            vals, bad, (rmin, rmax) = compose_replay_chunk(
                                raw, records['coord'], records['rho'], profiles,
                                rho_limit=rho_limit, positive_value=positive_value,
                                sigma=sigma_detail)
                        state['offset'] = end
                        state['bad'] += bad
                        state['rho_min'] = min(state['rho_min'], rmin)
                        state['rho_max'] = max(state['rho_max'], rmax)
                        return vals
                    for start, end, records in replay.iter_chunks(batch_size):
                        bounds.add(records['index'], replay_composed(start, end, records))
                        calls[0] += 1
                        if calls[0] % 32 == 0:
                            print('[part_adapt stream crop] bbox replay chunks=', calls[0],
                                  'accepted=', end, '/', count,
                                  'elapsed_s=', f'{time()-bounds_t0:.1f}', flush=True)
                    bounds_count = count
                else:
                    def measure_crop(acc, idx):
                        vals = composed_chunk(acc, idx)
                        bounds.add(idx, vals)
                        calls[0] += 1
                        if calls[0] % 32 == 0:
                            print('[part_adapt stream crop] bbox pass chunks=', calls[0],
                                  'accepted=', state['offset'], '/', count,
                                  'elapsed_s=', f'{time()-bounds_t0:.1f}', flush=True)
                    streaming_arg['_dcsdd_stream_callback'] = measure_crop
                    _, bounds_count, _ = curve.filter_grid_adapt(mc_grid, streaming_arg)
                if bounds_count != count or state['offset'] != count:
                    raise RuntimeError('SDF negative bbox pass changed accepted indices')
                neg_lo, neg_hi = bounds.bounds()
                step = float(mc_grid.grid_config['step'])
                band = self._dcsdd_band(step, extraction_config)
                pad = int(np.ceil(band / step)) + 2
                starts, side = self._crop_cube_bounds(neg_lo, neg_hi, full_n1, pad)
                bounds_s = time() - bounds_t0
                print('[part_adapt stream crop] negative=', bounds.count,
                      'negative_bbox=', (neg_lo.tolist(),neg_hi.tolist()),
                      'crop=', f'{side}^3', 'start=', starts.tolist(),
                      'pad=', pad, 'bbox_pass_s=', f'{bounds_s:.3f}', flush=True)
                t2 = time()
                acc_grid = make_crop_grid(mc_grid, starts, side)
                state.update(offset=0, bad=0, rho_min=np.inf, rho_max=-np.inf)
                written = [0]
                calls[0] = 0
                if replay is not None:
                    for start, end, records in replay.iter_chunks(batch_size):
                        vals = replay_composed(start, end, records)
                        written[0] += write_global_chunk_to_crop(
                            acc_grid, records['index'], vals, n1=full_n1,
                            starts=starts)
                        calls[0] += 1
                        if calls[0] % 32 == 0:
                            print('[part_adapt stream crop] write replay chunks=', calls[0],
                                  'accepted=', end, '/', count,
                                  'written=', written[0],
                                  'elapsed_s=', f'{time()-t2:.1f}', flush=True)
                    counted3 = count
                else:
                    def final_grid_write(acc, idx):
                        vals = composed_chunk(acc, idx)
                        written[0] += write_global_chunk_to_crop(
                            acc_grid, idx, vals, n1=full_n1, starts=starts)
                        calls[0] += 1
                        if calls[0] % 32 == 0:
                            print('[part_adapt stream crop] write pass chunks=', calls[0],
                                  'accepted=', state['offset'], '/', count,
                                  'written=', written[0],
                                  'elapsed_s=', f'{time()-t2:.1f}', flush=True)
                    streaming_arg['_dcsdd_stream_callback'] = final_grid_write
            else:
                t2 = time()
                acc_grid = utils.create_grid_like(
                    mc_grid,
                    defer_initial_fill=bool(getattr(mc_grid, 'memmap_dir', None)),
                )
                acc_grid.clear_grid()
                def final_grid_write(acc, idx):
                    vals = composed_chunk(acc, idx)
                    acc_grid.update_grid(vals, idx, mark=True, mode='overwrite')
                streaming_arg['_dcsdd_stream_callback'] = final_grid_write

            if replay is None:
                _, counted3, _ = curve.filter_grid_adapt(mc_grid, streaming_arg)
            if counted3 != count or state['offset'] != count:
                raise RuntimeError('Accepted sample indices changed between passes')
            if support:
                print(f'[adaptive_rho_clamp {accessory_key}] '
                      f'bad={state["bad"]}/{count} rho_limit={rho_limit:.3f} '
                      f'rho=[{state["rho_min"]:.3f},{state["rho_max"]:.3f}]')
            grid_s = time() - t2
            print('[part_adapt stream] compose_grid_s=', f'{grid_s:.3f}',
                  'stored_prediction_GB=', f'{writer.prediction_bytes / 1e9:.3f}',
                  'crop_first=', crop_first,
                  'crop_bbox_pass_s=', f'{bounds_s:.3f}' if crop_first else 'n/a',
                  'replay_metadata=', replay is not None, flush=True)

            t3 = time()
            cfg = dict(extraction_config)
            if crop_first:
                # The input MCGrid *already is* the exact global negative-bbox
                # crop. A second independent crop would change its origin.
                cfg['dcsdd_crop_grid'] = False
                print('[dcsdd:crop] full=', f'{full_n1}^3',
                      'crop=', f'{side}^3', 'start=', starts.tolist(),
                      'pad=', pad, 'samples=', f'{side**3}/{full_n1**3}',
                      '(precomposed; no second crop)', flush=True)
            if hasattr(self, 'run_all_reconstructions'):
                cfg['dcsdd_output_pattern'] = (
                    f'{item_index}_{{method}}_{mode}_{accessory_key.replace("|", "_")}.ply'
                )
            mesh_acc = self.extract_surface_mesh(
                acc_grid, cfg, mc_method='extract_mesh',
                context=f'adapt_{item_index}',
            )
            if len(mesh_acc.faces):
                parts = mesh_acc.split(only_watertight=False)
                if parts:
                    mesh_acc = max(parts, key=lambda m: len(m.faces))
                if 'dcsdd_output_pattern' not in cfg:
                    outfile = op.join(output_folder,
                        f'{item_index}_{mode}_{accessory_key.replace("|", "_")}.ply')
                    mesh_acc.export(outfile)
                    print('[part_adapt stream] saved',outfile)
            print('[part_adapt stream timing]',
                  'accepted=', count,
                  'count_s=', f'{count_s:.3f}',
                  'prediction_pass_s=', f'{infer_s:.3f}',
                  'crop_bbox_pass_s=', f'{bounds_s:.3f}' if crop_first else 'n/a',
                  'compose_grid_s=', f'{grid_s:.3f}',
                  'mesh_s=', f'{time()-t3:.3f}',
                  'total_s=', f'{time()-t0:.3f}')
            del mesh_acc, acc_grid

    @torch.no_grad()
    def _stream_combined_wrap_cone(self, arg, cfg, items, raw_config,
                                   avatar_handle, output_folder, out_name,
                                   batch_size, deformation_0117=None):
        """0046/0103: validated direct rigid/wrap sections, single output.

        One localization traversal per section. Each section retains compact
        prediction/replay arrays until the GLOBAL rho clamp is calibrated.
        Crossfade sections by global voxel index and construct only the final
        padded negative-SDF crop for DCSDD. No full (N+1)^3 SDF accumulator.
        """
        import tempfile
        import shutil
        from app.dcsdd_stream_crop import (
            NegativeVoxelBounds, make_crop_grid, write_global_chunk_to_crop,
        )
        from app.sdf_stream_combined_wrap import (
            validate_cone_stream, combine_two_sparse_parts,
        )
        shape_name = arg['shape']
        mc_grid = arg['mc_grid']
        post_seams = build_post_sdf_seam_plan(
            items, raw_config.get('blend_groups', {}))
        query_seams = build_seam_plan(
            items, raw_config.get('blend_groups', {}), self.curve_from_key)
        stream_plan = build_root_leaf_plan(items, cfg.get('root_leaves'))
        pair = validate_cone_stream(items, cfg, post_seams, query_seams,
                                    root_leaf_plan=stream_plan)
        seams = {1: pair} if len(items) == 2 else pair
        bool_spec = cfg.get('sdf_postblend_avatar_boolean_0093', False)
        if isinstance(bool_spec, dict):
            do_postblend_cut = bool(bool_spec.get('enabled', False))
            clearance = float(bool_spec.get('clearance', 0.0))
            tolerance = float(bool_spec.get('avatar_overlap_tolerance', 0.005))
        else:
            do_postblend_cut = bool(bool_spec)
            clearance, tolerance = 0.0, 0.005
        has_mixed_radius = (len({bool(item.get('wrap_radius', False))
                                for item in items}) > 1)
        # Keep pre-0103 wrap-only parity by default.  Mixed-mode sections
        # require an avatar field independent of their source intervals.
        requested_mode = (bool_spec.get('avatar_field_mode', 'auto')
                          if isinstance(bool_spec, dict) else 'auto')
        if requested_mode == 'auto':
            avatar_field_mode = ('canonical_world' if has_mixed_radius
                                 else 'section_parity')
        else:
            avatar_field_mode = requested_mode
        if do_postblend_cut and avatar_field_mode not in ('section_parity', 'canonical_world'):
            raise ValueError('Post-blend avatar_field_mode must be auto, '
                             'section_parity or canonical_world')
        if do_postblend_cut and has_mixed_radius and avatar_field_mode != 'canonical_world':
            raise ValueError('Mixed rigid/wrap sections require canonical_world '
                             'post-blend avatar field, not per-section parity')
        if do_postblend_cut and (not np.isfinite(clearance) or clearance < 0
                                 or not np.isfinite(tolerance) or tolerance < 0):
            raise ValueError('Post-blend Boolean clearance/tolerance must be finite and nonnegative')
        if not (hasattr(self, '_dcsdd_band') and hasattr(self, '_crop_cube_bounds')):
            raise ValueError('0046 requires AgentSDFDC for cropped contouring')
        if self._normalize_surface_extraction_method(
                cfg.get('surface_extraction', 'ours')) != 'ours':
            raise ValueError('0046 currently supports --surface-extraction ours only')
        if float(cfg.get('level', 0.0)) != 0.0:
            raise ValueError('0046 currently supports iso level 0 only')
        scratch = cfg.get('dcsdd_stream_replay_dir') or getattr(mc_grid, 'memmap_dir', None)
        if not scratch or not op.isdir(scratch):
            raise ValueError('0046 needs writable --dcsdd-stream-replay-dir or --sdf-grid-memmap-dir')
        t0 = time()
        print('[sdf_stream_combined_wrap] enabled=True group=', seams[1].group,
              'adaptations=', len(items), 'one_part=',
              None if stream_plan is None else stream_plan.part_names[0],
              'postblend_avatar_boolean=', do_postblend_cut,
              'avatar_field_mode=', avatar_field_mode if do_postblend_cut else 'none',
              'sparse_group=True crop_first=True', flush=True)
        # The stage needs to survive both pieces, until their sparse SDFs have
        # been merged. TemporaryDirectory also cleans up failed runs.
        with tempfile.TemporaryDirectory(prefix='oktopus-wrap-cone-', dir=scratch) as stage:
            pieces = []
            avatar_pieces = []
            for j, item in enumerate(items):
                target_key = item['target_key']
                accessory_key = item['accessory_key']
                curve = next((c for c in avatar_handle.curves
                              if self.encode_key(shape_name, c.name) == target_key), None)
                if curve is None:
                    raise KeyError('Unknown cone target curve ' + target_key)
                piece_dir = op.join(stage, f'piece_{j}')
                os.makedirs(piece_dir, exist_ok=True)
                wrap_arg = {
                    'mode': 'direct', 'avatar_curve_handle': curve,
                    'avatar_curve_idx': self.feat_dict[target_key],
                    'accessory_curve_idx': self.feat_dict[accessory_key],
                    'device': self.device, 'infer_scale': 2.0,
                }
                wrap_arg.update(item)
                wrap_arg['accessory_curve_handle'] = self.curve_from_key(accessory_key)
                wrap_arg['sdf_localize_after_gate'] = True
                wrap_arg['sdf_optimize_zero_angular_wrap'] = True
                wrap_arg['sdf_stream_combined_wrap'] = True
                wrap_arg['dcsdd_bounded_filtering'] = True
                wrap_arg['dcsdd_fast_bbox_marking'] = True
                # 0048: optional conservative interval-ROI broad phase for
                # the shared stream, with pre-inference exact-localizer audit.
                for roi_key in ('sdf_localization_common',
                                'sdf_candidate_safe_prune_0094',
                                'sdf_candidate_safe_audit_0094',
                                'sdf_candidate_interval_prune',
                                'sdf_candidate_interval_audit',
                                'sdf_candidate_interval_pad',
                                'sdf_candidate_piecewise_0057',
                                'sdf_candidate_piecewise_bins_0057',
                                'sdf_candidate_piecewise_verified_0057',
                                'sdf_projection_workers_0054',
                                'sdf_projection_cache_0054',
                                'sdf_projection_profile_0054',
                                'sdf_projection_refine_fast_0055',
                                'sdf_projection_profile_split_0055',
                                'sdf_projection_leafsize_0056',
                                'sdf_projection_grid_0062',
                                'sdf_projection_grid_audit_0062',
                                'sdf_projection_grid_cell_ratio_0062',
                                'sdf_projection_bound_query_0062',
                                'sdf_localize_sphere_0058',
                                'sdf_localize_sphere_audit_0058',
                                'sdf_localize_reuse_0059',
                                'sdf_localize_reuse_audit_0059',
                                'sdf_localize_reuse_verified_0059',
                                'sdf_localize_profile_0060',
                                'sdf_vectorize_wrap_0061',
                                'sdf_vectorize_wrap_audit_0061',
                                'sdf_localize_sphere_verified_0058'):
                    if roi_key in cfg and roi_key not in wrap_arg:
                        wrap_arg[roi_key] = cfg[roi_key]
                wrap_arg['dcsdd_filter_batch_size'] = int(
                    cfg.get('dcsdd_filter_batch_size', 262144))
                if int(wrap_arg['dcsdd_filter_batch_size']) <= 0:
                    raise ValueError('filter batch size must be positive')
                # 0045's mathematical no-op auto-snug is mandatory here.
                wrap_arg['auto_avatar_snug_field'] = False
                if deformation_0117 is not None:
                    deformation_0117.record(j, item, wrap_arg, ())
                from app.sdf_stream_evaluator import SDFStreamPiece
                piece_stream = SDFStreamPiece(
                    batch_size=batch_size, outdir=piece_dir,
                    inference=lambda data, key=accessory_key:
                        self._inference_full_vals(data, key),
                    record_avatar_source=True,
                    avatar_inference=(
                        (lambda data, key=target_key:
                            self._inference_full_vals(data, key, batch_size=batch_size,
                                                      slice_batches=True)['dist'])
                        if do_postblend_cut and avatar_field_mode == 'section_parity'
                        else None),
                )
                wrap_arg['_dcsdd_stream_callback'] = piece_stream.push
                t_piece = time()
                candidates, accepted, _ = curve.filter_grid_adapt(mc_grid, wrap_arg)
                t_finish = time()
                piece_stream.finish(
                    expected_accepted=accepted,
                    fallback=float(item.get('support_rho_limit', 1.35)))
                finalizing_s = time() - t_finish
                t_compose = time()
                values = piece_stream.compose_values(
                    sigma=float(self.model.detail_model.sigma),
                    rho_limit=float(item.get('support_rho_limit', 1.35)),
                    positive_value=float(item.get('support_positive_value', 1.0)),
                    chunk_size=batch_size, label=item.get('name', str(j)),
                )
                composing_s = time() - t_compose
                writer = piece_stream.writer
                indices = piece_stream.replay.records['index']
                sources = piece_stream.source_s
                pieces.append((indices, values, sources))
                if do_postblend_cut and avatar_field_mode == 'section_parity':
                    avatar_pieces.append((indices, piece_stream.avatar_sdf))
                if cfg.get('sdf_stream_export_sections_0093', False):
                    # Optional per-adaptation diagnostic, extracted from the
                    # uncarved, globally calibrated individual SDF field.
                    from app.sdf_puffer_sparse_groups import crop_final_piece
                    step = float(mc_grid.grid_config['step'])
                    section_grid, _sec_start, _sec_side = crop_final_piece(
                        mc_grid, indices, values,
                        band=self._dcsdd_band(step, cfg),
                        bounds_fn=self._crop_cube_bounds, batch_size=batch_size)
                    section_cfg = dict(cfg)
                    section_cfg['dcsdd_crop_grid'] = False
                    section_cfg.pop('dcsdd_output_pattern', None)
                    section_mesh = self.extract_surface_mesh(
                        section_grid, section_cfg, context=f'wrap_section_{j}')
                    section_dir = op.join(output_folder, 'individual_adaptations')
                    os.makedirs(section_dir, exist_ok=True)
                    section_mesh.export(op.join(section_dir, f'section_{j:02d}.ply'))
                    del section_grid, section_mesh
                print('[sdf_stream_piece timing] name=', item.get('name', str(j)),
                      'finish_s=', f'{finalizing_s:.3f}',
                      'compose_s=', f'{composing_s:.3f}',
                      'replay_write_s=', f'{piece_stream.replay.write_s:.3f}',
                      'source_write_s=', f'{piece_stream.source_write_s:.3f}',
                      flush=True)
                print('[sdf_stream_combined_wrap] piece=', j,
                      'candidates=', candidates, 'accepted=', accepted,
                      'prediction_calls=', writer.n_inference_calls,
                      'model_s=', f'{writer.inference_compute_s:.3f}',
                      'piece_s=', f'{time()-t_piece:.3f}', flush=True)
            merge_t0 = time()
            indices = pieces[0][0]
            sdf = pieces[0][1]
            seam_samples = 0
            for j in range(1, len(pieces)):
                indices, sdf, overlap = combine_two_sparse_parts(
                    indices, sdf, pieces[j][0], pieces[j][1],
                    pieces[j][2], seams[j])
                seam_samples += overlap
            print('[sdf_stream_combined_wrap] seam_blend=', seams[1].group,
                  'sections=', len(items), 'overlap_samples=', seam_samples,
                  'evaluated_union=', len(indices),
                  'merge_s=', f'{time()-merge_t0:.3f}', flush=True)
            if do_postblend_cut:
                if avatar_field_mode == 'canonical_world':
                    from app.sdf_stream_combined_wrap import apply_canonical_world_avatar_boolean
                    target_key = items[0]['target_key']  # validated SAME target
                    target_curve = next((c for c in avatar_handle.curves
                                         if self.encode_key(shape_name, c.name) == target_key), None)
                    if target_curve is None:
                        raise KeyError('Unknown canonical avatar curve ' + target_key)
                    sdf = apply_canonical_world_avatar_boolean(
                        indices, sdf, mc_grid, target_curve.core,
                        lambda data: self._inference_full_vals(
                            data, target_key, batch_size=batch_size,
                            slice_batches=True)['dist'],
                        clearance=clearance, chunk_size=batch_size)
                else:
                    from app.sdf_stream_combined_wrap import (
                        merge_sparse_avatar_field, apply_postblend_avatar_boolean)
                    avatar_indices, avatar_sdf = avatar_pieces[0]
                    for j in range(1, len(avatar_pieces)):
                        avatar_indices, avatar_sdf = merge_sparse_avatar_field(
                            avatar_indices, avatar_sdf,
                            avatar_pieces[j][0], avatar_pieces[j][1], tolerance=tolerance)
                    sdf = apply_postblend_avatar_boolean(
                        indices, sdf, avatar_indices, avatar_sdf, clearance=clearance)
                print('[sdf stream 0103] POSTBLEND_AVATAR_BOOLEAN applied'
                      ' mode=', avatar_field_mode,
                      ' clearance=', clearance, 'voxels=', len(indices), flush=True)
            # Match legacy final min-union semantics for a SINGLE completed
            # group: every valid group sample becomes a final valid sample.
            crop_t0 = time()
            full_n1 = int(mc_grid.reso) + 1
            bounds = NegativeVoxelBounds(full_n1, 0.0)
            for first in range(0, len(indices), batch_size):
                end = first + batch_size
                bounds.add(indices[first:end], sdf[first:end])
            lo, hi = bounds.bounds()
            grid_step = float(mc_grid.grid_config['step'])
            band = self._dcsdd_band(grid_step, cfg)
            pad = int(np.ceil(band / grid_step)) + 2
            starts, side = self._crop_cube_bounds(lo, hi, full_n1, pad)
            crop_grid = make_crop_grid(mc_grid, starts, side)
            written = 0
            for first in range(0, len(indices), batch_size):
                end = first + batch_size
                written += write_global_chunk_to_crop(
                    crop_grid, indices[first:end], sdf[first:end],
                    n1=full_n1, starts=starts)
            print('[dcsdd:crop] full=', f'{full_n1}^3',
                  'crop=', f'{side}^3', 'start=', starts.tolist(),
                  'pad=', pad, 'samples=', f'{side**3}/{full_n1**3}',
                  '(0046 combined wrap; precomposed)', flush=True)
            print('[sdf_stream_combined_wrap] negative=', bounds.count,
                  'crop_evaluated=', written,
                  'crop_s=', f'{time()-crop_t0:.3f}', flush=True)
            mesh_cfg = dict(cfg)
            mesh_cfg['dcsdd_crop_grid'] = False
            if hasattr(self, 'run_all_reconstructions'):
                mesh_cfg['dcsdd_output_pattern'] = f'combined_{{method}}_{out_name}.ply'
            extract_t0 = time()
            mesh = self.extract_surface_mesh(crop_grid, mesh_cfg, context='combined')
            if stream_plan is not None:
                # One Boolean-composed part, not an unstitched multi-part GLB.
                export_root_leaf_scene(
                    {stream_plan.part_names[0]: mesh}, output_folder,
                    out_name, stream_plan)
            if cfg.get('sdf_fused_exterior_0087', False):
                from pathlib import Path
                from app.sdf_fused_report_0087 import fused_surface_report
                target = Path(output_folder) / 'riggable_fused_sdf_exterior.ply'
                if len(mesh.faces) == 0:
                    raise RuntimeError('Empty streamed fused exterior mesh')
                mesh.export(target)
                report = fused_surface_report(mesh)
                report.update({
                    'mode': 'single_part_post_sdf_seam_and_optional_boolean',
                    'source_parts': ([stream_plan.part_names[0]]
                                     if stream_plan else [seams[1].group]),
                    'postblend_avatar_boolean': do_postblend_cut,
                    'udf_applied': False,
                    'fused_file': str(target),
                })
                (Path(output_folder) / 'riggable_fused_sdf_exterior_report.json').write_text(
                    json.dumps(report, indent=2), encoding='utf8')
                print('[sdf fused 0087] saved', target, flush=True)
            if 'dcsdd_output_pattern' not in mesh_cfg:
                outfile = op.join(output_folder, out_name + '.ply')
                mesh.export(outfile)
            print('[sdf_stream_combined_wrap timing] total_s=',
                  f'{time()-t0:.3f}', 'extract_s=',
                  f'{time()-extract_t0:.3f}', flush=True)

    def action_part_adapt(self, arg):
        output_folder = arg['output_folder']
        exp_name = arg['exp_name']
        mc_grid = arg['mc_grid']
        shape_name = arg['shape']

        # The adaptation YAML may be either:
        #
        #   1. Legacy list-only format:
        #        - target_key: ...
        #
        #   2. Top-level mapping format:
        #        surface_extraction: ...
        #        adaptations: [...]
        #
        # Accept the singular ``adaptation`` key too because some existing
        # experiment files use that spelling.
        raw_config = utils.load_yaml_file(arg['adapt_file'])

        extraction_config = dict(arg)
        if isinstance(raw_config, list):
            adaptation_items = raw_config
        elif isinstance(raw_config, dict):
            if 'surface_extraction' in raw_config:
                extraction_config['surface_extraction'] = raw_config[
                    'surface_extraction'
                ]
            if 'mesh_extractor' in raw_config:
                extraction_config['mesh_extractor'] = raw_config[
                    'mesh_extractor'
                ]

            # Also allow extraction/combination settings at YAML top level.
            for config_key, config_value in raw_config.items():
                key_text = str(config_key)
                if (
                    key_text.startswith('rfta_')
                    or key_text in {
                        'combine_adaptations',
                        'root_leaves',
                        'individual_support_aware_mc',
                        'export_individual_meshes',
                        'sdf_inference_batch_size',
                        'sdf_perf_timing',
                        'dcsdd_fast_bbox_marking',
                        'dcsdd_crop_grid',
                        'dcsdd_bounded_filtering',
                        'dcsdd_filter_batch_size',
                        'dcsdd_compact_staging',
                        'dcsdd_stream_inference',
                        'dcsdd_stream_crop_first',
                        'dcsdd_stream_replay_metadata',
                        'dcsdd_stream_replay_dir',
                        'dcsdd_stream_accepted_count',
                        'dcsdd_stream_one_pass',
                        'sdf_localize_after_gate',
                        'sdf_optimize_zero_angular_wrap',
                        'sdf_wrap_auto_safe_0093',
                        'sdf_postblend_avatar_boolean_0093',
                        'sdf_stream_export_sections_0093',
                        'sdf_stream_combined_wrap',
                        'sdf_stream_unified',
                        'sdf_puffer_sparse_groups',
                        'sdf_fused_exterior_0087',
                        'sdf_puffer_minimal_staging',
                        'sdf_snug_replay_0110',
                        'sdf_snug_replay_audit_0110',
                        'sdf_radius_only_0112',
                        'sdf_support_chunked_0113',
                        'sdf_support_chunk_size_0113',
                        'sdf_puffer_direct_predictions_0053',
                        'sdf_projection_workers_0054',
                        'sdf_projection_cache_0054',
                        'sdf_projection_profile_0054',
                        'sdf_projection_refine_fast_0055',
                        'sdf_projection_profile_split_0055',
                        'sdf_projection_leafsize_0056',
                        'sdf_projection_grid_0062',
                        'sdf_projection_grid_audit_0062',
                        'sdf_projection_grid_cell_ratio_0062',
                        'sdf_projection_bound_query_0062',
                        'sdf_localize_sphere_0058',
                        'sdf_localize_sphere_audit_0058',
                        'sdf_localize_reuse_0059',
                        'sdf_localize_reuse_audit_0059',
                        'sdf_localize_reuse_verified_0059',
                                'sdf_localize_profile_0060',
                                'sdf_vectorize_wrap_0061',
                                'sdf_vectorize_wrap_audit_0061',
                        'sdf_localize_sphere_verified_0058',
                        'sdf_prediction_scratch_dir_0056',
                        'sdf_prediction_zero_copy_write_0056',
                        'sdf_puffer_stop_after',
                        'sdf_localization_common',
                        'sdf_candidate_safe_prune_0094',
                                'sdf_candidate_safe_audit_0094',
                                'sdf_candidate_interval_prune',
                        'sdf_candidate_interval_audit',
                        'sdf_candidate_interval_pad',
                                'sdf_candidate_piecewise_0057',
                                'sdf_candidate_piecewise_bins_0057',
                                'sdf_candidate_piecewise_verified_0057',
                        'surface_extraction',
                        'mesh_extractor',
                    }
                ):
                    extraction_config[config_key] = config_value

            adaptation_items = raw_config.get(
                'adaptations',
                raw_config.get('adaptation', None),
            )
            if adaptation_items is None:
                raise ValueError(
                    "Adaptation YAML mapping must contain 'adaptations:' "
                    "(preferred) or 'adaptation:'."
                )
        else:
            raise TypeError(
                "Adaptation YAML must load as a list or mapping, got "
                f"{type(raw_config).__name__}."
            )

        if extraction_config.get('sdf_wrap_auto_safe_0093', True):
            # Eligibility remains per-adaptation (including rigid/wrap mixes),
            # never selected by garment or avatar identity. Each adaptation
            # can explicitly opt out by setting its own flag to false.
            extraction_config.setdefault('sdf_optimize_zero_angular_wrap', True)
        _postblend_spec = extraction_config.get('sdf_postblend_avatar_boolean_0093', False)
        _postblend_enabled = (_postblend_spec.get('enabled', False)
                              if isinstance(_postblend_spec, dict) else bool(_postblend_spec))
        if (_postblend_enabled
                and not extraction_config.get('sdf_stream_combined_wrap', False)):
            raise ValueError('0093 post-blend avatar Boolean currently requires '
                             'sdf_stream_combined_wrap: true on one safe wrap group; '
                             'combined direct group (rigid/wrap supported)')
        if (extraction_config.get('dcsdd_stream_crop_first', False)
                and not extraction_config.get('dcsdd_stream_inference', False)):
            raise ValueError('--dcsdd-stream-crop-first requires --dcsdd-stream-inference')
        if (extraction_config.get('dcsdd_stream_replay_metadata', False)
                and not extraction_config.get('dcsdd_stream_crop_first', False)):
            raise ValueError('--dcsdd-stream-replay-metadata requires --dcsdd-stream-crop-first')

        if not isinstance(adaptation_items, list):
            raise TypeError(
                "'adaptations'/'adaptation' must be a YAML list, got "
                f"{type(adaptation_items).__name__}."
            )

        # Expand every YAML entry into one concrete run per target key.
        # Existing files with a scalar ``target_key`` remain unchanged.
        # A shared configuration can now use:
        #
        #   target_keys:
        #     - shape|curve_a
        #     - shape|curve_b
        #
        # Duplicate target keys in separate YAML entries are intentionally
        # preserved: they are separate adaptations and must both execute.
        expanded_adaptation_items = []
        for yaml_index, item in enumerate(adaptation_items):
            if not isinstance(item, dict):
                raise TypeError(
                    f"adaptation entry {yaml_index} must be a mapping, got "
                    f"{type(item).__name__}."
                )

            if not bool(item.get('enabled', True)):
                print(f"[part_adapt] skipping disabled YAML entry {yaml_index}")
                continue

            target_spec = item.get('target_keys', item.get('target_key', None))
            if target_spec is None:
                raise KeyError(
                    f"adaptation entry {yaml_index} needs 'target_key' or "
                    "'target_keys'."
                )

            if isinstance(target_spec, str):
                target_keys = [target_spec]
            elif isinstance(target_spec, (list, tuple)):
                target_keys = list(target_spec)
            else:
                raise TypeError(
                    f"target_key(s) in adaptation entry {yaml_index} must be "
                    f"a string or list, got {type(target_spec).__name__}."
                )

            if len(target_keys) == 0:
                raise ValueError(
                    f"adaptation entry {yaml_index} has an empty target_keys list."
                )

            for target_index, target_key in enumerate(target_keys):
                expanded = dict(item)
                expanded.pop('target_keys', None)
                expanded['target_key'] = str(target_key)
                expanded['_yaml_index'] = int(yaml_index)
                expanded['_target_index'] = int(target_index)
                expanded_adaptation_items.append(expanded)

        adaptation_items = expanded_adaptation_items
        if len(adaptation_items) == 0:
            raise RuntimeError("No enabled adaptation entries were found.")
        # 0047: route validated independent rigid and combined wrap through
        # one replay/calibration evaluator.  Unsupported composition graphs
        # still use their existing code and are never silently changed.
        from app.sdf_stream_modes import configure_unified_sdf_stream
        _stream_method = extraction_config.get('surface_extraction', 'marching_cubes')
        if isinstance(_stream_method, dict):
            _stream_method = _stream_method.get('method', 'marching_cubes')
        extraction_config = configure_unified_sdf_stream(
            extraction_config, adaptation_items,
            extractor=self._normalize_surface_extraction_method(_stream_method))
        # 0042: SDF localization-after-gate is valid for direct wrap and rigid
        # adaptations, including combined meshes. It only changes when the
        # *avatar localizer* builds train-radius/model features; the cylinder
        # acceptance, wrap mapping, snug passes, blend groups and MC/DCSDD
        # extraction remain on their original paths.
        if extraction_config.get('dcsdd_stream_one_pass', False):
            if len(adaptation_items) != 1:
                raise ValueError('--dcsdd-stream-one-pass currently requires one independent rigid adaptation')
            if not (extraction_config.get('dcsdd_stream_inference', False)
                    and extraction_config.get('dcsdd_stream_crop_first', False)
                    and extraction_config.get('dcsdd_stream_replay_metadata', False)
                    and extraction_config.get('dcsdd_crop_grid', False)):
                raise ValueError('--dcsdd-stream-one-pass requires streaming, crop-first, replay metadata and crop-grid')
            if extraction_config.get('dcsdd_stream_accepted_count') is not None:
                raise ValueError('Cannot combine one-pass with an explicit accepted-count hint')
        if extraction_config.get('dcsdd_stream_accepted_count') is not None:
            if len(adaptation_items) != 1:
                raise ValueError('--dcsdd-stream-accepted-count requires exactly one enabled adaptation')
            if not (extraction_config.get('dcsdd_stream_inference', False)
                    and extraction_config.get('dcsdd_stream_crop_first', False)
                    and extraction_config.get('dcsdd_stream_replay_metadata', False)
                    and extraction_config.get('dcsdd_crop_grid', False)):
                raise ValueError('--dcsdd-stream-accepted-count requires streaming, '
                                 'crop-first, replay metadata and crop-grid')
            count_hint = extraction_config['dcsdd_stream_accepted_count']
            if isinstance(count_hint, bool) or not isinstance(count_hint, (int, np.integer)) or count_hint <= 0:
                raise ValueError('--dcsdd-stream-accepted-count must be a positive integer')

        extraction_spec = extraction_config.get(
            'surface_extraction',
            extraction_config.get('mesh_extractor', 'marching_cubes'),
        )
        if isinstance(extraction_spec, dict):
            requested_extractor = extraction_spec.get(
                'method',
                extraction_spec.get('backend', 'marching_cubes'),
            )
        else:
            requested_extractor = extraction_spec
        requested_extractor = self._normalize_surface_extraction_method(
            requested_extractor
        )
        combine_adaptations = bool(
            extraction_config.get("combine_adaptations", False)
        )
        # This mode deliberately produces multiple distinct mesh objects.
        # A single global min-union field cannot preserve leaf ownership at
        # leaf/leaf intersections, even with a root-vs-leaves blend graph.
        root_leaf_plan = build_root_leaf_plan(
            adaptation_items,
            extraction_config.get('root_leaves'),
        )
        # 0049: only replace dense grid staging; keep existing per-adaptation
        # filters, mapping, model inference, avatar cut and seam rules intact.
        puffer_sparse = bool(extraction_config.get('sdf_puffer_sparse_groups', False))
        fused_exterior_0087 = bool(extraction_config.get('sdf_fused_exterior_0087', False))
        if fused_exterior_0087 and not extraction_config.get('sdf_stream_combined_wrap', False):
            if not combine_adaptations:
                raise ValueError('0087 fused exterior requires combine_adaptations: true')
            if requested_extractor not in ('ours', 'marching_cubes'):
                raise ValueError('0087 fused exterior requires MC or DCSDD ours extraction')
            if root_leaf_plan is not None and root_leaf_plan.export_legacy_combined:
                raise ValueError('Use either 0087 fused exterior or export_legacy_combined, not both')
            from app.sdf_puffer_sparse_groups import merge_sparse_field_min
            if getattr(mc_grid, 'geometry_only', False):
                raise RuntimeError('0087 needs an allocated SDF accumulator; use patched test_dc.py')
            if not getattr(mc_grid, 'memmap_dir', None):
                raise ValueError('0087 requires --sdf-grid-memmap-dir to bound RAM use')
            print('[sdf fused 0087] enabled: scalar min-union of finished parts; '
                  'extra global disk-backed grid is required', flush=True)
        # 0052: explicitly partial benchmark mode: return immediately after
        # a requested number of COMPLETED adaptations. No root/leaf assembly
        # is exported, preventing a partial mesh being mistaken for final.
        puffer_stop_after = extraction_config.get('sdf_puffer_stop_after')
        if puffer_stop_after is not None:
            if (isinstance(puffer_stop_after, bool)
                    or not isinstance(puffer_stop_after, int)
                    or not (1 <= puffer_stop_after < len(adaptation_items))
                    or not puffer_sparse or root_leaf_plan is None):
                raise ValueError('0052 sdf_puffer_stop_after requires integer '
                                 '1..N-1 in sparse puffer root-leaves mode')
            print('[sdf_puffer_0052] PARTIAL BENCHMARK ONLY: stop_after=',
                  puffer_stop_after, 'of', len(adaptation_items),
                  'final_root_leaf_export=False', flush=True)
        if puffer_sparse:
            if (root_leaf_plan is None or not combine_adaptations
                    or root_leaf_plan.export_legacy_combined
                    or requested_extractor != 'ours'
                    or not hasattr(self, '_dcsdd_band')):
                raise ValueError('0049 sparse puffer groups require root_leaves, '
                                 'combine_adaptations, DCSDD ours, and no legacy union')
            from app.sdf_puffer_sparse_groups import SparseSDFGroup, crop_final_piece
            print('[sdf_puffer_0049] crop-first individual and group fields; '
                  'existing corrections preserved; no global leaf/leaf union', flush=True)

        if root_leaf_plan is not None:
            if not combine_adaptations:
                raise ValueError('root_leaves requires combine_adaptations: true')
            if requested_extractor not in ('marching_cubes', 'ours'):
                raise ValueError('root_leaves currently supports MC and DCSDD ours only')
            if requested_extractor == 'ours':
                methods = extraction_config.get('dcsdd_methods', ['ours'])
                if isinstance(methods, str):
                    methods = [m.strip() for m in methods.split(',')]
                if 'ours' not in methods:
                    raise ValueError('root_leaves DCSDD extraction requires --dcsdd-methods ours')
                extraction_config['dcsdd_crop_grid'] = True
                print('[root_leaves] extractor=ours group_by_group; '
                      'outputs are UNSTITCHED until attachment topology is implemented')
            print('[root_leaves] enabled parts=', list(root_leaf_plan.part_names),
                  'legacy_union=', root_leaf_plan.export_legacy_combined)
        print(
            "[part_adapt] adaptations=",
            len(adaptation_items),
            "surface_extraction=",
            requested_extractor,
            "combine_adaptations=",
            combine_adaptations,
        )

        data_root = arg['data_root']
        handle = self.load_shape_handle(data_root, shape_name, 'avatar')

        available_target_keys = {
            self.encode_key(shape_name, curve.name): curve
            for curve in handle.curves
        }
        missing_target_keys = sorted({
            item['target_key']
            for item in adaptation_items
            if item['target_key'] not in available_target_keys
        })
        if missing_target_keys:
            raise KeyError(
                "The following adaptation target_key values were not found: "
                f"{missing_target_keys}. Available targets: "
                f"{sorted(available_target_keys.keys())}"
            )

        out_name = f'{shape_name}_{exp_name}'
        os.makedirs(output_folder, exist_ok=True)
        deformation_0117 = None
        if shared_deformation_enabled(raw_config):
            deformation_0117 = SDFDeformationJournal(
                output_folder, adaptation_items,
                raw_config.get('blend_groups', {}) if isinstance(raw_config, dict) else {},
                mc_grid.reso)

        batch_size = int(extraction_config.get('sdf_inference_batch_size', 64**3))
        if batch_size <= 0:
            raise ValueError(
                f"sdf_inference_batch_size must be positive, got {batch_size}"
            )
        export_individual_meshes = bool(
            extraction_config.get('export_individual_meshes', True)
        )
        perf_timing = bool(extraction_config.get('sdf_perf_timing', True))
        part_adapt_t0 = time()
        print(
            "[part_adapt execution]",
            f"batch_size={batch_size}",
            f"export_individual_meshes={export_individual_meshes}",
            f"resolution={getattr(mc_grid, 'reso', 'unknown')}",
        )
        if extraction_config.get('sdf_stream_combined_wrap', False):
            # 0046 must branch BEFORE the legacy full-grid clear/initialization.
            # This path validates the actual cone YAML and refuses unsupported
            # combined/wrap features rather than changing their semantics.
            self._stream_combined_wrap_cone(
                arg, extraction_config, adaptation_items, raw_config,
                handle, output_folder, out_name, batch_size, deformation_0117)
            if deformation_0117 is not None:
                deformation_0117.finish(root_parts=root_leaf_plan is not None, fused=fused_exterior_0087)
            return
        # For independent per-item meshes, the full accumulator is unused.
        # Broad filtering uses only MCGrid geometry and separate marks.
        # An uninitialized, disk-backed accumulator need not be filled.
        # Root/leaves assemblies do not require a global SDF accumulator unless
        # the user also explicitly requests the old fused mesh.
        needs_global_union = (
            root_leaf_plan is None or root_leaf_plan.export_legacy_combined
            or fused_exterior_0087
        ) if combine_adaptations else False
        # 0114: optional durable corrected fields, with the same final crop and
        # scalar min union as 0087. Only the sparse root/leaf Ours path qualifies.
        journal_0114 = None
        if os.environ.get('SDF_CHECKPOINT_FUSION_0114', '0') == '1':
            if not (puffer_sparse and fused_exterior_0087 and root_leaf_plan is not None
                    and requested_extractor == 'ours' and combine_adaptations
                    and getattr(mc_grid, 'memmap_dir', None)
                    and not root_leaf_plan.export_legacy_combined
                    and not puffer_stop_after
                    and float(mc_grid.grid_config['level']) == 0.
                    and float(extraction_config.get('level', 0.)) == 0.):
                raise ValueError('0114 requires sparse root/leaf fused Ours, level=0, disk scratch, no partial benchmark')
            from app.sdf_checkpoint_0114 import FinishedFields
            journal_0114 = FinishedFields.create(output_folder, mc_grid, root_leaf_plan,
                                                 extraction_config, out_name,
                                                 deformation_manifest=(str(deformation_0117.run_manifest)
                                                                       if deformation_0117 is not None else None))
        if journal_0114 is None and needs_global_union and getattr(mc_grid, 'geometry_only', False):
            raise RuntimeError('Combined legacy SDF needs a non-geometry-only MCGrid')
        if journal_0114 is not None:
            print('[sdf_checkpoint_0114] skipping global accumulator initialization', flush=True)
        elif needs_global_union or (
            not getattr(mc_grid, '_deferred_initialization', False)
            and not getattr(mc_grid, 'geometry_only', False)
        ):
            mc_grid.clear_grid()
        else:
            print('[part_adapt] skipping unused full-grid initialization '
                  '(riggable root-leaves or independent outputs)')

        # Fit per blend_group before starting any expensive grid inference.
        # A group may reuse the same puffer source as another group without
        # sharing corrections, since each entry retains its own avatar target.
        seam_plan = build_seam_plan(
            adaptation_items,
            raw_config.get("blend_groups", {}) if isinstance(raw_config, dict) else {},
            self.curve_from_key,
        )
        # Some constructions (notably wrap-radius cone sections) must retain
        # their original adaptation/tilt exactly.  For those groups, blend the
        # already inferred SDFs only inside the explicit src overlap instead of
        # warping accessory query coordinates before inference.
        post_sdf_seam_plan = build_post_sdf_seam_plan(
            adaptation_items,
            raw_config.get("blend_groups", {}) if isinstance(raw_config, dict) else {},
        )

        # Only the finished logical parts are kept as meshes, not a dense SDF
        # per leaf. This preserves intra-tentacle seam optimization while
        # avoiding a global leaf/leaf Boolean fusion in the rigging output.
        rig_part_meshes = {} if root_leaf_plan is not None else None
        adapted_support_cache = {}
        # Combine incrementally. Do not retain a complete grid per adaptation:
        # one 512^3 value grid plus its occupancy mask can exceed 1 GiB.
        # mc_grid is already cleared above and is the ungrouped union accumulator.
        blend_groups = {}
        # Track how many members remain in each blend group. Once the last
        # member has been accumulated we can merge that group immediately into
        # the final grid and free its dense buffer instead of retaining every
        # group until the end of a high-resolution run.
        blend_group_remaining = {}
        if combine_adaptations:
            for planned_item in adaptation_items:
                planned_group = str(planned_item.get('blend_group', 'none'))
                if planned_group not in ('none', '', 'false'):
                    blend_group_remaining[planned_group] = (
                        blend_group_remaining.get(planned_group, 0) + 1
                    )

        for item_index, item in enumerate(adaptation_items):
            item_t0 = time()
            target_key = item['target_key']
            accessory_key = item['accessory_key']
            mode = item.get('mode', 'direct')
            run_name = str(
                item.get(
                    'name',
                    item.get('run_name', f'adaptation_{item_index:02d}'),
                )
            )
            print(
                f"[part_adapt {item_index + 1}/{len(adaptation_items)}]",
                f"name={run_name}",
                f"target={target_key}",
                f"accessory={accessory_key}",
                f"yaml_entry={item.get('_yaml_index')}",
                f"target_index={item.get('_target_index')}",
            )

            matched_target = False
            for curve in handle.curves:
                key = self.encode_key(shape_name, curve.name)
                if key != target_key:
                    continue
                matched_target = True
                print(
                    f"[part_adapt {item_index + 1}/{len(adaptation_items)}] "
                    f"matched {key}"
                )

                # filter_grid_adapt only needs the grid geometry/indexing;
                # it does not write SDF values into the supplied grid. Reuse the
                # final accumulator here instead of allocating and clearing a
                # complete temporary (N+1)^3 SDF grid for every adaptation.
                adapt_arg = {
                    'mode': mode,
                    'avatar_curve_handle': curve,
                    'device': self.device,
                    'infer_scale': 2.0,
                    'avatar_curve_idx': self.feat_dict[key],
                    'accessory_curve_idx': self.feat_dict[accessory_key],
                }
                adapt_arg.update(item)
                adapt_arg['sdf_localize_after_gate'] = bool(
                    extraction_config.get('sdf_localize_after_gate', False))
                # 0045: optional strict no-op elimination for wrap mapping with
                # angular follow == 0.0. The auto snug field only multiplies
                # the *angular* component, which is raised to exponent zero.
                # It therefore cannot affect SDF queries in this configuration.
                adapt_arg.setdefault(
                    'sdf_optimize_zero_angular_wrap',
                    bool(extraction_config.get('sdf_optimize_zero_angular_wrap', False)),
                )
                if adapt_arg.get('sdf_optimize_zero_angular_wrap', False):
                    from app.sdf_zero_angle_optimization import can_skip_inert_snug
                    if can_skip_inert_snug(adapt_arg):
                        adapt_arg['auto_avatar_snug_field'] = False
                        print('[sdf_zero_angular_wrap] name=', run_name,
                              'skip_inert_auto_snug=True',
                              'reason=multiplicative_snug_has_zero_angular_weight',
                              flush=True)
                if adapt_arg['sdf_localize_after_gate']:
                    print('[sdf_localize_0042]',
                          'name=', run_name, 'mode=', mode,
                          'wrap_radius=', bool(adapt_arg.get('wrap_radius', False)),
                          'rigid_radius=', bool(adapt_arg.get('rigid_radius', False)),
                          'combine_adaptations=', combine_adaptations,
                          flush=True)
                # Opt-in DCSDD broad-phase acceleration.  Only voxel marking
                # changes; no radius, interval, localization or SDF parameters.
                adapt_arg.setdefault(
                    'dcsdd_bounded_filtering',
                    bool(extraction_config.get('dcsdd_bounded_filtering', False)),
                )
                # 0050a: opt in *only* the correction-preserving staged wrap
                # body of a puffer sparse root/leaf run.  Other wrap paths and
                # the cone streaming callback retain their existing guards.
                adapt_arg['_sdf_puffer_bounded_wrap_staging'] = bool(
                    puffer_sparse and root_leaf_plan is not None
                    and combine_adaptations
                    and mode == 'direct'
                    and adapt_arg.get('wrap_radius', False)
                    and not adapt_arg.get('rigid_radius', False)
                    and adapt_arg.get('dcsdd_bounded_filtering', False)
                    and not extraction_config.get('dcsdd_stream_inference', False)
                )
                # 0091: YAML/global CLI defaults are NOT proof that every
                # adaptation can use bounded filtering. In particular, the
                # ordinary cone wrap path is not the cone callback stream.
                # Disable only the unsupported acceleration; keep geometry,
                # correction settings, and part ownership unchanged.
                if adapt_arg.get('dcsdd_bounded_filtering', False):
                    from app.sdf_bounded_eligibility_0091 import permitted_bounded_localization
                    allowed_bounded, bounded_reason = permitted_bounded_localization(
                        adapt_arg,
                        staged_wrap=adapt_arg['_sdf_puffer_bounded_wrap_staging'],
                    )
                    if not allowed_bounded:
                        adapt_arg['dcsdd_bounded_filtering'] = False
                        adapt_arg['_sdf_puffer_bounded_wrap_staging'] = False
                        print('[sdf bounded 0091] name=', run_name,
                              'enabled=False', 'reason=', bounded_reason,
                              'using_original_full_localization=True', flush=True)
                if adapt_arg['_sdf_puffer_bounded_wrap_staging']:
                    print('[sdf_puffer_0050a] name=', run_name,
                          'bounded_wrap_staging=True',
                          'preserve_avatar_fields=True', flush=True)
                # 0051: explicit puffer-only model-input staging. Enable for
                # the measured 512 case; correctness tests compare against
                # 0050a's full-stage data without changing SDF computations.
                adapt_arg['_sdf_puffer_minimal_staging'] = bool(
                    extraction_config.get('sdf_puffer_minimal_staging', False)
                    and puffer_sparse and root_leaf_plan is not None
                    and combine_adaptations and mode == 'direct'
                    and adapt_arg.get('dcsdd_bounded_filtering', False)
                    and (bool(adapt_arg.get('rigid_radius', False))
                         != bool(adapt_arg.get('wrap_radius', False)))
                    and not extraction_config.get('dcsdd_stream_inference', False)
                )
                if adapt_arg['_sdf_puffer_minimal_staging']:
                    print('[sdf_puffer_0051] name=', run_name,
                          'minimal_correction_staging=True',
                          'sdf_formulas_unchanged=True', flush=True)
                # 0053: infer in each accepted bounded localization chunk.
                # Preserve original whole-section global support-quantile clamps.
                direct_0053 = bool(
                    extraction_config.get('sdf_puffer_direct_predictions_0053', False)
                    and puffer_sparse and root_leaf_plan is not None
                    and combine_adaptations and mode == 'direct'
                    and adapt_arg.get('dcsdd_bounded_filtering', False)
                    and (bool(adapt_arg.get('rigid_radius', False))
                         != bool(adapt_arg.get('wrap_radius', False)))
                    and not extraction_config.get('dcsdd_stream_inference', False)
                )
                if extraction_config.get('sdf_puffer_direct_predictions_0053', False) and not direct_0053:
                    raise ValueError('0053 requires bounded mixed-puffer root-leaf direct adaptations')
                if direct_0053 and adapt_arg.get('auto_avatar_snug_field', False):
                    raise ValueError('0053 direct predictions do not support automatic snug; use 0051/0110 staging')
                adapt_arg['_sdf_puffer_direct_predictions_0053'] = direct_0053
                for flag in ('sdf_snug_replay_0110', 'sdf_snug_replay_audit_0110'):
                    adapt_arg.setdefault(flag, bool(extraction_config.get(flag, False)))
                adapt_arg.setdefault(
                    'dcsdd_filter_batch_size',
                    int(extraction_config.get('dcsdd_filter_batch_size', 262144)),
                )
                adapt_arg.setdefault(
                    'dcsdd_fast_bbox_marking',
                    bool(extraction_config.get('dcsdd_fast_bbox_marking', False)),
                )
                # 0054a: forward projection controls to each puffer adaptation.
                # Loading them into extraction_config alone does not activate
                # caching/workers in localize_samples_adapt.
                for roi_key in ('sdf_localization_common',
                                'sdf_candidate_safe_prune_0094',
                                'sdf_candidate_safe_audit_0094',
                                'sdf_candidate_interval_prune',
                                'sdf_candidate_interval_audit',
                                'sdf_candidate_interval_pad',
                                'sdf_candidate_piecewise_0057',
                                'sdf_candidate_piecewise_bins_0057',
                                'sdf_candidate_piecewise_verified_0057',
                                'sdf_projection_workers_0054',
                                'sdf_projection_cache_0054',
                                'sdf_projection_profile_0054',
                                'sdf_projection_refine_fast_0055',
                                'sdf_projection_profile_split_0055',
                                'sdf_projection_leafsize_0056',
                                'sdf_projection_grid_0062',
                                'sdf_projection_grid_audit_0062',
                                'sdf_projection_grid_cell_ratio_0062',
                                'sdf_projection_bound_query_0062',
                        'sdf_localize_sphere_0058',
                        'sdf_localize_sphere_audit_0058',
                        'sdf_localize_reuse_0059',
                        'sdf_localize_reuse_audit_0059',
                        'sdf_localize_reuse_verified_0059',
                                'sdf_localize_profile_0060',
                                'sdf_vectorize_wrap_0061',
                                'sdf_vectorize_wrap_audit_0061',
                        'sdf_localize_sphere_verified_0058',
                                'sdf_prediction_scratch_dir_0056',
                                'sdf_prediction_zero_copy_write_0056'):
                    if roi_key in extraction_config and roi_key not in adapt_arg:
                        adapt_arg[roi_key] = extraction_config[roi_key]
                stream_requested = bool(extraction_config.get('dcsdd_stream_inference', False))
                compact_requested = bool(extraction_config.get('dcsdd_compact_staging', False))
                # Only independent pieces with standard model input can drop
                # unused avatar fields. Others retain the 0034 staging path.
                compact_reasons = []
                if not adapt_arg.get('dcsdd_bounded_filtering', False):
                    compact_reasons.append('requires bounded filtering')
                if combine_adaptations:
                    compact_reasons.append('combined adaptations')
                if item_index in seam_plan:
                    compact_reasons.append('seam query warp')
                if mode != 'direct' or not adapt_arg.get('rigid_radius', False) or adapt_arg.get('wrap_radius', False):
                    compact_reasons.append('non-rigid direct mode')
                for flag in ('use_tiled_detail', 'auto_avatar_snug_field', 'cut_avatar',
                             'detail_avatar_gate', 'final_carve', 'use_soft_snug',
                             'use_hard_avatar_clamp', 'use_adapt_control_field',
                             'use_adapt_train_radius'):
                    if adapt_arg.get(flag, False):
                        compact_reasons.append(flag)
                if str(adapt_arg.get('accessory_offset_mode', 'none')).lower() != 'none':
                    compact_reasons.append('offset mode')
                if str(adapt_arg.get('snug_mode', 'multiplicative')).lower() == 'additive':
                    compact_reasons.append('additive snug')
                if stream_requested:
                    stream_reasons = list(compact_reasons)
                    if not export_individual_meshes:
                        stream_reasons.append('requires export_individual_meshes')
                    if not getattr(mc_grid, 'memmap_dir', None):
                        stream_reasons.append('requires memmap directory')
                    if adapt_arg.get('use_adaptive_shell_thinning', False):
                        stream_reasons.append('adaptive shell thinning')
                    if float(adapt_arg.get('accessory_offset', 0.0)) != 0.0:
                        stream_reasons.append('nonzero accessory_offset')
                    if adapt_arg.get('avatar_snug_scale_field') is not None:
                        stream_reasons.append('avatar_snug_scale_field')
                    if extraction_config.get('dcsdd_stream_replay_metadata', False) and not adapt_arg.get('use_accessory_support_clamp', False):
                        stream_reasons.append('replay metadata requires support clamp')
                    if extraction_config.get('dcsdd_stream_crop_first', False):
                        if not extraction_config.get('dcsdd_crop_grid', False):
                            stream_reasons.append('crop-first requires --dcsdd-crop-grid')
                        if str(requested_extractor).lower() != 'ours':
                            stream_reasons.append('crop-first supports only DCSDD ours')
                    if stream_reasons:
                        raise ValueError('0036/0037 streaming supports only independent rigid boots: '
                                         + ', '.join(stream_reasons))
                adapt_arg['dcsdd_compact_staging'] = compact_requested and not compact_reasons
                # 0112: only SDF paths that consume model inputs, not accessory
                # world geometry. Includes guarded independent rigid streaming.
                adapt_arg['_sdf_radius_only_0112'] = bool(
                    adapt_arg.get('sdf_radius_only_0112',
                                  extraction_config.get('sdf_radius_only_0112', True))
                    and (adapt_arg['_sdf_puffer_minimal_staging'] or direct_0053
                         or adapt_arg['dcsdd_compact_staging'] or stream_requested)
                    and not adapt_arg.get('use_adapt_control_field', False))
                if adapt_arg['_sdf_radius_only_0112']:
                    print('[sdf_radius_only_0112] name=', run_name,
                          'enabled=True accessory_points_frames=False', flush=True)
                if compact_requested:
                    print('[part_adapt compact staging]',
                          'enabled=', adapt_arg['dcsdd_compact_staging'],
                          'reason=', ', '.join(compact_reasons) if compact_reasons else 'independent rigid boot')

                if mode == 'direct':
                    accessory_curve_handle = self.curve_from_key(accessory_key)
                    root_scale = self.compute_root_assembly_scale(
                        avatar_curve_handle=curve,
                        accessory_curve_handle=accessory_curve_handle,
                        src_0=float(adapt_arg["src_0"]),
                        src_1=float(adapt_arg["src_1"]),
                        tgt_0=float(adapt_arg["tgt_0"]),
                        tgt_1=float(adapt_arg["tgt_1"]),
                    )
                    adapt_arg['accessory_curve_handle'] = accessory_curve_handle

                    if stream_requested:
                        if deformation_0117 is not None:
                            deformation_0117.record(item_index, item, adapt_arg, ())
                        self._stream_individual_rigid_boot(
                            curve, mc_grid, adapt_arg, accessory_key,
                            extraction_config, item_index, mode, batch_size,
                            output_folder)
                        break

                    filter_t0 = time()
                    projection_profile_start_0055 = (
                        getattr(curve.core, '_projection_knn_seconds_0055', 0.0),
                        getattr(curve.core, '_projection_refine_seconds_0055', 0.0),
                    )
                    projection_profile_start_0054 = (
                        getattr(curve.core, '_projection_profile_seconds_0054', 0.0),
                        getattr(curve.core, '_projection_profile_calls_0054', 0))
                    direct_record_0053 = None
                    prediction_stream_0053 = None
                    if direct_0053:
                        from app.sdf_puffer_prediction_stream_0053 import PredictionStream0053
                        prediction_stream_0053 = PredictionStream0053(
                            self, accessory_key, key, adapt_arg,
                            seam_plan.get(item_index),
                            getattr(mc_grid, 'memmap_dir', None), batch_size)
                        adapt_arg['_dcsdd_stream_callback'] = prediction_stream_0053.push
                        try:
                            n_candidates, n_accepted, _ = curve.filter_grid_adapt(
                                mc_grid, adapt_arg)
                            direct_record_0053 = prediction_stream_0053.finish()
                            if len(direct_record_0053['index']) != n_accepted:
                                raise RuntimeError('0053 stream accepted-count mismatch')
                        except BaseException:
                            prediction_stream_0053.cleanup()
                            raise
                        finally:
                            adapt_arg.pop('_dcsdd_stream_callback', None)
                        kidx = direct_record_0053['index']
                        accessory_data = {
                            'coords': direct_record_0053['acc_coords'],
                            'samples_local': direct_record_0053['acc_local']}
                        avatar_data = {
                            'coords': direct_record_0053['av_coords'],
                            'angles': direct_record_0053['av_angles']}
                        inside = None
                    else:
                        accessory_data, avatar_data, kidx, inside = curve.filter_grid_adapt(
                            mc_grid, adapt_arg)
                    filter_elapsed = time() - filter_t0
                    if adapt_arg.get('sdf_projection_profile_split_0055', False):
                        print('[sdf_projection_0055] name=', run_name,
                              'fast_refine=', bool(adapt_arg.get('sdf_projection_refine_fast_0055', False)),
                              'knn_s=', f"{getattr(curve.core, '_projection_knn_seconds_0055', 0.0) - projection_profile_start_0055[0]:.3f}",
                              'refine_s=', f"{getattr(curve.core, '_projection_refine_seconds_0055', 0.0) - projection_profile_start_0055[1]:.3f}",
                              flush=True)
                    if adapt_arg.get('sdf_projection_profile_0054', False):
                        print('[sdf_projection_0054] name=', run_name,
                              'workers=', adapt_arg.get('sdf_projection_workers_0054', 1),
                              'cached_tree=', bool(adapt_arg.get('sdf_projection_cache_0054', False)),
                              'leafsize_0056=', int(adapt_arg.get('sdf_projection_leafsize_0056', 10)),
                              'projection_s=', f"{getattr(curve.core, '_projection_profile_seconds_0054', 0.0) - projection_profile_start_0054[0]:.3f}",
                              'projection_calls=', getattr(curve.core, '_projection_profile_calls_0054', 0) - projection_profile_start_0054[1],
                              'filter_s=', f'{filter_elapsed:.3f}', flush=True)

                    if adapt_arg.get('sdf_projection_grid_0062', False):
                        print('[sdf_projection_grid_0062] name=', run_name,
                              'candidates=', getattr(curve.core, '_projection_grid_considered_0062', 0),
                              'knn_queried=', getattr(curve.core, '_projection_grid_queried_0062', 0),
                              'prequery_skipped=', (getattr(curve.core, '_projection_grid_considered_0062', 0)
                                                   - getattr(curve.core, '_projection_grid_queried_0062', 0)),
                              'grid_cells=', getattr(curve.core, '_projection_grid_cells_0062', 0),
                              'grid_build_s=', f"{getattr(curve.core, '_projection_grid_build_seconds_0062', 0.):.3f}",
                              'grid_filter_s=', f"{getattr(curve.core, '_projection_grid_filter_seconds_0062', 0.):.3f}",
                              'grid_fallbacks=', getattr(curve.core, '_projection_grid_fallbacks_0062', 0),
                              'bounded_query=', bool(adapt_arg.get('sdf_projection_bound_query_0062', False)),
                              'audited_rows=', getattr(curve.core, '_projection_grid_audited_rows_0062', 0),
                              flush=True)

                    cache_key = item.get("cache_as", accessory_key)

                    # IMPORTANT:
                    # For direct mode, store the actual support used by inference.
                    # The cache block below is commented out. Do not retain an
                    # otherwise-unused alias to the full first-pass coordinates;
                    # at 2048 this can keep a multi-GB staging array alive.
                    #acc_intpl = accessory_curve_handle.core.interpolate(acc_coords)
                    #adapted_support_cache[cache_key] = {
                    #    "coords": acc_coords.copy(),
                    #    "points": accessory_data["runtime_points"].copy(),
                    #    "frame": accessory_data["runtime_frame"].copy(),
                    #    "radius": accessory_data["radius"].copy(),
                    #    "x_radius": accessory_data["x_radius"].copy(),
                    #    "assembly_scale": root_scale,
                    #    #"x_radius": accessory_curve_handle.core.calc_x_radius(acc_coords).copy(),
                    #}
                    #adapted_support_cache[cache_key]["assembly_scale"] = root_scale

                else:
                    raise ValueError(f"Unknown adapt mode: {mode}")

                #acc_vals, acc_vals_base = self._inference_vals(
                #    accessory_data, accessory_key, batch_size=batch_size
                #)
                # ------------------------------------------------------------
                # Optional two-pass implicit snug-wrap correction.
                #
                # Pass 1:
                #   normal adapted accessory + avatar SDF
                #   measure local gap on near-accessory-surface points
                #
                # Pass 2:
                #   rerun filter_grid_adapt with avatar_snug_scale_field
                # ------------------------------------------------------------
                if bool(adapt_arg.get("auto_avatar_snug_field", False)) and mode == "direct":
                    if not adapt_arg.get("wrap_radius", False):
                        print(
                            "[snug_field] auto_avatar_snug_field requested, "
                            "but wrap_radius is false. Skipping snug field."
                        )
                    else:
                        # First-pass accessory SDF
                        acc_out0 = self._inference_full_vals(
                            accessory_data,
                            accessory_key,
                            batch_size=batch_size,
                            slice_batches=bool(adapt_arg.get('_sdf_puffer_minimal_staging', False)),
                        )
                        # Debug: first-pass base BEFORE snug rerun
#                        pre_snug_base_grid = utils.create_grid_like(mc_grid)
#                        pre_snug_base_grid.clear_grid()
#                        pre_snug_base_grid.update_grid(
#                            acc_out0["dist_base"],
#                            kidx,
#                            mark=True,
#                            mode="overwrite",
#                        )
#
#                        mesh_pre_snug_base = pre_snug_base_grid.extract_mesh()
#                        if len(mesh_pre_snug_base.faces) > 0:
#                            parts = mesh_pre_snug_base.split(only_watertight=False)
#                            if len(parts) > 0:
#                                mesh_pre_snug_base = max(parts, key=lambda m: len(m.faces))
#                            mesh_pre_snug_base.export(
#                                op.join(
#                                    output_folder,
#                                    f"{cc}_{mode}_PRE_SNUG_base_{accessory_key.replace('|','_')}.ply"
#                                )
#                            )

                        # First-pass avatar SDF on same samples/order
                        avatar_out0 = self._inference_full_vals(
                            avatar_data,
                            key,
                            batch_size=batch_size,
                            slice_batches=bool(adapt_arg.get('_sdf_puffer_minimal_staging', False)),
                        )

                        snug_field = self.build_avatar_snug_scale_field(
                            acc_sdf=acc_out0['dist_base'],
                            avatar_sdf=avatar_out0['dist'],
                            avatar_coords=avatar_data["coords"],
                            avatar_theta=avatar_data["angles"],
                            n_s=int(adapt_arg.get("snug_field_n_s", 48)),
                            n_theta=int(adapt_arg.get("snug_field_n_theta", 64)),
                            surface_band=float(adapt_arg.get("snug_surface_band", 0.015)),
                            target_gap=float(adapt_arg.get("snug_target_gap", 0.001)),
                            gain=float(adapt_arg.get("snug_gain", 12.0)),
                            min_scale=float(adapt_arg.get("snug_min_scale", 0.85)),
                            max_scale=float(adapt_arg.get("snug_max_scale", 1.15)),
                            min_count=int(adapt_arg.get("snug_min_count", 5)),
                            smooth_s=float(adapt_arg.get("snug_smooth_s", 2.0)),
                            smooth_theta=float(adapt_arg.get("snug_smooth_theta", 1.0)),
                            delta_in_max=adapt_arg.get("snug_delta_in_max", None),
                            delta_out_max=adapt_arg.get("snug_delta_out_max", None),
                            debug=bool(adapt_arg.get("snug_debug", True)),
                        )
                        # These two whole-section inference outputs are no
                        # longer needed. Free them BEFORE the expensive second
                        # filter_grid_adapt call, preserving the snug result.
                        del acc_out0, avatar_out0

                        if snug_field is not None:
                            # Explicit opt-in hand-off to UDF/NSDUDF. When the
                            # key is absent, the existing SDF path is unchanged.
                            shared_snug_spec = adapt_arg.get(
                                "shared_snug_field", None
                            )
                            if shared_snug_spec:
                                shared_snug_path = resolve_shared_snug_field_path(
                                    str(shared_snug_spec),
                                    root_path=arg.get("root_path", os.getcwd()),
                                    output_folder=output_folder,
                                    item_index=item_index,
                                    mode=mode,
                                    target_key=key,
                                    accessory_key=accessory_key,
                                )
                                saved_field = save_shared_snug_field(
                                    shared_snug_path, snug_field
                                )
                                print(
                                    "[shared snug save]",
                                    shared_snug_path,
                                    snug_field_stats(saved_field),
                                )

                            # NOTE: previous code had a typo here
                            # ("avatar_snu g_scale_field" with a stray space)
                            # which meant the snug field was never read by
                            # PWLA_curve_handle. Fixed.
                            adapt_arg["avatar_snug_scale_field"] = snug_field

                            # Rerun direct adaptation with the correction field.
                            # Reuse mc_grid as the geometry/indexing source; this
                            # call does not mutate its SDF accumulator.
                            if '_snug_replay_batches_0110' in adapt_arg:
                                accessory_data, avatar_data, kidx, inside = curve.replay_snug_localization_0110(
                                    mc_grid, adapt_arg, accessory_data, avatar_data, kidx, inside)
                            else:
                                accessory_data, avatar_data, kidx, inside = curve.filter_grid_adapt(
                                    mc_grid, adapt_arg)

                            # If this direct accessory is cached for dependent children,
                            # refresh the cached support to match the corrected pass.
#                            cache_key = item.get("cache_as", accessory_key)
#                            if cache_key in adapted_support_cache:
#                                acc_coords = accessory_data["coords"]
#                                adapted_support_cache[cache_key] = {
#                                    "coords": acc_coords.copy(),
#                                    "points": accessory_data["runtime_points"].copy(),
#                                    "frame": accessory_data["runtime_frame"].copy(),
#                                    "radius": accessory_data["radius"].copy(),
#                                    "x_radius": accessory_data["x_radius"].copy(),
#                                    "assembly_scale": root_scale,
#                                }


                # Save the actual field used by the corrected pass and the exact
                # seam coefficients (0053 applies these in its callback).
                if deformation_0117 is not None:
                    deformation_0117.record(item_index, item, adapt_arg,
                                            seam_plan.get(item_index, ()))
                # Warp the accessory's normalized radial inference queries,
                # not the output SDF or grid. Do this after any snug-field rerun.
                if item_index in seam_plan and not direct_0053:
                    accessory_data = warp_accessory_queries(
                        accessory_data, avatar_data, seam_plan[item_index], adapt_arg
                    )

                use_tiled_detail = bool(adapt_arg.get("use_tiled_detail", False))

                if direct_record_0053 is not None:
                    acc_out = {name: direct_record_0053['acc_' + name]
                               for name in ('dist', 'dist_base', 'dist_detail')}
                elif use_tiled_detail:
                    accessory_data = self.add_tiled_detail_coords_for_adapt(
                        accessory_data,
                        adapt_arg,
                    )
                    acc_out = self._inference_full_vals(
                        accessory_data,
                        accessory_key,
                        batch_size=batch_size,
                        transform="stretch",
                    )
                else:
                    acc_out = self._inference_full_vals(
                        accessory_data,
                        accessory_key,
                        batch_size=batch_size,
                        slice_batches=bool(adapt_arg.get('dcsdd_compact_staging', False)
                                           or adapt_arg.get('_sdf_puffer_minimal_staging', False)),
                    )

                acc_vals = acc_out["dist"]
                acc_vals_base = acc_out["dist_base"]
                acc_vals_detail = acc_out["dist_detail"]

                if bool(adapt_arg.get("use_accessory_support_clamp", False)):
                    support_chunk_0113 = (int(adapt_arg.get(
                        'sdf_support_chunk_size_0113', extraction_config.get(
                            'sdf_support_chunk_size_0113', 262144)))
                        if adapt_arg.get('sdf_support_chunked_0113',
                                         extraction_config.get('sdf_support_chunked_0113', True))
                        else None)
                    acc_vals, valid_support = self.clamp_pred_sdf_by_support(
                        acc_vals,
                        accessory_data,
                        positive_value=float(adapt_arg.get("support_positive_value", 1.0)),
                        w_limit=float(adapt_arg.get("support_w_limit", 999.0)),
                        rho_limit=float(adapt_arg.get("support_rho_limit", 1.35)),
                        end_margin=float(adapt_arg.get("support_end_margin", 0.0)),
                        verbose=bool(adapt_arg.get("support_clamp_verbose", True)),
                        name=accessory_key,
                        chunk_size=support_chunk_0113,
                    )

                    acc_vals_base, _ = self.clamp_pred_sdf_by_support(
                        acc_vals_base,
                        accessory_data,
                        positive_value=float(adapt_arg.get("support_positive_value", 1.0)),
                        w_limit=float(adapt_arg.get("support_w_limit", 999.0)),
                        rho_limit=float(adapt_arg.get("support_rho_limit", 1.35)),
                        end_margin=float(adapt_arg.get("support_end_margin", 0.0)),
                        verbose=False,
                        name=accessory_key + "_base",
                        chunk_size=support_chunk_0113,
                    )

                    if acc_vals_detail is not None:
                        acc_vals_detail = np.where(valid_support, acc_vals_detail, 0.0)
                    # The mask has served every consumer; do not retain it
                    # throughout the remaining stages of this adaptation.
                    del valid_support


                if acc_vals_detail is None:
                    raise ValueError(
                        "model.inference_full did not return sdf_detail. "
                        "Need sdf_detail for base-snug + detail reconstruction."
                    )


#                acc_vals, valid_support = self.clamp_pred_sdf_by_support(
#                    acc_vals,
#                    accessory_data,
#                    positive_value=1.0,
#                    w_limit=item.get("support_w_limit", arg.get("support_w_limit", 1.2)),
#                    rho_limit=item.get("support_rho_limit", arg.get("support_rho_limit", 1.3)),
#                    end_margin=item.get("support_end_margin", arg.get("support_end_margin", 0.0)),
#                    verbose=item.get("support_clamp_verbose", arg.get("support_clamp_verbose", True)),
#                    name=accessory_key,
#                )

                # Keep the inferred values sparse (kidx + arrays) until an
                # individual mesh is explicitly requested. Dense per-item grids
                # are unnecessary for fitting, carving, or group accumulation.

                # Collision/snug operations happen on BASE only.
                vals_base_fit = acc_vals_base.copy()
                vals_final = acc_vals.copy()

                # Optional avatar SDF for local offset / cut.
                offset_mode = str(adapt_arg.get("accessory_offset_mode", "none")).lower()
                wants_local_offset = offset_mode in ["local", "both"]
                cut_avatar = bool(adapt_arg.get("cut_avatar", False))
                print("curt avatar = ", cut_avatar)

                # New flags also need the avatar SDF on the same active samples.
                wants_detail_avatar_gate = bool(
                    adapt_arg.get("detail_avatar_gate", False)
                )
                wants_final_carve = bool(adapt_arg.get("final_carve", False))
                wants_additive_snug = (
                    str(adapt_arg.get("snug_mode", "multiplicative")).lower()
                    == "additive"
                )

                avatar_sdf_for_offset = None
                avatar_out = None

                if (
                    wants_local_offset
                    or cut_avatar
                    or wants_detail_avatar_gate
                    or wants_final_carve
                    or wants_additive_snug
                ) and (avatar_data is not None):
                    if direct_record_0053 is not None:
                        if 'av_dist' not in direct_record_0053:
                            raise RuntimeError('0053 missing avatar prediction for cutting')
                        avatar_out = {'dist': direct_record_0053['av_dist']}
                    else:
                        avatar_out = self._inference_full_vals(
                            avatar_data,
                            key,
                            batch_size=batch_size,
                            slice_batches=bool(adapt_arg.get('_sdf_puffer_minimal_staging', False)),
                        )

                    # Use avatar FINAL as obstacle.
                    avatar_sdf_for_offset = avatar_out["dist"]

                    if avatar_sdf_for_offset.shape[0] != vals_base_fit.shape[0]:
                        raise ValueError(
                            f"avatar_sdf and accessory sdf length mismatch: "
                            f"avatar={avatar_sdf_for_offset.shape[0]}, "
                            f"accessory={vals_base_fit.shape[0]}"
                        )

                # Apply local soft snug / hard clamp to BASE only.
                vals_base_fit = self.apply_accessory_avatar_offset(
                    vals_base_fit,
                    adapt_arg,
                    avatar_sdf=avatar_sdf_for_offset,
                )
                vals_base_fit = self.apply_adaptive_shell_thinning(
                    vals_base_fit,
                    adapt_arg,
                    avatar_sdf=avatar_sdf_for_offset,
                )


                # Boolean difference, but apply to BASE only:
                # accessory_base \ avatar = max(sdf_accessory_base, -sdf_avatar)
                if cut_avatar and avatar_sdf_for_offset is not None:
                    print("cut_avatar")
                    avatar_clearance = float(adapt_arg.get("avatar_clearance", 0.0))
                    avatar_vals_inflated = avatar_sdf_for_offset - avatar_clearance

                    avatar_cut_field = -avatar_vals_inflated

                    # Preserve ownership for the detail gate: detail stays off
                    # where the avatar Boolean operand owns the carved cavity.
                    detail_boot_owned_mask = vals_base_fit >= avatar_cut_field
                    vals_base_fit = np.maximum(vals_base_fit, avatar_cut_field)

                # ------------------------------------------------------------
                # Recompute detail gate from the corrected/snugged base.
                #
                # Standard form:
                #   final = base_snug + gate(base_snug) * sdf_detail
                #
                # NEW (optional) avatar-proximity gate on the detail term:
                # Even if base is correctly carved, the signed detail term
                # can drag the iso-surface back inside the avatar.
                # We multiply the detail amplitude by a smoothstep that is
                # 0 inside the avatar clearance band and 1 outside.
                # Off by default (preserves legacy behavior); enable with
                # detail_avatar_gate: true in YAML.
                # ------------------------------------------------------------
                sigma_detail = float(self.model.detail_model.sigma)
                gate_detail_snug = np.exp(
                    -(vals_base_fit * vals_base_fit)
                    / (2.0 * sigma_detail * sigma_detail + 1e-12)
                )

                detail_amp = acc_vals_detail.copy()

                # The hard avatar Boolean already created the intended cavity
                # in vals_base_fit. Do not let the learned accessory detail
                # residual alter samples where the avatar operand owns that
                # Boolean result. Detail remains active on boot-owned regions.
                if cut_avatar and avatar_sdf_for_offset is not None:
                    detail_amp = np.where(
                        detail_boot_owned_mask, detail_amp, 0.0
                    )

                use_detail_avatar_gate = bool(
                    adapt_arg.get("detail_avatar_gate", False)
                )
                if use_detail_avatar_gate and avatar_sdf_for_offset is not None:
                    detail_clearance = float(
                        adapt_arg.get("detail_clearance", 0.0005)
                    )
                    detail_band = float(
                        adapt_arg.get("detail_band", 0.004)
                    )
                    x = (avatar_sdf_for_offset - detail_clearance) / (
                        detail_band + 1e-12
                    )
                    x = np.clip(x, 0.0, 1.0)
                    gate_avatar = x * x * (3.0 - 2.0 * x)  # smoothstep01
                    detail_amp = detail_amp * gate_avatar

                    if bool(adapt_arg.get("snug_debug", False)):
                        print(
                            "[detail_avatar_gate]",
                            "clearance=", detail_clearance,
                            "band=", detail_band,
                            "gate min/mean/max=",
                            float(np.min(gate_avatar)),
                            float(np.mean(gate_avatar)),
                            float(np.max(gate_avatar)),
                        )

                vals_final = vals_base_fit + gate_detail_snug * detail_amp

                # ------------------------------------------------------------
                # Additive snug delta: applied to the FINAL SDF.
                #
                # Active when:
                #   adapt_arg["snug_mode"] == "additive"
                #   adapt_arg["avatar_snug_scale_field"] has "delta"
                #
                # Two-sided, local in (s, theta). Does NOT inflate the wrap.
                # ------------------------------------------------------------
                snug_mode = str(adapt_arg.get("snug_mode", "multiplicative")).lower()
                snug_field_obj = adapt_arg.get("avatar_snug_scale_field", None)
                if (
                    snug_mode == "additive"
                    and snug_field_obj is not None
                    and "delta" in snug_field_obj
                    and avatar_data is not None
                ):
                    avatar_curve = adapt_arg.get("avatar_curve_handle", None)
                    if avatar_curve is not None:
                        # avatar_curve is the wrapped Curve; helpers live on .core
                        avatar_curve_core = getattr(avatar_curve, "core", avatar_curve)
                        delta_per_sample = avatar_curve_core.interpolate_snug_delta_field(
                            snug_field_obj,
                            avatar_data["coords"],
                            avatar_data["angles"],
                        )
                        # convention: positive delta -> push outward
                        # vals_final - delta moves the iso-surface outward
                        # along the accessory normal by ~delta.
                        vals_final = vals_final - delta_per_sample

                        if bool(adapt_arg.get("snug_debug", False)):
                            print(
                                "[snug_additive_apply]",
                                "delta_per_sample min/mean/max=",
                                float(np.min(delta_per_sample)),
                                float(np.mean(delta_per_sample)),
                                float(np.max(delta_per_sample)),
                            )

                # ------------------------------------------------------------
                # Final-SDF carve with optional curvature-aware clearance.
                #
                # Hard guarantee: vals_final >= clearance(x) - avatar_sdf(x)
                # so the accessory iso-surface is at least clearance(x) away
                # from the avatar surface everywhere.
                #
                # clearance(x) = c0 + k_bulge * bulge_proxy(x)
                # bulge_proxy is computed from avatar_sdf either as
                #   "grad_deficit": clip(1 - |grad(avatar_sdf)|, 0, 1)
                #     positive on convex bulges where the SDF gradient is
                #     not unit (the network deviates most there), or
                #   "neg_lap": clip(-laplacian(avatar_sdf), 0, +inf)
                #     positive on convex bulges (mean curvature > 0).
                #
                # Off by default; enable with final_carve: true.
                # ------------------------------------------------------------
                use_final_carve = bool(adapt_arg.get("final_carve", False))
                if use_final_carve and avatar_sdf_for_offset is not None:
                    c0 = float(adapt_arg.get("carve_c0", 0.0002))
                    k_bulge = float(adapt_arg.get("carve_k_bulge", 0.0))
                    proxy_kind = str(
                        adapt_arg.get("carve_curvature_proxy", "grad_deficit")
                    ).lower()

                    bulge_active = np.zeros_like(avatar_sdf_for_offset)

                    if k_bulge > 0.0:
                        # Compute curvature proxy on a temp grid and read back.
                        try:
                            av_grid_full = utils.create_grid_like(mc_grid)
                            av_grid_full.clear_grid()
                            av_grid_full.update_grid(
                                avatar_sdf_for_offset,
                                kidx,
                                mark=True,
                                mode="overwrite",
                            )
                            val_arr = np.asarray(av_grid_full.val_grid)

                            grid3d = None
                            if val_arr.ndim == 3:
                                grid3d = val_arr
                            else:
                                # try to reshape from reso
                                reso = getattr(av_grid_full, "reso", None)
                                if reso is not None:
                                    if np.isscalar(reso):
                                        nx = ny = nz = int(reso)
                                    else:
                                        try:
                                            nx, ny, nz = (int(r) for r in reso)
                                        except Exception:
                                            nx = ny = nz = None
                                    if nx is not None and val_arr.size == nx * ny * nz:
                                        grid3d = val_arr.reshape(nx, ny, nz)

                            if grid3d is not None:
                                if proxy_kind == "neg_lap":
                                    gx = np.gradient(grid3d, axis=0)
                                    gy = np.gradient(grid3d, axis=1)
                                    gz = np.gradient(grid3d, axis=2)
                                    lap = (
                                        np.gradient(gx, axis=0)
                                        + np.gradient(gy, axis=1)
                                        + np.gradient(gz, axis=2)
                                    )
                                    proxy_full = np.clip(-lap, 0.0, None)
                                else:
                                    gx = np.gradient(grid3d, axis=0)
                                    gy = np.gradient(grid3d, axis=1)
                                    gz = np.gradient(grid3d, axis=2)
                                    grad_mag = np.sqrt(
                                        gx * gx + gy * gy + gz * gz
                                    )
                                    proxy_full = np.clip(
                                        1.0 - grad_mag, 0.0, 1.0
                                    )

                                # normalize so k_bulge has stable magnitude
                                pmax = float(np.max(proxy_full)) + 1e-12
                                proxy_full = proxy_full / pmax

                                bulge_active = proxy_full.reshape(-1)[kidx]
                        except Exception as e:
                            print(
                                "[final_carve] curvature proxy unavailable, "
                                f"falling back to constant clearance: {e}"
                            )
                            bulge_active = np.zeros_like(avatar_sdf_for_offset)

                    clearance_local = c0 + k_bulge * bulge_active
                    forbidden_final = clearance_local - avatar_sdf_for_offset
                    vals_final_pre = vals_final.copy()
                    vals_final = np.maximum(vals_final, forbidden_final)

                    if bool(adapt_arg.get("snug_debug", False)):
                        carved = vals_final > vals_final_pre
                        print(
                            "[final_carve]",
                            "c0=", c0,
                            "k_bulge=", k_bulge,
                            "proxy=", proxy_kind,
                            "carved=", int(np.sum(carved)),
                            "/", int(vals_final.size),
                            "clearance min/mean/max=",
                            float(np.min(clearance_local)),
                            float(np.mean(clearance_local)),
                            float(np.max(clearance_local)),
                        )

                # No dense base-fit grid is built here; the old debug extraction
                # was disabled and the values already live in vals_base_fit.




                # 3) Optional individual accessory export.
                #
                # UDF-cut runs currently consume these per-item meshes, so the
                # default remains True. High-resolution final-SDF-only runs can
                # set export_individual_meshes: false to skip both the dense
                # per-item grid construction and its Marching Cubes pass.
                mesh_acc = None
                individual_mesh_elapsed = 0.0
                part_group = str(adapt_arg.get("blend_group", "none"))
                rig_single_part = (
                    root_leaf_plan is not None
                    and part_group in ("none", "", "false")
                )
                if journal_0114 is not None and rig_single_part:
                    # Commit BEFORE native contouring: a crash here is recoverable.
                    journal_0114.record(root_leaf_plan.item_to_part[item_index],
                                        kidx, vals_final)
                if export_individual_meshes or rig_single_part:
                    mesh_t0 = time()
                    # Do not fall back to allocating a second full RAM grid.
                    # The caller clears this grid immediately, so defer its
                    # first full-volume initialization in the constructor.
                    if puffer_sparse:
                        _step = float(mc_grid.grid_config['step'])
                        acc_grid, _crop_start, _crop_side = crop_final_piece(
                            mc_grid, kidx, vals_final,
                            band=self._dcsdd_band(_step, extraction_config),
                            bounds_fn=self._crop_cube_bounds, batch_size=batch_size)
                        print('[sdf_puffer_0049] individual crop=', _crop_side,
                              'start=', _crop_start.tolist(), flush=True)
                    else:
                        acc_grid = utils.create_grid_like(
                            mc_grid,
                            defer_initial_fill=bool(getattr(mc_grid, 'memmap_dir', None)),
                        )
                        acc_grid.clear_grid()
                        acc_grid.update_grid(
                            vals_final, kidx, mark=True, mode="overwrite"
                        )

                    # Blend-group members are partial SDF fields. Unknown voxels
                    # carry the +10 background sentinel; masked MC prevents an
                    # artificial support-boundary closure.
                    blend_group_name = str(adapt_arg.get("blend_group", "none"))
                    use_support_aware_individual_mc = (
                        bool(
                            extraction_config.get(
                                "individual_support_aware_mc", False
                            )
                        )
                        and (blend_group_name.lower() not in {"none", "", "false"}
                             or root_leaf_plan is not None)
                    )
                    individual_mc_method = (
                        "extract_mesh_masked_cropped"
                        if rig_single_part
                        else ("extract_mesh_masked"
                              if use_support_aware_individual_mc
                              else "extract_mesh")
                    )
                    if use_support_aware_individual_mc:
                        print(
                            "[part_adapt support-aware MC]",
                            f"item={item_index}",
                            f"group={blend_group_name}",
                        )

                    individual_extraction_config = dict(extraction_config)
                    if puffer_sparse:
                        individual_extraction_config['dcsdd_crop_grid'] = False
                    if hasattr(self, "run_all_reconstructions"):
                        accessory_label = accessory_key.replace("|", "_")
                        individual_extraction_config["dcsdd_output_pattern"] = (
                            f"{item_index}_{{method}}_{mode}_{accessory_label}.ply"
                        )

                    mesh_acc = self.extract_surface_mesh(
                        acc_grid,
                        individual_extraction_config,
                        mc_method=individual_mc_method,
                        context=f"adapt_{item_index}",
                    )
                    if rig_single_part:
                        part_name = root_leaf_plan.item_to_part[item_index]
                        if part_name in rig_part_meshes:
                            raise RuntimeError(f'Duplicate root-leaf part: {part_name}')
                        # Keep the full support-aware mesh, not the largest
                        # component of a partial adapted section.
                        rig_part_meshes[part_name] = mesh_acc
                    if export_individual_meshes and len(mesh_acc.faces) > 0:
                        parts = mesh_acc.split(only_watertight=False)
                        if len(parts) > 0:
                            mesh_acc = max(parts, key=lambda m: len(m.faces))

                        if "dcsdd_output_pattern" not in individual_extraction_config:
                            individual_mesh_file = op.join(
                                output_folder,
                                f"{item_index}_{mode}_{accessory_key.replace('|','_')}.ply",
                            )
                            mesh_acc.export(individual_mesh_file)
                            print(
                                f"[part_adapt {item_index + 1}/{len(adaptation_items)}] "
                                f"saved individual mesh: {individual_mesh_file}"
                            )
                    individual_mesh_elapsed = time() - mesh_t0
                    del acc_grid

                # Accumulate directly from sparse active indices. This avoids
                # allocating another dense per-item grid just to read it back.
                accumulate_t0 = time()
                if combine_adaptations:
                    blend_group = str(adapt_arg.get("blend_group", "none"))

                    if puffer_sparse and blend_group not in ("none", "", "false"):
                        group = blend_groups.get(blend_group)
                        if group is None:
                            group = SparseSDFGroup(
                                blend_delta=float(adapt_arg.get('mesh_blend_delta', 0.0)))
                            blend_groups[blend_group] = group
                        post_pair = post_sdf_seam_plan.get(item_index)
                        if post_pair is not None and post_pair.group != blend_group:
                            raise RuntimeError('Post-SDF seam/group mismatch')
                        if post_pair is not None and avatar_data is None:
                            raise RuntimeError('Post-SDF seam requires avatar source coords')
                        info = group.add(
                            kidx, vals_final, post_pair=post_pair,
                            source_s=(avatar_data['coords'] if post_pair is not None else None),
                            overlap_crossfade=overlap_crossfade_sdf,
                            smooth_union=self.smooth_union_sdf)
                        print('[sdf_puffer_0049] group=', blend_group,
                              'piece=', item_index, 'overlap=', info['overlap'],
                              'evaluated_union=', info['total'], flush=True)
                        blend_group_remaining[blend_group] -= 1
                        if blend_group_remaining[blend_group] == 0:
                            part_name = root_leaf_plan.group_to_part[blend_group]
                            if part_name in rig_part_meshes:
                                raise RuntimeError('Duplicate root/leaf part: ' + part_name)
                            if journal_0114 is not None:
                                journal_0114.record(part_name, group.indices, group.values)
                            _step = float(mc_grid.grid_config['step'])
                            part_grid, starts, side = crop_final_piece(
                                mc_grid, group.indices, group.values,
                                band=self._dcsdd_band(_step, extraction_config),
                                bounds_fn=self._crop_cube_bounds, batch_size=batch_size)
                            part_cfg = dict(extraction_config)
                            part_cfg['dcsdd_crop_grid'] = False
                            part_mesh = self.extract_surface_mesh(
                                part_grid, part_cfg, mc_method='extract_mesh',
                                context=f'root_leaf_{part_name}')
                            rig_part_meshes[part_name] = part_mesh
                            print('[sdf_puffer_0049] finished group=', blend_group,
                                  'part=', part_name, 'crop=', side,
                                  'start=', starts.tolist(),
                                  'faces=', len(part_mesh.faces), flush=True)
                            if fused_exterior_0087 and journal_0114 is None:
                                merged = merge_sparse_field_min(
                                    mc_grid, group.indices, group.values,
                                    batch_size=batch_size,
                                )
                                print('[sdf fused 0087] part=', part_name,
                                      'merged_samples=', merged, flush=True)
                            del group, part_grid, blend_groups[blend_group]
                            print('[part_adapt group release] group=', blend_group,
                                  'merged_into_final= False', flush=True)
                    elif blend_group not in ("none", "", "false"):
                        group = blend_groups.get(blend_group)
                        if group is None:
                            # Riggable high-res cases can keep the intra-leaf
                            # seam field disk-backed, one finished group at a
                            # time, without allocating a global union grid.
                            group_grid = None
                            if root_leaf_plan is not None and getattr(mc_grid, 'memmap_dir', None):
                                group_grid = utils.create_grid_like(
                                    mc_grid, defer_initial_fill=True
                                )
                                group_grid.clear_grid()
                                values = group_grid.val_grid
                                marks = group_grid.empty_marks
                            else:
                                # Preserve the existing allocation semantics
                                # for all legacy combined-SDF configurations.
                                values = np.full_like(mc_grid.val_grid, 10.0)
                                marks = np.ones_like(mc_grid.empty_marks, dtype=bool)
                            group = {
                                "val_grid": values,
                                "empty_marks": marks,
                                "part_grid": group_grid,
                                "blend_delta": float(
                                    adapt_arg.get("mesh_blend_delta", 0.0)
                                ),
                            }
                            blend_groups[blend_group] = group

                        group_vals = group["val_grid"]
                        group_empty = group["empty_marks"]
                        group_empty_local = group_empty[kidx]
                        overlap_local = ~group_empty_local

                        post_pair = post_sdf_seam_plan.get(item_index)
                        if post_pair is not None:
                            if post_pair.group != blend_group:
                                raise RuntimeError(
                                    "Post-SDF seam plan/group mismatch: "
                                    f"{post_pair.group!r} vs {blend_group!r}"
                                )
                            if avatar_data is None:
                                raise RuntimeError(
                                    f"Group {blend_group!r}: post-SDF seam blend "
                                    "requires avatar source coordinates"
                                )
                            if np.any(overlap_local):
                                overlap_idx = kidx[overlap_local]
                                source_s = np.asarray(
                                    avatar_data["coords"], dtype=np.float64
                                ).reshape(-1)[overlap_local]
                                before = group_vals[overlap_idx].copy()
                                incoming = np.asarray(vals_final)[overlap_local]
                                group_vals[overlap_idx] = overlap_crossfade_sdf(
                                    before, incoming, source_s, post_pair
                                )
                                weights = overlap_crossfade_weights(
                                    source_s, post_pair
                                )
                                print(
                                    f"[seam_blend {blend_group}] "
                                    f"src=[{post_pair.source_lo:.4f}, "
                                    f"{post_pair.source_hi:.4f}] "
                                    f"samples={int(overlap_idx.size)} "
                                    f"weight_min/max="
                                    f"{float(np.min(weights)):.3f}/"
                                    f"{float(np.max(weights)):.3f}"
                                )
                                del before, incoming, source_s, weights, overlap_idx
                        elif group["blend_delta"] > 0.0 and np.any(overlap_local):
                            overlap_idx = kidx[overlap_local]
                            group_vals[overlap_idx] = self.smooth_union_sdf(
                                group_vals[overlap_idx],
                                np.asarray(vals_final)[overlap_local],
                                group["blend_delta"],
                            )
                            del overlap_idx

                        new_local = group_empty_local
                        if np.any(new_local):
                            group_vals[kidx[new_local]] = np.asarray(vals_final)[new_local]
                        group_empty[kidx] = False

                        blend_group_remaining[blend_group] -= 1
                        if blend_group_remaining[blend_group] == 0:
                            if root_leaf_plan is not None:
                                part_name = root_leaf_plan.group_to_part[blend_group]
                                if part_name in rig_part_meshes:
                                    raise RuntimeError(f'Duplicate root-leaf part: {part_name}')
                                # Reuse the completed group's values and marks
                                # without allocating/copying another dense grid.
                                part_grid = group['part_grid']
                                if part_grid is None:
                                    part_grid = copy(mc_grid)
                                    part_grid.val_grid = group_vals
                                    part_grid.empty_marks = group_empty
                                part_mesh = self.extract_surface_mesh(
                                    part_grid, extraction_config,
                                    mc_method='extract_mesh_masked_cropped',
                                    context=f'root_leaf_{part_name}',
                                )
                                rig_part_meshes[part_name] = part_mesh
                                del part_grid
                                print('[root_leaves] completed part=', part_name,
                                      'faces=', len(part_mesh.faces))
                            if (fused_exterior_0087 or root_leaf_plan is None
                                    or root_leaf_plan.export_legacy_combined):
                                valid_group = ~group_empty
                                np.minimum(
                                    mc_grid.val_grid,
                                    group_vals,
                                    out=mc_grid.val_grid,
                                    where=valid_group,
                                )
                                mc_grid.empty_marks[valid_group] = False
                                del valid_group
                            del blend_groups[blend_group]
                            print(
                                "[part_adapt group release]",
                                f"group={blend_group}",
                                "merged_into_final=",
                                fused_exterior_0087 or root_leaf_plan is None or root_leaf_plan.export_legacy_combined,
                            )

                        del new_local, overlap_local, group_empty_local
                        del group_vals, group_empty, group
                    else:
                        if journal_0114 is not None:
                            # The exact singleton field was already committed.
                            pass
                        elif puffer_sparse and fused_exterior_0087:
                            merged = merge_sparse_field_min(
                                mc_grid, kidx, vals_final, batch_size=batch_size)
                            print('[sdf fused 0087] single=',
                                  root_leaf_plan.item_to_part[item_index],
                                  'merged_samples=', merged, flush=True)
                        elif (fused_exterior_0087 or root_leaf_plan is None
                              or root_leaf_plan.export_legacy_combined):
                            current = mc_grid.val_grid[kidx]
                            mc_grid.val_grid[kidx] = np.minimum(
                                current, np.asarray(vals_final)
                            )
                            mc_grid.empty_marks[kidx] = False
                            del current

                accumulate_elapsed = time() - accumulate_t0
                active_count_0053 = len(kidx)
                if prediction_stream_0053 is not None:
                    # All downstream consumers of model inputs, predictions and
                    # source coordinates have finished before this point.
                    del acc_out, acc_vals, acc_vals_base, acc_vals_detail
                    del accessory_data, avatar_data, kidx, vals_final, vals_base_fit
                    if avatar_out is not None:
                        del avatar_out
                    del direct_record_0053
                    prediction_stream_0053.cleanup()
                else:
                    # Without 0053, the same large output/staging arrays were
                    # previously retained until later items overwrote them.
                    # All downstream consumers have finished by this point.
                    del acc_out, acc_vals, acc_vals_base, acc_vals_detail
                    del accessory_data, avatar_data, kidx, vals_final, vals_base_fit
                    if avatar_out is not None:
                        del avatar_out
                # Release any final-avatar SDF view and the localization mask.
                # Both were only used in composition above.
                del avatar_sdf_for_offset, inside

                # The remaining steps only need the accumulated values.
                if perf_timing:
                    print(
                        "[part_adapt timing]",
                        f"item={item_index}",
                        f"active={int(active_count_0053)}",
                        f"filter_s={filter_elapsed:.3f}",
                        f"individual_mesh_s={individual_mesh_elapsed:.3f}",
                        f"accumulate_s={accumulate_elapsed:.3f}",
                        f"total_s={time() - item_t0:.3f}",
                    )
                if mesh_acc is not None:
                    del mesh_acc

                # target_key is unique within this loaded avatar handle. Once
                # matched, this concrete adaptation run is complete.
                break

            if not matched_target:
                # This should already be caught by the validation above, but
                # keep a local guard so future handle changes fail loudly.
                raise KeyError(
                    f"Adaptation target did not run: {target_key!r}. "
                    f"Available targets: {sorted(available_target_keys.keys())}"
                )
            if puffer_stop_after is not None and item_index + 1 == puffer_stop_after:
                print('[sdf_puffer_0052] PARTIAL BENCHMARK COMPLETED',
                      'adaptations=', puffer_stop_after,
                      'total_s=', f'{time()-part_adapt_t0:.3f}',
                      'no final root-leaf export', flush=True)
                return

        if not combine_adaptations:
            print(
                "[part_adapt] individual adaptations saved; "
                "combined union/extraction skipped "
                "(combine_adaptations=false)."
            )
            if deformation_0117 is not None:
                deformation_0117.finish()
            return

        # Every blend group is merged and released as soon as its last member
        # finishes. Reaching here with a live group indicates a counting bug.
        if blend_groups:
            raise RuntimeError(
                "Unreleased blend-group accumulators at end of adaptation: "
                f"{sorted(blend_groups)}"
            )

        if root_leaf_plan is not None:
            export_root_leaf_scene(
                rig_part_meshes, output_folder, out_name, root_leaf_plan
            )
            if not root_leaf_plan.export_legacy_combined and not fused_exterior_0087:
                print('[part_adapt] riggable root-leaves exported; '
                      'global Boolean union deliberately skipped')
                if deformation_0117 is not None:
                    deformation_0117.finish(root_parts=True)
                return

        if journal_0114 is not None:
            mc_grid, valid_final = journal_0114.compose(
                mc_grid, band=self._dcsdd_band(float(mc_grid.grid_config['step']), extraction_config),
                bounds_fn=self._crop_cube_bounds)
        else:
            valid_final = int(np.sum(~mc_grid.empty_marks))
        if valid_final == 0:
            raise RuntimeError(
                "Final adaptation SDF grid is empty. No accessory samples were "
                "merged, so surface extraction cannot run."
            )

        combined_extraction_config = dict(extraction_config)
        if journal_0114 is not None:
            combined_extraction_config['dcsdd_crop_grid'] = False
        if hasattr(self, "run_all_reconstructions"):
            combined_extraction_config["dcsdd_output_pattern"] = (
                f"combined_{{method}}_{out_name}.ply"
            )

        final_extract_t0 = time()
        mesh = self.extract_surface_mesh(
            mc_grid,
            combined_extraction_config,
            context="combined",
        )
        if perf_timing:
            print(
                "[part_adapt timing final]",
                f"combined_extract_s={time() - final_extract_t0:.3f}",
                f"total_s={time() - part_adapt_t0:.3f}",
            )
        if fused_exterior_0087:
            from pathlib import Path
            fused_path = Path(output_folder) / 'riggable_fused_sdf_exterior.ply'
            if len(mesh.faces) == 0:
                raise RuntimeError('0087 fused SDF extraction returned an empty mesh')
            mesh.export(fused_path)
            # Face-sharing topology measures remain diagnostic; a scalar union
            # does not itself guarantee watertight extraction at partial grid
            # support limits or that physically disjoint objects touch.
            # Keep full geometry; do not silently discard disconnected pieces.
            from app.sdf_fused_report_0087 import fused_surface_report
            report = fused_surface_report(mesh)
            report.update({'mode': 'scalar_sdf_min_union',
                           'source_parts': list(root_leaf_plan.part_names) if root_leaf_plan is not None else ['combined'],
                           'udf_applied': False,
                           'fused_file': str(fused_path)})
            report_path = Path(output_folder) / 'riggable_fused_sdf_exterior_report.json'
            report_path.write_text(json.dumps(report, indent=2), encoding='utf8')
            print('[sdf fused 0087] saved', fused_path,
                  'faces=', len(mesh.faces),
                  'components=', report['face_components'],
                  'boundary_edges=', report['boundary_edges'], flush=True)
        if "dcsdd_output_pattern" not in combined_extraction_config:
            mesh_file = op.join(output_folder, f'{out_name}.ply')
            os.makedirs(op.dirname(mesh_file), exist_ok=True)
            mesh.export(mesh_file)
        if deformation_0117 is not None:
            deformation_0117.finish(root_parts=root_leaf_plan is not None, fused=fused_exterior_0087)

    @torch.no_grad()
    def action_part_mixing(self, arg):
        output_folder = arg['output_folder']
        exp_name = arg['exp_name']
        mc_grid = arg['mc_grid']
        shape_name = arg['shape']
        config = utils.load_yaml_file(arg['mixing_file'])

        data_root = arg['data_root']
        handle = self.load_shape_handle(data_root, shape_name)
        # out_name = exp_name
        out_name = f'{shape_name}_{exp_name}_mix'

        batch_size = 64**3
        cc = 0
        for curve in handle.curves:
            key = self.encode_key(shape_name, curve.name)
            print(key)

            if key in config:
                mix_config = config[key]
                new_key = mix_config['new_key']

                if new_key == 'None':
                    continue
                
                func1 = utils.define_mix_func(mix_config, weights_reverse=True)
                func2 = utils.define_mix_func(mix_config, weights_reverse=False)

                mix_arg = {
                    'curve_handle': self.curve_from_key(new_key),
                    'mix_func1': func1,
                    'mix_func2': func2,
                    'device': self.device,
                    'curve_idx': self.feat_dict[key],
                    'new_idx': self.feat_dict[new_key],
                }

                curve_data, kidx = curve.filter_grid_mix(mc_grid, mix_arg)
                vals, vals_base = self._mix_inference(curve_data, mix_arg, batch_size)
            else:
                curve_data, kidx = curve.filter_grid(mc_grid)
                vals, vals_base = self._inference_vals(curve_data, key, batch_size)

            mc_grid.update_grid(vals, kidx, mode='minimum')

        mesh = self.extract_surface_mesh(mc_grid, arg)
        os.makedirs(output_folder, exist_ok=True)
        mesh_file = op.join(output_folder, f'{out_name}.ply')
        #os.makedirs(op.dirname(mesh_file), exist_ok=True)
        mesh.export(mesh_file)

    @torch.no_grad()
    def action_visualize_SDF(self, arg):
        output_folder = arg['output_folder']
        exp_name = arg['exp_name']
        shape_name = arg['shape']
        handle = self.handles[shape_name]
        
        samples = arg['samples']
        N = samples.shape[0]
        sdfs = 10*np.ones(N)
        mask = np.zeros(N, dtype=bool)

        batch_size = 64**3
        for curve in handle.curves:
            key = self.encode_key(shape_name, curve.name)
            curve_data, inside = curve.localize_samples(samples)
            mask[inside] = True
            
            vals = self._inference_vals(curve_data, key, batch_size)
            sdfs[inside] = np.minimum(sdfs[inside], vals)

        out_file = op.join(output_folder, 'vis_sdf', f'VisSDF_{shape_name}.png')
        os.makedirs(op.dirname(out_file), exist_ok=True)
        img_size = int(np.sqrt(N))
        utils.sdf2image(out_file, img_size, sdfs, mask, a_max=0.2)

    @torch.no_grad()
    def action_shape_manipulate(self, arg):
        output_folder = arg['output_folder']
        exp_name = arg['exp_name']
        mc_grid = arg['mc_grid']
        shape_name = arg['shape']

        handle = self.handles[shape_name]
        # manipuate armadillo
        cR_leg = handle.curve_dict['R_leg']
        cR_foot = handle.curve_dict['R_foot']
        cL_arm = handle.curve_dict['L_arm']
        cL_hand = handle.curve_dict['L_hand']
        idx = 2
        anchor,rot = cR_leg.rot_part(idx, 'z', -45)
        cR_leg.update()
        cR_foot.apply_rotation(anchor, rot)
        cR_foot.update()

        anchor,rot = cL_arm.rot_part(idx, 'y', -30)
        cL_arm.update()
        cL_hand.apply_rotation(anchor, rot)
        cL_hand.update()

        out_name = f'{exp_name}_{shape_name}'
        cyl_folder = op.join(output_folder, out_name)
        os.makedirs(cyl_folder, exist_ok=True)
        handle.export_skeleton_mesh(cyl_folder, reso=256)
        # raise ValueError

        batch_size = 64**3
        for curve in handle.curves:
            key = self.encode_key(shape_name, curve.name)
            curve_data, kidx = curve.filter_grid(mc_grid)
            
            vals = self._inference_vals(curve_data, key, batch_size)
            mc_grid.update_grid(vals, kidx, mode='minimum')

        t0 = time()
        mesh = self.extract_surface_mesh(mc_grid, arg)
        print('MC time cost: ', time()-t0)
        mesh_file = op.join(output_folder, f'{exp_name}_{shape_name}.ply')
        os.makedirs(op.dirname(mesh_file), exist_ok=True)
        mesh.export(mesh_file)

    def action_add_part(self, arg):
        mc_grid = arg['mc_grid']
        delta = arg['delta']
        shape_arg = arg['shape']
        new_part_arg = arg['new_part']

        shape_name = shape_arg['name']
        new_shape_name = new_part_arg['shape_name']
        new_part_name = new_part_arg['part_name']
        
        handle = self.handles[shape_name]

        new_handle = self.handles[new_shape_name]
        if 'pose_file' in new_part_arg:
            pose_file = new_part_arg['pose_file']
            new_handle.apply_pose(pose_file)

        if 'rotation' in new_part_arg:
            rot_arg = new_part_arg['rotation']
            vec = rot_arg['vec']
            anchor_idx = rot_arg['anchor_idx']
            new_handle.action_rotate(
                new_part_name, vec, anchor_idx
            )

        smooth = utils.SmoothMaxMin(3, delta)
        new_curve = new_handle.curve_dict[new_part_name]
        new_grid = utils.create_grid_like(mc_grid)

        if arg['area_mode'] == 'large':
            ## Step1: calculate cylinders and blend new part cylinder
            # NOTE: only handle considered, not content(shape).
            for curve in handle.curves:
                # points inside delta-level set of cylinders
                sdfs, kidx = curve.calc_global_implicit(mc_grid, delta)
                # NOTE: use np.minimum for simple boolean union
                mc_grid.update_grid(sdfs, kidx, mode='minimum', mark=True)

            cyl_sdfs, cyl_kidx = new_curve.calc_global_implicit(mc_grid, delta)
            new_grid.update_grid(cyl_sdfs, cyl_kidx, mode='overwrite')

            ## Step2: filter out grid points in the blended area
            vals1, common_kidx,_ = mc_grid.get_marked_intersection(cyl_kidx)
            vals2 = new_grid.get_vals(common_kidx)

            # NOTE: Area is: |d1-d2|_{n,delta} \leq delta
            # d1: value of handle cylinders implicit; 
            # d2: value of new part cylinder implicit
            area = smooth.abs(vals1 - vals2) <= delta
            area_kidx = common_kidx[area]

            mc_grid.clear_grid()
            new_grid.clear_grid()

        ## Step3: calculate SDF values of two shapes
        with torch.no_grad():
            for cid in range(handle.num_curve):
                curve = handle.curves[cid]
                key = self.encode_key(shape_name, curve.name)
                curve_data, kidx = curve.filter_grid(mc_grid)
                
                vals = self._inference_vals(curve_data, key)
                # overwrite cylinder SDF, take min with other curve part
                mc_grid.update_grid_func(vals, kidx, func=np.minimum)

            key = self.encode_key(new_shape_name, new_curve.name)
            curve_data, new_kidx = new_curve.filter_grid(mc_grid)
            new_vals = self._inference_vals(curve_data, key)
            new_grid.update_grid_func(new_vals, new_kidx, np.minimum)

            # cyl_sdfs, cyl_kidx = new_curve.calc_global_implicit(mc_grid, 0.)
            # pos = cyl_sdfs > -1.
            # pos_sdfs = cyl_sdfs[pos]
            # pos_kidx = cyl_kidx[pos]
            # new_grid.update_grid_func(pos_sdfs, pos_kidx, func=np.maximum)

        if arg['area_mode'] == 'small':
            # new_grid_kidx = np.argwhere(new_grid.func_marks).flatten()
            # area_marks = mc_grid.func_marks[new_grid_kidx]
            # area_kidx = new_grid_kidx[area_marks]

            # for mode-2: blending on intersection of cylinders
            area_marks = mc_grid.func_marks[new_kidx]
            area_kidx = new_kidx[area_marks]
        
        ## Step4: blend two shapes SDFs on the filtered grid points
        vals_shape = mc_grid.get_vals(area_kidx)
        vals_part = new_grid.get_vals(area_kidx)
        vals_area = smooth.min(vals_shape, vals_part)

        cyl_sdfs, cyl_kidx = new_curve.calc_global_implicit(mc_grid, delta)
        pos = cyl_sdfs > 0.
        pos_sdfs = cyl_sdfs[pos]
        pos_kidx = cyl_kidx[pos]
        mc_grid.update_grid(pos_sdfs, pos_kidx, mode='minimum')

        mc_grid.update_grid(new_vals, new_kidx, mode='minimum')
        mc_grid.update_grid(vals_area, area_kidx, mode='overwrite')

        mesh = self.extract_surface_mesh(mc_grid, arg)
        output_path = op.join(arg['output_path'], arg['config_name'])
        os.makedirs(output_path, exist_ok=True)
        out_name = '{}_{}|{}_{}.ply'.format(
            shape_name, new_shape_name, new_part_name, arg['exp_name']
        )
        # out_name = 'debug_blend.ply'
        mesh.export(op.join(output_path, out_name))
        print('{}|{} Done.'.format(
            arg['exp_name'], arg['config_name']
        ))

    def action_add_parts(self, arg):
        mc_grid = arg['mc_grid']
        delta = arg['delta']
        shape_arg = arg['shape']
        new_part_arg = arg['new_part']

        shape_name = shape_arg['name']
        smooth = utils.SmoothMaxMin(3, delta)
        new_grid = utils.create_grid_like(mc_grid)
        
        handle = self.handles[shape_name]
        for cid in range(handle.num_curve):
            curve = handle.curves[cid]
            key = self.encode_key(shape_name, curve.name)
            curve_data, kidx = curve.filter_grid(mc_grid)
            
            vals = self._inference_vals(curve_data, key)
            # overwrite cylinder SDF, take min with other curve part
            mc_grid.update_grid_func(vals, kidx, np.minimum)

        for item_arg in new_part_arg:
            new_shape_name = item_arg['shape_name']
            new_part_name = item_arg['part_name']
            new_handle = self.handles[new_shape_name]
            if 'pose_file' in item_arg:
                pose_file = item_arg['pose_file']
                new_handle.apply_pose(pose_file)

            new_curve = new_handle.curve_dict[new_part_name]

            ## Step3: calculate SDF values of two shapes
            key = self.encode_key(new_shape_name, new_curve.name)
            curve_data, new_kidx = new_curve.filter_grid(mc_grid)
            new_vals = self._inference_vals(curve_data, key)
            new_grid.update_grid_func(new_vals, new_kidx, np.minimum)

            # blending on intersection of cylinders
            area_marks = mc_grid.func_marks[new_kidx]
            area_kidx = new_kidx[area_marks]
        
            ## blend two shapes SDFs on the filtered grid points
            vals_shape = mc_grid.get_vals(area_kidx)
            vals_part = new_grid.get_vals(area_kidx)
            vals_area = smooth.min(vals_shape, vals_part)

            cyl_sdfs, cyl_kidx = new_curve.calc_global_implicit(mc_grid, 0.)
            pos = cyl_sdfs > 0.
            pos_sdfs = cyl_sdfs[pos]
            pos_kidx = cyl_kidx[pos]
            mc_grid.update_grid_func(pos_sdfs, pos_kidx, np.minimum)

            mc_grid.update_grid_func(new_vals, new_kidx, np.minimum)
            mc_grid.update_grid_func(vals_area, area_kidx, func=None)

            new_grid.clear_grid()

        mesh = self.extract_surface_mesh(mc_grid, arg)
        output_path = op.join(arg['output_path'], arg['config_name'])
        os.makedirs(output_path, exist_ok=True)
        out_name = '{}_{}.ply'.format(
            shape_name, arg['exp_name']
        )
        # out_name = 'debug_blend.ply'
        mesh.export(op.join(output_path, out_name))
        print('{}|{} Done.'.format(
            arg['exp_name'], arg['config_name']
        ))

    def action_slot_part(self, arg):
        mc_grid = arg['mc_grid']
        delta = arg['delta']
        shape_arg = arg['shape']
        shape_name = shape_arg['name']
        
        handle1 = self.handles[shape_name]

        new_part_arg = arg['new_part']
        new_shape_name = new_part_arg['shape_name']
        new_part_name = new_part_arg['part_name']
        handle2 = self.handles[new_shape_name]
        curve2_ori = handle2.curve_dict[new_part_name]
        curve2 = utils.copy_curve(handle2, new_part_name)
        curve2.apply_action_arg(new_part_arg)
        
        smooth = utils.SmoothMaxMin(3, delta)
        ball_arg = new_part_arg['ball']
        origin = ball_arg['origin']
        radius = ball_arg['radius']

        # shape1 sdf grid
        for cid in range(handle1.num_curve):
            curve = handle1.curves[cid]
            key = self.encode_key(shape_name, curve.name)
            curve_data, kidx = curve.filter_grid(mc_grid)
            
            vals = self._inference_vals(curve_data, key)
            # overwrite cylinder SDF, take min with other curve part
            mc_grid.update_grid(vals, kidx, mode='minimum')

        # NOTE: filter radius + delta
        ball_pts, ball_kidx = mc_grid.filter_grid_ball(origin, radius+delta)
        sdf_val1 = mc_grid.get_vals(ball_kidx)
        sdf_ball = np.linalg.norm(ball_pts-origin, axis=1)
        sdf_ball -= radius
        sdf_ball = smooth.min(sdf_val1, sdf_ball)

        # move new part and re-scale
        anchor_idx = new_part_arg['anchor_idx']
        utils.curve_transform({
            'curve': curve2,
            'anchor_idx': anchor_idx,
            'origin': origin,
            'radius': radius,
        })

        # calculate extended part 
        area_coords, area_ts = curve2.core.localize_samples_global(ball_pts)
        points_shape2 = curve2_ori.core.inverse_transform(area_coords, area_ts)
        sdf_val2 = 10*np.ones(points_shape2.shape[0])
        for curve in handle2.curves:
            key = self.encode_key(new_shape_name, curve.name)
            curve_data, inside = curve.localize_samples(points_shape2)
            if np.any(inside):
                vals = self._inference_vals(curve_data, key)
                # overwrite cylinder SDF, take min with other curve part
                vals = np.minimum(vals, sdf_val2[inside])
                sdf_val2[inside] = vals

        sdf_val2 = smooth.max(sdf_val2, sdf_ball)
        sdf_val1 = np.minimum(sdf_val1, sdf_val2)
        mc_grid.update_grid(sdf_val1, ball_kidx, mode='overwrite')

        key = self.encode_key(new_shape_name, curve2.name)
        curve_data, new_kidx = curve2.filter_grid(mc_grid)
        new_vals = self._inference_vals(curve_data, key)

        # calculate intersection of ball and new part cylinder
        new_grid = utils.create_grid_like(mc_grid)
        new_grid.update_grid_func(sdf_val1, ball_kidx, func=None)
        area_marks = mc_grid.func_marks[new_kidx]
        area_kidx = new_kidx[area_marks]
        new_grid.update_grid_func(new_vals, new_kidx, func=smooth.min)
        area_vals = new_grid.get_vals(area_kidx)

        mc_grid.update_grid(new_vals, new_kidx, mode='minimum')
        mc_grid.update_grid(area_vals, area_kidx, mode='overwrite')
        mesh = self.extract_surface_mesh(mc_grid, arg)
        out_name = '{}_{}|{}_{}.ply'.format(
            shape_name, new_shape_name, new_part_name, arg['exp_name']
        )
        self.output_mesh(mesh, out_name, arg)

    def action_slot_move_part(self, arg):
        mc_grid = arg['mc_grid']
        delta = arg['delta']
        shape_arg = arg['shape']
        shape_name = shape_arg['name']
        part_name = shape_arg['part']
        
        handle = self.handles[shape_name]

        smooth = utils.SmoothMaxMin(3, delta)
        curve_ori = handle.curve_dict[part_name]
        curve_new = utils.copy_curve(handle, part_name)
        curve_new.apply_action_arg(shape_arg)

        for cid in range(handle.num_curve):
            curve = handle.curves[cid]
            if curve.name == part_name:
                continue

            key = self.encode_key(shape_name, curve.name)
            curve_data, kidx = curve.filter_grid(mc_grid)
            
            vals = self._inference_vals(curve_data, key)
            # overwrite cylinder SDF, take min with other curve part
            mc_grid.update_grid_func(vals, kidx, func=np.minimum)

        anchor_idx = shape_arg['anchor_idx']
        origin = curve_new.core.key_points[anchor_idx]
        radius = curve_new.core.key_radius[anchor_idx].max()
        # NOTE: filter radius + delta
        ball_pts, ball_kidx = mc_grid.filter_grid_ball(origin, radius+delta)
        sdf_val1 = mc_grid.get_vals(ball_kidx)
        sdf_ball = np.linalg.norm(ball_pts-origin, axis=1)
        sdf_ball -= radius
        sdf_ball = smooth.min(sdf_val1, sdf_ball)

        # calculate extended part 
        area_coords, area_ts = curve_new.core.localize_samples_global(ball_pts)
        points_shape = curve_ori.core.inverse_transform(area_coords, area_ts)
        sdf_val2 = 10*np.ones(points_shape.shape[0])
        for curve in handle.curves:
            key = self.encode_key(shape_name, curve.name)
            curve_data, inside = curve.localize_samples(points_shape)
            if np.any(inside):
                vals = self._inference_vals(curve_data, key)
                # overwrite cylinder SDF, take min with other curve part
                vals = np.minimum(vals, sdf_val2[inside])
                sdf_val2[inside] = vals
        
        sdf_val2 = smooth.max(sdf_val2, sdf_ball)
        sdf_val1 = np.minimum(sdf_val1, sdf_val2)
        mc_grid.update_grid(sdf_val1, ball_kidx, mode='overwrite')

        key = self.encode_key(shape_name, curve_new.name)
        curve_data, new_kidx = curve_new.filter_grid(mc_grid)
        new_vals = self._inference_vals(curve_data, key)

        # calculate intersection of ball and new part cylinder
        new_grid = utils.create_grid_like(mc_grid)
        new_grid.update_grid_func(sdf_val1, ball_kidx, func=None)
        area_marks = mc_grid.func_marks[new_kidx]
        area_kidx = new_kidx[area_marks]
        new_grid.update_grid_func(new_vals, new_kidx, func=smooth.min)
        area_vals = new_grid.get_vals(area_kidx)

        mc_grid.update_grid(new_vals, new_kidx, mode='minimum')
        mc_grid.update_grid(area_vals, area_kidx, mode='overwrite')
        mesh = self.extract_surface_mesh(mc_grid, arg)
        out_name = '{}|{}_{}.ply'.format(
            shape_name, part_name, arg['exp_name']
        )
        self.output_mesh(mesh, out_name, arg)



Agent = AgentSDF
