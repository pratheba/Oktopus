#!/usr/bin/env python3
"""Root/leaf-aware UDF surface-support cutter for *unstitched* SDF meshes.

Each `riggable_parts/<part>.ply` is cut against UDF surfaces from adaptations
OWNED by that part only. No global fused-SDF min-union, 0100 consistency mask,
or inter-part distance/face adjacency is used. Siblings remain independent meshes.
The 0.01..0.05 debug bands are nested diagnostics, never independent votes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
import yaml

from udf_debug_band_consensus_preview import (
    DEFAULT_BANDS, find_one, get_surface_samples, nearest_surface,
    read_pointcloud, near_points, constrained_edges, grow, subsets,
)


def _get_plan(common_yaml):
    cfg = yaml.safe_load(Path(common_yaml).read_text(encoding='utf-8'))
    app_dir = str(Path(__file__).resolve().parents[1] / 'src' / 'app')
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    from root_leaf_combination import build_root_leaf_plan
    plan = build_root_leaf_plan(cfg['adaptations'], cfg['root_leaves'])
    if plan is None:
        raise ValueError('root_leaves must be configured for independent-part multiband')
    return plan


def _check_sources(sdf_shape, udf_root, common_yaml, plan, allow_unstamped=False):
    manifest_path = sdf_shape / 'root_leaves_ownership.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('adaptation_fingerprint') != plan.adaptation_fingerprint:
        raise ValueError('SDF manifest fingerprint differs from common YAML; do not filter mismatched geometry')
    if manifest.get('part_names') != list(plan.part_names):
        raise ValueError('SDF manifest part order differs from common YAML')
    if manifest.get('connected_mesh') is not False or manifest.get('stitched_root_leaf_interfaces') is not False:
        raise ValueError('SDF manifest does not declare separate unstitched parts')
    if manifest.get('leaf_leaf_boolean') is not False:
        raise ValueError('SDF manifest declares leaf/leaf Boolean fusion')
    manifest_owners = {int(k): v for k, v in manifest.get('item_to_part', {}).items()}
    if manifest_owners != plan.item_to_part:
        raise ValueError('SDF manifest part ownership differs from common YAML')
    for name in plan.part_names:
        if not (sdf_shape / 'riggable_parts' / (name + '.ply')).is_file():
            raise FileNotFoundError(f'Missing original unstitched SDF mesh: {name}.ply')
    from shared_deformation_0117 import BINDING, SETTING, binding_for_sdf, enabled
    cfg = yaml.safe_load(Path(common_yaml).read_text(encoding='utf-8'))
    stamp_file = udf_root / 'udf_only_consensus_provenance.json'
    if stamp_file.is_file():
        stamp = json.loads(stamp_file.read_text(encoding='utf-8'))
        # This postprocessor receives only the common YAML, not the generated
        # UDF config. The validated evidence stamp records the actual mode.
        # A null binding means explicitly independent evidence.
        mode = {SETTING: stamp[BINDING] is not None} if BINDING in stamp else None
        binding = binding_for_sdf(sdf_shape, cfg['adaptations'], cfg.get('blend_groups', {}), config=mode)
        digest = hashlib.sha256(Path(common_yaml).read_bytes()).hexdigest()
        if stamp.get(BINDING) != binding:
            raise ValueError('UDF-only evidence is not aligned to the selected SDF run')
        if stamp.get('common_sha256') != digest:
            raise ValueError('UDF-only evidence was produced using a different common YAML')
    elif enabled() or not allow_unstamped:
        raise ValueError('UDF-only evidence has no provenance stamp; regenerate or pass --allow-unstamped-udf explicitly')
    return manifest


def run(*, sdf_shape, udf_root, common_yaml, out, surface_radius=.025,
        normal_dot=.55, fill_hops=2, debug_radius=.025,
        min_mesh_support_fraction=.05, allow_unstamped_udf=False):
    """Return per-part summary and export no-weld filtered part meshes.

    This is deliberately the original `all_unsupported` support policy, applied
    separately to each input mesh. No global fused mesh is read or produced.
    """
    sdf_shape, udf_root, common_yaml, out = map(Path, (sdf_shape, udf_root, common_yaml, out))
    if not (0 < normal_dot <= 1 and surface_radius > 0 and debug_radius > 0):
        raise ValueError('Invalid UDF surface matching tolerances')
    if fill_hops < 0 or not (0 <= min_mesh_support_fraction <= 1):
        raise ValueError('Invalid support growth/coverage settings')
    # Never allow an output inside or above input directories.
    dest = out.resolve()
    for src in (sdf_shape, udf_root, common_yaml):
        p = src.resolve()
        if dest == p or dest in p.parents or p in dest.parents:
            raise ValueError(f'Output overlaps an input: {out} vs {src}')
    if out.exists():
        raise FileExistsError(f'Output already exists (choose a new run): {out}')

    plan = _get_plan(common_yaml)
    common_cfg = yaml.safe_load(common_yaml.read_text(encoding='utf-8'))
    manifest = _check_sources(sdf_shape, udf_root, common_yaml, plan,
                              allow_unstamped=allow_unstamped_udf)
    from root_leaf_combination import export_unstitched_parts_ply

    kept_meshes = {}
    original_meshes = {}
    masks = {}
    reports = []
    for part in plan.part_names:
        path = sdf_shape / 'riggable_parts' / f'{part}.ply'
        mesh = trimesh.load(str(path), force='mesh', process=False)
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            raise ValueError(f'Missing or empty input SDF part: {part}')
        original_meshes[part] = mesh
        part_owners = sorted(i for i, p in plan.item_to_part.items() if p == part)
        face_centers = np.asarray(mesh.triangles_center, dtype=np.float64)
        face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
        direct_support = np.zeros(len(mesh.faces), dtype=bool)
        near_by_band = np.zeros((len(DEFAULT_BANDS), len(mesh.faces)), dtype=bool)
        owner_reports = []
        for owner in part_owners:
            surface_path = find_one(udf_root, f'{owner}_direct_*.ply')
            samples, normals = get_surface_samples(surface_path)
            support, distances = nearest_surface(face_centers, face_normals,
                                                  samples, normals, surface_radius,
                                                  normal_dot)
            direct_support |= support
            for bi, band in enumerate(DEFAULT_BANDS):
                point_path = find_one(udf_root / 'udf_debug',
                                      f'{owner}_*_near_{band:.3f}.ply')
                near_by_band[bi] |= near_points(
                    face_centers, read_pointcloud(point_path), debug_radius)
            valid_d = distances[np.isfinite(distances)]
            owner_reports.append({
                'adaptation_name': str(common_cfg['adaptations'][owner].get('name', owner)),
                'udf_surface': str(surface_path),
                'direct_support_faces': int(support.sum()),
                'median_distance_world': float(np.median(valid_d)) if len(valid_d) else None,
            })
        if np.any(near_by_band[:-1] & ~near_by_band[1:]):
            raise ValueError(f'Nested UDF bands are not monotone for part {part}')
        # Only adjacency inside THIS mesh is eligible to propagate support.
        edges = constrained_edges(mesh, np.zeros(len(mesh.faces), dtype=np.int64))
        supported = grow(direct_support, edges, int(fill_hops))
        fraction = float(supported.mean())
        if fraction < min_mesh_support_fraction:
            raise ValueError(
                f'Part {part}: UDF/SDF surface support {fraction:.1%} below minimum '
                f'{min_mesh_support_fraction:.1%}; refusing unsafe deletion')
        if not np.any(supported):
            raise ValueError(f'Part {part}: UDF support would remove the entire part')
        cleaned = trimesh.Trimesh(vertices=np.asarray(mesh.vertices).copy(),
                                  faces=np.asarray(mesh.faces)[supported].copy(),
                                  process=False)
        cleaned.remove_unreferenced_vertices()
        kept_meshes[part] = cleaned
        masks[part] = (supported, near_by_band)
        reports.append({
            'part': part, 'source_faces': int(len(mesh.faces)),
            'kept_faces': int(supported.sum()),
            'removed_faces': int((~supported).sum()),
            'direct_support_faces': int(direct_support.sum()),
            'support_fraction': fraction,
            'near_fraction_by_band': {
                f'{b:.3f}': float(near_by_band[k].mean())
                for k, b in enumerate(DEFAULT_BANDS)
            },
            'owners': owner_reports,
        })
        print(f'[rootleaf multiband] {part}: kept={supported.sum()} '
              f'removed={(~supported).sum()} support={fraction:.1%}', flush=True)

    out.mkdir(parents=True, exist_ok=False)
    parts_dir = out / 'riggable_parts'
    removed_dir = out / 'riggable_parts_removed'
    masks_dir = out / 'masks'
    parts_dir.mkdir()
    removed_dir.mkdir()
    masks_dir.mkdir()
    for part in plan.part_names:
        kept_meshes[part].export(parts_dir / f'{part}.ply')
        supported, near = masks[part]
        if np.any(~supported):
            subsets(original_meshes[part], ~supported, removed_dir / f'{part}.ply')
        np.savez_compressed(masks_dir / f'{part}.npz',
                            supported=supported, uncertain=~supported,
                            near_by_band=near)

    output_ply = out / 'riggable_UNSTITCHED_multiband_kept.ply'
    export_unstitched_parts_ply(kept_meshes, output_ply, plan)
    scene = trimesh.Scene()
    for part in plan.part_names:
        scene.add_geometry(kept_meshes[part], geom_name=part, node_name=part)
    scene.export(str(out / 'riggable_multiband_kept.glb'))
    total_kept = sum(len(mesh.faces) for mesh in kept_meshes.values())
    total_source = sum(len(mesh.faces) for mesh in original_meshes.values())
    report = {
        'mode': 'root_leaf_multiband_unstitched',
        'rule': 'keep matched UDF surface support per SDF part; no cross-part union',
        'source_shape': str(sdf_shape), 'udf_only_root': str(udf_root),
        'common_yaml': str(common_yaml),
        'adaptation_fingerprint': plan.adaptation_fingerprint,
        'source_manifest': str(sdf_shape / 'root_leaves_ownership.json'),
        'part_names': list(plan.part_names), 'attachments': dict(manifest.get('attachments', {})),
        'source_faces': total_source, 'kept_faces': total_kept,
        'removed_faces': total_source-total_kept,
        'surface_radius_world': surface_radius, 'normal_alignment_min_dot': normal_dot,
        'fill_hops': int(fill_hops), 'parts': reports,
        'unstitched_ply': str(output_ply),
        'warnings': [
            'Original SDF parts are not modified; this output has independent vertex sets per part.',
            'UDF surface matching is approximate; inspect each removed part mesh.',
            'Overlapping parts can look connected in a shaded viewport, but are not topologically welded.',
            'Attachments are metadata only; this output does not physically weld body/limb seams.',
        ],
    }
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'[rootleaf multiband] total kept={total_kept} removed={total_source-total_kept}; '
          f'unstitched={output_ply}', flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sdf-shape', type=Path, required=True,
                   help='Completed SDF shape folder containing riggable_parts and manifest')
    p.add_argument('--udf-only-root', type=Path, required=True,
                   help='UDF-only shape folder with adaptation meshes and near-band clouds')
    p.add_argument('--common-yaml', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True,
                   help='New output directory; refuses to overwrite anything')
    p.add_argument('--surface-radius', type=float, default=.025)
    p.add_argument('--normal-dot', type=float, default=.55)
    p.add_argument('--fill-hops', type=int, default=2)
    p.add_argument('--debug-radius', type=float, default=.025)
    p.add_argument('--min-mesh-support-fraction', type=float, default=.05)
    p.add_argument('--allow-unstamped-udf', action='store_true',
                   help='Explicitly bypass missing UDF provenance; not recommended')
    args = p.parse_args()
    run(sdf_shape=args.sdf_shape, udf_root=args.udf_only_root,
        common_yaml=args.common_yaml, out=args.out,
        surface_radius=args.surface_radius, normal_dot=args.normal_dot,
        fill_hops=args.fill_hops, debug_radius=args.debug_radius,
        min_mesh_support_fraction=args.min_mesh_support_fraction,
        allow_unstamped_udf=args.allow_unstamped_udf)


if __name__ == '__main__':
    main()
