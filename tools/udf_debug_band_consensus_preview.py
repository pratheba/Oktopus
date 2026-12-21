#!/usr/bin/env python3
"""Non-destructive, part-aware UDF-only debug bands -> SDF face consensus.

Uses one *extracted UDF surface mesh per adaptation* as the primary, normal-
aware evidence. The UDF-only near_0.010/0.020/0.030/0.050 point clouds are
nested scalar-value bands, NOT independent surfaces or votes: they are used
only for diagnostics and to veto risky removals.

Requires 0100/0107 consistency.npz for fused-face part ownership. This never
changes the SDF or executes 0103 cleanup; it writes preview PLYs and masks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.sparse.csgraph import connected_components

DEFAULT_BANDS = (0.01, 0.02, 0.03, 0.05)


def owner_plan(common_yaml):
    cfg = yaml.safe_load(Path(common_yaml).read_text(encoding='utf-8'))
    # Use the SDF's canonical ownership resolver (including part ordering).
    # Import the standalone module without loading app/__init__.py, which
    # imports the neural agents and their GPU dependencies.
    app_dir = str(Path(__file__).resolve().parents[1] / 'src' / 'app')
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    from root_leaf_combination import build_root_leaf_plan

    plan = build_root_leaf_plan(cfg['adaptations'], cfg['root_leaves'])
    if plan is None:
        raise ValueError('Common YAML requires root_leaves for UDF consensus')
    part_names = list(plan.part_names)
    part_ids = {name: i for i, name in enumerate(part_names)}
    assignment = {index: part_ids[part]
                  for index, part in plan.item_to_part.items()}
    return part_names, assignment

def find_one(directory, pattern):
    matches = sorted(Path(directory).glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f'Expected exactly one {directory}/{pattern}, found {len(matches)}')
    return matches[0]


def read_pointcloud(path):
    obj = trimesh.load(str(path), process=False)
    if not isinstance(obj, (trimesh.points.PointCloud, trimesh.Trimesh)):
        raise ValueError(f'Expected point cloud or mesh: {path}: {type(obj)}')
    return np.asarray(obj.vertices, dtype=np.float64)


def get_surface_samples(path, max_samples=500000):
    mesh = trimesh.load(str(path), force='mesh', process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f'Expected triangle UDF mesh: {path}')
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    pts = np.concatenate([vertices, centers])
    normal = np.concatenate([np.asarray(mesh.vertex_normals, dtype=np.float64),
                             np.asarray(mesh.face_normals, dtype=np.float64)])
    if len(pts) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(pts), max_samples, replace=False)
        pts, normal = pts[idx], normal[idx]
    valid = np.isfinite(pts).all(axis=1) & np.isfinite(normal).all(axis=1)
    pts, normal = pts[valid], normal[valid]
    norms = np.linalg.norm(normal, axis=1)
    normal[norms > 1e-10] /= norms[norms > 1e-10, None]
    normal[norms <= 1e-10] = 0
    return pts, normal


def nearest_surface(centers, sdf_normals, pts, normals, radius, normal_dot=.55):
    result = np.zeros(len(centers), bool)
    distances = np.full(len(centers), np.inf)
    if not len(pts) or not len(centers):
        return result, distances
    tree = cKDTree(pts)
    for first in range(0, len(centers), 60000):
        last = min(len(centers), first + 60000)
        d, idx = tree.query(centers[first:last], k=min(12, len(pts)),
                            distance_upper_bound=radius, workers=-1)
        if np.asarray(d).ndim == 1:
            d, idx = d[:, None], idx[:, None]
        ok = np.isfinite(d) & (idx < len(pts))
        distances[first:last] = np.where(ok, d, np.inf).min(axis=1)
        safe = np.minimum(idx, len(pts) - 1)
        dots = np.abs(np.einsum('ijk,ik->ij', normals[safe], sdf_normals[first:last]))
        has_normal = np.linalg.norm(normals[safe], axis=2) > 1e-10
        result[first:last] = (ok & has_normal & (dots >= normal_dot)).any(axis=1)
    return result, distances


def near_points(centers, pts, radius):
    if not len(pts) or not len(centers):
        return np.zeros(len(centers), bool)
    return np.isfinite(cKDTree(pts).query(centers, distance_upper_bound=radius,
                                         workers=-1)[0])


def constrained_edges(mesh, part_idx, normal_dot=.84):
    edges = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if len(edges) == 0:
        return edges.reshape(0, 2)
    ns = np.asarray(mesh.face_normals)
    good = (part_idx[edges[:, 0]] == part_idx[edges[:, 1]])
    good &= np.einsum('ij,ij->i', ns[edges[:, 0]], ns[edges[:, 1]]) >= normal_dot
    return edges[good]


def grow(mask, edges, hops):
    out = mask.copy()
    if len(edges) == 0:
        return out
    u, v = edges.T
    for _ in range(max(0, hops)):
        prev = out.copy()
        out[u] |= prev[v]
        out[v] |= prev[u]
        if np.array_equal(prev, out):
            break
    return out


def connected_face_groups(mask, edges):
    ids = np.flatnonzero(mask)
    if not len(ids):
        return []
    inv = np.full(len(mask), -1, np.int64)
    inv[ids] = np.arange(len(ids))
    selected = edges[mask[edges[:, 0]] & mask[edges[:, 1]]]
    if len(selected):
        rows = np.concatenate([inv[selected[:, 0]], inv[selected[:, 1]]])
        cols = np.concatenate([inv[selected[:, 1]], inv[selected[:, 0]]])
        graph = sparse.coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)),
                                  shape=(len(ids), len(ids))).tocsr()
        _, labels = connected_components(graph, directed=False)
    else:
        labels = np.arange(len(ids))
    return [ids[labels == k] for k in np.unique(labels)]


def subsets(mesh, mask, path):
    ids = np.flatnonzero(mask)
    if len(ids) == 0:
        return
    result = trimesh.Trimesh(vertices=np.asarray(mesh.vertices),
                             faces=np.asarray(mesh.faces)[ids], process=False)
    result.remove_unreferenced_vertices()
    result.export(str(path))


def run(*, sdf, udf_root, owner_npz, common_yaml, out, surface_radius=.025,
        debug_radius=.025, min_mesh_support_fraction=.05, normal_dot=.55,
        fill_hops=2, min_faces=80, min_area_fraction=.004,
        max_plane_rms=.025, normal_coherent=.87, max_near_fraction=.35,
        seam_protect_hops=2, bands=DEFAULT_BANDS,
        apply_support_cut=False, cut_policy='cap_candidates'):
    if cut_policy not in {'cap_candidates', 'all_unsupported'}:
        raise ValueError(f'Unsupported multiband cut policy: {cut_policy}')
    sdf, udf_root, owner_npz, out = map(Path, (sdf, udf_root, owner_npz, out))
    mesh = trimesh.load(str(sdf), force='mesh', process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError('No valid fused SDF triangle mesh')
    with np.load(owner_npz) as data:
        part_idx = np.asarray(data['part_index'], np.int64)
    if part_idx.shape != (len(mesh.faces),):
        raise ValueError('0100 part_index shape does not match fused SDF face order')
    part_names, assignment = owner_plan(common_yaml)
    if np.any((part_idx < -1) | (part_idx >= len(part_names))):
        raise ValueError('part_index outside common YAML part list')
    if list(bands) != sorted(bands):
        raise ValueError('Debug bands must be ascending')

    pts_sdf = np.asarray(mesh.triangles_center)
    ns_sdf = np.asarray(mesh.face_normals)
    n = len(mesh.faces)
    mesh_support = np.zeros(n, bool)
    cloud_presence = np.zeros((len(bands), n), bool)
    mesh_support_part = {}
    reports = []
    for part_i, part in enumerate(part_names):
        ids = np.flatnonzero(part_idx == part_i)
        if len(ids) == 0:
            reports.append({'part': part, 'faces': 0})
            continue
        owner_ids = [k for k, v in assignment.items() if v == part_i]
        per_owner = []
        for owner in owner_ids:
            surface_path = find_one(udf_root, f'{owner}_direct_*.ply')
            pts, normals = get_surface_samples(surface_path)
            support, distances = nearest_surface(pts_sdf[ids], ns_sdf[ids],
                                                 pts, normals, surface_radius, normal_dot)
            mesh_support[ids] |= support
            for bi, band in enumerate(bands):
                point_path = find_one(udf_root / 'udf_debug',
                                      f'{owner}_*_near_{band:.3f}.ply')
                cloud_presence[bi, ids] |= near_points(
                    pts_sdf[ids], read_pointcloud(point_path), debug_radius)
            per_owner.append({'item': int(owner), 'surface_file': str(surface_path),
                              'surface_samples': int(len(pts)),
                              'surface_support_faces': int(support.sum()),
                              'median_nearest_surface_world': (
                                  float(np.median(distances[np.isfinite(distances)]))
                                  if np.any(np.isfinite(distances)) else None)})
        fraction = float(np.mean(mesh_support[ids]))
        mesh_support_part[part_i] = fraction >= min_mesh_support_fraction
        reports.append({'part': part, 'faces': int(len(ids)),
                        'mesh_supported': int(mesh_support[ids].sum()),
                        'mesh_supported_fraction': fraction,
                        'debug_near_fraction_by_band': {
                            f'{b:.3f}': float(cloud_presence[i, ids].mean())
                            for i, b in enumerate(bands)},
                        'alignment_ok': bool(mesh_support_part[part_i]),
                        'owners': per_owner})
        print(f'[consensus] {part}: mesh support {fraction:.1%}; '
              f'near <= {bands[-1]:.3f} {cloud_presence[-1, ids].mean():.1%}', flush=True)

    # The 4 clouds are nested and MUST NOT be summed as independent votes.
    if np.any(cloud_presence[:-1] & ~cloud_presence[1:]):
        raise ValueError('Nested UDF debug point cloud bands were not monotone')

    same = constrained_edges(mesh, part_idx)
    supported = grow(mesh_support, same, fill_hops)
    unknown_ownership = part_idx < 0
    unsupported = ~supported

    # Exclude seams between body and sleeves, including a small adjacency band.
    edges = np.asarray(mesh.face_adjacency, np.int64)
    seam = np.zeros(n, bool)
    if len(edges):
        cross = edges[part_idx[edges[:, 0]] != part_idx[edges[:, 1]]]
        if len(cross):
            seam[cross.ravel()] = True
            seam = grow(seam, edges, seam_protect_hops)

    candidate = np.zeros(n, bool)
    cap_like = np.zeros(n, bool)
    areas, normals, centers = np.asarray(mesh.area_faces), ns_sdf, pts_sdf
    cap_regions = []
    for indices in connected_face_groups(unsupported & ~unknown_ownership, same):
        owner = int(part_idx[indices[0]])
        area = float(areas[indices].sum())
        if len(indices) < min_faces or area < mesh.area * min_area_fraction:
            continue
        avg = (normals[indices] * areas[indices, None]).sum(axis=0)
        norm = float(np.linalg.norm(avg))
        if norm <= 1e-12:
            continue
        avg /= norm
        coherence = float(np.mean(normals[indices] @ avg))
        center = np.average(centers[indices], weights=areas[indices], axis=0)
        rms = float(np.sqrt(np.average(((centers[indices] - center) @ avg) ** 2,
                                       weights=areas[indices])))
        near = float(np.mean(cloud_presence[-1, indices]))
        protected = float(np.mean(seam[indices]))
        geometry_plausible = bool(mesh_support_part.get(owner, False)
                                  and coherence >= normal_coherent
                                  and rms <= max_plane_rms)
        if geometry_plausible:
            cap_like[indices] = True
        accepted = bool(geometry_plausible and near <= max_near_fraction)
        cap_regions.append({'part': part_names[owner], 'faces': int(len(indices)),
                            'area': area, 'normal_coherence': coherence,
                            'plane_rms_world': rms,
                            'near_loose_fraction': near,
                            'seam_protected_fraction': protected,
                            'candidate_geometry_plausible': geometry_plausible,
                            'candidate_accepted': accepted})
        if accepted:
            candidate[indices] = True
    candidate &= ~seam
    cap_like &= ~seam
    uncertain = unsupported & ~candidate
    if not np.any(supported):
        raise ValueError('No matching UDF mesh support; inspect coordinate frames')
    if apply_support_cut:
        bad_parts = [p['part'] for p in reports
                     if p.get('faces', 0) > 0 and not p['alignment_ok']]
        if bad_parts:
            raise ValueError('Refusing to cut: poor UDF/SDF alignment for '
                             + ', '.join(bad_parts))

    out.mkdir(parents=True, exist_ok=True)
    for name, mask in [('supported', supported),
                       ('unsupported_candidate', candidate),
                       ('geometry_cap_like', cap_like),
                       ('uncertain', uncertain),
                       ('unsupported_raw', unsupported),
                       ('preview_kept', ~candidate)]:
        subsets(mesh, mask, out / f'{name}.ply')
    # Missing UDF evidence is *unknown*, not proof of empty space. Default to
    # cutting only supported, planar, low-near-evidence cap candidates.
    # Strict historical removal of every unsupported face remains opt-in.
    cut_kept = (~candidate if cut_policy == 'cap_candidates' else supported)
    if apply_support_cut:
        subsets(mesh, cut_kept, out / 'fused_multiband_support_kept.ply')
        subsets(mesh, ~cut_kept, out / 'fused_multiband_support_removed.ply')
    np.savez_compressed(out / 'consensus.npz',
                        mesh_support=mesh_support, supported=supported,
                        geometry_cap_like=cap_like,
                        near_by_band=cloud_presence, candidate=candidate,
                        uncertain=uncertain, part_index=part_idx,
                        cut_kept=cut_kept)
    report = {'source_sdf': str(sdf), 'udf_root': str(udf_root),
              'ownership_npz': str(owner_npz), 'source_faces': n,
              'cut_mode': 'multiband_support' if apply_support_cut else 'preview_only',
              'cut_policy': cut_policy,
              'multiband_support_kept_faces': int(cut_kept.sum()),
              'multiband_support_removed_faces': int((~cut_kept).sum()),
              'bands': list(bands), 'surface_radius_world': surface_radius,
              'debug_radius_world': debug_radius, 'supported_faces': int(supported.sum()),
              'unsupported_candidate_faces': int(candidate.sum()),
              'geometry_cap_like_faces': int(cap_like.sum()),
              'uncertain_faces': int(uncertain.sum()), 'protected_seam_faces': int(seam.sum()),
              'per_part': reports, 'candidate_region_details': cap_regions,
              'warnings': [
                  'Non-destructive output: never modifies original SDF or performs 0103 cleanup.',
                  ('Strict mode removes every face without UDF support.'
                   if cut_policy == 'all_unsupported' else
                   'Default conservative cut removes only cap candidates; uncertain faces remain.'),
                  'Inspect cut mesh for scattered valid-surface holes before using downstream.',
                  'near_0.010...0.050 are nested point sets, not independent surfaces.',
                  'A missing UDF point is not in itself proof of a physical opening.',
                  'SDF/UDF geometry may be displaced where UDF disables SDF snug/detail.',
                  'Flat unsupported fabric can resemble a cap; manually inspect candidates.',
                  'Face order and geometry must exactly match the supplied 0100 NPZ.',
              ]}
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'[consensus] supported={supported.sum()} candidate={candidate.sum()} '
          f'uncertain={uncertain.sum()} policy={cut_policy} '
          f'kept={cut_kept.sum()} removed={(~cut_kept).sum()} -> {out}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdf', required=True, type=Path)
    parser.add_argument('--udf-root', required=True, type=Path,
                        help='Contains *_direct_*.ply and udf_debug/*_near_*.ply')
    parser.add_argument('--ownership-npz', required=True, type=Path)
    parser.add_argument('--common-yaml', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--surface-radius', type=float, default=.025)
    parser.add_argument('--debug-radius', type=float, default=.025)
    parser.add_argument('--min-mesh-support-fraction', type=float, default=.05)
    parser.add_argument('--normal-dot', type=float, default=.55)
    parser.add_argument('--fill-hops', type=int, default=2)
    parser.add_argument('--min-faces', type=int, default=80)
    parser.add_argument('--min-area-fraction', type=float, default=.004)
    parser.add_argument('--max-plane-rms', type=float, default=.025)
    parser.add_argument('--normal-coherent', type=float, default=.87)
    parser.add_argument('--max-near-fraction', type=float, default=.35)
    parser.add_argument('--seam-protect-hops', type=int, default=2)
    parser.add_argument('--apply-support-cut', action='store_true',
                        help='Export a cut with the selected support policy')
    parser.add_argument('--cut-policy', choices=('cap_candidates', 'all_unsupported'),
                        default='cap_candidates',
                        help='Conservative caps-only cut (default) or historical strict cut')
    args = parser.parse_args()
    run(sdf=args.sdf, udf_root=args.udf_root,
        owner_npz=args.ownership_npz, common_yaml=args.common_yaml,
        out=args.out, surface_radius=args.surface_radius,
        debug_radius=args.debug_radius,
        min_mesh_support_fraction=args.min_mesh_support_fraction,
        normal_dot=args.normal_dot, fill_hops=args.fill_hops,
        min_faces=args.min_faces, min_area_fraction=args.min_area_fraction,
        max_plane_rms=args.max_plane_rms,
        normal_coherent=args.normal_coherent,
        max_near_fraction=args.max_near_fraction,
        seam_protect_hops=args.seam_protect_hops,
        apply_support_cut=args.apply_support_cut,
        cut_policy=args.cut_policy)


if __name__ == '__main__':
    main()
