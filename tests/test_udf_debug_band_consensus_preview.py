"""Synthetic cap vs fabric regression; no trained model or GPU required."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
import yaml

FILE = Path(__file__).resolve().parents[1] / 'tools' / 'udf_debug_band_consensus_preview.py'
spec = importlib.util.spec_from_file_location('udf_debug_band_consensus_preview', FILE)
consensus = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = consensus
spec.loader.exec_module(consensus)


def test_caps_cleared_wall_preserved_nested_bands(tmp_path):
    sdf = trimesh.creation.cylinder(radius=.5, height=2.0, sections=256)
    center = np.asarray(sdf.triangles_center)
    normal = np.asarray(sdf.face_normals)
    side = np.abs(normal[:, 2]) < .5
    sdf_path = tmp_path / 'sdf.ply'
    sdf.export(sdf_path)

    udf_root = tmp_path / 'udf'
    (udf_root / 'udf_debug').mkdir(parents=True)
    udf_mesh = consensus.subsets(sdf, side, udf_root / '0_direct_puffer_body.ply')
    ud = trimesh.load(str(udf_root / '0_direct_puffer_body.ply'), force='mesh', process=False)
    points = np.asarray(ud.vertices)
    for band, step in [(.01, 8), (.02, 4), (.03, 2), (.05, 1)]:
        trimesh.PointCloud(points[::step]).export(
            udf_root / 'udf_debug' / f'0_puffer_body_near_{band:.3f}.ply')
    np.savez(tmp_path / 'consistency.npz', part_index=np.zeros(len(sdf.faces), dtype=int))
    common = {'adaptations': [{'name': 'body'}],
              'root_leaves': {'parts': {'body': {'adaptation_indices': [0]}}}}
    (tmp_path / 'common.yaml').write_text(yaml.safe_dump(common), encoding='utf-8')
    report = consensus.run(sdf=sdf_path, udf_root=udf_root,
                           owner_npz=tmp_path / 'consistency.npz',
                           common_yaml=tmp_path / 'common.yaml',
                           out=tmp_path / 'out', min_faces=15,
                           min_area_fraction=.001, max_plane_rms=.015)
    with np.load(tmp_path / 'out' / 'consensus.npz') as data:
        cap = ~side
        assert data['candidate'][cap].mean() > .90
        assert data['candidate'][side].mean() < .01
        assert data['supported'][side].mean() > .95
        near = data['near_by_band']
        assert np.all(near[:-1] <= near[1:])
    assert report['unsupported_candidate_faces'] > 0
    assert (tmp_path / 'out' / 'supported.ply').exists()
    assert (tmp_path / 'out' / 'unsupported_candidate.ply').exists()
    assert not (tmp_path / 'out' / 'fused_multiscale_cut.ply').exists()
