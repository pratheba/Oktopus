"""CPU-only regression for the supported-only 0100 cut, without 0103."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import trimesh
import yaml

FILE = Path(__file__).resolve().parents[1] / 'tools' / 'udf_debug_band_consensus_preview.py'
spec = importlib.util.spec_from_file_location('udf_consensus_for_0100', FILE)
consensus = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = consensus
spec.loader.exec_module(consensus)


def test_multiband_support_removes_caps_and_preserves_sdf_wall(tmp_path):
    sdf_mesh = trimesh.creation.cylinder(radius=0.5, height=2.0, sections=128)
    surface_faces = np.abs(sdf_mesh.face_normals[:, 2]) < 0.5
    sdf = tmp_path / 'sdf.ply'
    sdf_mesh.export(sdf)
    udf_root = tmp_path / 'udf'
    (udf_root / 'udf_debug').mkdir(parents=True)
    consensus.subsets(sdf_mesh, surface_faces, udf_root / '0_direct_puffer_body.ply')
    udf_mesh = trimesh.load(str(udf_root / '0_direct_puffer_body.ply'), process=False)
    points = np.asarray(udf_mesh.vertices)
    for threshold, step in [(0.01, 8), (0.02, 4), (0.03, 2), (0.05, 1)]:
        trimesh.PointCloud(points[::step]).export(
            udf_root / 'udf_debug' / f'0_puffer_body_near_{threshold:.3f}.ply')
    own = tmp_path / 'consistency.npz'
    np.savez(own, part_index=np.zeros(len(sdf_mesh.faces), dtype=int))
    common = tmp_path / 'common.yaml'
    common.write_text(yaml.safe_dump({
        'adaptations': [{'name': 'body'}],
        'root_leaves': {'parts': {'body': {'adaptation_indices': [0]}}}}),
        encoding='utf-8')
    out = tmp_path / 'out'
    report = consensus.run(sdf=sdf, udf_root=udf_root,
                           owner_npz=own, common_yaml=common, out=out,
                           apply_support_cut=True,
                           cut_policy='all_unsupported')
    with np.load(out / 'consensus.npz') as data:
        supported = data['supported']
        assert supported[surface_faces].mean() > 0.95
        assert (~supported[~surface_faces]).mean() > 0.9
        assert report['multiband_support_kept_faces'] == int(supported.sum())
        assert report['multiband_support_removed_faces'] == int((~supported).sum())
        assert report['cut_mode'] == 'multiband_support'
    kept = trimesh.load(out / 'fused_multiband_support_kept.ply', force='mesh', process=False)
    removed = trimesh.load(out / 'fused_multiband_support_removed.ply', force='mesh', process=False)
    assert len(kept.faces) == report['multiband_support_kept_faces']
    assert len(removed.faces) == report['multiband_support_removed_faces']
    assert len(kept.faces) + len(removed.faces) == len(sdf_mesh.faces)
    assert (out / 'preview_kept.ply').exists()  # legacy diagnostic unchanged


def test_0100_runner_can_reuse_consistency_without_model(tmp_path):
    """The user-facing 0100 runner must not start network inference in reuse mode."""
    import json
    import shutil
    import subprocess

    root = tmp_path / 'project'
    (root / 'tools').mkdir(parents=True)
    source_tools = Path(__file__).resolve().parents[1] / 'tools'
    for name in ('udf_run_direct.py', 'udf_debug_band_consensus_preview.py'):
        shutil.copyfile(source_tools / name, root / 'tools' / name)
    (root / 'src/app').mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] /
                    'src/app/root_leaf_combination.py',
                    root / 'src/app/root_leaf_combination.py')
    yaml_dir = root / 'exp/train/manipulation'
    yaml_dir.mkdir(parents=True)
    (yaml_dir / 'generated.yaml').write_text('adaptations: []\n')
    sdf_dir = root / 'inference/4M/sdf256/shape'
    sdf_dir.mkdir(parents=True)
    (sdf_dir / 'riggable_parts').mkdir()
    (sdf_dir / 'root_leaves_ownership.json').write_text('{}')
    sdf_mesh = trimesh.creation.cylinder(radius=0.5, height=2.0, sections=64)
    side = np.abs(sdf_mesh.face_normals[:, 2]) < 0.5
    sdf_path = sdf_dir / 'riggable_fused_sdf_exterior.ply'
    sdf_mesh.export(sdf_path)

    udf_root = root / 'inference/4M/udf_only256/shape'
    (udf_root / 'udf_debug').mkdir(parents=True)
    consensus.subsets(sdf_mesh, side, udf_root / '0_direct_body.ply')
    pts = np.asarray(trimesh.load(udf_root / '0_direct_body.ply',
                                  process=False).vertices)
    for band in (0.01, 0.02, 0.03, 0.05):
        trimesh.PointCloud(pts).export(
            udf_root / 'udf_debug' / f'0_body_near_{band:.3f}.ply')

    common = root / 'common.yaml'
    common.write_text(yaml.safe_dump({
        'adaptations': [{'name': 'body'}],
        'root_leaves': {'parts': {'body': {'adaptation_indices': [0]}}}}))
    direct = root / 'prior_0100'
    direct.mkdir()
    np.savez(direct / 'consistency.npz',
             part_index=np.zeros(len(sdf_mesh.faces), dtype=int))
    (direct / 'report.json').write_text(json.dumps({
        'source_fused_sdf': str(sdf_path)}))
    cmd = [sys.executable, str(root / 'tools/udf_run_direct.py'),
           '--sdf-run', 'sdf256', '--out', 'support_only', '--shape', 'shape',
           '--model-size', '4M', '--yaml', 'generated.yaml',
           '--parts', 'body', '--skip-connected-cleanup',
           '--cut-mode', 'multiband_support',
           '--multiband-cut-policy', 'all_unsupported',
           '--udf-only-root', str(udf_root), '--common-yaml', str(common),
           '--reuse-consistency', str(direct / 'consistency.npz')]
    result = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr
    out = root / 'inference/4M/support_only/shape/udf_direct_fused_0100/multiband_support'
    with (out / 'report.json').open() as f:
        report = json.load(f)
    assert report['multiband_support_kept_faces'] > 0
    assert report['multiband_support_removed_faces'] > 0
    assert (out / 'fused_multiband_support_kept.ply').exists()
    assert not (root / 'inference/4M/support_only/shape/udf_connected_final_0106').exists()


def test_conservative_cut_keeps_uncertain_unsupported_faces(tmp_path):
    """Incomplete UDF evidence is not proof that the SDF surface is a cap."""
    sdf_mesh = trimesh.creation.cylinder(radius=0.5, height=2.0, sections=64)
    side = np.abs(sdf_mesh.face_normals[:, 2]) < 0.5
    sdf = tmp_path / 'sdf.ply'
    sdf_mesh.export(sdf)
    udf_root = tmp_path / 'udf'
    (udf_root / 'udf_debug').mkdir(parents=True)
    consensus.subsets(sdf_mesh, side, udf_root / '0_direct_body.ply')
    pts = np.asarray(trimesh.load(udf_root / '0_direct_body.ply',
                                  process=False).vertices)
    for band in (0.01, 0.02, 0.03, 0.05):
        trimesh.PointCloud(pts).export(
            udf_root / 'udf_debug' / f'0_body_near_{band:.3f}.ply')
    own = tmp_path / 'ownership.npz'
    np.savez(own, part_index=np.zeros(len(sdf_mesh.faces), dtype=int))
    common = tmp_path / 'common.yaml'
    common.write_text(yaml.safe_dump({
        'adaptations': [{'name': 'body'}],
        'root_leaves': {'parts': {'body': {'adaptation_indices': [0]}}}}))
    out = tmp_path / 'conservative'
    # The cap faces are unsupported, but each cap has fewer than 80 faces;
    # deliberately classify them as uncertain rather than accepted candidates.
    report = consensus.run(sdf=sdf, udf_root=udf_root,
                           owner_npz=own, common_yaml=common, out=out,
                           apply_support_cut=True)
    assert report['cut_policy'] == 'cap_candidates'
    assert report['multiband_support_kept_faces'] == len(sdf_mesh.faces)
    assert report['multiband_support_removed_faces'] == 0
    with np.load(out / 'consensus.npz') as data:
        assert data['supported'][side].mean() > 0.95
        assert np.any(~data['supported'])
        assert np.all(data['cut_kept'])


def test_conservative_cut_removes_only_validated_caps(tmp_path):
    """A sufficiently large planar cap is removed with conservative policy."""
    sdf_mesh = trimesh.creation.cylinder(radius=0.5, height=2.0, sections=128)
    side = np.abs(sdf_mesh.face_normals[:, 2]) < 0.5
    sdf = tmp_path / 'sdf.ply'
    sdf_mesh.export(sdf)
    udf_root = tmp_path / 'udf'
    (udf_root / 'udf_debug').mkdir(parents=True)
    consensus.subsets(sdf_mesh, side, udf_root / '0_direct_body.ply')
    pts = np.asarray(trimesh.load(udf_root / '0_direct_body.ply',
                                  process=False).vertices)
    for band in (0.01, 0.02, 0.03, 0.05):
        trimesh.PointCloud(pts).export(
            udf_root / 'udf_debug' / f'0_body_near_{band:.3f}.ply')
    own = tmp_path / 'ownership.npz'
    np.savez(own, part_index=np.zeros(len(sdf_mesh.faces), dtype=int))
    common = tmp_path / 'common.yaml'
    common.write_text(yaml.safe_dump({
        'adaptations': [{'name': 'body'}],
        'root_leaves': {'parts': {'body': {'adaptation_indices': [0]}}}}))
    out = tmp_path / 'conservative'
    report = consensus.run(sdf=sdf, udf_root=udf_root,
                           owner_npz=own, common_yaml=common, out=out,
                           min_faces=15, min_area_fraction=.001,
                           max_plane_rms=.015, apply_support_cut=True)
    with np.load(out / 'consensus.npz') as data:
        np.testing.assert_array_equal(data['cut_kept'], ~data['candidate'])
        assert data['candidate'][~side].mean() > .90
        assert data['candidate'][side].mean() < .01
    assert report['multiband_support_removed_faces'] > 0
