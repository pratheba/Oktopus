"""CPU tests: sibling root/leaf surfaces remain unstitched after UDF filtering."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pytest
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'src' / 'app'))
from root_leaf_combination import build_root_leaf_plan, export_root_leaf_scene
from udf_root_leaf_multiband import run


def fixture_paths(tmp_path):
    cfg = {
        'adaptations': [
            {'name': 'body', 'target_key': 'toy|body', 'accessory_key': 'sleeve|body',
             'src_0': 0.0, 'src_1': 1.0, 'tgt_0': 0.0, 'tgt_1': 1.0, 'mode': 'direct',
             'cut_avatar': False},
            {'name': 'l_arm', 'target_key': 'toy|l_arm', 'accessory_key': 'sleeve|arm',
             'src_0': 0.0, 'src_1': 1.0, 'tgt_0': 0.0, 'tgt_1': 1.0, 'mode': 'direct'},
            {'name': 'r_arm', 'target_key': 'toy|r_arm', 'accessory_key': 'sleeve|arm',
             'src_0': 0.0, 'src_1': 1.0, 'tgt_0': 0.0, 'tgt_1': 1.0, 'mode': 'direct'},
        ],
        'root_leaves': {'output_mode': 'separate_parts', 'parts': {
            'body': {'adaptation_name': 'body'},
            'l_arm': {'adaptation_name': 'l_arm', 'attach_to': 'body'},
            'r_arm': {'adaptation_name': 'r_arm', 'attach_to': 'body'},
        }}
    }
    common = tmp_path / 'common.yaml'
    common.write_text(yaml.safe_dump(cfg))
    plan = build_root_leaf_plan(cfg['adaptations'], cfg['root_leaves'])
    # Deliberately overlapping lobes. They must never be unified.
    meshes = {}
    for i, part in enumerate(plan.part_names):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        mesh.apply_translation([i * 0.3, 0, 0])
        meshes[part] = mesh
    sdf = tmp_path / 'sdf_shape'
    sdf.mkdir()
    export_root_leaf_scene(meshes, sdf, 'test', plan)
    udf = tmp_path / 'udf_shape'
    (udf / 'udf_debug').mkdir(parents=True)
    for i, part in enumerate(plan.part_names):
        mesh = meshes[part]
        if part == 'l_arm':
            faces = mesh.faces[mesh.triangles_center[:,2] > 0.1]
            evidence = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=faces,
                                       process=False)
            evidence.remove_unreferenced_vertices()
        else:
            evidence = mesh
        evidence.export(udf / f'{i}_direct_test.ply')
        points = trimesh.points.PointCloud(np.asarray(mesh.vertices))
        for band in (0.01, 0.02, 0.03, 0.05):
            points.export(udf / 'udf_debug' / f'{i}_shape_near_{band:.3f}.ply')
    (udf / 'udf_only_consensus_provenance.json').write_text(json.dumps({
        'common_sha256': hashlib.sha256(common.read_bytes()).hexdigest()
    }))
    return common, sdf, udf


def test_removes_unsupported_faces_without_stitching(tmp_path):
    common, sdf, udf = fixture_paths(tmp_path)
    out = tmp_path / 'out'
    report = run(sdf_shape=sdf, udf_root=udf, common_yaml=common, out=out,
                 surface_radius=0.07, normal_dot=.5, fill_hops=0)
    assert report['mode'] == 'root_leaf_multiband_unstitched'
    assert report['removed_faces'] > 0
    assert report['kept_faces'] < report['source_faces']
    results = {r['part']: r for r in report['parts']}
    assert results['body']['removed_faces'] == 0
    assert results['r_arm']['removed_faces'] == 0
    assert results['l_arm']['removed_faces'] > 0
    for part in ('body', 'l_arm', 'r_arm'):
        assert (out / 'riggable_parts' / (part + '.ply')).is_file()
    combined = out / 'riggable_UNSTITCHED_multiband_kept.ply'
    assert combined.is_file()
    header = combined.read_bytes().split(b'end_header\n',1)[0]
    assert b'unstitched_root_leaf_assembly true' in header
    assert header.count(b'property int part_id') == 2
    glb = trimesh.load(str(out / 'riggable_multiband_kept.glb'), force='scene')
    assert len(glb.geometry) == 3
    assert report['part_names'] == ['body', 'l_arm', 'r_arm']
    with np.load(out / 'masks' / 'l_arm.npz') as masks:
        assert np.any(masks['uncertain'])
        assert np.all(masks['supported'] == ~masks['uncertain'])


def test_mismatched_common_yaml_refused(tmp_path):
    common, sdf, udf = fixture_paths(tmp_path)
    config = yaml.safe_load(common.read_text())
    config['adaptations'][0]['cut_avatar'] = True
    common.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='fingerprint'):
        run(sdf_shape=sdf, udf_root=udf, common_yaml=common, out=tmp_path / 'out')


def test_missing_or_different_udf_provenance_refused(tmp_path):
    common, sdf, udf = fixture_paths(tmp_path)
    (udf / 'udf_only_consensus_provenance.json').unlink()
    with pytest.raises(ValueError, match='provenance'):
        run(sdf_shape=sdf, udf_root=udf, common_yaml=common, out=tmp_path / 'out')


def test_no_deleting_input_directory(tmp_path):
    common, sdf, udf = fixture_paths(tmp_path)
    with pytest.raises(ValueError, match='overlaps'):
        run(sdf_shape=sdf, udf_root=udf, common_yaml=common, out=sdf / 'bad')


def test_yaml_only_aligned_stamp_validated_without_environment(tmp_path, monkeypatch):
    from shared_deformation_0117 import BINDING, SETTING, SWITCH, SDFDeformationJournal, binding_for_sdf
    from udf_root_leaf_multiband import _check_sources, _get_plan
    monkeypatch.delenv(SWITCH, raising=False)
    common, sdf, udf = fixture_paths(tmp_path)
    cfg = yaml.safe_load(common.read_text())
    items = cfg['adaptations']
    journal = SDFDeformationJournal(sdf, items, {}, 256)
    for i, item in enumerate(items):
        journal.record(i, item, item, [])
    journal.finish(root_parts=True)
    binding = binding_for_sdf(sdf, items, {}, config={SETTING: True})
    stamp_file = udf / 'udf_only_consensus_provenance.json'
    stamp = json.loads(stamp_file.read_text())
    stamp[BINDING] = binding
    stamp_file.write_text(json.dumps(stamp))
    plan = _get_plan(common)
    _check_sources(sdf, udf, common, plan)
    stamp[BINDING]['sha256'] = 'wrong'
    stamp_file.write_text(json.dumps(stamp))
    with pytest.raises(ValueError, match='not aligned'):
        _check_sources(sdf, udf, common, plan)
    stamp[BINDING] = None
    stamp_file.write_text(json.dumps(stamp))
    monkeypatch.setenv(SWITCH, '1')
    _check_sources(sdf, udf, common, plan)
