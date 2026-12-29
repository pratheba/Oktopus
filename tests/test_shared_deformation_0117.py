"""CPU regression checks for the exact run-specific query field handoff."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in ('src', 'src/app', 'tools'):
    sys.path.insert(0, str(ROOT / p))
from shared_deformation_0117 import (BINDING, MANIFEST, SDFDeformationJournal,
    binding_for_sdf, bind_items, configure_query, seam_plan_from_items, restore_for_resume, enabled, SWITCH)
from snug_field_io import load_shared_snug_field
from seam_optimization import SeamCorrection, radius_scale_uv_at, angular_radius_scale_at
from root_leaf_combination import adaptation_fingerprint
from build_split_manipulation import bind_saved_deformation
from udf_only_assets import signature


@pytest.fixture(autouse=True)
def enable_alignment(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")


def inputs():
    a = dict(target_key='toy|body', accessory_key='src|body', wrap_radius=True,
             auto_avatar_snug_field=True)
    b = dict(target_key='toy|arm', accessory_key='src|arm', rigid_radius=True)
    groups = {'g': {'seam_optimization': {'enabled': True}}}
    field = dict(scale=np.array([[.9, 1.1], [.8, 1.2]]),
                 delta=np.array([[.01, -.02], [.03, -.04]]),
                 s_bins=np.array([0., 1.]), theta_bins=np.array([-np.pi, 0.]),
                 gap_field=np.ones((2, 2)), count=np.ones((2, 2), dtype=np.int32))
    seam = SeamCorrection(.5, .2, .1, -.02, position_uv=(.02, .03),
                          log_radius_scale_uv=(.1,.2), angular_log_radius_coeffs=(.1,.2))
    return [a, b], groups, field, seam


def run(tmp_path):
    items, groups, field, seam = inputs()
    j = SDFDeformationJournal(tmp_path, items, groups, 1024)
    j.record(0, items[0], dict(items[0], avatar_snug_scale_field=field,
                              sdf_localize_after_gate=True), [seam])
    j.record(1, items[1], items[1], [])
    j.finish()
    return j, items, groups, field, seam


def test_exact_roundtrip(tmp_path):
    j, items, groups, field, seam = run(tmp_path)
    binding = binding_for_sdf(tmp_path, items, groups)
    new = bind_items(binding, items, groups)
    assert adaptation_fingerprint(new) == adaptation_fingerprint(items)
    assert 'shared_snug_field' not in items[0]
    query = dict(new[0])
    p = configure_query(query, new[0])
    assert query['sdf_localize_after_gate'] is True
    for k, v in field.items():
        np.testing.assert_array_equal(load_shared_snug_field(p)[k], v)
    loaded = seam_plan_from_items(new)[0]
    s = np.linspace(.2, .8, 19)
    np.testing.assert_array_equal(radius_scale_uv_at(s, loaded), radius_scale_uv_at(s, [seam]))
    np.testing.assert_array_equal(angular_radius_scale_at(s, s, loaded), angular_radius_scale_at(s, s, [seam]))
    assert configure_query(dict(new[1]), new[1]) is None


def test_wrong_run_or_changed_geometry(tmp_path):
    j, items, groups, field, seam = run(tmp_path)
    old = binding_for_sdf(tmp_path, items, groups)
    with pytest.raises(ValueError, match='does not match'):
        binding_for_sdf(tmp_path, items, {'different': {}})
    with pytest.raises(ValueError, match='does not match'):
        binding_for_sdf(tmp_path, list(reversed(items)), groups)
    SDFDeformationJournal(tmp_path, items, groups, 512)
    with pytest.raises(ValueError, match='changed'):
        bind_items(old, items, groups)
    with pytest.raises(ValueError, match='incomplete'):
        binding_for_sdf(tmp_path, items, groups)


def test_missing_or_invalid_field(tmp_path):
    items, groups, field, seam = inputs()
    with pytest.raises(ValueError, match='Missing'):
        binding_for_sdf(tmp_path, items, groups)
    j = SDFDeformationJournal(tmp_path, items, groups, 256)
    j.record(0, items[0], items[0], [])
    j.record(1, items[1], items[1], [])
    j.finish()
    with pytest.raises(ValueError, match='not_built'):
        binding_for_sdf(tmp_path, items, groups)


def test_corrupt_field(tmp_path):
    j, items, groups, field, seam = run(tmp_path)
    (tmp_path / j.data['items']['0']['field']).write_bytes(b'broken')
    with pytest.raises(ValueError, match='changed'):
        binding_for_sdf(tmp_path, items, groups)


def test_static_legacy_and_inert_snug(tmp_path, monkeypatch):
    items, groups, field, seam = inputs()
    monkeypatch.setenv(SWITCH, "0")
    assert binding_for_sdf(tmp_path, [items[1]], {}) is None
    monkeypatch.setenv(SWITCH, "1")
    with pytest.raises(ValueError, match="Missing"):
        binding_for_sdf(tmp_path, [items[1]], {})
    j = SDFDeformationJournal(tmp_path, items, {}, 256)
    j.record(0, items[0], dict(items[0], auto_avatar_snug_field=False), [])
    j.record(1, items[1], items[1], [])
    j.finish()
    bound = bind_items(binding_for_sdf(tmp_path, items, {}), items, {})
    assert seam_plan_from_items(bound) == {}
    q = dict(bound[0])
    assert configure_query(q, bound[0]) is None and not q['auto_avatar_snug_field']


def test_builder_and_0114_recovery(tmp_path):
    j, items, groups, field, seam = run(tmp_path / 'old')
    cfg = {'adaptations': items, 'blend_groups': groups}
    bind_saved_deformation(cfg, j.output / 'root_leaves_ownership.json')
    original_binding = cfg[BINDING]
    recovered = restore_for_resume(j.run_manifest, tmp_path / 'recovered')
    recovered.finish()
    new_binding = binding_for_sdf(recovered.output, items, groups)
    assert new_binding != original_binding
    q = bind_items(new_binding, items, groups)
    np.testing.assert_array_equal(load_shared_snug_field(configure_query(dict(q[0]), q[0]))['scale'], field['scale'])
    assert adaptation_fingerprint(items) == adaptation_fingerprint(q)


def test_mesh_identity(tmp_path):
    j, items, groups, field, seam = run(tmp_path)
    fused = tmp_path / 'riggable_fused_sdf_exterior.ply'
    fused.write_text('mesh')
    j.finish(fused=True)
    binding_for_sdf(tmp_path, items, groups)
    fused.write_text('new mesh')
    with pytest.raises(ValueError, match='mesh or ownership'):
        binding_for_sdf(tmp_path, items, groups)


def test_cache_signature_and_runtime_loaders(tmp_path, monkeypatch):
    from agent_3dvec_udf import AgentUDF
    from agent_3dvec_udf_cut import AgentUDFCut
    monkeypatch.delenv('UDF_SDF_SHAPE_DIR', raising=False)
    monkeypatch.delenv('UDF_ALLOW_UNALIGNED', raising=False)
    j, items, groups, field, seam = run(tmp_path / 'sdf')
    cfg = {'adaptations': items, 'blend_groups': groups}
    common = tmp_path / 'common.yaml'
    combined = tmp_path / 'combined.yaml'
    model = tmp_path / 'model.yaml'
    common.write_text(yaml.safe_dump(cfg))
    bind_saved_deformation(cfg, j.output / 'root_leaves_ownership.json')
    combined.write_text(yaml.safe_dump(cfg))
    model.write_text('model: {}\n')
    args = SimpleNamespace(common_yaml=common, combined_yaml=combined, config=model,
                           checkpoint='final', resolution=1024, shape='toy')
    assert signature(args)[BINDING] == cfg[BINDING]
    for cls in (AgentUDF, AgentUDFCut):
        agent = cls.__new__(cls)
        bound, effective = agent._load_adaptations({'adapt_file': str(combined)})
        assert effective[BINDING] == cfg[BINDING]
        assert adaptation_fingerprint(bound) == adaptation_fingerprint(items)
        assert seam_plan_from_items(bound)[0][0].source_s == seam.source_s
        with pytest.raises(ValueError, match='UDF requires SDF snug fields'):
            agent._load_adaptations({'adapt_file': str(common)})
    SDFDeformationJournal(j.output, items, groups, 512)
    with pytest.raises(ValueError, match='changed'):
        signature(args)


def test_opt_out_does_not_read_journal_or_bind_yaml(tmp_path, monkeypatch):
    items, groups, _, _ = inputs()
    monkeypatch.delenv(SWITCH, raising=False)
    assert not enabled()
    (tmp_path / MANIFEST).write_text('invalid JSON')
    assert binding_for_sdf(tmp_path, items, groups) is None
    cfg = {'adaptations': items, 'blend_groups': groups}
    bind_saved_deformation(cfg, tmp_path / 'root_leaves_ownership.json')
    assert BINDING not in cfg
    monkeypatch.setenv(SWITCH, '0')
    assert binding_for_sdf(tmp_path, items, groups) is None
    monkeypatch.setenv(SWITCH, '1')
    assert enabled()
    with pytest.raises(json.JSONDecodeError):
        binding_for_sdf(tmp_path, items, groups)


def test_legacy_udf_loader_ignores_stale_binding(tmp_path, monkeypatch):
    from agent_3dvec_udf import AgentUDF
    from agent_3dvec_udf_cut import AgentUDFCut
    items, groups, _, _ = inputs()
    monkeypatch.setenv(SWITCH, '0')
    monkeypatch.setenv('UDF_SDF_SHAPE_DIR', str(tmp_path / 'missing'))
    cfg = {'adaptations': items, 'blend_groups': groups,
           BINDING: {'manifest': 'missing', 'sha256': 'invalid'}}
    path = tmp_path / 'legacy.yaml'
    path.write_text(yaml.safe_dump(cfg))
    for cls in (AgentUDF, AgentUDFCut):
        loaded, config = cls.__new__(cls)._load_adaptations({'adapt_file': str(path)})
        assert BINDING not in config
        assert seam_plan_from_items(loaded) is None
        assert loaded[0]['auto_avatar_snug_field'] is True
        assert configure_query(dict(loaded[0]), loaded[0]) is None


def test_yaml_switch_overrides_environment_and_selects_only_0117(tmp_path, monkeypatch):
    from shared_deformation_0117 import SETTING
    from build_split_manipulation import make_explicit
    monkeypatch.setenv(SWITCH, '1')
    assert not enabled({SETTING: False})
    monkeypatch.setenv(SWITCH, '0')
    assert enabled({SETTING: True})
    with pytest.raises(ValueError, match='YAML boolean'):
        enabled({SETTING: 'false'})
    fixed = tmp_path / 'udf.yaml'
    fixed.write_text(yaml.safe_dump({'defaults': {SETTING: False, 'udf_keep': 1},
        'case_overrides': {'example': {SETTING: True, 'udf_keep': 2}}}))
    items, groups, _, _ = inputs()
    common = {'adaptations': items, 'blend_groups': groups}
    selected = make_explicit(fixed, common, deformation_case='example')
    assert enabled(selected) and selected['udf_keep'] == 1
    assert not enabled(make_explicit(fixed, common, deformation_case='other'))
    explicit = make_explicit(fixed, common, 'example', deformation_case='other')
    assert enabled(explicit) and explicit['udf_keep'] == 2
    assert adaptation_fingerprint(selected['adaptations']) == adaptation_fingerprint(items)


def test_yaml_only_binding_cache_and_both_agents(tmp_path, monkeypatch):
    from shared_deformation_0117 import SETTING
    from agent_3dvec_udf import AgentUDF
    from agent_3dvec_udf_cut import AgentUDFCut
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv('UDF_SDF_SHAPE_DIR', raising=False)
    j, items, groups, _, seam = run(tmp_path / 'sdf')
    common_cfg = {'adaptations': items, 'blend_groups': groups}
    common = tmp_path / 'common.yaml'
    combined = tmp_path / 'combined.yaml'
    model = tmp_path / 'model.yaml'
    common.write_text(yaml.safe_dump(common_cfg))
    cfg = dict(common_cfg, **{SETTING: True})
    bind_saved_deformation(cfg, j.output / 'root_leaves_ownership.json')
    assert cfg[BINDING] == binding_for_sdf(j.output, items, groups, config=cfg)
    combined.write_text(yaml.safe_dump(cfg))
    model.write_text('model: {}\n')
    args = SimpleNamespace(common_yaml=common, combined_yaml=combined, config=model,
                           checkpoint='final', resolution=1024, shape='toy')
    assert signature(args)[BINDING] == cfg[BINDING]
    for cls in (AgentUDF, AgentUDFCut):
        bound, effective = cls.__new__(cls)._load_adaptations({'adapt_file': str(combined)})
        assert effective[BINDING] == cfg[BINDING]
        assert seam_plan_from_items(bound)[0][0].source_s == seam.source_s
    cfg[SETTING] = False
    monkeypatch.setenv(SWITCH, '1')
    combined.write_text(yaml.safe_dump(cfg))  # deliberately stale binding
    assert signature(args)[BINDING] is None
    for cls in (AgentUDF, AgentUDFCut):
        loaded, effective = cls.__new__(cls)._load_adaptations({'adapt_file': str(combined)})
        assert BINDING not in effective and seam_plan_from_items(loaded) is None
    bind_saved_deformation(cfg, j.output / 'root_leaves_ownership.json')
    assert BINDING not in cfg


def test_yaml_enabled_requires_completed_sdf(tmp_path, monkeypatch):
    from shared_deformation_0117 import SETTING
    monkeypatch.delenv(SWITCH, raising=False)
    items, groups, _, _ = inputs()
    cfg = {'adaptations': items, 'blend_groups': groups, SETTING: True}
    with pytest.raises(ValueError, match='Missing'):
        bind_saved_deformation(cfg, tmp_path / 'root_leaves_ownership.json')
