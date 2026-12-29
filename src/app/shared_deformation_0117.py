"""Run-scoped handoff of SDF query deformation to UDF (not signed CSG corrections).

Only small numeric fields and seam coefficients are persisted. The editable
adaptations and their ownership fingerprint are never modified.
"""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import uuid
import shutil

import numpy as np
from snug_field_io import save_shared_snug_field, load_shared_snug_field

MANIFEST = 'shared_deformation_0117.json'
BINDING = 'udf_shared_deformation_0117'
ITEM = '_shared_deformation_0117'
SWITCH = 'SDF_UDF_SHARED_DEFORMATION_0117'
SETTING = 'sdf_udf_shared_deformation_0117'


def enabled(config=None):
    """Explicit YAML boolean wins; environment is a legacy fallback only."""
    if isinstance(config, dict) and SETTING in config:
        value = config[SETTING]
        if type(value) is not bool:
            raise ValueError(f'{SETTING} must be a YAML boolean (true or false)')
        return value
    value = os.environ.get(SWITCH, '0')
    if value not in ('0', '1'):
        raise ValueError(f'{SWITCH} must be 0 or 1')
    return value == '1'


def digest(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     default=_json, allow_nan=False).encode()).hexdigest()


def geometry_id(items, groups):
    return _hash({'adaptations': [{k: v for k, v in a.items() if not str(k).startswith('_')}
                                  for a in items], 'blend_groups': groups or {}})


def _write(path, obj):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(obj, indent=2, default=_json, allow_nan=False) + '\n')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def needs_snug(item):
    return (bool(item.get('auto_avatar_snug_field', False))
            and bool(item.get('wrap_radius', False))
            and item.get('mode', 'direct') == 'direct')


class SDFDeformationJournal:
    def __init__(self, output, items, groups, resolution):
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        run = uuid.uuid4().hex
        self.directory = self.output / 'shared_deformation_0117' / run
        self.directory.mkdir(parents=True)
        self.path = self.output / MANIFEST
        self.run_manifest = self.directory / 'manifest.json'
        self.data = {'version': 1, 'run_id': run, 'status': 'running',
                     'geometry_id': geometry_id(items, groups),
                     'resolution': int(resolution), 'count': len(items), 'items': {}}
        # Invalidate any previous completed run in this output before inference.
        self._publish()
        print('[shared deformation 0117] started', self.path, 'run=', run, flush=True)

    def _publish(self):
        _write(self.run_manifest, self.data)
        _write(self.path, self.data)

    def record(self, index, item, effective, corrections):
        index = str(index)
        if index in self.data['items']:
            raise ValueError('Duplicate deformation record: ' + index)
        field = effective.get('avatar_snug_scale_field')
        # An intentionally skipped inert snug differs from a requested field
        # that could not be estimated. The latter must not silently align UDF.
        state = ('saved' if field is not None else
                 'not_built' if needs_snug(effective) else 'none')
        entry = {'target_key': item['target_key'], 'accessory_key': item['accessory_key'],
                 'snug': state,
                 'sdf_localize_after_gate': bool(effective.get('sdf_localize_after_gate', False)),
                 'seams': [asdict(c) for c in corrections]}
        if field is not None:
            p = self.directory / ('item_' + index + '.npz')
            try:
                save_shared_snug_field(str(p), field)
            except ValueError as exc:
                # Do not change the SDF result or clamp a field just to serialize
                # it. Paired UDF will refuse this invalid field explicitly.
                entry.update(snug='invalid', error=str(exc))
            else:
                entry.update(field=str(p.relative_to(self.output)), sha256=digest(p))
        self.data['items'][index] = entry
        self._publish()
        print('[shared deformation 0117] item=', index, 'snug=', entry['snug'],
              'seams=', len(corrections), flush=True)

    def finish(self, *, root_parts=False, fused=False):
        if set(self.data['items']) != {str(i) for i in range(self.data['count'])}:
            raise ValueError('Cannot publish incomplete SDF deformation journal')
        self.data['outputs'] = output_signatures(self.output, root_parts=root_parts, fused=fused)
        self.data['status'] = 'complete'
        self._publish()
        print('[shared deformation 0117] complete', self.path, flush=True)


def output_signatures(output, *, root_parts, fused):
    paths = []
    if root_parts:
        own = output / 'root_leaves_ownership.json'
        paths.append(own)
        for part in json.loads(own.read_text())['part_names']:
            paths.append(output / 'riggable_parts' / (part + '.ply'))
    if fused:
        paths.append(output / 'riggable_fused_sdf_exterior.ply')
    signatures = {}
    for p in paths:
        stat = p.stat()
        signatures[str(p.relative_to(output))] = [stat.st_size, stat.st_mtime_ns]
    return signatures


def restore_for_resume(source_manifest, output):
    """0114 recovery: copy fields from its own immutable run generation only."""
    source_manifest = Path(source_manifest).resolve()
    data = json.loads(source_manifest.read_text())
    if (source_manifest.name != 'manifest.json' or source_manifest.parent.name != data['run_id']
            or source_manifest.parent.parent.name != 'shared_deformation_0117'
            or data['version'] != 1 or set(data['items']) != {str(i) for i in range(data['count'])}):
        raise ValueError('0114 recovery has an incomplete/invalid deformation journal')
    original_output = source_manifest.parent.parent.parent
    obj = SDFDeformationJournal.__new__(SDFDeformationJournal)
    obj.output = Path(output).resolve()
    obj.path = obj.output / MANIFEST
    run = uuid.uuid4().hex
    obj.directory = obj.output / 'shared_deformation_0117' / run
    obj.directory.mkdir(parents=True)
    obj.run_manifest = obj.directory / 'manifest.json'
    data.update(run_id=run, status='running')
    data.pop('outputs', None)
    for i, entry in data['items'].items():
        if entry['snug'] == 'saved':
            src = (original_output / entry['field']).resolve()
            if source_manifest.parent not in src.parents or digest(src) != entry['sha256']:
                raise ValueError(f'Corrupt 0114 recovery field at item {i}')
            dst = obj.directory / ('item_' + i + '.npz')
            shutil.copyfile(src, dst)
            entry['field'] = str(dst.relative_to(obj.output))
    obj.data = data
    obj._publish()
    return obj


def binding_for_sdf(sdf_dir, items, groups, config=None):
    """Called by launcher builder before UDF cache lookup, and by direct runner."""
    if not enabled(config):
        return None
    path = Path(sdf_dir).resolve() / MANIFEST
    if not path.is_file():
        raise ValueError(f'Missing {path}; regenerate this SDF run with {SETTING}: true before UDF.')
    binding = {'manifest': str(path), 'sha256': digest(path)}
    validate_binding(binding, items, groups)
    return binding


def validate_binding(binding, items, groups):
    path = Path(binding['manifest']).resolve()
    if path.name != MANIFEST or digest(path) != binding['sha256']:
        raise ValueError(f'SDF deformation journal changed: {path}; rebuild UDF configuration')
    data = json.loads(path.read_text())
    if data.get('version') != 1 or data.get('status') != 'complete':
        raise ValueError(f'SDF deformation journal is incomplete: {path}')
    if data.get('geometry_id') != geometry_id(items, groups):
        raise ValueError('SDF deformation journal does not match adaptations/blend_groups')
    for filename, signature in data.get('outputs', {}).items():
        p = (path.parent / filename).resolve()
        if path.parent not in p.parents:
            raise ValueError('Invalid SDF output path in deformation journal')
        stat = p.stat()
        if [stat.st_size, stat.st_mtime_ns] != signature:
            raise ValueError(f'SDF mesh or ownership manifest changed after deformation export: {p}')
    records = data['items']
    if set(records) != {str(i) for i in range(len(items))}:
        raise ValueError('SDF deformation journal has missing/extra adaptations')
    result = []
    for i, item in enumerate(items):
        entry = dict(records[str(i)])
        if any(entry[k] != item[k] for k in ('target_key', 'accessory_key')):
            raise ValueError(f'SDF deformation owner mismatch at item {i}')
        if entry['snug'] == 'saved':
            p = (path.parent / entry['field']).resolve()
            if path.parent not in p.parents or digest(p) != entry['sha256']:
                raise ValueError(f'SDF snug field changed at item {i}: {p}')
            load_shared_snug_field(str(p))
            entry['field'] = str(p)
        elif entry['snug'] != 'none':
            raise ValueError(f'SDF snug field unavailable at item {i}: {entry["snug"]}; {entry.get("error", "check SDF log")}')
        result.append(entry)
    return result


def bind_items(binding, items, groups):
    if binding is None:
        return items
    entries = validate_binding(binding, items, groups)
    print('[shared deformation 0117] loaded', binding['manifest'],
          'items=', len(entries), flush=True)
    return [dict(item, **{ITEM: entry}) for item, entry in zip(items, entries)]


def seam_plan_from_items(items):
    """None means legacy unbound path. Empty dict means recorded no seams."""
    if not items or ITEM not in items[0]:
        return None
    from seam_optimization import SeamCorrection
    return {i: [SeamCorrection(**c) for c in item[ITEM]['seams']]
            for i, item in enumerate(items) if item[ITEM]['seams']}


def configure_query(adapt_arg, item):
    """Apply recorded gate and resolve snug via existing strict loader.

    Legacy manual paths remain usable for standalone runs without a binding.
    Return None for a recorded absence, even if a legacy manual path exists.
    """
    entry = item.get(ITEM)
    if entry is None:
        return adapt_arg.get('shared_snug_field')
    adapt_arg['sdf_localize_after_gate'] = entry['sdf_localize_after_gate']
    if entry['snug'] == 'saved':
        return entry['field']
    adapt_arg.pop('avatar_snug_scale_field', None)
    adapt_arg['auto_avatar_snug_field'] = False
    return None
