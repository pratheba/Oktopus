#!/usr/bin/env python3
"""Validate/stamp UDF-only meshes + nested debug bands for consensus cutting.

Exit codes for `check`: 0 = complete, 3 = missing directory,
4 = incomplete/corrupt, 5 = known provenance mismatch.
Existing UDF-only runs without provenance remain usable after mesh/band checks.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/app'))
from shared_deformation_0117 import BINDING, validate_binding, enabled as shared_deformation_enabled

BANDS = (0.01, 0.02, 0.03, 0.05)
STAMP = 'udf_only_consensus_provenance.json'
# Cache validity depends on code too, not just YAML/model settings.
EVIDENCE_SOURCE_FILES = (
    'src/app/agent_3dvec_udf.py',
    'src/app/shared_deformation_0117.py',
    'src/app/snug_field_io.py',
    'src/app/udf_stream_prepass.py',
    'src/app/seam_optimization.py',
    'src/ngc/pwla_curve/_localize.py',
    'src/ngc/pwla_curve/_core.py',
    'src/ngc/pwla_curve/_frames.py',
    'src/ngc/curve_handle.py',
    'src/ngc/wrap_tilt.py',
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(args):
    data = yaml.safe_load(Path(args.combined_yaml).read_text())
    binding = data.get(BINDING) if shared_deformation_enabled(data) else None
    if shared_deformation_enabled(data) and binding is None:
        raise ValueError('Aligned UDF evidence requires a completed SDF deformation binding')
    if binding is not None:
        validate_binding(binding, data['adaptations'], data.get('blend_groups', {}))
    return {
        BINDING: binding,
        'common_sha256': digest(args.common_yaml),
        'combined_sha256': digest(args.combined_yaml),
        'model_config_sha256': digest(args.config),
        'checkpoint': args.checkpoint,
        'resolution': int(args.resolution),
        'stream_prepass_0115': os.environ.get('UDF_STREAM_PREPASS_0115', '0'),
        'prepass_resolution': int(os.environ.get('UDF_PREPASS_RESOLUTION') or args.resolution),
        'prepass_batch_size': int(os.environ.get('UDF_PREPASS_BATCH_SIZE', '32768')),
        'shape': args.shape,
        'evidence_code_sha256': {
            name: digest(Path(__file__).resolve().parents[1] / name)
            for name in EVIDENCE_SOURCE_FILES
        },
    }


def inspect(root, combined_yaml):
    root = Path(root)
    if not root.is_dir():
        return 3, ['UDF-only folder is missing']
    data = yaml.safe_load(Path(combined_yaml).read_text(encoding='utf-8'))
    adaptations = data.get('adaptations') if isinstance(data, dict) else None
    if not isinstance(adaptations, list) or not adaptations:
        return 4, ['Combined UDF YAML has no adaptations list']
    errors = []
    for i in range(len(adaptations)):
        meshes = list(root.glob(f'{i}_direct_*.ply'))
        if len(meshes) != 1 or meshes[0].stat().st_size == 0:
            errors.append(f'adaptation {i}: expected 1 nonempty {i}_direct_*.ply, found {len(meshes)}')
        for band in BANDS:
            clouds = list((root / 'udf_debug').glob(f'{i}_*_near_{band:.3f}.ply'))
            if len(clouds) != 1 or clouds[0].stat().st_size == 0:
                errors.append(f'adaptation {i}: missing nonempty near_{band:.3f}.ply')
    return (0 if not errors else 4), errors


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['check', 'stamp'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--common-yaml', type=Path, required=True)
    p.add_argument('--combined-yaml', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--resolution', type=int, required=True)
    p.add_argument('--shape', required=True)
    p.add_argument('--require-provenance', action='store_true',
                   help='Refuse to reuse unstamped UDF meshes in strict workflows')
    args = p.parse_args(argv)
    status, errors = inspect(args.root, args.combined_yaml)
    if status:
        print('[UDF-only assets] ' + '; '.join(errors[:8]), file=sys.stderr)
        if len(errors) > 8:
            print(f'[UDF-only assets] ...and {len(errors)-8} more', file=sys.stderr)
        return status
    expected = signature(args)
    stamp_file = args.root / STAMP
    if args.action == 'stamp':
        stamp_file.write_text(json.dumps(expected, indent=2) + '\n', encoding='utf-8')
        print('[UDF-only assets] validated and saved provenance:', stamp_file)
        return 0
    if stamp_file.is_file():
        stored = json.loads(stamp_file.read_text(encoding='utf-8'))
        differences = [k for k, v in expected.items() if stored.get(k) != v]
        if differences:
            print('[UDF-only assets] Provenance mismatch in: ' + ', '.join(differences), file=sys.stderr)
            return 5
    else:
        if args.require_provenance or expected.get(BINDING):
            print('[UDF-only assets] Missing provenance; regenerate UDF-only evidence '
                  'after code changes.', file=sys.stderr)
            return 5
        print('[UDF-only assets] Existing meshes complete, but provenance is unrecorded; '
              'verify they correspond to this SDF manually.', file=sys.stderr)
    print('[UDF-only assets] complete:', args.root)
    return 0


if __name__ == '__main__':
    sys.exit(main())
