#!/usr/bin/env python3
"""Experimental learned-UDF queries ON the existing fused SDF mesh.

Routes fused faces using the SDF's own riggable_parts + ownership manifest.
No previous UDF/0092 run is needed. Queries UDF on fused SDF geometry.
"""
import argparse
from pathlib import Path
import subprocess
import shutil
import sys
import uuid
import yaml

ROOT = Path(__file__).resolve().parents[1]
YAMLS = ROOT / 'exp/train/manipulation'
sys.path.insert(0, str(ROOT / 'src/app'))
from shared_deformation_0117 import BINDING, binding_for_sdf, enabled as shared_deformation_enabled


def paths_overlap(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def clean_udf_output(dest, *protected):
    """Remove only a local inference/<size>/<run>/<shape> directory."""
    base = (ROOT / 'inference').resolve()
    dest = Path(dest).absolute()
    # Reject symlinks below inference, including aliases to another run.
    try:
        rel = dest.relative_to(ROOT / 'inference')
    except ValueError as exc:
        raise ValueError(f'Not an inference output: {dest}') from exc
    if len(rel.parts) != 3 or any(part in ('.', '..') for part in rel.parts):
        raise ValueError(f'Not a shape-level inference output: {dest}')
    current = base
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f'Refusing to overwrite symlink: {current}')
    if any(paths_overlap(current, p) for p in protected if p is not None):
        raise ValueError(f'Output overlaps a protected input: {dest}; use a different run or copy the input elsewhere')
    if current.exists():
        if not current.is_dir():
            raise ValueError(f'Expected an output directory: {current}')
        print('[UDF overwrite] Removing old shape output:', current, flush=True)
        shutil.rmtree(current)


def parse_parts(value):
    """Preserve the runtime's 'all' sentinel; otherwise return part names."""
    raw = value.strip()
    if raw.lower() == 'all':
        return 'all'
    parts = [part.strip() for part in raw.split(',')]
    if not parts or any(not part or part.lower() == 'all' for part in parts):
        raise ValueError('Use --parts all or comma-separated part names (no empty entries)')
    if len(parts) != len(set(parts)):
        raise ValueError('Duplicate part name in --parts')
    return parts


def needs_nonbody_opt_in(parts):
    """Tentacle thresholds are not calibrated by the body-only 0100 trial."""
    return parts == 'all' or any(part != 'body' for part in parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sdf-run', required=True)
    ap.add_argument('--udf-run', default=None,
                    help='DEPRECATED and ignored: this tool no longer needs a previous UDF run')
    ap.add_argument('--out', required=True, help='Output run name')
    ap.add_argument('--overwrite', action='store_true',
                    help='Replace existing UDF shape output; never overwrite inputs')
    ap.add_argument('--shape', default='oktopus_9_v1')
    ap.add_argument('--model-size', default='4M')
    ap.add_argument('--resolution', type=int, default=1024)
    ap.add_argument('--yaml', default='oct22_adapt_oktopus_puffer_full_udf_fused_0092.yaml')
    ap.add_argument('--config', default='config/config_udf_grid_b13d3_oktopus_puffer.yaml')
    ap.add_argument('--parts', default='all',
                    help='Part names separated by commas, or all (default: all)')
    ap.add_argument('--ckpt', default='final')
    ap.add_argument('--face-batch-size', type=int, default=16384)
    ap.add_argument('--allow-uncalibrated-nonbody', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--skip-connected-cleanup', action='store_true',
                    help='Save direct classifications only; do not run connected unknown cleanup')
    ap.add_argument('--cut-mode', choices=('direct', 'multiband_support'),
                    default='direct', help='Optional SDF-face support-mask cutter')
    ap.add_argument('--multiband-cut-policy', choices=('cap_candidates', 'all_unsupported'),
                    default='cap_candidates',
                    help='Conservative caps-only removal or old strict unsupported-face removal')
    ap.add_argument('--udf-only-root', type=Path, default=None,
                    help='UDF-only extraction folder with *_direct_*.ply and udf_debug/')
    ap.add_argument('--common-yaml', type=Path, default=None,
                    help='The exact common adaptation YAML used for SDF and UDF')
    ap.add_argument('--reuse-consistency', type=Path, default=None,
                    help='Use an existing 0100 consistency.npz; skip learned-model rerun')
    ap.add_argument('--surface-radius', type=float, default=0.025)
    ap.add_argument('--debug-radius', type=float, default=0.025)
    ap.add_argument('--normal-dot-support', type=float, default=0.55)
    ap.add_argument('--fill-hops', type=int, default=2)
    args = ap.parse_args()
    try:
        selected_parts = parse_parts(args.parts)
    except ValueError as exc:
        ap.error(str(exc))
    if args.cut_mode == 'multiband_support':
        if args.udf_only_root is None or args.common_yaml is None:
            ap.error('multiband_support requires --udf-only-root and --common-yaml')
        if not args.udf_only_root.is_dir():
            ap.error(f'UDF-only root not found: {args.udf_only_root}')
        if not args.common_yaml.is_file():
            ap.error(f'Common YAML not found: {args.common_yaml}')
        if not args.skip_connected_cleanup:
            ap.error('multiband_support requires --skip-connected-cleanup (no 0103)')
    elif args.reuse_consistency is not None:
        ap.error('--reuse-consistency is only valid for multiband_support')
    if args.reuse_consistency is not None and not args.reuse_consistency.is_file():
        ap.error(f'0100 consistency not found: {args.reuse_consistency}')
    if needs_nonbody_opt_in(selected_parts) and not args.allow_uncalibrated_nonbody:
        ap.error('Non-body 0100 UDF distance thresholds are not calibrated. '
                 'For an experimental all-parts preview, pass '
                 '--allow-uncalibrated-nonbody; or use --parts body.')
    for item in (args.sdf_run, args.out, args.shape, args.model_size):
        if not item or Path(item).name != item or item in ('.', '..'):
            ap.error('run names and shape must be single directory names')
    config = YAMLS / args.yaml
    if Path(args.yaml).name != args.yaml or not config.is_file():
        ap.error('YAML must be an existing filename directly in exp/train/manipulation')
    udf_cfg = yaml.safe_load(config.read_text(encoding='utf-8'))
    if not shared_deformation_enabled(udf_cfg):
        udf_cfg.pop(BINDING, None)
    sdf = ROOT / 'inference' / args.model_size / args.sdf_run / args.shape
    dest = ROOT / 'inference' / args.model_size / args.out / args.shape
    protected = (sdf, args.udf_only_root, args.reuse_consistency)
    if any(paths_overlap(dest, p) for p in protected if p is not None):
        ap.error('Output overlaps an input; choose a different --out or copy the input elsewhere')
    if dest.exists() and not args.dry_run and not args.overwrite:
        ap.error('Output already exists; pass --overwrite or use a new --out')
    if not args.dry_run:
        needed = [sdf / 'riggable_fused_sdf_exterior.ply',
                  sdf / 'root_leaves_ownership.json']
        if args.reuse_consistency is None:
            needed.append(ROOT / args.config)
        for path in needed:
            if not path.is_file():
                ap.error(f'Required SDF/model input missing: {path}')
        if not (sdf / 'riggable_parts').is_dir():
            ap.error(f'Missing SDF riggable_parts: {sdf / "riggable_parts"}')
    if not args.dry_run:
        try:
            binding = binding_for_sdf(sdf, udf_cfg['adaptations'], udf_cfg.get('blend_groups', {}), config=udf_cfg)
            if udf_cfg.get(BINDING) and udf_cfg[BINDING] != binding:
                raise ValueError('Combined UDF YAML belongs to a different or changed SDF run; rebuild it')
            if binding is not None:
                udf_cfg[BINDING] = binding
            if args.udf_only_root is not None:
                import json
                stamp = args.udf_only_root / 'udf_only_consensus_provenance.json'
                if (stamp.is_file() and json.loads(stamp.read_text()).get(BINDING) != binding
                        or binding is not None and not stamp.is_file()):
                    raise ValueError('UDF-only evidence has a different SDF deformation binding; regenerate it')
        except (ValueError, KeyError, OSError) as exc:
            ap.error(str(exc))
    if args.reuse_consistency is not None:
        import json
        prior_report_file = args.reuse_consistency.parent / 'report.json'
        if not prior_report_file.is_file():
            ap.error('Reusing 0100 requires its report.json beside consistency.npz')
        prior_report = json.loads(prior_report_file.read_text(encoding='utf-8'))
        prior_source = prior_report.get('source_fused_sdf')
        if not prior_source or Path(prior_source).resolve() != (sdf / 'riggable_fused_sdf_exterior.ply').resolve():
            ap.error('Reused 0100 consistency was generated for a different SDF source')
        if prior_report.get('shared_deformation_0117') != udf_cfg.get(BINDING):
            ap.error('Reused 0100 consistency has a different SDF deformation binding')
    if args.udf_run:
        print('[udf direct fused 0107] --udf-run is deprecated and ignored; '
              'no saved 0092 evidence is read')
    udf_cfg['udf_direct_fused_0100'] = {
        'enabled': True,
        'sdf_shape': str(sdf),
        'parts': selected_parts,
        'face_batch_size': args.face_batch_size,
        'allow_uncalibrated_nonbody': args.allow_uncalibrated_nonbody,
    }
    # Preserve original 15 adaptation entries and fingerprint. The runtime
    # flag has a separate classifier and never invokes the old 0081 pipeline.
    runtime = YAMLS / ('.udf_0100_' + uuid.uuid4().hex + '.yaml')
    cmd = [sys.executable, str(ROOT/'test_sdf_udf_cut.py'),
           '-c', args.config, '-o', args.out, '-s', args.shape,
           '-y', str(runtime), '-r', str(args.resolution),
           '-ckpt', args.ckpt, '--udf-far-value', '0.1',
           '--udf-model-batch-size', '32768', '--udf-cut-query-batch-size', '32768']
    print('[udf direct fused 0100] source:', sdf)
    print('[udf direct fused 0107] routing from SDF riggable_parts + root_leaves manifest')
    print('[udf direct fused 0100] query parts:', selected_parts)
    print('[udf direct fused 0100] new output:', dest / 'udf_direct_fused_0100')
    if args.dry_run:
        if args.reuse_consistency is None:
            print('Command:', ' '.join(cmd))
        else:
            print('[multiband_support] reuse ownership:', args.reuse_consistency)
        return
    if args.overwrite:
        try:
            clean_udf_output(dest, *protected)
        except ValueError as exc:
            ap.error(str(exc))
    if args.reuse_consistency is None:
        try:
            runtime.write_text(yaml.safe_dump(udf_cfg, sort_keys=False), encoding='utf-8')
            subprocess.run(cmd, cwd=ROOT, check=True)
        finally:
            runtime.unlink(missing_ok=True)
    if args.cut_mode == 'multiband_support':
        from udf_debug_band_consensus_preview import run as consensus_run
        ownership = (args.reuse_consistency if args.reuse_consistency is not None
                     else dest / 'udf_direct_fused_0100' / 'consistency.npz')
        result_dir = dest / 'udf_direct_fused_0100' / 'multiband_support'
        report = consensus_run(
            sdf=sdf / 'riggable_fused_sdf_exterior.ply',
            owner_npz=ownership,
            common_yaml=args.common_yaml,
            udf_root=args.udf_only_root,
            out=result_dir,
            surface_radius=args.surface_radius,
            debug_radius=args.debug_radius,
            normal_dot=args.normal_dot_support,
            fill_hops=args.fill_hops,
            apply_support_cut=True,
            cut_policy=args.multiband_cut_policy,
        )
        print('[udf 0100 multiband_support] SDF kept:',
              result_dir / 'fused_multiband_support_kept.ply')
        print('[udf 0100 multiband_support] kept:',
              report['multiband_support_kept_faces'], 'removed:',
              report['multiband_support_removed_faces'])
        return
    if not args.skip_connected_cleanup:
        # Direct UDF and connected-region cleanup are a single user-facing run.
        # Import the tested 0103 implementation: no second shell invocation.
        from udf_0103_connected_unknown_preview import run as connected_cleanup
        cleanup_dest = dest / 'udf_connected_final_0106'
        cleanup_args = argparse.Namespace(
            direct=str(dest / 'udf_direct_fused_0100'),
            out=str(cleanup_dest),
            parts=args.parts,
            allow_uncalibrated_nonbody=args.allow_uncalibrated_nonbody,
            min_area_fraction=0.005,
            min_invalid_fraction=0.60,
            min_removed_contact_fraction=0.80,
            min_removed_contact_edges=4,
            min_main_fraction=0.85,
            save_precleanup_preview=False,
        )
        cleanup_report = connected_cleanup(cleanup_args)
        print('[udf 0106] cleaned fused mesh:',
              cleanup_dest / 'fused_kept_connected_unknown_preview.ply')
        print('[udf 0106] cleanup:', cleanup_report['cleanup_largest_component'])


if __name__ == '__main__':
    main()
