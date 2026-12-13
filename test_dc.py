# --- project path bootstrap (restructure: src/, SDF/, UDF/) ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
for _p in ('src', 'src/app', 'SDF', 'UDF'):
    _sys.path.insert(0, _os.path.join(_ROOT, _p))
# --- end bootstrap ---
from time import time
from app import AgentSDF, AgentUDF, AgentSDFasUDF
from app.agent_3dvec_sdf_dc import AgentSDFDC
import argparse
import os
import os.path as op

import torch
import yaml
from utils import MCGrid, process_options, DotDict

# seed = 2025
# np.random.seed(seed)
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
device = torch.device('cuda:0')
def start_test(opt):
    selected_agent = getattr(opt, 'agent', 'sdf_dc')
    _agent_cls = {
        'sdf_dc': AgentSDFDC,
        'sdf': AgentSDF,
        'udf': AgentUDF,
        'sdf_as_udf': AgentSDFasUDF,
    }.get(selected_agent, AgentSDFDC)
    agent = _agent_cls()
    print('[test] agent =', _agent_cls.__name__)

    config_path = op.join(opt.root_path, opt.config_path) # the config is yaml file path
    output_path = op.join(opt.root_path, 'inference', str(opt.num_samples), str(opt.out_path))
    os.makedirs(output_path, exist_ok=True)


    if isinstance(config_path, str):
        config =  yaml.safe_load(open(config_path))
    else:
        config = config_path

    model_path = opt.model_directory
    checkpoint = opt['checkpoints'][0]

    exp_name = 'train'
    #log_path = op.join(root_path, 'results', exp_name)
    data_root = op.join(opt.root_path, config['dataset']['root'])
    data_list = config['dataset']['data_path']
    if op.isabs(data_list):
        data_path = data_list
    else:
        candidates = [op.join(data_root, data_list),
                      op.join(op.dirname(data_root), data_list)]
        data_path = next((p for p in candidates if op.isfile(p)), candidates[0])
    if not op.isfile(data_path):
        raise FileNotFoundError(f'Model list not found: {data_path}')
    data_path = op.abspath(data_path)

    #output_path = op.join(root_path, 'inference', exp_name)
    os.makedirs(output_path, exist_ok=True)

    #agent.load_model(device, log_path, checkpoint='final')
    t0 = time()
    agent.load_model(device, config_path, model_path, mode='train', checkpoint=checkpoint)
    agent.load_data(data_root, data_path)
    print('Model and handle data loaded, time cost: ', time()-t0)

    # Marching Cubes config
    config_path = './exp/train/manipulation'
    # Independent meshes never read the shared SDF accumulator. At high
    # resolution allocate only its grid geometry, not huge unused files.
    geometry_only = False
    transform_stream = False
    grid_scratch = args.sdf_grid_memmap_dir
    if (args.operation != 'shape_transform' and selected_agent == 'sdf_dc'
            and args.sdf_grid_memmap_dir):
        with open(op.join(config_path, args.test_file)) as _adapt_stream:
            _adapt_spec = yaml.safe_load(_adapt_stream)
        if isinstance(_adapt_spec, list):
            geometry_only = True
        elif isinstance(_adapt_spec, dict):
            geometry_only = not bool(_adapt_spec.get('combine_adaptations', False))
            _rig = _adapt_spec.get('root_leaves')
            if _adapt_spec.get('sdf_stream_combined_wrap', False):
                # 0093 single-part streaming owns its compact crop; no need
                # for a second full-resolution global accumulator.
                geometry_only = True
            if (isinstance(_rig, dict)
                    and not bool(_rig.get('export_legacy_combined', False))
                    and not bool(_adapt_spec.get('sdf_fused_exterior_0087', False))):
                # Multi-object rigging output has no global union SDF grid.
                geometry_only = True

    if args.operation == 'shape_transform':
        from shape_transform_stream import stream_compatible
        compatible = (selected_agent == 'sdf_dc' and stream_compatible(
            args.extractor or args.surface_extraction, args.dcsdd_methods))
        auto_stream = selected_agent == 'sdf_dc' and args.resolution >= 1024
        transform_stream = (not args.shape_transform_dense and
                            (args.shape_transform_stream or auto_stream))
        if transform_stream and not compatible:
            raise ValueError('Streaming shape_transform requires -a sdf_dc and '
                             '--surface-extraction ours (or dc/mc_ref); for legacy '
                             'methods explicitly use --shape-transform-dense')
        geometry_only = transform_stream
        if transform_stream:
            grid_scratch = grid_scratch or args.dcsdd_stream_replay_dir or 'logs'
            print(f'[shape stream] enabled; scratch={grid_scratch}', flush=True)

    grid_config = {
        'reso': args.resolution,
        'level': 0.,
        'size': args.grid_size,
        'memmap_dir': grid_scratch,
        # action_part_adapt clears the grid itself (and boots does not use
        # the combined accumulator). Avoid a duplicate ~77 GiB write at 2048.
        'defer_initial_fill': bool(args.sdf_grid_memmap_dir and selected_agent == 'sdf_dc' and args.operation == 'part_adapt'),
        'geometry_only': geometry_only,
    }

    t0 = time()
    mc_grid = MCGrid(grid_config)
#    shape_name = 'boots'
#
#    arg = {
#        'exp_name': 'adapt',
#        'data_root': data_root, 
#        'mc_grid': mc_grid,
#        'output_folder': op.join(output_path, f'{shape_name}'),
#        'shape': shape_name,
#        'adapt_file': op.join(config_path, f'adapt_{shape_name}.yaml'),
#    }
#    agent('part_adapt', arg)
#    print('time cost: ', time()-t0)
#############################################################################
    shape_name = args.shape_name #'oktopus_9_v1'
    test_file = args.test_file
    arg = {
        'exp_name': 'adapt',
        'data_root': data_root,
        'mc_grid': mc_grid,
        'output_folder': op.join(output_path, f'{shape_name}'),
        'shape': shape_name,
        'adapt_file': op.join(config_path, f'{test_file}'),
        'checkpoint': checkpoint,
        # AgentSDFDC surface extraction controls.
        'surface_extraction': args.surface_extraction,
        'level': args.level,
    }

    for _key in (
        'dcsdd_repo',
        'dcsdd_methods',
        'dcsdd_gt_mesh',
        'dcsdd_outer_iters',
        'dcsdd_inner_iters',
        'dcsdd_mu',
        'dcsdd_dc_weight',
        'dcsdd_batch_size',
        'dcsdd_sdf_band',
        'dcsdd_crop_grid',
        'dcsdd_full_grid_diagnostics',
    ):
        _value = getattr(args, _key, None)
        if _value is not None:
            arg[_key] = _value

    if args.dcsdd_verbose:
        arg['dcsdd_verbose'] = True
    if args.dcsdd_stream_inference:
        arg['dcsdd_stream_inference'] = True
    if args.dcsdd_stream_crop_first:
        arg['dcsdd_stream_crop_first'] = True
    if args.dcsdd_stream_replay_metadata:
        arg['dcsdd_stream_replay_metadata'] = True
    if args.dcsdd_stream_one_pass:
        arg['dcsdd_stream_one_pass'] = True
    if args.sdf_localize_after_gate:
        arg['sdf_localize_after_gate'] = True
    if args.sdf_optimize_zero_angular_wrap:
        arg['sdf_optimize_zero_angular_wrap'] = True
    if args.sdf_stream_combined_wrap:
        arg['sdf_stream_combined_wrap'] = True
    if args.sdf_stream_unified:
        arg['sdf_stream_unified'] = True
    if args.sdf_candidate_interval_prune:
        arg['sdf_candidate_interval_prune'] = True
    if args.sdf_candidate_interval_audit:
        arg['sdf_candidate_interval_audit'] = True
    if args.sdf_candidate_interval_pad is not None:
        arg['sdf_candidate_interval_pad'] = args.sdf_candidate_interval_pad
    if args.dcsdd_stream_accepted_count is not None:
        arg['dcsdd_stream_accepted_count'] = args.dcsdd_stream_accepted_count
    if args.dcsdd_stream_replay_dir:
        arg['dcsdd_stream_replay_dir'] = args.dcsdd_stream_replay_dir
    if args.dcsdd_compact_staging:
        arg['dcsdd_compact_staging'] = True
    if args.dcsdd_bounded_filtering:
        arg['dcsdd_bounded_filtering'] = True
        arg['dcsdd_filter_batch_size'] = args.dcsdd_filter_batch_size
    if args.dcsdd_fast_bbox_marking:
        arg['dcsdd_fast_bbox_marking'] = True
    if getattr(args, 'extractor', None):
        arg['surface_extraction'] = args.extractor
    if getattr(args, 'udf_max_depth', None) is not None:
        arg['udf_max_depth'] = args.udf_max_depth
    if getattr(args, 'udf_domain_padding', None) is not None:
        arg['udf_domain_padding'] = args.udf_domain_padding
    if getattr(args, 'udf_domain_band', None) is not None:
        arg['udf_domain_band'] = args.udf_domain_band
    if getattr(args, 'udf_fd_cell_fraction', None) is not None:
        arg['udf_fd_cell_fraction'] = args.udf_fd_cell_fraction
    if getattr(args, 'udf_far_value', None) is not None:
        arg['udf_far_value'] = args.udf_far_value
    if getattr(args, 'udf_reliable', None) is not None:
        arg['udf_reliable_threshold'] = args.udf_reliable
    if getattr(args, 'udf_subdivide_threshold', None) is not None:
        arg['udf_subdivide_threshold'] = args.udf_subdivide_threshold
    if getattr(args, 'udf_projection_threshold', None) is not None:
        arg['udf_projection_threshold'] = args.udf_projection_threshold
    if getattr(args, 'udf_sample_threshold', None) is not None:
        arg['udf_sample_threshold'] = args.udf_sample_threshold
    if getattr(args, 'udf_sampling_depth', None) is not None:
        arg['udf_sampling_depth'] = args.udf_sampling_depth
    if getattr(args, 'udf_cleanup', False):
        arg['udf_cleanup'] = True
    if getattr(args, 'udf_no_fill_holes', False):
        arg['udf_fill_holes'] = False
    if args.operation == 'shape_transform':
        arg.update(shape_transform_stream=transform_stream,
                   shape_transform_max_crop_gib=args.shape_transform_max_crop_gib,
                   dcsdd_filter_batch_size=args.dcsdd_filter_batch_size)
        arg['transform_file'] = arg['adapt_file']
        agent('shape_transform', arg)
        print('time cost: ', time()-t0)
        return

    agent('part_adapt', arg)
    print('time cost: ', time()-t0)
################################################################################
#    shape_name = 'armadillo'
#    arg = {
#        'exp_name': 'mix',
#        'data_root': data_root, 
#        'mc_grid': mc_grid,
#        'output_folder': op.join(output_path, f'{shape_name}'),
#        'shape': shape_name,
#        'mixing_file': op.join(config_path, f'mix_{shape_name}.yaml'),
#    }
#    agent('part_mixing', arg)
#    print('time cost: ', time()-t0)
    
#    arg = {
#        'exp_name': 'mix',
#        'data_root': data_root, 
#        'mc_grid': mc_grid,
#        'output_folder': op.join(output_path, f'{shape_name}'),
#        'shape': shape_name,
#        'mixing_file': op.join(config_path, f'mix_{shape_name}.yaml'),
#    }
#    agent('part_mixing', arg)
#    print('time cost: ', time()-t0)

#    t0 = time()
#    mc_grid = MCGrid(grid_config)
#    shape_name = 'boots_2_v1'

#    arg = {
#        'exp_name': 'stretch',
#        'data_root': data_root, 
#        'mc_grid': mc_grid,
#        'output_folder': op.join(output_path, f'{shape_name}'),
#        'shape': shape_name,
#        'stretch_file': op.join(config_path, f'stretch_{shape_name}.yaml'),
#    }
#    agent('shape_stretch', arg)
#    print('time cost: ', time()-t0)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Oktopus adaptation with MC, DC and DC-SDD extraction')
    p.add_argument('-ck', '--checkpoint_path', required=False, default='checkpoints', help='Path to checkpoint directory.')
    p.add_argument('-ckpt', '--checkpoints', required=False, type=str, nargs="+", default=['eval'], help='checkpoints to evaluate.')
    p.add_argument('-c', '--config_path', required=True)
    p.add_argument('-o', '--out_path', required=True)
    p.add_argument('-s', '--shape_name', required=True)
    p.add_argument('-y', '--test_file', required=True)
    p.add_argument('--operation', choices=['part_adapt', 'shape_transform'],
                   default='part_adapt',
                   help='shape_transform reads a scaling/pose/tilt YAML, not adaptations')
    transform_mode = p.add_mutually_exclusive_group()
    transform_mode.add_argument('--shape-transform-stream', action='store_true',
                                help='Bound localization and replay into cropped DCSDD grid; automatic at >=1024 for sdf_dc')
    transform_mode.add_argument('--shape-transform-dense', action='store_true',
                                help='Use legacy dense shape transform (comparison/debug only at high resolution)')
    p.add_argument('--shape-transform-max-crop-gib', type=float, default=64.0,
                   help='Heuristic Python-array crop budget in GiB (native DCSDD needs extra memory)')
    p.add_argument('--grid-size', type=float, default=1.2,
                   help='World-space side length of the extraction cube (increase for 5x stretches)')
    p.add_argument('-r', '--resolution', required=False, type=int, default=64)
    p.add_argument(
        '-a', '--agent',
        choices=['sdf_dc', 'sdf', 'udf', 'sdf_as_udf'],
        default='sdf_dc',
        help='agent to use; sdf_dc runs MC/DC/DC-SDD during adaptation',
    )
    p.add_argument(
        '--surface-extraction',
        dest='surface_extraction',
        default='run_ours',
        help='run_ours, mc, mc_ref, dc, ours, or rfta',
    )
    p.add_argument(
        '--dcsdd-repo',
        dest='dcsdd_repo',
        default=None,
        help='path to the built DC-SDD repository',
    )
    p.add_argument(
        '--dcsdd-methods',
        dest='dcsdd_methods',
        default='mc,mc_ref,dc,ours',
        help='comma-separated methods saved for every adapted SDF grid',
    )
    p.add_argument('--level', type=float, default=0.0)
    p.add_argument('--dcsdd-outer-iters', dest='dcsdd_outer_iters', type=int, default=None)
    p.add_argument('--dcsdd-inner-iters', dest='dcsdd_inner_iters', type=int, default=None)
    p.add_argument('--dcsdd-mu', dest='dcsdd_mu', type=float, default=None)
    p.add_argument('--dcsdd-dc-weight', dest='dcsdd_dc_weight', type=float, default=None)
    p.add_argument('--dcsdd-batch-size', dest='dcsdd_batch_size', type=int, default=None)
    p.add_argument('--dcsdd-sdf-band', dest='dcsdd_sdf_band', type=float, default=None)
    p.add_argument('--dcsdd-gt-mesh', dest='dcsdd_gt_mesh', default=None)
    p.add_argument('--sdf-grid-memmap-dir', dest='sdf_grid_memmap_dir', default=None,
                   help='Optional writable scratch directory for disk-backed float64 SDF grid arrays at 1024.')
    p.add_argument('--dcsdd-crop-grid' , dest='dcsdd_crop_grid', action='store_true', default=None,
                   help='EXPERIMENTAL: crop the Ours/DC input to the padded SDF negative bbox; may change sphere sampling.')
    p.add_argument('--dcsdd-full-grid-diagnostics', dest='dcsdd_full_grid_diagnostics', action='store_true', default=None,
                   help='Enable expensive full-grid percentile and edge scans even above resolution 512.')
    p.add_argument('--dcsdd-bounded-filtering', action='store_true',
                   help='Use bounded voxel-slab filtering and batch-localized SDF adaptation')
    p.add_argument('--dcsdd-stream-inference', action='store_true',
                   help='0036: exact global support-calibration with compact prediction-only staging for independent rigid boots')
    p.add_argument('--dcsdd-stream-replay-dir', default=None,
                   help='Optional node-local scratch directory for compact predictions and replay metadata (must have sufficient free space)')
    p.add_argument('--dcsdd-stream-replay-metadata', action='store_true',
                   help='0038: cache only index, curve coordinate and radial norm during model pass; replay instead of re-localizing crop bounds and composition')
    p.add_argument('--sdf-stream-unified', action='store_true',
                   help='0047 shared evaluator for independent rigid or validated two-part combined wrap DCSDD, automatically selects existing safe composition mode')
    p.add_argument('--sdf-candidate-interval-prune', action='store_true',
                   help='0048: experimental smaller broad-phase cylinder limited to the padded adaptation source interval')
    p.add_argument('--sdf-candidate-interval-audit', action='store_true',
                   help='0048: validate every removed broad candidate using the UNCHANGED exact localizer before inference; start here at 512')
    p.add_argument('--sdf-candidate-interval-pad', type=float, default=None,
                   help='0048: source-curve parameter padding on each end (default 0.10); increase if audit fails')
    p.add_argument('--sdf-stream-combined-wrap', action='store_true',
                   help='0046 experimental two-piece combined wrap cone: one-pass inference, sparse seam blend, crop-first DCSDD')
    p.add_argument('--sdf-optimize-zero-angular-wrap', action='store_true',
                   help='0045: skip mathematically inactive angular wrap and snug passes')
    p.add_argument('--sdf-localize-after-gate', action='store_true',
                   help='0042: defer model features until after the identical cylinder gate; supported for direct rigid/wrap, including combined SDF, with or without 0040 streaming')
    p.add_argument('--dcsdd-stream-one-pass', action='store_true',
                   help='0040: discover accepted count automatically in one localization pass; fixed-size accepted-sample inference batches (test mesh parity before production)')
    p.add_argument('--dcsdd-stream-accepted-count', type=int, default=None,
                   help='0039: verified accepted-voxel count from a previous identical run; skip the localization counting pass. Requires single rigid boot with crop-first replay. Exact count is checked during inference.')
    p.add_argument('--dcsdd-stream-crop-first', action='store_true',
                   help='0037: compose exact negative-bbox crop without ever initializing full dense SDF grid; requires --dcsdd-stream-inference and --dcsdd-crop-grid')
    p.add_argument('--dcsdd-compact-staging', action='store_true',
                   help='Opt-in reduced localization staging and slice inference for independent rigid boots')
    p.add_argument('--dcsdd-filter-batch-size', type=int, default=262144,
                   help='Candidate localization chunk size for --dcsdd-bounded-filtering')
    p.add_argument('--dcsdd-fast-bbox-marking', action='store_true',
                   help='Exact-equivalent voxel-box slice marking from patch 0031.')
    p.add_argument('--dcsdd-verbose', dest='dcsdd_verbose', action='store_true')
    p.add_argument('-e', '--extractor', required=False, default=None,
                   help='legacy extractor override; normally leave unset in test_dc.py')
    p.add_argument('--udf-max-depth', dest='udf_max_depth', type=int, default=None,
                   help="DualMesh-UDF octree depth; 7 corresponds to about 128^3.")
    p.add_argument('--udf-domain-padding', dest='udf_domain_padding', type=float, default=None,
                   help="Padding around the low-UDF support bbox (default 0.15).")
    p.add_argument('--udf-domain-band', dest='udf_domain_band', type=float, default=None,
                   help="Raw model UDF band used only to choose the extraction bbox.")
    p.add_argument('--udf-fd-cell-fraction', dest='udf_fd_cell_fraction',
                   type=float, default=None,
                   help="Finite-difference step as a fraction of one octree cell.")
    p.add_argument('--udf-far-value', dest='udf_far_value', type=float, default=None,
                   help="Raw UDF returned outside adaptation support (default 0.1).")
    p.add_argument('--udf-reliable', dest='udf_reliable', type=float, default=None,
                   help="DualMesh reliable threshold in cube units (default 0.002).")
    p.add_argument('--udf-subdivide-threshold', dest='udf_subdivide_threshold',
                   type=float, default=None,
                   help="Octree adaptive-subdivide threshold (defaults to reliable).")
    p.add_argument('--udf-projection-threshold', dest='udf_projection_threshold',
                   type=float, default=None,
                   help="Grid-vertex validity threshold pu<thr (defaults to reliable).")
    p.add_argument('--udf-sample-threshold', dest='udf_sample_threshold',
                   type=float, default=None,
                   help="Dense-sample near-band threshold (default min(0.25*reliable,0.005)).")
    p.add_argument('--udf-sampling-depth', dest='udf_sampling_depth', type=int, default=None,
                   help="Dense-sampling octree depth.")
    p.add_argument('--udf-cleanup', dest='udf_cleanup', action='store_true',
                   help="Apply post-extraction cleanup (keep-largest, merge, fill holes, fix normals).")
    p.add_argument('--udf-no-fill-holes', dest='udf_no_fill_holes', action='store_true',
                   help="Disable hole-filling inside cleanup.")

    args = p.parse_args()
    opt = {
            'checkpoint_path': args.checkpoint_path,
            'root_path': op.dirname(op.abspath(__file__)),
            'checkpoints': args.checkpoints,
            'config_path': args.config_path,
            'out_path': args.out_path,
            'test_file': args.test_file,
            'shape_name': args.shape_name,
            'resolution': args.resolution,
            'extractor': args.extractor,
            'agent': args.agent,
            'surface_extraction': args.surface_extraction,
            'dcsdd_repo': args.dcsdd_repo,
            'dcsdd_methods': args.dcsdd_methods,
            'level': args.level,
    }

    opt = process_options(opt, mode='inference')
    print(opt)
    #opt['checkpoint_path'] = args.checkpoint_path
    #opt['root_path']= op.dirname(op.abspath(__file__))
    #opt['checkpoints']= args.checkpoints
    #opt['config_path']= args.config_path
    

    opt = DotDict(opt)
    
    print(opt)
    start_test(opt)
