"""0110: second snug pass must preserve the full legacy corrected model inputs."""
import contextlib
import io
import tempfile
import unittest
from unittest import mock
import numpy as np
from ngc.curve_handle import CurveHandle
from ngc.handle_utils.mesh_utils import CylindersMesh
from utils.mc_utils import MCGrid
from test_localize_reuse_0059 import WorkingCurve


class SnugReplay0110(unittest.TestCase):
    def setUp(self):
        self.handle = CurveHandle.__new__(CurveHandle)
        self.handle.core = WorkingCurve()
        rng = np.random.default_rng(110)
        self.handle.core.key_wrap_radius_full = .1 + rng.random((6,16))*.1
        tgt = WorkingCurve()
        tgt.key_wrap_radius_full = .1 + rng.random((6,16))*.2
        cyl = CylindersMesh()
        cyl.cylinder_samples = rng.normal(0, .35, (18, 15, 3))
        self.handle.cyl_mesh = cyl
        self.grid = MCGrid({'reso': 19, 'size': 2., 'level': 0.})
        self.args = dict(mode='direct', src_0=.3, src_1=.98, tgt_0=.1, tgt_1=.5,
                         scale=.9, rot_deg=0., tloc=[.1,0.,0.], tilt_v=0.,
                         wrap_radius=True, rigid_radius=False,
                         accessory_curve_handle=type('Accessory', (), {'core': tgt})(),
                         auto_avatar_snug_field=True,
                         _sdf_puffer_bounded_wrap_staging=True,
                         _sdf_puffer_minimal_staging=True,
                         dcsdd_bounded_filtering=True, dcsdd_filter_batch_size=43,
                         sdf_localize_after_gate=True, sdf_vectorize_wrap_0061=True,
                         sdf_projection_cache_0054=True, sdf_projection_refine_fast_0055=True,
                         adapt_debug_counts=False, snug_debug=True,
                         sdf_snug_replay_0110=True)
        self.field = dict(scale=.7+.5*rng.random((8,16)),
                          s_bins=np.linspace(0,1,8),
                          theta_bins=np.linspace(-np.pi,np.pi,16,endpoint=False))

    def test_exact_parity_no_second_projection_and_inplace_stage(self):
        for audit in (False, True):
            with self.subTest(audit=audit), tempfile.TemporaryDirectory() as tmp:
                self.grid.memmap_dir=tmp
                args=dict(self.args, sdf_snug_replay_audit_0110=audit)
                with contextlib.redirect_stdout(io.StringIO()):
                    acc,av,idx,inside=self.handle.filter_grid_adapt(self.grid,args)
                    before=acc['samples_local'].copy()
                    self.assertGreater(len(idx),0)
                    args['avatar_snug_scale_field']=self.field
                    reference=self.handle.filter_grid_adapt(self.grid,dict(args,sdf_snug_replay_0110=False))
                    stages=len(self.grid._bounded_scratch)
                    if audit:
                        result=self.handle.replay_snug_localization_0110(self.grid,args,acc,av,idx,inside)
                    else:
                        with mock.patch.object(self.handle.core,'curve_projection_interval',side_effect=AssertionError('second projection')):
                            result=self.handle.replay_snug_localization_0110(self.grid,args,acc,av,idx,inside)
                        self.assertEqual(len(self.grid._bounded_scratch),stages)
                self.assertIs(result[0],acc)
                self.assertIs(result[1],av)
                self.assertIs(result[2],idx)
                self.assertTrue(np.any(before!=acc['samples_local']))
                np.testing.assert_array_equal(result[2],reference[2])
                for new,old in zip(result[:2],reference[:2]):
                    for key in new:
                        np.testing.assert_array_equal(new[key],old[key],err_msg=key)
                for stage in self.grid._bounded_scratch:
                    stage.cleanup()
                self.grid._bounded_scratch.clear()

    def test_single_batch_inference_metadata_is_not_replayed(self):
        import torch
        from agent_3dvec_base import AgentBase

        agent = AgentBase()
        agent.device = torch.device('cpu')
        agent.feat_dict = {'acc': 1, 'avatar': 2}
        agent.model = mock.Mock()
        agent.model.inference_full.side_effect = lambda data, **kw: {
            'dist': torch.zeros(len(data['coords'])),
            'dist_base': torch.zeros(len(data['coords'])),
        }
        for audit in (False, True):
            with self.subTest(audit=audit), tempfile.TemporaryDirectory() as tmp:
                self.grid.memmap_dir = tmp
                args = dict(self.args, sdf_snug_replay_audit_0110=audit)
                with contextlib.redirect_stdout(io.StringIO()):
                    acc, av, idx, inside = self.handle.filter_grid_adapt(self.grid, args)
                    self.assertGreater(len(idx), 0)
                    # Invoke the actual single-batch helper that mutates both
                    # dictionaries in the production auto-snug first pass.
                    for data, key in ((acc, 'acc'), (av, 'avatar')):
                        agent._inference_full_vals(data, key, batch_size=len(idx)+1,
                                                   slice_batches=True)
                        self.assertIn('device', data)
                        self.assertIn('curve_idx', data)
                    args['avatar_snug_scale_field'] = self.field
                    ref = self.handle.filter_grid_adapt(
                        self.grid, dict(args, sdf_snug_replay_0110=False))
                    result = self.handle.replay_snug_localization_0110(
                        self.grid, args, acc, av, idx, inside)
                np.testing.assert_array_equal(result[2], ref[2])
                for new, old in zip(result[:2], ref[:2]):
                    self.assertEqual(set(new), set(old))
                    for key in old:
                        np.testing.assert_array_equal(new[key], old[key], err_msg=key)
                for stage in self.grid._bounded_scratch:
                    stage.cleanup()
                self.grid._bounded_scratch.clear()

    def test_unsupported_penetration_guard_does_not_record_replay(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            self.grid.memmap_dir=tmp
            args=dict(self.args,snug_penetration_guard=True)
            self.handle.filter_grid_adapt(self.grid,args)
            self.assertNotIn('_snug_replay_batches_0110',args)
            for stage in self.grid._bounded_scratch:
                stage.cleanup()
            self.grid._bounded_scratch.clear()


if __name__ == '__main__':
    unittest.main()
