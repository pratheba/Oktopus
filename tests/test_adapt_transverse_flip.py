"""CPU tests of direct material-coordinate reflection, not mesh postprocessing."""
import unittest
import contextlib
import io
import tempfile
import numpy as np
from unittest import mock
import ngc.pwla_curve._localize as loc
from app.seam_optimization import _reject_post_wrap_tilt_for_query_seams
from test_wrap_tilt_space import StraightCurve


class TransverseFlip(unittest.TestCase):
    def setUp(self):
        self.src, self.tgt = StraightCurve(), StraightCurve()
        self.tgt.key_wrap_radius_full *= 1.2 + .4*np.sin(self.tgt.wrap_theta_bins)[None, :]
        rng = np.random.default_rng(42)
        self.points = np.column_stack((np.linspace(-.35,.35,201), rng.uniform(-.05,.05,(201,2))))
        self.arg = dict(src_0=.1, src_1=.9, tgt_0=.95, tgt_1=.05,
                        scale=1.2, rot_deg=125., adapt_debug_counts=False,
                        adapt_localize_norm=4., accessory_curve_handle=self.tgt)

    def run_map(self, points=None, **kw):
        return self.src.localize_samples_adapt(self.points if points is None else points,
                                              dict(self.arg, **kw))

    def test_default_exact_parity_and_rigid_reflection(self):
        for wrap in (False, True):
            mode = dict(wrap_radius=wrap, rigid_radius=not wrap)
            ref, avatar, idx = self.run_map(**mode)
            got, av, ii = self.run_map(**mode, flip_u=False, flip_v=False)
            np.testing.assert_array_equal(idx, ii)
            for k in ref:
                np.testing.assert_array_equal(got[k], ref[k])
            for u,v in ((True,False),(False,True),(True,True)):
                got,av,ii = self.run_map(**mode,flip_u=u,flip_v=v)
                np.testing.assert_array_equal(ii,idx)
                for k in avatar:
                    np.testing.assert_array_equal(av[k],avatar[k])
                np.testing.assert_array_equal(got['coords'], ref['coords'])
                if not wrap:
                    expected = ref['samples_local']*np.array([1,-1 if u else 1,-1 if v else 1])
                    np.testing.assert_allclose(got['samples_local'],expected,atol=1e-12)

    def test_wrap_uses_reflected_accessory_angle_not_avatar_angle(self):
        for fast in (False,True):
            kwargs = dict(wrap_radius=True, rigid_radius=False, sdf_vectorize_wrap_0061=fast,
                          avatar_snug_scale_field=object())
            with mock.patch.object(loc, 'interpolate_wrap_radius1', wraps=loc.interpolate_wrap_radius1) as lookup:
                ref,_,idx = self.run_map(**kwargs)
                source_angle = lookup.call_args_list[0].args[2].copy()
                target_angle = lookup.call_args_list[1].args[2].copy()
                lookup.reset_mock()
                out,_,ii = self.run_map(**kwargs,flip_u=True)
                np.testing.assert_array_equal(ii,idx)
                np.testing.assert_array_equal(lookup.call_args_list[0].args[2],source_angle)
                np.testing.assert_allclose(lookup.call_args_list[1].args[2], np.pi-target_angle,atol=1e-12)
                self.assertGreater(np.max(np.abs(out['rho']-ref['rho'])),1e-4)

    def test_post_wrap_tilt_inverse_with_reflection(self):
        arg=dict(wrap_radius=True,rigid_radius=False,flip_u=True,flip_v=False)
        q=self.points.copy()
        # Reversed target arc; the .5 anchor maps to source .5.
        # end=.05 points toward increasing avatar s.
        du=np.tan(np.deg2rad(20.))*np.maximum(q[:,0],0.)
        a=np.deg2rad(self.arg['rot_deg'])
        q[:,1]+=np.cos(a)*du
        q[:,2]-=np.sin(a)*du
        ref,_,idx=self.run_map(q,**arg)
        got,_,ii=self.run_map(**arg,tilt_u=20.,tilt_u_anchor=.5,tilt_u_end=.05)
        np.testing.assert_array_equal(ii,idx)
        np.testing.assert_allclose(got['samples_local'],ref['samples_local'],atol=1e-12)

    def test_snug_replay_reflected_matches_full_second_pass(self):
        from test_snug_replay_0110 import SnugReplay0110
        case = SnugReplay0110()
        case.setUp()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            case.grid.memmap_dir = tmp
            args = dict(case.args, flip_u=True, rot_deg=125., sdf_snug_replay_audit_0110=True)
            acc, av, idx, inside = case.handle.filter_grid_adapt(case.grid, args)
            self.assertGreater(len(idx), 0)
            args['avatar_snug_scale_field'] = case.field
            ref = case.handle.filter_grid_adapt(case.grid, dict(args, sdf_snug_replay_0110=False))
            got = case.handle.replay_snug_localization_0110(case.grid, args, acc, av, idx, inside)
            np.testing.assert_array_equal(got[2], ref[2])
            for new, old in zip(got[:2], ref[:2]):
                for key in old:
                    np.testing.assert_array_equal(new[key], old[key], err_msg=key)
            for stage in case.grid._bounded_scratch:
                stage.cleanup()

    def test_unsupported_query_seams_rejected(self):
        with self.assertRaisesRegex(ValueError,'flip_u/flip_v'):
            _reject_post_wrap_tilt_for_query_seams(dict(flip_u=True))
