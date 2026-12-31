"""Orientation-aware direct query regression tests (CPU)."""
import itertools
import contextlib
import io
import tempfile
import unittest
import numpy as np
from ngc.adapt_handedness import effective_transverse_flips
from app.seam_optimization import _reject_post_wrap_tilt_for_query_seams
from test_wrap_tilt_space import StraightCurve


class Handedness(unittest.TestCase):
    def setUp(self):
        self.src, self.tgt = StraightCurve(), StraightCurve()
        self.tgt.key_wrap_radius_full *= 1.2 + .4*np.sin(self.tgt.wrap_theta_bins)[None,:]
        rng = np.random.default_rng(42)
        self.points = np.column_stack((np.linspace(-.35,.35,201), rng.uniform(-.05,.05,(201,2))))
        self.arg = dict(src_0=.1, src_1=.9, tgt_0=.95, tgt_1=.05,
                        scale=1.2, rot_deg=125., adapt_debug_counts=False,
                        adapt_localize_norm=4., accessory_curve_handle=self.tgt)

    def compare(self, a, b):
        x = self.src.localize_samples_adapt(self.points, dict(self.arg, **a))
        y = self.src.localize_samples_adapt(self.points, dict(self.arg, **b))
        self.assertGreater(len(x[2]),0)
        np.testing.assert_array_equal(x[2],y[2])
        for first,second in zip(x[:2],y[:2]):
            self.assertEqual(first.keys(),second.keys())
            for k in first:
                np.testing.assert_array_equal(first[k],second[k],err_msg=k)

    def test_interval_direction_and_manual_xor(self):
        for sr,tr,u,v in itertools.product((False,True),repeat=4):
            arg=dict(src_0=.9 if sr else .1,src_1=.1 if sr else .9,
                     tgt_0=.9 if tr else .1,tgt_1=.1 if tr else .9,
                     preserve_handedness=True,flip_u=u,flip_v=v)
            with self.subTest(sr=sr,tr=tr,u=u,v=v):
                eu,ev=effective_transverse_flips(arg)
                self.assertEqual((eu,ev),(u ^ sr ^ tr,v))
                # Sign of the material-coordinate orientation in a
                # right-handed orthogonal frame away from degenerate maps.
                self.assertEqual((-1)**(sr+tr+eu+ev),(-1)**(u+v))
                self.assertEqual(effective_transverse_flips(dict(arg,preserve_handedness=False)),(u,v))

    def test_matches_explicit_reflection_all_directions(self):
        for sr,tr,wrap in itertools.product((False,True),repeat=3):
            opts=dict(src_0=.9 if sr else .1,src_1=.1 if sr else .9,
                      tgt_0=.95 if tr else .05,tgt_1=.05 if tr else .95,
                      wrap_radius=wrap,rigid_radius=not wrap)
            for u,v in itertools.product((False,True),repeat=2):
                with self.subTest(sr=sr,tr=tr,wrap=wrap,u=u,v=v):
                    self.compare(dict(opts,preserve_handedness=True,flip_u=u,flip_v=v),
                                 dict(opts,flip_u=u ^ sr ^ tr,flip_v=v))

    def test_legacy_and_auto_wrap_tilt_snug(self):
        for after in (False,True):
            opts=dict(wrap_radius=True,rigid_radius=False, tilt_u=20.,
                      tilt_u_anchor=.5,tilt_u_end=.05,
                      tilt_v=-10.,tilt_v_anchor=.5,tilt_v_end=.95,
                      wrap_tilt_order='after_wrap' if after else 'before_wrap',
                      avatar_snug_scale_field=object(),sdf_vectorize_wrap_0061=True)
            self.compare(opts,dict(opts,preserve_handedness=False))
            self.compare(dict(opts,preserve_handedness=True),dict(opts,flip_u=True))

    def test_local_jacobian_sign_on_straight_curves(self):
        x = np.array([-.13, .025, .04])
        eps = 1e-6
        points = np.vstack((x + eps*np.eye(3), x - eps*np.eye(3)))
        for reverse, auto, manual in itertools.product((False,True),repeat=3):
            args = dict(self.arg, tgt_0=.95 if reverse else .05,
                        tgt_1=.05 if reverse else .95,
                        wrap_radius=False,rigid_radius=True,
                        preserve_handedness=auto,flip_u=manual)
            acc,_,idx = self.src.localize_samples_adapt(points,args)
            np.testing.assert_array_equal(idx,np.arange(6))
            q = acc['samples_local']
            jac = ((q[:3]-q[3:])/(2*eps)).T
            sign = (-1)**(reverse ^ (auto and reverse) ^ manual)
            self.assertGreater(sign*np.linalg.det(jac),0.)

    def test_auto_snug_replay_matches_full_second_pass(self):
        from test_snug_replay_0110 import SnugReplay0110
        case = SnugReplay0110()
        case.setUp()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            case.grid.memmap_dir = tmp
            args = dict(case.args, preserve_handedness=True, tgt_0=.5, tgt_1=.1,
                        rot_deg=125., sdf_snug_replay_audit_0110=True)
            acc,av,idx,inside = case.handle.filter_grid_adapt(case.grid,args)
            self.assertGreater(len(idx),0)
            args['avatar_snug_scale_field'] = case.field
            ref = case.handle.filter_grid_adapt(case.grid,dict(args,sdf_snug_replay_0110=False))
            got = case.handle.replay_snug_localization_0110(case.grid,args,acc,av,idx,inside)
            np.testing.assert_array_equal(got[2],ref[2])
            for new,old in zip(got[:2],ref[:2]):
                for key in old:
                    np.testing.assert_array_equal(new[key],old[key],err_msg=key)
            for stage in case.grid._bounded_scratch:
                stage.cleanup()

    def test_query_seam_guard_checks_effective_flags(self):
        arg=dict(self.arg,preserve_handedness=True)
        with self.assertRaisesRegex(ValueError,'preserve_handedness'):
            _reject_post_wrap_tilt_for_query_seams(arg)
        _reject_post_wrap_tilt_for_query_seams(dict(arg,flip_u=True))
        _reject_post_wrap_tilt_for_query_seams(dict(arg,tgt_0=.05,tgt_1=.95))

    def test_invalid_intervals_and_no_mutation(self):
        self.assertEqual(effective_transverse_flips({}),(False,False))
        arg=dict(self.arg,preserve_handedness=True)
        before=arg.copy()
        self.assertEqual(effective_transverse_flips(arg),(True,False))
        self.assertEqual(arg,before)
        for opts in (dict(src_1=arg['src_0']),dict(tgt_1=arg['tgt_0']),
                     dict(tgt_0=float('nan')),dict(tgt_1=-.1)):
            with self.assertRaises(ValueError):
                effective_transverse_flips(dict(arg,**opts))
