"""CPU regression tests for inverse tilt of an already wrapped accessory.

PYTHONPATH=src:src/ngc python -m unittest discover -s tests -p test_wrap_tilt_space.py -v
"""
import unittest
import numpy as np
from ngc.pwla_curve._localize import _LocalizeMixin, _wrap_tilt_inverse_uv
from app.seam_optimization import _reject_post_wrap_tilt_for_query_seams
from test_sdf_wrap_after_gate_0042 import CurveFixture


class StraightCurve(CurveFixture):
    def __init__(self):
        super().__init__()
        self.key_ts = np.linspace(0., 1., 6)
        self.key_wrap_radius_full = ((.12 + .10 * self.key_ts[:, None]) *
                                    (1. + .45 * np.cos(self.wrap_theta_bins)[None, :]))

    def calc_curve_length(self):
        return 1., self.key_ts.copy()

    map_coords_to_by_arclen = _LocalizeMixin.map_coords_to_by_arclen


class WrapTiltTest(unittest.TestCase):
    def setUp(self):
        self.src, self.tgt = StraightCurve(), StraightCurve()
        self.tgt.key_wrap_radius_full *= 1.2 + .4 * np.sin(self.tgt.wrap_theta_bins)[None, :]
        self.arg = dict(src_0=.1, src_1=.9, tgt_0=.0, tgt_1=1.,
                        scale=1.2, rot_deg=31., wrap_radius=True,
                        rigid_radius=False, wrap_angular_follow=1.,
                        adapt_debug_counts=False, adapt_localize_norm=4.,
                        accessory_curve_handle=self.tgt)
        rng = np.random.default_rng(42)
        s = np.linspace(.15, .85, 201)
        self.points = np.column_stack((s-.5, rng.uniform(-.05,.05,(len(s),2))))

    def run_map(self, points, **kw):
        return self.src.localize_samples_adapt(points, {**self.arg, **kw})

    def test_composition_matches_untilted_field_at_inverse_shear(self):
        # Independent oracle: anchor maps to source u=.5 via smoothstep;
        # source s=.5. Tilt V is in rotated accessory axes.
        for follow in (0., .5, 1.):
            for fast in (False, True):
                opts = dict(wrap_angular_follow=follow, sdf_optimize_zero_angular_wrap=fast)
                q = self.points.copy()
                d = np.tan(np.deg2rad(-20.)) * np.maximum(.5 - (q[:,0]+.5), 0.)
                theta = np.deg2rad(self.arg['rot_deg'])
                q[:,1] -= np.sin(theta)*d
                q[:,2] -= np.cos(theta)*d
                ref, _, ref_idx = self.run_map(q, **opts)
                got, avatar, idx = self.run_map(self.points, **opts,
                    tilt_v=-20., tilt_v_anchor=.5, tilt_v_end=.2)
                np.testing.assert_array_equal(idx, ref_idx)
                self.assertEqual(len(idx), len(q))
                np.testing.assert_allclose(got['samples_local'], ref['samples_local'], atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(avatar['samples'], self.points[idx], atol=1e-12)
                legacy, _, _ = self.run_map(self.points, **opts, wrap_tilt_order='before_wrap', tilt_v=-20., tilt_v_anchor=.5, tilt_v_end=.2)
                self.assertGreater(np.max(np.abs(legacy['samples_local']-got['samples_local'])), .01)

    def test_zero_and_legacy_parity(self):
        for a,b in (({},dict(wrap_tilt_space='avatar',tilt_v=0.)),
                    (dict(tilt_v=-20.),dict(tilt_v=-20.,wrap_tilt_order='after_wrap')),
                    (dict(tilt_v=-20.),dict(tilt_v=-20.,wrap_tilt_space='avatar')),
                    (dict(tilt_v=-20.,wrap_tilt_order='before_wrap'),dict(tilt_v=-20.,wrap_tilt_space='accessory')),
                    (dict(wrap_radius=False,rigid_radius=True,tilt_v=-20.),
                     dict(wrap_radius=False,rigid_radius=True,tilt_v=-20.,wrap_tilt_space='avatar'))):
            out1 = self.run_map(self.points,**a); out2 = self.run_map(self.points,**b)
            for x,y in zip(out1[:2],out2[:2]):
                self.assertEqual(x.keys(), y.keys())
                for k in x: np.testing.assert_array_equal(x[k],y[k],err_msg=k)
            np.testing.assert_array_equal(out1[2],out2[2])

    def test_reversed_target_anchor_and_both_axes(self):
        s = np.array([.2,.35,.5,.65,.8])
        # A non-midpoint anchor corresponding to source u=.25 via smoothstep.
        # Reversed target means decreasing target s goes toward increasing src s.
        anchor = 1. - (.25**2 * (3.-2.*.25))
        arg = dict(self.arg,tgt_0=1.,tgt_1=0.,tilt_u=10.,tilt_v=-20.,
                   tilt_u_anchor=anchor,tilt_v_anchor=anchor,tilt_u_end=0.,tilt_v_end=0.)
        u,v = _wrap_tilt_inverse_uv(self.src,self.tgt,s,arg,np.zeros_like(s),np.zeros_like(s),0.)
        d = np.maximum(s-.3,0.)
        np.testing.assert_allclose(u,-np.tan(np.deg2rad(10.))*d,atol=1e-12)
        np.testing.assert_allclose(v,-np.tan(np.deg2rad(-20.))*d,atol=1e-12)

    def test_seam_guard(self):
        _reject_post_wrap_tilt_for_query_seams(dict(self.arg,tilt_v=-20.,wrap_tilt_order='before_wrap'))
        _reject_post_wrap_tilt_for_query_seams(dict(self.arg,tilt_v=0.))
        with self.assertRaisesRegex(ValueError,'query seam'):
            _reject_post_wrap_tilt_for_query_seams(dict(self.arg,tilt_v=-20.))

    def test_invalid_order(self):
        with self.assertRaisesRegex(ValueError, 'wrap_tilt_order'):
            self.run_map(self.points, wrap_tilt_order='unknown', tilt_v=-20.)
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            self.run_map(self.points, wrap_tilt_order='after_wrap', wrap_tilt_space='accessory')


if __name__ == '__main__':
    unittest.main()
