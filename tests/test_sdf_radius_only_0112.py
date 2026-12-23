"""Radius-only accessory interpolation retains exact SDF model input fields."""
import contextlib
import io
import tempfile
import unittest
from unittest import mock
import numpy as np
import test_snug_replay_0110 as replay

class RadiusOnly0112(unittest.TestCase):
    def test_rigid_wrap_and_snug(self):
        for wrap, snug in ((False, False), (True, False), (True, True)):
            with self.subTest(wrap=wrap, snug=snug), tempfile.TemporaryDirectory() as tmp:
                case = replay.SnugReplay0110()
                case.setUp()
                case.grid.memmap_dir = tmp
                args = dict(case.args, wrap_radius=wrap, rigid_radius=not wrap,
                            auto_avatar_snug_field=snug, sdf_snug_replay_0110=False,
                            _sdf_puffer_bounded_wrap_staging=wrap)
                if snug:
                    args['avatar_snug_scale_field'] = case.field
                tgt = args['accessory_curve_handle'].core
                with contextlib.redirect_stdout(io.StringIO()):
                    ref = case.handle.filter_grid_adapt(case.grid, args)
                    with mock.patch.object(tgt, 'interpolate', wraps=tgt.interpolate) as interp:
                        got = case.handle.filter_grid_adapt(case.grid,
                                dict(args, _sdf_radius_only_0112=True))
                    self.assertTrue(any(c.kwargs.get('points') is False and
                                        c.kwargs.get('frame') is False for c in interp.call_args_list))
                np.testing.assert_array_equal(ref[2], got[2])
                self.assertGreater(len(got[2]), 0)
                for expected, actual in zip(ref[:2], got[:2]):
                    self.assertEqual(set(expected), set(actual))
                    for key in expected:
                        np.testing.assert_array_equal(expected[key], actual[key], err_msg=key)
                for stage in case.grid._bounded_scratch:
                    stage.cleanup()

    def test_replay_with_radius_only(self):
        case = replay.SnugReplay0110()
        case.setUp()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            case.grid.memmap_dir = tmp
            args = dict(case.args, _sdf_radius_only_0112=True, sdf_snug_replay_audit_0110=True)
            acc, av, idx, inside = case.handle.filter_grid_adapt(case.grid, args)
            args['avatar_snug_scale_field'] = case.field
            ref = case.handle.filter_grid_adapt(case.grid,
                        dict(args, _sdf_radius_only_0112=False, sdf_snug_replay_0110=False))
            got = case.handle.replay_snug_localization_0110(case.grid, args, acc, av, idx, inside)
            np.testing.assert_array_equal(ref[2], got[2])
            for expected, actual in zip(ref[:2], got[:2]):
                for key in expected:
                    np.testing.assert_array_equal(expected[key], actual[key], err_msg=key)
            for stage in case.grid._bounded_scratch:
                stage.cleanup()
