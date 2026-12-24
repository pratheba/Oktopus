import tempfile
import unittest
from pathlib import Path

import numpy as np
from app.agent_3dvec_sdf_dc import AgentSDFDC
from app.root_leaf_combination import RootLeafPlan
from app.sdf_checkpoint_0114 import FinishedFields
from app.sdf_puffer_sparse_groups import merge_sparse_field_min, SparseSDFGroup
from utils.mc_utils import MCGrid


class FinishedFieldParity(unittest.TestCase):
    def test_exact_crop_and_support_ram_and_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            full = MCGrid(dict(reso=31, size=.6, level=0.))
            full.memmap_dir = tmp
            plan = RootLeafPlan({0:'body',1:'leg',2:'leg'}, {'g':'leg'}, ('body','leg'), False)
            cfg = {'dcsdd_crop_grid': True}
            journal = FinishedFields.create(tmp, full, plan, cfg, 'test')
            rng = np.random.default_rng(42)
            ids = np.sort(rng.choice(32**3, 9000, replace=False))
            v = np.linalg.norm(full.idx2pts(ids), axis=1)-.13
            v[0] = 15. # evaluated, not background; test inside crop below too
            # Test a >10 sample inside the crop, not clipped to sentinel.
            center = 16 + 32*(16+32*16)
            ids = np.union1d(ids, [center])
            v = np.linalg.norm(full.idx2pts(ids), axis=1)-.13
            v[np.searchsorted(ids, center)] = 15.
            journal.record('body', ids, v, batch_size=37)
            merge_sparse_field_min(full, ids, v)
            group = SparseSDFGroup()
            for k in range(2):
                idx = np.sort(rng.choice(32**3, 5000, replace=False))
                idx = idx[idx != center]
                vals = np.linalg.norm(full.idx2pts(idx)-[.13,0,0], axis=1)-.12
                group.add(idx, vals)
            journal.record('leg', group.indices, group.values, batch_size=53)
            merge_sparse_field_min(full, group.indices, group.values)
            agent = AgentSDFDC()
            s,u,empty,n = agent._grid_to_S_U(full,cfg)
            for cap in (100000000, 1):
                crop, valid = FinishedFields(journal.directory).compose(
                    full, band=agent._dcsdd_band(full.grid_config['step'],cfg),
                    bounds_fn=agent._crop_cube_bounds, batch_size=51,
                    slab_samples=400, max_ram_samples=cap)
                cs,cu,ce,cn = agent._grid_to_S_U(crop,{'dcsdd_crop_grid':False})
                self.assertEqual(cn,n)
                self.assertEqual(valid,int((~empty).sum()))
                np.testing.assert_array_equal(cs,s)
                np.testing.assert_array_equal(ce,empty)
                np.testing.assert_array_equal(cu,u)
                self.assertIn(15.,cs)
                del crop

    def test_incomplete_and_truncated_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            grid = MCGrid(dict(reso=4,size=1.,level=0.))
            plan = RootLeafPlan({0:'a'}, {}, ('a',), False)
            journal = FinishedFields.create(tmp,grid,plan,{},'test')
            with self.assertRaises(RuntimeError):
                journal.require_complete()
            journal.record('a', [2,3], [-.1, .2])
            journal.require_complete()
            (Path(journal.directory)/journal.manifest['fields'][0]['values']).write_bytes(b'')
            with self.assertRaises(IOError):
                journal.require_complete()

    def test_invalid_indices_not_committed(self):
        with tempfile.TemporaryDirectory() as tmp:
            grid = MCGrid(dict(reso=4,size=1.,level=0.))
            plan = RootLeafPlan({0:'a'}, {}, ('a',), False)
            journal = FinishedFields.create(tmp,grid,plan,{},'test')
            with self.assertRaises(ValueError):
                journal.record('a', [2,2], [-.1,.2], batch_size=1)
            with self.assertRaises(RuntimeError):
                FinishedFields(journal.directory).require_complete()

if __name__ == '__main__':
    unittest.main()
