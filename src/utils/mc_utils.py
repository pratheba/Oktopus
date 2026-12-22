import os
import tempfile
import numpy as np
import trimesh
import skimage

class MCGrid():
    """docstring for MCGrid."""
    def __init__(self, arg):
        N = arg['reso']
        size = arg['size']
        self.size = size
        self.reso = N
        N1 = N + 1
        origin = np.asarray([-size, -size, -size]) # np.asarray([-1., -1., -1.])
        #step = 2. / N
        step = 2.*size / N
        k_basis = np.asarray([1, N1, N1**2])
        self.grid_config = {
            'level': arg['level'],
            'origin': origin,
            'reso': N,
            'step': step,
            'size': size,
            'k_basis': k_basis,
            'do_flip': True,
        }

        # 10: large positive number for background vals.
        # Optional disk-backed arrays avoid retaining a ~10 GiB anonymous
        # val_grid + marks allocation at resolution 1024. Defaults unchanged.
        self._grid_tempdir = None
        memmap_dir = arg.get('memmap_dir')
        self.memmap_dir = memmap_dir
        self.geometry_only = bool(arg.get('geometry_only', False))
        if self.geometry_only:
            if not memmap_dir:
                raise ValueError('geometry_only requires memmap_dir')
            # Independent meshes use the main MCGrid for geometry/indexing
            # only. Do not reserve an unused 2049^3 SDF+marks backing file.
            self.val_grid = None
            self.empty_marks = None
            self._deferred_initialization = True
            print('[MCGrid] geometry-only grid (no accumulator storage)')
            return
        # Caller guarantees clear_grid() before reading any deferred array.
        self._deferred_initialization = bool(arg.get('defer_initial_fill', False))
        if self._deferred_initialization and not memmap_dir:
            raise ValueError('defer_initial_fill requires memmap_dir')
        if memmap_dir:
            os.makedirs(memmap_dir, exist_ok=True)
            self._grid_tempdir = tempfile.TemporaryDirectory(
                prefix='oktopus-sdf-grid-', dir=memmap_dir
            )
            self.val_grid = np.memmap(
                os.path.join(self._grid_tempdir.name, 'values.f64'),
                dtype=np.float64, mode='w+', shape=(N1**3,)
            )
            self.empty_marks = np.memmap(
                os.path.join(self._grid_tempdir.name, 'empty.bool'),
                dtype=np.bool_, mode='w+', shape=(N1**3,)
            )
            if not self._deferred_initialization:
                self.val_grid.fill(10.0)
                self.empty_marks.fill(True)
            print('[MCGrid] disk-backed SDF grid:', self._grid_tempdir.name,
                  'initialization=', 'deferred' if self._deferred_initialization else 'complete')
        else:
            self.val_grid = 10 * np.ones(N1**3)
            self.empty_marks = np.ones(N1**3, dtype=bool)


    def update_grid(self, val, kidx, mode='overwrite', mark=False):
        if mode == 'minimum':
            # TODO: inplace minimum
            self.val_grid[kidx] = np.minimum(self.val_grid[kidx], val)
        elif mode == 'overwrite':
            self.val_grid[kidx] = val
        elif mode == 'min_nonmark':
            kidx_mark = self.empty_marks[kidx]
            kidx_empty = kidx[kidx_mark]
            val_empty = val[kidx_mark]
            self.val_grid[kidx_empty] = np.minimum(
                self.val_grid[kidx_empty], val_empty)
        else:
            raise NotImplementedError
        
        if mark:
            self.empty_marks[kidx] = False
    
    def update_grid_func(self, val, kidx, func=None):
        if not hasattr(self, 'func_marks'):
            self.func_marks = self.create_marks()
        
        marks = self.func_marks[kidx]
        marks_false = np.logical_not(marks)
        kidx_true = kidx[marks]
        kidx_false = kidx[marks_false]

        self.val_grid[kidx_false] = val[marks_false]

        if np.any(marks):
            vals_true = self.val_grid[kidx_true]
            # diff_vals = vals_true - val[marks]
            if func is None:
                self.val_grid[kidx_true] = val[marks]
            else:
                self.val_grid[kidx_true] = func(val[marks], vals_true)

        self.func_marks[kidx] = True
        # return diff_vals, kidx_true
    
    def clear_grid(self, val=10.):
        if self.geometry_only:
            raise RuntimeError('Cannot clear a geometry-only MCGrid')
        self.val_grid[:] = val
        self.empty_marks[:] = True
        self._deferred_initialization = False
        if hasattr(self, 'func_marks'):
            self.func_marks[:] = False

    @staticmethod
    def get_plane(arg):
        N = arg['reso']
        N1 = N + 1
        #origin = np.asarray([-1., -1.])
        #step = 2. / N
        origin = np.asarray([-self.size, -self.size])
        step = 2*self.size / N
        k_basis = np.asarray([1, N1])

        kidx = np.arange(N1**2)
        samples_j = kidx // k_basis[1]
        samples_i = kidx % k_basis[1]
        samples_ij = np.stack([
            samples_i, samples_j
        ]).T

        samples2d = samples_ij*step + origin
        samples = np.zeros((samples2d.shape[0], 3))
        samples[:, 0] = samples2d[:,0]
        samples[:, 2] = samples2d[:,1]
        return samples
    
    def get_config(self):
        return self.grid_config
    
    def get_marked_intersection(self, kidx):
        marks = self.empty_marks[kidx]
        intsct = np.logical_not(marks)
        kidx_int = kidx[intsct]
        vals = self.val_grid[kidx_int]
        return vals, kidx_int, intsct
    
    def get_vals(self, kidx):
        return self.val_grid[kidx]
    
    def generate_samples(self, min_corner=None, max_corner=None, only_kid=False):
        N = self.reso
        step = self.grid_config['step']
        origin = self.grid_config['origin']
        k_basis = self.grid_config['k_basis']
        if max_corner is None:
            max_corner = np.asarray([N, N, N])
        else:
            max_corner = np.clip(max_corner, a_min=None, a_max=N).astype(int)
        
        if min_corner is None:
            min_corner = np.asarray([0, 0, 0])
        else:
            min_corner = np.clip(min_corner, a_min=0, a_max=None).astype(int)

        xr = np.arange(min_corner[0], max_corner[0]+1)
        yr = np.arange(min_corner[1], max_corner[1]+1)
        zr = np.arange(min_corner[2], max_corner[2]+1)
        X, Y, Z = np.meshgrid(xr, yr, zr)
        sample_ijk = np.vstack([X.flatten(), Y.flatten(), Z.flatten()]).T
        samples_kid = (sample_ijk.astype(k_basis.dtype)) @ k_basis
        if only_kid:
            return samples_kid
        
        samples = sample_ijk*step + origin
        return samples, samples_kid

    def generate_samples_bbox(self, bmin, bmax):
        origin = self.grid_config['origin']
        step = self.grid_config['step']
        max_corner = np.floor((bmax - origin) / step) + 1
        min_corner = np.floor((bmin - origin) / step)
        return self.generate_samples(min_corner, max_corner)
    

    def filter_grid_ball(self, p, r):
        bmin = p - r
        bmax = p + r
        samples, kidx = self.generate_samples_bbox(bmin, bmax)
        ds = np.linalg.norm(samples-p, axis=1)
        inside = ds <= r
        return samples[inside], kidx[inside]

    def create_marks(self):
        N1 = self.reso + 1
        return np.zeros(N1**3, dtype=bool)
    

    def mark_bbox(self, bmax, bmin, marks=None, extend_bbox=False):
        origin = self.grid_config['origin']
        step = self.grid_config['step']
        max_corner = np.floor((bmax - origin) / step) + 1
        min_corner = np.floor((bmin - origin) / step)
        
        if extend_bbox:
            max_corner += 1
            min_corner -= 1

        kidx = self.generate_samples(min_corner, max_corner, only_kid=True)
        if marks is None:
            self.empty_marks[kidx] = False
        else:
            marks[kidx] = True

    def get_marked(self, marks=None):
        origin = self.grid_config['origin']
        step = self.grid_config['step']
        k_basis = self.grid_config['k_basis']

        if marks is None:
            marks = np.logical_not(self.empty_marks)

        kidx = np.argwhere(marks).flatten()
        samples_k = kidx // k_basis[2]
        samples_j = (kidx - k_basis[2]*samples_k) // k_basis[1]
        samples_i = kidx % k_basis[1]
        samples_ijk = np.stack([
            samples_i, samples_j, samples_k
        ]).T

        samples = samples_ijk*step + origin
        return samples, kidx
    
    def idx2pts(self, kidx):
        origin = self.grid_config['origin']
        step = self.grid_config['step']
        k_basis = self.grid_config['k_basis']

        samples_k = kidx // k_basis[2]
        samples_j = (kidx - k_basis[2]*samples_k) // k_basis[1]
        samples_i = kidx % k_basis[1]
        samples_ijk = np.stack([
            samples_i, samples_j, samples_k
        ]).T

        samples = samples_ijk*step + origin
        return samples

    def voxelize_points(self, points):
        origin = self.grid_config['origin']
        step = self.grid_config['step']
        k_basis = self.grid_config['k_basis']
        
        ijk = ((points - origin) / step).astype(int)
        kid = ijk @ k_basis

        N1 = self.reso + 1
        voxel = np.zeros(N1**3, dtype=bool)
        voxel[kid] = True
        return voxel

    def extract_mesh(self, face_flip=True, pad=2, keep_largest=True):
        config = self.grid_config
        N1 = self.reso + 1

        sdf_val = self.val_grid.reshape(N1, N1, N1)
        valid = (~self.empty_marks).reshape(N1, N1, N1)

        if not np.any(valid):
            return trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64), process=False)

        ijk = np.argwhere(valid)
        mn = np.maximum(ijk.min(axis=0) - pad, 0)
        mx = np.minimum(ijk.max(axis=0) + pad, N1 - 1)

        sdf_crop = sdf_val[mn[0]:mx[0]+1, mn[1]:mx[1]+1, mn[2]:mx[2]+1]

        verts, faces, _, _ = skimage.measure.marching_cubes(
            sdf_crop,
            level=config['level'],
            spacing=[config['step']] * 3
        )

        crop_origin = config['origin'] + mn * config['step']
        verts = verts + crop_origin

        if config['do_flip']:
            verts_align = np.zeros_like(verts)
            verts_align[:, 0] = verts[:, 2]
            verts_align[:, 1] = verts[:, 1]
            verts_align[:, 2] = verts[:, 0]
        else:
            verts_align = verts

        if face_flip:
            faces = faces[:, [0, 2, 1]]

        mesh = trimesh.Trimesh(vertices=verts_align, faces=faces, process=False)

        # Keep all disconnected components for standalone shape_transform:
        # right/left wings must not be reduced to the largest one.
        if (keep_largest and not getattr(self, '_shape_transform_keep_all_components', False)
                and len(mesh.faces) > 0):
            parts = mesh.split(only_watertight=False)
            if len(parts) > 0:
                mesh = max(parts, key=lambda m: len(m.faces))

        return mesh


    def extract_mesh_masked_cropped(self, face_flip=True, pad=1):
        """Contour only evaluated SDF support, on its cropped bounding box.

        ``empty_marks`` distinguishes unqueried grid cells from valid positive
        SDF samples.  Without ``mask=valid``, native MC interprets the +10
        sentinel outside the evaluated support as real outside geometry and
        can create false caps across an accessory's cropped boundary.

        The active runtime grid is ``utils.mc_utils.MCGrid`` (used by
        test_dc.py), which previously lacked this method even though the
        separate ``ngc.handle_utils.MCGrid`` already implemented it.
        """
        n = self.reso + 1
        valid_idx = np.flatnonzero(~self.empty_marks)
        if valid_idx.size == 0:
            return trimesh.Trimesh(
                vertices=np.zeros((0, 3)),
                faces=np.zeros((0, 3), dtype=np.int64),
                process=False,
            )

        axis0 = valid_idx // (n * n)
        axis1 = (valid_idx // n) % n
        axis2 = valid_idx % n
        lo = np.array([axis0.min(), axis1.min(), axis2.min()], dtype=int)
        hi = np.array([axis0.max(), axis1.max(), axis2.max()], dtype=int)
        lo = np.maximum(lo - int(pad), 0)
        hi = np.minimum(hi + int(pad), n - 1)
        slc = tuple(slice(int(lo[i]), int(hi[i]) + 1) for i in range(3))
        values = np.ascontiguousarray(self.val_grid.reshape((n, n, n))[slc])
        valid = np.ascontiguousarray((~self.empty_marks).reshape((n, n, n))[slc])
        level = float(self.grid_config['level'])
        active = values[valid]
        if not (np.any(active < level) and np.any(active > level)):
            return trimesh.Trimesh(
                vertices=np.zeros((0, 3)),
                faces=np.zeros((0, 3), dtype=np.int64),
                process=False,
            )
        step = float(self.grid_config['step'])
        verts, faces, _, _ = skimage.measure.marching_cubes(
            values, level=level, spacing=[step] * 3, mask=valid
        )
        verts += self.grid_config['origin'] + lo * step
        if self.grid_config['do_flip']:
            verts = verts[:, [2, 1, 0]]
        if face_flip:
            faces = faces[:, [0, 2, 1]]
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    def extract_mesh_masked(self, face_flip=True):
        """Support-aware native MC without materializing the full dense mask."""
        return self.extract_mesh_masked_cropped(face_flip=face_flip)


    def extract_mesh1(self, face_flip=True, pad=2, keep_largest=True):
        config = self.grid_config
        N1 = self.reso + 1
        sdf_val = self.val_grid.reshape(N1, N1, N1)
        valid = (~self.empty_marks).reshape(N1, N1, N1)
        verts, faces, _, _ = skimage.measure.marching_cubes(
            sdf_val,
            level=config['level'],
            spacing=[config['step']] * 3
        )

        verts = verts + config['origin']
        # move the origin and flip x-z axis
        if config['do_flip']:
            verts_align = np.zeros_like(verts)
            verts_align[:, 0] = verts[:, 2]
            verts_align[:, 1] = verts[:, 1]
            verts_align[:, 2] = verts[:, 0]

        if face_flip:
            faces = faces[:, [0, 2, 1]]

        mesh = trimesh.Trimesh(
            vertices=verts_align,
            faces=faces,
            process=False
        )
        return mesh
