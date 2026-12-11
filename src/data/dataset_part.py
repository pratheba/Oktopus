import os, sys, pickle
import torch
import numpy as np
import trimesh

import os.path as op
from pathlib import Path
from torch.utils.data import Dataset
from ngc import Handle


# src/data/dataset_part.py -> project root
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_dataset_root(path_spec):
    """Use a YAML dataset root, relative to Oktopus when not absolute."""
    path = Path(path_spec).expanduser()
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(
            f"Dataset root does not exist: {path}. "
            "Expected Pack3MDataset/SDF or Pack3MDataset/UDF."
        )
    return path


def resolve_model_list(root_path, data_path, dataset_root=None):
    """Match the model-list lookup used by the SDF/UDF preprocessors.

    Samples/handles remain under root_path/<model>; the shared dataset_root
    is consulted ONLY for the list of models, never for training samples.
    """
    root_path = Path(root_path).resolve()
    shared_root = (Path(dataset_root).expanduser().resolve()
                   if dataset_root is not None else root_path.parent)
    requested = Path(data_path).expanduser()
    if requested.is_absolute():
        candidates = [requested]
    else:
        candidates = [root_path / requested,
                      shared_root / requested,
                      _PROJECT_ROOT / requested,
                      Path.cwd() / requested]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        f"Model list {data_path!r} could not be found. Tried: "
        + ", ".join(str(path) for path in candidates)
    )

class NGCDataset(Dataset):
    """
    docstring for NGCDataset.

    """
    def __init__(self, arg):
        super(NGCDataset, self).__init__()
        self.root_path = str(resolve_dataset_root(arg['root']))

        self.mode = arg['mode']
        self.n_sample = arg['n_sample'] # default 1024
        self.n_surface_sample = self.n_sample * 2 #arg['n_surface_sample'] # default 2048
        self.input_data_path = arg['data_path']

        model_list = resolve_model_list(
            self.root_path, self.input_data_path, arg.get('dataset_root')
        )
        print(f"[training dataset] root={self.root_path} list={model_list}")
        self.data_name_type = np.atleast_1d(
            np.loadtxt(model_list, dtype=str)
        ).tolist()
        if not self.data_name_type:
            raise ValueError(f"Model list is empty: {model_list}")

        self.data_names = []
        self.shape_type = []
        for name in self.data_name_type:
            name, shape_type = name.split('|')
            self.data_names.append(name)
            self.shape_type.append(shape_type)
        
        if 'shape_name' in arg:
            self.data_names = [str(arg['shape_name'])]

        # SDF or UDF is selected purely by config: file_name + field.
        # field='udf' reads udf/udf_base/udf_res into the same gt slots,
        # so the model, loss and training loop are unchanged.
        self.file_name = arg.get('file_name', 'sdf_samples.pkl')
        self.field = arg.get('field', 'sdf')

        self.handles = self.load_handles()
        self.inputs = self.load_inputs()

        if self.mode == 'train':
            self.data_path = 'train_data'

        if self.mode == 'val':
            self.data_path = 'val_data'

        if self.mode == 'all':
            self.data_path = 'all_data'

        if self.mode == 'inference':
            self.data_path = 'val_data'

    
    def load_handles(self):
        handles = []
        for name,shape_type in zip(self.data_names, self.shape_type):
            item_path = op.join(self.root_path, name)
            #handle_path = op.join(item_path, 'handle', 'std_handle.pkl')
            handle_path = op.join(item_path, 'handle', 'std_handle.npz')
            if not op.isfile(handle_path):
                raise FileNotFoundError(
                    f"Missing handle: {handle_path}. "
                    "The handle must be under SDF/<model>/handle or "
                    "UDF/<model>/handle, matching dataset.root."
                )
            print(handle_path)
            handle = Handle()
            handle.load(handle_path, shape_type)
            handles.append(handle)

        return handles
    
    def load_inputs(self):
        inputs = []
        curve_nums = [handle.num_curve for handle in self.handles]
        print('Total num of curves:{}, {} shapes'.format(
            sum(curve_nums), len(curve_nums)
        ))
        curve_nums.insert(0, 0)
        idx_range = np.cumsum(curve_nums)
        hid = 0

        for name in self.data_names:
            start, end = idx_range[hid], idx_range[hid+1]
            inputs.append(np.arange(start, end))
            hid += 1
            
        return inputs


    def __len__(self):
        return len(self.data_names)
    
    def __getitem__(self, idx):
        name = self.data_names[idx]
        item_path = op.join(self.root_path, name)

        data_path = op.join(item_path, self.data_path, self.file_name)
        #print("data path = ", data_path)

        if not op.isfile(data_path):
            raise FileNotFoundError(
                f"Missing training samples: {data_path}. "
                f"Expected {self.file_name} under {self.root_path}/<model>/"
                f"{self.data_path}/. Check that preprocessing finished."
            )
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        
        input_curve_idx = self.inputs[idx]
        ### The curve IDS are indexed for all the shapes
        # i.e if first shape has 4 curves, the ids becomes [0, 1, 2, 3]
        # the next shape with 3 curves will have the global curve IDS [ 4, 5, 6]
        # the local curve ids internally can start from [0, 1, 2]

        # here input_curve_idx is the global one
        #print("input_curve_idx = ", input_curve_idx, flush=True)
        #exit()

        #input1, gt1, sidx1 = self.get_curve_data(data['surface'], input_curve_idx, self.n_sample)
        #input2, gt2, sidx2 = self.get_curve_data(data['space'], input_curve_idx, self.n_sample)
        #input3, gt3, sidx3 = self.get_curve_data(data['on_surface'], input_curve_idx, self.n_surface_sample)
        input1, gt1, sidx1 = self.get_curve_data(data['pert_surface'], input_curve_idx, self.n_sample)
        input2, gt2, sidx2 = self.get_curve_data(data['space'], input_curve_idx, self.n_sample)
        input3, gt3, sidx3 = self.get_curve_data(data['on_surface'], input_curve_idx, self.n_surface_sample)
        #gt_base1 = torch.from_numpy(data['base_pert_surface_sdf'][sidx1]).float()
        #gt_base2 = torch.from_numpy(data['base_space_sdf'][sidx2]).float()
        #gt_base3 = torch.from_numpy(data['base_on_surface_sdf'][sidx3]).float()
        #gt_residual1 = torch.from_numpy(data['residual_pert_surface_sdf'][sidx1]).float()
        #gt_residual2 = torch.from_numpy(data['residual_space_sdf'][sidx2]).float()
        #gt_residual3 = torch.from_numpy(data['residual_on_surface_sdf'][sidx3]).float()
        #input_base1, gt_base1 = self.get_curve_data(data['base_surface'], input_curve_idx, self.n_sample)
        #input_base2, gt_base2 = self.get_curve_data(data['base_space'], input_curve_idx, self.n_sample)
        #input_base3, gt_base3 = self.get_curve_data(data['base_on_surface'], input_curve_idx, self.n_surface_sample)
        #input_residual1, gt_residual1 = self.get_curve_data(data['residual_surface'], input_curve_idx, self.n_sample)
        #input_residual2, gt_residual2 = self.get_curve_data(data['residual_space'], input_curve_idx, self.n_sample)
        #input_residual3, gt_residual3 = self.get_curve_data(data['residual_on_surface'], input_curve_idx, self.n_surface_sample)
        data_input = {
            'samples': torch.cat([input1['samples'], input2['samples'], input3['samples']], dim=0),
            'coords': torch.cat([input1['coords'], input2['coords'], input3['coords']]),
            'angles': torch.cat([input1['angles'], input2['angles'], input3['angles']]),
            'rho': torch.cat([input1['rho'], input2['rho'], input3['rho']]),
            'rho_n': torch.cat([input1['rho_n'], input2['rho_n'], input3['rho_n']]),
            'radius': torch.cat([input1['radius'], input2['radius'], input3['radius']]),
            'curve_idx': torch.cat([input1['curve_idx'], input2['curve_idx'], input3['curve_idx']]),
        }
        data_gt = {
            'dist': torch.cat([gt1['dist'], gt2['dist'], gt3['dist']]),
            'dist_base': torch.cat([gt1['dist_base'], gt2['dist_base'], gt3['dist_base']]),
            'dist_res': torch.cat([gt1['dist_res'], gt2['dist_res'], gt3['dist_res']]),
        }
        #exit()

        info = {}

        return data_input, data_gt, info

    def get_curve_base_residual_data(self, curve_data,sample_idx):
        samples_sdf = curve_data[self.field][sample_idx]

    def get_curve_data(self, curve_data, input_curve_idx, n_samples=1024):
        samples_local = curve_data['samples_local']
        #samples_global = curve_data['samples_global']
        #print("sample local = ", samples_local[0:10])
        samples_coords = curve_data['coords']
        samples_angle = curve_data['angles']
        samples_radius = curve_data['radius']
        samples_rho = curve_data['rho']
        samples_rho_n = curve_data['rho_n']
        #print("samples coords = ", samples_coords.shape)
        #print("sample coords = ", samples_coords[0:10])
        #print("samples_local = ",samples_local.shape)
        #exit()
        
        samples_sdf = curve_data[self.field]
        samples_base_sdf = curve_data[self.field + '_base']
        samples_res_sdf = curve_data[self.field + '_res']
        #print(samples_sdf.shape)
        cids = curve_data['curve_idx'].astype(np.int32)
        #print("cids", cids, flush=True)
        #exit()

        num_samples = samples_local.shape[0]
        #print(f"{num_samples} AND {n_samples}", flush=True)
        if n_samples <= 0:
            sidx = np.arange(num_samples)
        else:
            n_s = n_samples
            if n_s <= num_samples:
                sidx = np.random.choice(num_samples, size=n_s, replace=False)
                #sidx = np.random.choice(num_samples, size=n_s, replace=True)
            else:
                #sidx = np.random.choice(num_samples, size=n_s, replace=True)
                raise ValueError(f'num of samples{num_samples} smaller than the threshold {n_s}')
        
        gt_sdf = samples_sdf[sidx]
        gt_base_sdf = samples_base_sdf[sidx]
        gt_res_sdf = samples_res_sdf[sidx]
        samples_local = samples_local[sidx]
        samples_coords = samples_coords[sidx]
        samples_angle = samples_angle[sidx]
        samples_radius = samples_radius[sidx]
        samples_rho = samples_rho[sidx]
        samples_rho_n = samples_rho_n[sidx]
        cids = cids[sidx]

        ### This maps the local curve_ids to global ones
        ### cids are local curve_ids
        curve_idx = input_curve_idx[cids]

        model_input = {
            'samples': torch.from_numpy(samples_local).float(),
            #'samples_global': torch.from_numpy(samples_global).float(),
            'coords': torch.from_numpy(samples_coords).float(),
            'angles': torch.from_numpy(samples_angle).float(),
            'rho': torch.from_numpy(samples_rho).float(),
            'rho_n': torch.from_numpy(samples_rho_n).float(),
            'radius': torch.from_numpy(samples_radius).float(),
            'curve_idx': torch.from_numpy(curve_idx).long(),
        }
        gt = {
            'dist': torch.from_numpy(gt_sdf).float(),
            'dist_base': torch.from_numpy(gt_base_sdf).float(),
            'dist_res': torch.from_numpy(gt_res_sdf).float(),
        }
        return model_input, gt, sidx
    

