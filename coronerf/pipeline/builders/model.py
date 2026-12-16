##################################################
### building model
##################################################

import logging
import numpy as np
import torch

from ...models.tests.test_encoding import test_posenc
from ...models.tests.test_density_mlp import test_mlp
from ...models.tests.test_density_hash_mlp import test_density_hash_mlp
from ...models.tests.test_plasma_mlp import test_plasma_mlp
from ...models.tests.test_plasma_spherical_grid import test_plasma_spherical_grid

from ...util.torch import get_torch_dtype

from ...models.density_mlp import DensityMLP
from ...models.density_spherical_grid import DensitySphericalGrid
from ...models.density_hash_mlp import DensityHashMLP
from ...models.plasma_hash_field import PlasmaHashField
from ...models.plasma_mlp import PlasmaMLP
from ...models.plasma_spherical_grid import PlasmaSphericalGrid

from ...data.psi import get_psi_axes_torch


def build_model(state):
    logger = logging.getLogger('coroNeRF.setup_model')

    # unit testing positional encoder
    if state.cfg.model.get('test_pe', False):
        logger.info('Testing Positional Encoder Class')
        test_posenc(state)

    # get model params
    model_dtype = get_torch_dtype(state.cfg.model.get('dtype', 'float'))
    model_name = state.cfg.model.get('name', 'density_mlp')
    target = state.shared.get('reconstruction_target', 'ne')

    ######################
    # case
    ######################
    if model_name == 'density_mlp':
        # unit test model
        if state.cfg.model.get('test_model', False):
            logger.info('Testing Model Class')
            test_mlp(state)
        
        # define instance of model
        state.model = DensityMLP(**state.cfg.DensityMLP_kwargs, dtype = model_dtype)
        logger.debug('created DensityMLP model')
    elif model_name == 'density_spherical_grid':
        state.model = build_density_spherical_grid(state, model_dtype)
        logger.debug('created DensitySphericalGrid model')
    elif model_name == 'density_hash_mlp':
        if state.cfg.model.get('test_model', False):
            logger.info('Testing DensityHashMLP')
            test_density_hash_mlp(state)
        
        state.model = DensityHashMLP(**state.cfg.DensityHashMLP_kwargs, dtype = model_dtype)
        logger.debug('created DensityHashMLP model')
    elif model_name == 'plasma_mlp':
        # unit test model
        if state.cfg.model.get('test_model', False):
            logger.info('Testing PlasmaMLP')
            test_plasma_mlp(state)

        # PE + MLP baseline for the joint plasma fields: one output per field of reconstruction.target
        kwargs = dict(state.cfg.get('PlasmaMLP_kwargs', {}) or {})
        bound_outputs = bool(kwargs.pop('bound_outputs', False))       # a builder option: the ranges come from the LUT
        state.model = PlasmaMLP(
            **kwargs,
            n_outputs = plasma_n_outputs(target),
            output_ranges = plasma_output_ranges(state, target) if bound_outputs else None,
            dtype = model_dtype,
            strict_types = state.cfg.model.get('strict_types', True),
        )
        logger.debug(f'created PlasmaMLP model: {state.model.layout} layout, {plasma_n_outputs(target)} output(s), '
                     f'output ranges {state.model.output_ranges}')
    elif model_name == 'plasma_spherical_grid':
        # unit test model
        if state.cfg.model.get('test_model', False):
            logger.info('Testing PlasmaSphericalGrid')
            test_plasma_spherical_grid(state)

        # voxel grid baseline for the joint plasma fields: one trainable grid per field on the PSI axes
        state.model = build_plasma_spherical_grid(state, model_dtype, n_outputs = plasma_n_outputs(target))
        logger.debug(f'created PlasmaSphericalGrid model with {plasma_n_outputs(target)} field(s)')
    elif model_name == 'plasma_hash_field':
        kwargs = dict(state.cfg.PlasmaField_kwargs)
        state.model = PlasmaHashField(
            **kwargs,
            dtype = model_dtype,
            strict_types = state.cfg.model.get('strict_types', True),
            target = target,
        )
        logger.debug('created PlasmaHashField model')
    else:
        raise ValueError(f'Unknown model.name: {model_name}')

    # send to device
    state.model.to(state.device)
    logger.debug(f'sent model {model_name} to device: {state.device}')

    # match dataloader dtype and device with model!!
    # for vpgen, there is no data to match
    if state.cfg.get('mode', 'train') in ['train', 'resume', 'regen']:
        match_data_with_model(state, model_dtype)

def build_density_spherical_grid(state, model_dtype):
    '''
    builds trainable spherical density grid
    uses PSI psherical axes
    '''
    logger = logging.getLogger('coroNeRF.build_density_spherical_grid')

    # load psi axes
    lons, lats, rs = get_psi_axes_torch(state.dataset_dir, torch_dtype = model_dtype)

    # grab field kwargs
    kwargs = dict(state.cfg.DensitySphericalGrid_kwargs)
    #kwargs['aabb_scale'] = state.aabb_scale

    # instantiate model
    model = DensitySphericalGrid(
        lon_axis = lons,
        phi_axis = lats,
        r_axis = rs,
        dtype = model_dtype,
        strict_types = state.cfg.model.get('strict_types', True),
        shared_context = state.shared,
        **kwargs,
    )

    return model

def plasma_n_outputs(target: str) -> int:
    '''
    number of plasma fields a joint model predicts for reconstruction.target,
    in the order unpack_plasma_outputs reads them
    '''
    n_outputs = {'ne': 1, 'ne_t': 2}.get(target)    # [log10 n_e] | [log10 n_e, log10 T_e]
    if n_outputs is None:
        raise ValueError(f'Unknown reconstruction target: {target}')
    return n_outputs

def plasma_output_ranges(state, target: str) -> list:
    '''
    the emissivity LUT's (log10 n_e, log10 T_e) axis ranges, one (lo, hi) per field in the order
    unpack_plasma_outputs reads them: exactly the ranges the renderer clamps the fields to
    (build_fields -> build_ccoef_field writes them on cfg.renderer before build_model, in every mode)
    '''
    renderer_cfg = state.cfg.renderer
    keys = [('log_ne_min', 'log_ne_max'), ('log_temp_min', 'log_temp_max')][:plasma_n_outputs(target)]
    missing = [k for pair in keys for k in pair if renderer_cfg.get(k) is None]
    if missing:
        raise RuntimeError(f'PlasmaMLP_kwargs.bound_outputs needs the LUT ranges {missing} on cfg.renderer: '
                           f'build_fields must run before build_model')
    return [(float(renderer_cfg[lo]), float(renderer_cfg[hi])) for lo, hi in keys]

def build_plasma_spherical_grid(state, model_dtype, n_outputs: int):
    '''
    builds trainable spherical grid for the plasma fields, one channel per field
    uses PSI spherical axes (same as build_density_spherical_grid)
    '''
    logger = logging.getLogger('coroNeRF.build_plasma_spherical_grid')

    # load psi axes
    lons, lats, rs = get_psi_axes_torch(state.dataset_dir, torch_dtype = model_dtype)

    # grab field kwargs
    kwargs = dict(state.cfg.get('PlasmaSphericalGrid_kwargs', {}) or {})

    # instantiate model
    model = PlasmaSphericalGrid(
        lon_axis = lons,
        phi_axis = lats,
        r_axis = rs,
        n_outputs = n_outputs,
        dtype = model_dtype,
        strict_types = state.cfg.model.get('strict_types', True),
        shared_context = state.shared,
        **kwargs,
    )
    logger.debug(f'plasma grid: {n_outputs} x {lons.numel()} x {lats.numel()} x {rs.numel()} = '
                 f'{sum(p.numel() for p in model.parameters()):,} trainable values')

    return model

def match_data_with_model(state, model_dtype):
    '''
    check dtype and device for data and match with model

    Notes:
    --we load to device per batch during training
    --so really only thing to check is dtype
    '''
    for split_name in ["train_data", "test_data"]:
        split = getattr(state, split_name)
        split = {k: (v.to(dtype=model_dtype) if v.is_floating_point() else v)
                for k, v in split.items()}
        setattr(state, split_name, split)


