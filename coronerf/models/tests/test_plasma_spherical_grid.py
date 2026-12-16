###############################################
## small unit test for plasma spherical grid
###############################################

import logging
import math
import torch

from ...util.torch import get_torch_dtype
from ..plasma_spherical_grid import PlasmaSphericalGrid

def test_plasma_spherical_grid(pipeline):
    '''
    quick unit test for PlasmaSphericalGrid sanity on small synthetic (lon, lat, r) axes: a uniform grid returns its
    value for every field at any point (poles, the longitude seam and beyond the axes included), the bias hooks set
    the field they name, a uniform grid has zero smoothness penalty, and gradients reach every field
    (called by build_model when model.test_model is True; pytest finds it too, with conftest's pipeline)
    '''
    cfg = pipeline.cfg

    lg = logging.getLogger('coroNeRF.test_plasma_spherical_grid')
    dtype = get_torch_dtype(cfg.model['dtype'])

    # small axes shaped like the PSI ones: lon on [0, 2pi] inclusive, lat on [-pi/2, pi/2], r on [1, 30] R_sun
    lons = torch.linspace(0.0, 2.0 * math.pi, 9, dtype = dtype)
    lats = torch.linspace(-0.5 * math.pi, 0.5 * math.pi, 7, dtype = dtype)
    rs = torch.linspace(1.0, 30.0, 6, dtype = dtype)
    shared = {'aabb_scale': float((getattr(pipeline, 'shared', None) or {}).get('aabb_scale', 30.0))}

    # instantiate with two fields (log10 n_e, log10 T_e)
    model = PlasmaSphericalGrid(
        lon_axis = lons,
        phi_axis = lats,
        r_axis = rs,
        shared_context = shared,
        n_outputs = 2,
        init_values = [8.0, 6.0],
        dtype = dtype,
        strict_types = cfg.model['strict_types'],
    )

    # equator, north pole, just below the longitude seam, and a box corner beyond r = 30 R_sun
    x = torch.tensor([
        [0.05, 0.0, 0.0],
        [0.0, 0.0, 0.05],
        [0.04, -1.0e-6, 0.01],
        [0.9, 0.9, 0.9],
    ], dtype = dtype)

    lg.debug(f'x_AABB: {x}, dtype: {x.dtype}')

    # single forward pass: one value per point and field, equal to each field's uniform value
    out = model(x)
    lg.debug(f'plasma out: {out}, shape={out.shape}, dtype={out.dtype}')

    assert out.shape == (4, 2), f'Expected output shape (4, 2), got {tuple(out.shape)}'
    assert torch.allclose(out[:, 0], torch.full_like(out[:, 0], 8.0)), 'field 0 is not uniform'
    assert torch.allclose(out[:, 1], torch.full_like(out[:, 1], 6.0)), 'field 1 is not uniform'

    # bias hooks: each fills only the field it names
    model.initialize_density_bias(7.0)
    model.initialize_temperature_bias(6.2)
    out = model(x)
    assert torch.allclose(out[:, 0], torch.full_like(out[:, 0], 7.0)), 'initialize_density_bias missed field 0'
    assert torch.allclose(out[:, 1], torch.full_like(out[:, 1], 6.2)), 'initialize_temperature_bias missed field 1'

    # a uniform grid is perfectly smooth
    smooth = model.smoothness_loss()
    lg.debug(f'smoothness loss of a uniform grid: {smooth.item()}')
    assert smooth.item() == 0.0, f'uniform grid should have zero smoothness loss, got {smooth.item()}'

    # gradient smoke test: both fields get a gradient
    out.sum().backward()
    g_grad = model.log_plasma_grid.grad
    assert g_grad is not None and (g_grad.abs().sum(dim = (1, 2, 3)) > 0).all(), 'a PlasmaSphericalGrid field got no gradient'