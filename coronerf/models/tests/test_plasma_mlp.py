###############################################
## small unit test for plasma MLP
###############################################

import logging
import torch

from ...util.torch import get_torch_dtype
from ..plasma_mlp import PlasmaMLP
from ..field_outputs import unpack_plasma_outputs

def test_plasma_mlp(pipeline):
    '''
    quick unit test for PlasmaMLP sanity, both layouts: one output per field, the bias hooks, gradients to every field;
    and the bounded outputs: a field pushed far outside its range stays strictly inside, with a gradient
    (called by build_model when model.test_model is True; pytest finds it too, with conftest's pipeline)
    '''
    cfg = pipeline.cfg

    lg = logging.getLogger('coroNeRF.test_plasma_mlp')
    dtype = get_torch_dtype(cfg.model['dtype'])

    x = torch.tensor([
        [0.1 * 1/30, 0.1 * 1/30, 0.1 * 1/30],
        [0.2 * 1/30, -0.1 * 1/30, 0.05 * 1/30],
    ], dtype = dtype)

    lg.debug(f'x_AABB: {x}, dtype: {x.dtype}')

    for layout in ('shared', 'separate'):
        # instantiate a small model with two fields (log10 n_e, log10 T_e)
        model = PlasmaMLP(
            n_outputs = 2,
            hidden_dim = 32,
            num_hidden = 2,
            L = 4,
            dtype = dtype,
            strict_types = cfg.model['strict_types'],
            use_sh_encoding = True,
            sh_degree = 2,
            layout = layout,
        )

        # single forward pass: one value per point and field
        out = model(x)
        lg.debug(f'{layout}: plasma out: {out}, shape={out.shape}, dtype={out.dtype}')

        assert out.shape == (2, 2), f'{layout}: expected output shape (2, 2), got {tuple(out.shape)}'
        assert torch.isfinite(out).all(), f'{layout}: PlasmaMLP produced non-finite outputs'

        # gradient smoke test: each field reaches the last-layer row that produces it
        out.sum().backward()
        for c in (0, 1):
            layer, row = model._output_layer(c)
            assert layer.weight.grad is not None and layer.weight.grad[row].abs().sum() > 0, \
                f'{layout}: PlasmaMLP output {c} got no gradient'

        # bias hooks: with the last layers' weights at zero, each field is exactly its bias
        with torch.no_grad():
            for c in (0, 1):
                model._output_layer(c)[0].weight.zero_()
        model.initialize_density_bias(8.0)
        model.initialize_temperature_bias(6.0)
        fields = unpack_plasma_outputs(model(x), 'ne_t')
        lg.debug(f'{layout}: after bias init: log_ne={fields.log_ne}, log_temp={fields.log_temp}')

        assert torch.allclose(fields.log_ne, torch.full_like(fields.log_ne, 8.0)), f'{layout}: initialize_density_bias missed output 0'
        assert torch.allclose(fields.log_temp, torch.full_like(fields.log_temp, 6.0)), f'{layout}: initialize_temperature_bias missed output 1'

    # bounded outputs (v2 LUT ranges): the midpoints map to themselves, raw values far below stay strictly inside
    ranges = [(2.161, 12.316), (5.5, 6.355)]
    model = PlasmaMLP(n_outputs = 2, hidden_dim = 32, num_hidden = 2, L = 4, dtype = dtype,
                      strict_types = cfg.model['strict_types'], layout = 'separate', output_ranges = ranges)
    with torch.no_grad():
        for c in (0, 1):
            model._output_layer(c)[0].weight.zero_()
    mids = [0.5 * (lo + hi) for lo, hi in ranges]
    model.initialize_density_bias(mids[0])
    model.initialize_temperature_bias(mids[1])
    out = model(x)
    assert torch.allclose(out, torch.tensor(mids, dtype = dtype).expand_as(out)), 'bounded outputs: the midpoint moved'

    model.initialize_density_bias(-50.0)                    # raw values far below both LUT floors
    model.initialize_temperature_bias(0.0)
    out = model(x)
    lg.debug(f'bounded outputs for raw values far below the floors: {out}')
    assert (out[:, 0] > ranges[0][0]).all() and (out[:, 1] > ranges[1][0]).all(), 'bounded outputs left the LUT range'
    out[:, 1].sum().backward()
    layer, row = model._output_layer(1)
    assert layer.bias.grad[row] > 0, 'bounded T output got no gradient below the floor'