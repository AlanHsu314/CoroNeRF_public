#####################################################################################
### check the joint baseline models: PlasmaMLP and PlasmaSphericalGrid
#####################################################################################

'''
A more thorough check than the shallow unit tests in models/tests, without a dataset or a training run.

    python -m coronerf.tools.check_plasma_models                                   # synthetic PSI-like axes, cpu
    python -m coronerf.tools.check_plasma_models --dataset_dir datasets/master_datasets_multiline/res256__seed-12648430__eb4c3af3
    python -m coronerf.tools.check_plasma_models --dataset_dir <...> --device cuda  # the same on the GPU
    python -m coronerf.tools.check_plasma_models --skip_dynamics                   # without check [15] (~30 s on cpu)

PlasmaMLP:
    [1] output shape (..., n_outputs) for n_outputs = 1, 2, 5 and any leading shape
    [2] unpack_plasma_outputs reads the outputs for targets ne and ne_t
    [3] the bias hooks set the output they name; the temperature hook refuses a 1-field model
    [4] each output's gradient reaches only its own row of the last layer, and every hidden layer
    [5] input width 3 + 6 L + 9 (L = 6: 48, the paper's MLP) and parameter counts for L = 6 and 10
PlasmaSphericalGrid:
    [6] output shape (..., n_outputs) for n_outputs = 1, 2, 5 and any leading shape
    [7] every channel equals DensitySphericalGrid holding the same values, at random points and at the poles, the
        longitude seam, r below 1 and beyond 30 R_sun: the copied coordinate code is exactly DensitySphericalGrid's
        (bit for bit on the cpu; within a few ulps on a gpu)
    [8] smoothness_loss = the sum over fields of DensitySphericalGrid.smoothness_loss (L2 and L1, any lambdas), and
        channel_weights scale each field's term
    [9] the bias hooks fill only the field they name; the temperature hook refuses a 1-field grid
    [10] a field's output gradient reaches only that field's grid; unpack_plasma_outputs reads ne_t
    [11] strict_types refuses a mismatched input dtype; parameter count = n_fields x lon x lat x r
PlasmaMLP, separate layout and bounded outputs (layout = 'separate', output_ranges):
    [12] separate layout: shapes, one A2-size MLP per field (2 x 210,177 at L = 6), no shared trainable parameter
         (field c's gradient reaches only nets[c]); the default (shared, unbounded) keeps the original state_dict keys
    [13] the bound y = mid + half s / sqrt(1 + s^2): strictly inside (lo, hi) for raw values up to 1e4 half-widths
         away (float32 included), monotone, y(mid) = mid with slope 1, slope = (1 + s^2)^(-3/2) by autograd; behind the
         renderer's hard clamp the gradient survives for raw values far outside the range (the clamp alone gives 0)
    [14] the bias hooks with bounds: the renderer's midpoints start every field exactly at its midpoint
    [15] dynamics (30 'colder' Adam steps, then 300 'warmer', renderer clamp applied, lr 5e-4): the shared unbounded
         model stays dead at the T floor; separate + bounded comes back up (skip with --skip_dynamics)
exit code 0 if every check passes, 1 otherwise
'''

from __future__ import annotations

import argparse
import math
import sys

import torch

from ..models.density_spherical_grid import DensitySphericalGrid
from ..models.field_outputs import unpack_plasma_outputs
from ..models.plasma_mlp import OUTPUT_MARGIN, PlasmaMLP
from ..models.plasma_spherical_grid import PlasmaSphericalGrid

RESULTS: list[tuple[str, bool, str]] = []

def check(name: str, ok: bool, detail: str = '') -> None:
    '''
    record and print one check
    '''
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ''))

def synthetic_axes(dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    '''
    small axes shaped like the PSI ones: lon on [0, 2pi] inclusive (uniform), lat on [-pi/2, pi/2] (nonuniform),
    r on [1, 30] R_sun (strongly nonuniform, dense near the surface)
    '''
    lons = torch.linspace(0.0, 2.0 * math.pi, 37, dtype = torch.float64)
    u = torch.linspace(-1.0, 1.0, 19, dtype = torch.float64)
    lats = 0.5 * math.pi * torch.sin(0.5 * math.pi * u)                  # denser near the equator
    rs = 1.0 + 29.0 * torch.linspace(0.0, 1.0, 25, dtype = torch.float64) ** 3
    return lons.to(dtype), lats.to(dtype), rs.to(dtype)

def query_points(dtype, device, n_random: int = 20000, seed: int = 0) -> torch.Tensor:
    '''
    random points in the whole AABB plus the special ones: the poles, both sides of the longitude seam, a point on
    the lon = 0 meridian, inside the Sun (r < 1, clamped to the border) and the box corners (r > 30, border)
    '''
    gen = torch.Generator().manual_seed(seed)
    x = 2.0 * torch.rand((n_random, 3), generator = gen, dtype = torch.float64) - 1.0
    special = torch.tensor([
        [0.0, 0.0, 0.05], [0.0, 0.0, -0.05],                  # poles
        [0.05, 1.0e-7, 0.0], [0.05, -1.0e-7, 0.0],            # just above / below the seam
        [0.05, 0.0, 0.01],                                    # on the lon = 0 meridian
        [0.01, 0.005, 0.0],                                   # r = 0.34 R_sun, inside the Sun
        [1.0, 1.0, 1.0], [-1.0, -1.0, -1.0],                  # box corners, r = 52 R_sun
    ], dtype = torch.float64)
    return torch.cat([x, special], dim = 0).to(dtype = dtype, device = device)

def check_mlp(dtype, device) -> None:
    x = query_points(dtype, device, n_random = 64)

    # [1] shapes
    for n_out in (1, 2, 5):
        m = PlasmaMLP(n_outputs = n_out, hidden_dim = 32, num_hidden = 2, L = 4, dtype = dtype).to(device)
        out_flat, out_3d = m(x), m(x[:56].reshape(8, 7, 3))
        check(f'[1] PlasmaMLP n_outputs={n_out}: shapes',
              out_flat.shape == (x.shape[0], n_out) and out_3d.shape == (8, 7, n_out),
              f'{tuple(out_flat.shape)}, {tuple(out_3d.shape)}')

    # [2] unpack for the two targets
    m1 = PlasmaMLP(n_outputs = 1, hidden_dim = 32, num_hidden = 2, L = 4, dtype = dtype).to(device)
    m2 = PlasmaMLP(n_outputs = 2, hidden_dim = 32, num_hidden = 2, L = 4, dtype = dtype).to(device)
    f1, f2 = unpack_plasma_outputs(m1(x), 'ne'), unpack_plasma_outputs(m2(x), 'ne_t')
    check('[2] PlasmaMLP unpack ne / ne_t',
          f1.log_ne.shape == (x.shape[0],) and f1.log_temp is None and f2.log_temp.shape == (x.shape[0],))

    # [3] bias hooks
    with torch.no_grad():
        m2.net[-1].weight.zero_()
    m2.initialize_density_bias(8.25)
    m2.initialize_temperature_bias(6.125)
    out = m2(x)
    check('[3] PlasmaMLP bias hooks set outputs 0 and 1',
          bool((out[:, 0] == 8.25).all() and (out[:, 1] == 6.125).all()))
    try:
        m1.initialize_temperature_bias(6.0)
        refused = False
    except ValueError:
        refused = True
    check('[3] PlasmaMLP temperature hook refuses a 1-field model', refused)

    # [4] gradients: output c reaches row c of the last layer only, and every hidden layer
    m = PlasmaMLP(n_outputs = 2, hidden_dim = 32, num_hidden = 2, L = 4, dtype = dtype).to(device)
    for c in (0, 1):
        m.zero_grad(set_to_none = True)
        m(x)[:, c].sum().backward()
        row_norms = m.net[-1].weight.grad.abs().sum(dim = 1)
        hidden_ok = all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.net[:-1].parameters())
        check(f'[4] PlasmaMLP output {c}: gradient on its last-layer row only, and on every hidden layer',
              bool(row_norms[c] > 0 and row_norms[1 - c] == 0 and hidden_ok))

    # [5] input width and parameter counts (the paper's MLP has 48 input dims at L = 6)
    for L, width in ((6, 48), (10, 72)):
        m = PlasmaMLP(n_outputs = 2, L = L, dtype = dtype)
        n_params = sum(p.numel() for p in m.parameters())
        check(f'[5] PlasmaMLP L={L}: input width {width}', m.net[0].in_features == width,
              f'{m.net[0].in_features} inputs, {n_params:,} parameters')

def check_grid(lons, lats, rs, dtype, device, label: str) -> None:
    shared = {'aabb_scale': 30.0}
    x = query_points(dtype, device)
    gen = torch.Generator().manual_seed(1)

    # [6] shapes (synthetic axes only for 5 fields, to stay light on the real ones)
    for n_out in ((1, 2, 5) if label == 'synthetic' else (1, 2)):
        g = PlasmaSphericalGrid(lons, lats, rs, shared, n_outputs = n_out, init_values = [7.0] * n_out,
                                dtype = dtype).to(device)
        out_flat, out_3d = g(x), g(x[:56].reshape(8, 7, 3))
        check(f'[6] PlasmaSphericalGrid ({label}) n_outputs={n_out}: shapes',
              out_flat.shape == (x.shape[0], n_out) and out_3d.shape == (8, 7, n_out),
              f'{tuple(out_flat.shape)}, {tuple(out_3d.shape)}')
        del g

    # [7] every channel == DensitySphericalGrid holding the same values (random fields)
    plasma = PlasmaSphericalGrid(lons, lats, rs, shared, n_outputs = 2, dtype = dtype).to(device)
    dens = DensitySphericalGrid(lons, lats, rs, shared, dtype = dtype).to(device)
    with torch.no_grad():
        vals = torch.rand(plasma.log_plasma_grid.shape, generator = gen, dtype = torch.float64)
        plasma.log_plasma_grid.copy_(7.0 + 2.0 * vals.to(dtype))
    out = plasma(x)
    for c in (0, 1):
        with torch.no_grad():
            dens.log_ne_grid.copy_(plasma.log_plasma_grid[c])
        ref = dens(x)
        diff = (out[:, c] - ref).abs().max().item()
        exact = bool(torch.equal(out[:, c], ref))
        # exact on the cpu; on a gpu allow a few ulps, in case a kernel orders its arithmetic per channel count
        tol = 0.0 if x.device.type == 'cpu' else 4.0 * torch.finfo(dtype).eps * ref.abs().max().item()
        check(f'[7] PlasmaSphericalGrid ({label}) field {c} == DensitySphericalGrid', exact or diff <= tol,
              f'max |diff| = {diff:.3g} over {x.shape[0]:,} points' + ('' if exact else f', gpu tolerance {tol:.3g}'))

    # [8] smoothness = sum over fields of DensitySphericalGrid's penalty
    for squared in (True, False):
        for lam in ((1.0, 1.0, 1.0), (0.5, 2.0, 3.0)):
            kw = dict(lambda_lon = lam[0], lambda_lat = lam[1], lambda_r = lam[2], squared = squared)
            per_field = []
            for c in (0, 1):
                with torch.no_grad():
                    dens.log_ne_grid.copy_(plasma.log_plasma_grid[c])
                per_field.append(dens.smoothness_loss(**kw).item())
            got = plasma.smoothness_loss(**kw).item()
            weighted = plasma.smoothness_loss(**kw, channel_weights = [2.0, 0.5]).item()
            want, want_w = sum(per_field), 2.0 * per_field[0] + 0.5 * per_field[1]
            ok = math.isclose(got, want, rel_tol = 1e-5) and math.isclose(weighted, want_w, rel_tol = 1e-5)
            check(f'[8] PlasmaSphericalGrid ({label}) smoothness squared={squared} lambdas={lam}', ok,
                  f'{got:.6g} vs {want:.6g}; weighted {weighted:.6g} vs {want_w:.6g}')

    # [9] bias hooks fill only their own field
    plasma.initialize_density_bias(7.75)
    ok0 = bool((plasma.log_plasma_grid[0] == 7.75).all() and not (plasma.log_plasma_grid[1] == 7.75).all())
    plasma.initialize_temperature_bias(5.875)
    ok1 = bool((plasma.log_plasma_grid[1] == 5.875).all() and (plasma.log_plasma_grid[0] == 7.75).all())
    check(f'[9] PlasmaSphericalGrid ({label}) bias hooks fill fields 0 and 1 only', ok0 and ok1)
    if label == 'synthetic':
        g1 = PlasmaSphericalGrid(lons, lats, rs, shared, n_outputs = 1, init_values = [7.0], dtype = dtype)
        try:
            g1.initialize_temperature_bias(6.0)
            refused = False
        except ValueError:
            refused = True
        check('[9] PlasmaSphericalGrid temperature hook refuses a 1-field grid', refused)

    # [10] a field's output gradient reaches only that field's grid; unpack reads ne_t
    with torch.no_grad():
        plasma.log_plasma_grid.copy_(7.0 + 2.0 * vals.to(dtype))
    for c in (0, 1):
        plasma.zero_grad(set_to_none = True)
        plasma(x)[:, c].sum().backward()
        per_field = plasma.log_plasma_grid.grad.abs().sum(dim = (1, 2, 3))
        check(f'[10] PlasmaSphericalGrid ({label}) field {c}: gradient on its own grid only',
              bool(per_field[c] > 0 and per_field[1 - c] == 0))
    fields = unpack_plasma_outputs(plasma(x).detach(), 'ne_t')
    check(f'[10] PlasmaSphericalGrid ({label}) unpack ne_t',
          fields.log_ne.shape == (x.shape[0],) and fields.log_temp.shape == (x.shape[0],))

    # [11] strict types and parameter count
    strict = PlasmaSphericalGrid(lons, lats, rs, shared, n_outputs = 2, dtype = dtype, strict_types = True).to(device)
    other = torch.float64 if dtype == torch.float32 else torch.float32
    try:
        strict(x.to(other))
        refused = False
    except AssertionError:
        refused = True
    check(f'[11] PlasmaSphericalGrid ({label}) strict_types refuses a {other} input', refused)
    n_params = sum(p.numel() for p in plasma.parameters())
    want = 2 * lons.numel() * lats.numel() * rs.numel()
    check(f'[11] PlasmaSphericalGrid ({label}) parameters = 2 x {lons.numel()} x {lats.numel()} x {rs.numel()}',
          n_params == want, f'{n_params:,}')

LUT_RANGES = [(2.161, 12.316), (5.5, 6.355)]               # the v2 emissivity LUT's log10 n_e and log10 T_e axes

def check_mlp_separate(dtype, device) -> None:
    x = query_points(dtype, device, n_random = 64)

    # [12] shapes, sizes, no shared parameter, the default model unchanged
    for n_out in (1, 2, 5):
        m = PlasmaMLP(n_outputs = n_out, hidden_dim = 32, num_hidden = 2, L = 4, dtype = dtype, layout = 'separate').to(device)
        out_flat, out_3d = m(x), m(x[:56].reshape(8, 7, 3))
        check(f'[12] PlasmaMLP separate n_outputs={n_out}: shapes',
              out_flat.shape == (x.shape[0], n_out) and out_3d.shape == (8, 7, n_out),
              f'{tuple(out_flat.shape)}, {tuple(out_3d.shape)}')
    for L, per_field in ((6, 210177), (10, 216321)):
        m = PlasmaMLP(n_outputs = 2, L = L, dtype = dtype, layout = 'separate')
        n_params = sum(p.numel() for p in m.parameters())
        check(f'[12] PlasmaMLP separate L={L}: 2 x {per_field:,} parameters (one A2-size MLP per field)',
              n_params == 2 * per_field, f'{n_params:,}')
    m = PlasmaMLP(n_outputs = 2, hidden_dim = 32, num_hidden = 2, L = 4, dtype = dtype, layout = 'separate').to(device)
    for c in (0, 1):
        m.zero_grad(set_to_none = True)
        m(x)[:, c].sum().backward()
        own = all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.nets[c].parameters())
        other = all(p.grad is None or p.grad.abs().sum() == 0 for p in m.nets[1 - c].parameters())
        check(f'[12] PlasmaMLP separate output {c}: gradient on its own MLP only', own and other)
    keys = set(PlasmaMLP(n_outputs = 2, dtype = dtype).state_dict().keys())
    check('[12] PlasmaMLP default (shared, unbounded): original state_dict keys',
          'net.0.weight' in keys and 'net.8.bias' in keys and not any(k.startswith(('nets.', 'out_')) for k in keys),
          f'{len(keys)} tensors')

def check_bound(dtype, device) -> None:
    # [13] the bound map, on raw values from the midpoint out to 1e4 half-widths on either side
    m = PlasmaMLP(n_outputs = 2, hidden_dim = 32, num_hidden = 2, L = 4, dtype = dtype, layout = 'separate',
                  output_ranges = LUT_RANGES).to(device)
    for c, (lo, hi) in enumerate(LUT_RANGES):
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * (1.0 - OUTPUT_MARGIN)
        s = torch.cat([-torch.logspace(4, -3, 400, dtype = torch.float64),        # -1e4 ... -1e-3 (ascending)
                       torch.zeros(1, dtype = torch.float64),
                       torch.logspace(-3, 4, 400, dtype = torch.float64)])        # 1e-3 ... 1e4
        z = (mid + half * s).to(dtype = dtype, device = device).requires_grad_(True)
        zz = torch.stack([z, z], dim = -1)
        y = m.bound(zz)[:, c]
        inside = bool((y > lo).all() and (y < hi).all())
        ulps = 4.0 * torch.finfo(dtype).eps * y.detach().abs()              # rounding where u(s) is saturated near +-1
        monotone = bool((y.detach()[1:] >= y.detach()[:-1] - ulps[1:]).all())
        check(f'[13] bound field {c} [{lo}, {hi}]: strictly inside for raw values up to 1e4 half-widths away, monotone',
              inside and monotone, f'y in [{y.min().item():.6f}, {y.max().item():.6f}]')
        y.sum().backward()
        slope = z.grad.detach().double().cpu()
        s64 = ((z.detach().double().cpu() - mid) / half)
        want = (1.0 + s64 * s64) ** -1.5
        i0 = int(torch.argmin(s64.abs()))
        rel = ((slope - want).abs() / want).max().item()
        tol = 1e-3 if dtype == torch.float32 else 1e-9
        check(f'[13] bound field {c}: y(mid) = mid, slope 1 there, slope = (1 + s^2)^(-3/2) everywhere',
              abs(float(y.detach()[i0]) - mid) < 1e-5 and abs(float(slope[i0]) - 1.0) < 1e-5 and rel < tol,
              f'max rel. slope error {rel:.2e}, slope at 1e4 half-widths {float(slope[-1]):.2e}')
    # behind the renderer's hard clamp: the gradient of the rendered T survives far below the floor
    lo, hi = LUT_RANGES[1]
    z = torch.tensor([3.0, 4.5, 9.0], dtype = dtype, device = device, requires_grad = True)
    zz = torch.stack([torch.full_like(z, 7.0), z], dim = -1)
    m.bound(zz)[:, 1].clamp(lo, hi).sum().backward()
    g_bound = z.grad.clone()
    z.grad = None
    z.clamp(lo, hi).sum().backward()
    g_clamp = z.grad.clone()
    check('[13] behind the renderer clamp: bounded T keeps a gradient at raw log10 T = 3, 4.5, 9; clamp alone has none',
          bool((g_bound > 0).all() and (g_clamp == 0).all()),
          f'bounded {[f"{v:.1e}" for v in g_bound.tolist()]}, clamp only {g_clamp.tolist()}')

    # [14] the bias hooks with bounds: the renderer's midpoints map to themselves
    with torch.no_grad():
        for c in (0, 1):
            m._output_layer(c)[0].weight.zero_()
    mids = [0.5 * (lo + hi) for lo, hi in LUT_RANGES]
    m.initialize_density_bias(mids[0])
    m.initialize_temperature_bias(mids[1])
    with torch.no_grad():
        out = m(query_points(dtype, device, n_random = 64))
    err = max(float((out[:, c] - mids[c]).abs().max()) for c in (0, 1))
    check('[14] bounded PlasmaMLP: the renderer\'s midpoint bias starts every field exactly at its midpoint',
          err < 1e-5, f'max |y - mid| = {err:.1e}')

def check_dynamics(device) -> None:
    # [15] 30 Adam steps that want T colder everywhere (the too-bright start), then 300 that want it warmer, through the
    # renderer's clamp: the shared unbounded model stays dead at the floor, the separate bounded model comes back up
    lo, hi = LUT_RANGES[1]
    gen = torch.Generator().manual_seed(0)
    u = torch.randn(2048, 3, generator = gen, dtype = torch.float64)
    x = (u / u.norm(dim = -1, keepdim = True) * (1.0 + 3.0 * torch.rand(2048, 1, generator = gen, dtype = torch.float64)) / 30.0)
    x = x.to(dtype = torch.float32, device = device)
    results = {}
    for label, kw in (('shared, unbounded', dict(layout = 'shared')),
                      ('separate, bounded', dict(layout = 'separate', output_ranges = LUT_RANGES))):
        torch.manual_seed(2)
        m = PlasmaMLP(n_outputs = 2, L = 6, **kw).to(device)
        m.initialize_density_bias(0.5 * sum(LUT_RANGES[0]))
        m.initialize_temperature_bias(0.5 * (lo + hi))
        opt = torch.optim.AdamW(m.parameters(), lr = 5e-4, weight_decay = 1e-5)
        for k in range(1, 331):
            opt.zero_grad(set_to_none = True)
            t_rendered = m(x)[:, 1].clamp(lo, hi)                # the renderer's clamp
            ((1.0 if k <= 30 else -1.0) * t_rendered.mean()).backward()
            opt.step()
            if k == 30:
                with torch.no_grad():
                    t30 = float(m(x)[:, 1].clamp(lo, hi).mean())
        with torch.no_grad():
            results[label] = (t30, float(m(x)[:, 1].clamp(lo, hi).mean()))
    (a30, a_end), (b30, b_end) = results.values()
    check('[15] dynamics: unbounded MLP dead at the T floor after the push reverses; bounded MLP comes back up',
          a_end < lo + 0.01 and b_end > lo + 0.5 * (hi - lo),
          f'mean rendered T after 30 / 330 steps: unbounded {a30:.3f} / {a_end:.3f}, bounded {b30:.3f} / {b_end:.3f}')

def main() -> None:
    ap = argparse.ArgumentParser(description = 'Check PlasmaMLP and PlasmaSphericalGrid.')
    ap.add_argument('--dataset_dir', default = None,
                    help = 'a dataset folder with psi_fields.npz: also check the grid on the real PSI axes')
    ap.add_argument('--device', default = 'cpu')
    ap.add_argument('--dtype', default = 'float', choices = ['float', 'double'])
    ap.add_argument('--skip_dynamics', action = 'store_true', help = 'skip check [15] (~30 s of Adam steps on the cpu)')
    a = ap.parse_args()
    dtype = torch.float32 if a.dtype == 'float' else torch.float64
    device = torch.device(a.device)
    torch.manual_seed(0)

    print(f'torch {torch.__version__}, device {device}, dtype {dtype}')
    check_mlp(dtype, device)
    check_mlp_separate(dtype, device)
    check_bound(dtype, device)
    if not a.skip_dynamics:
        check_dynamics(device)
    check_grid(*synthetic_axes(dtype), dtype, device, 'synthetic')
    if a.dataset_dir is not None:
        from ..data.psi import get_psi_axes_torch
        lons, lats, rs = get_psi_axes_torch(a.dataset_dir, torch_dtype = dtype)
        print(f'PSI axes from {a.dataset_dir}: lon {lons.numel()}, lat {lats.numel()}, r {rs.numel()}')
        check_grid(lons, lats, rs, dtype, device, 'PSI')

    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f'\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()