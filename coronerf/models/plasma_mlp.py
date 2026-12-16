######################################################
### PosEnc + MLP for generic plasma fields
######################################################

'''
Baseline model for the joint inversion: positional encoding + MLP for all the plasma fields

the multi-field version of DensityMLP (.density_mlp), which stays as it is:
(a) same encoding gamma(x): raw x_AABB, sin/cos(2^k pi x) for k < L per axis, optional real spherical harmonics of the
    direction (48 numbers at L = 6, 72 at L = 10)
(b) same SiLU MLP, one output per plasma field, in the order unpack_plasma_outputs reads:
    reconstruction.target = 'ne'   -> [log10 n_e]
    reconstruction.target = 'ne_t' -> [log10 n_e, log10 T_e]
(c) layout = 'shared':   one MLP whose last layer has one output per field (the fields share every hidden layer)
    layout = 'separate': one MLP per field, all reading the same encoding gamma(x), no shared trainable parameter
                         (like PlasmaHashField's separate decoder heads on one encoding); each is A2's density MLP
(d) output_ranges (optional): each field is mapped smoothly into its emissivity-LUT range [lo_c, hi_c]
        y_c = mid_c + half_c * s_c / sqrt(1 + s_c^2),   s_c = (z_c - mid_c) / half_c
    z_c the network's raw output, mid_c = (lo_c + hi_c) / 2, half_c = (hi_c - lo_c) / 2 (shrunk by OUTPUT_MARGIN).
    y_c never leaves (lo_c, hi_c), so the renderer's hard clamp never acts, and dy_c / dz_c = (1 + s_c^2)^(-3/2) is
    never zero. Without it the global MLP pushes log10 T_e below the LUT floor within ~10 steps (cooling dims the
    too-bright start fastest), where the clamp passes no gradient, and T never recovers (in a short smoke run). tanh would bound
    it too, but its slope decays like exp(-2|s|): Adam drives z deep into the tail and T stays pinned at the floor;
    the algebraic slope decays like |s|^-3 and T recovers

finest positional-encoding period: the AABB [-1, 1] spans 60 R_sun, so sin(2^k pi x) has period 60 / 2^k R_sun:
L = 6 -> 1.9 R_sun (A2's MLP), L = 10 -> 0.117 R_sun (the hash grid's finest cell, 60 / 512)
'''

from __future__ import annotations
from typing import Union

import torch
import torch.nn as nn

from .encoding import PosEnc, spherical_harmonics_encoding
from ..util.torch import match_ref

# bounded outputs stay this fraction of a half-width inside the LUT range, so float32 rounding can never land them
# exactly on a bound: torch.clamp (the renderer's) passes no gradient even exactly at the bound
OUTPUT_MARGIN = 1.0e-4

class _InvSqrtUnit(torch.autograd.Function):
    '''
    u(s) = s / sqrt(1 + s^2), with its exact derivative u'(s) = (1 + s^2)^(-3/2) = r^3 (r = 1 / sqrt(1 + s^2)):
    autograd's product rule would compute r - s^2 r^3, which cancels catastrophically in float32 once |s| > ~1e3
    (zero or even wrong-signed gradients far outside the range, exactly where the bound must keep a gradient)
    '''
    @staticmethod
    def forward(ctx, s):
        r = torch.rsqrt(1.0 + s * s)
        ctx.save_for_backward(r)
        return s * r

    @staticmethod
    def backward(ctx, grad_out):
        r, = ctx.saved_tensors
        return grad_out * r * r * r

def _make_mlp(in_features: int, hidden_dim: int, num_hidden: int, out_features: int) -> nn.Sequential:
    '''
    DensityMLP's stack: in -> hidden x num_hidden (SiLU) -> out (linear)
    '''
    dims = [in_features] + [hidden_dim]*num_hidden + [out_features]
    layers = []
    # everything except the last layer
    for i in range(len(dims) - 2):
        layers.append(nn.Linear(dims[i], dims[i+1]))
        layers.append(nn.SiLU())
    # last layer: linear outputs
    layers.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*layers)

class PlasmaMLP(nn.Module):
    '''
    positional encoding + MLP(s) for the plasma fields

    input:  x_AABB (..., 3) in [-1, 1]^3
    output: (..., n_outputs), output c = log10 of plasma field c
    '''
    def __init__(self,
                 n_outputs: int = 2,
                 hidden_dim: int = 256,
                 num_hidden: int = 4,
                 L: int = 6,
                 in_dim: int = 3,
                 dtype: torch.dtype = torch.float32,
                 strict_types: bool = False,
                 use_sh_encoding: bool = True,
                 sh_degree: int = 2,
                 layout: str = 'shared',
                 output_ranges: Union[list, tuple, None] = None):
        super().__init__()
        self.dtype = dtype
        self.strict_types = strict_types
        self.use_sh_encoding = use_sh_encoding
        self.sh_degree = sh_degree
        self.n_outputs = int(n_outputs)                     # number of plasma fields = number of outputs
        if self.n_outputs < 1:
            raise ValueError(f'PlasmaMLP needs n_outputs >= 1, got {n_outputs}')
        if layout not in ('shared', 'separate'):
            raise ValueError(f"PlasmaMLP layout must be 'shared' or 'separate', got {layout!r}")
        self.layout = layout

        # define pos enc: raw x plus sin/cos at L octaves per axis -> in_dim + 2 in_dim L features
        self.pe = PosEnc(in_dim = in_dim, L = L, dtype = dtype, strict_types = strict_types)
        pe_dim = self.pe.out_dim

        # angular (SH) feature dimension
        if self.use_sh_encoding:
            self.sh_dim = (self.sh_degree + 1)**2 # l = 0..sh_degree
        else:
            self.sh_dim = 0

        # build the MLP(s) on the encoding gamma(x)
        in_features = pe_dim + self.sh_dim
        if self.layout == 'shared':
            # one MLP, one output per field: the fields share every hidden layer
            self.net = _make_mlp(in_features, hidden_dim, num_hidden, self.n_outputs)
        else:
            # one MLP per field, nets[c] -> field c, no shared trainable parameter
            self.nets = nn.ModuleList([_make_mlp(in_features, hidden_dim, num_hidden, 1) for _ in range(self.n_outputs)])

        # optional smooth bounds: one (lo, hi) per field, the LUT range the renderer clamps that field to
        self.output_ranges = None
        if output_ranges is not None:
            ranges = [(float(lo), float(hi)) for lo, hi in output_ranges]
            if len(ranges) != self.n_outputs:
                raise ValueError(f'PlasmaMLP needs one output range per field ({self.n_outputs}), got {ranges}')
            if any(hi <= lo for lo, hi in ranges):
                raise ValueError(f'PlasmaMLP output ranges need lo < hi, got {ranges}')
            self.output_ranges = ranges
            mid = [0.5 * (lo + hi) for lo, hi in ranges]
            half = [0.5 * (hi - lo) * (1.0 - OUTPUT_MARGIN) for lo, hi in ranges]
            # not saved in checkpoints (persistent = False): rebuilt from the LUT at every build; made in float64 so
            # that self.to(dtype) below rounds them once, to the model's dtype
            self.register_buffer('out_mid', torch.tensor(mid, dtype = torch.float64), persistent = False)
            self.register_buffer('out_half', torch.tensor(half, dtype = torch.float64), persistent = False)

        # typing
        self.to(dtype)

    def _output_layer(self, c: int) -> tuple[nn.Linear, int]:
        '''
        the last linear layer that produces output c, and the row of that layer that does
        '''
        if self.layout == 'shared':
            return self.net[-1], c
        return self.nets[c][-1], 0

    def _fill_output_bias(self, c: int, value: float):
        '''
        set the bias of output c, i.e. the raw value field c starts from (the hidden layers start near zero mean);
        with output_ranges the field starts at bound(value), and the renderer's value (the midpoint) maps to itself
        '''
        layer, row = self._output_layer(c)
        with torch.no_grad():
            layer.bias[row] = float(value)

    def initialize_density_bias(self, value: float):
        '''
        init the log10 n_e output (output 0), called by the renderer with the clamp midpoint
        '''
        self._fill_output_bias(0, value)

    def initialize_temperature_bias(self, value: float):
        '''
        init the log10 T_e output (output 1), called by the renderer for target ne_t
        '''
        if self.n_outputs < 2:
            raise ValueError('tried to initialize temp bias, but PlasmaMLP does not predict temp')
        self._fill_output_bias(1, value)

    def encode(self, x_AABB: torch.Tensor) -> torch.Tensor:
        '''
        gamma(x): positional encoding (+ spherical harmonics of the direction), the input of every MLP
        '''

        # match dtype and device if needed
        ref_param = next(self.parameters())

        if self.strict_types:
            assert x_AABB.dtype == ref_param.dtype, f"PlasmaMLP dtype mismatch: x={x_AABB.dtype}, params={ref_param.dtype}"
            assert x_AABB.device == ref_param.device, f"PlasmaMLP device mismatch: x={x_AABB.device}, params={ref_param.device}"
            x_AABB = x_AABB.contiguous()
        else:
            x_AABB = match_ref(ref_param, x_AABB)

        # positional encoding
        x_enc = self.pe(x_AABB)

        # optional angular encoding (same as DensityMLP)
        if self.use_sh_encoding:
            r = torch.linalg.norm(x_AABB, dim = -1, keepdim=True)
            u = x_AABB / (r + 1e-9)

            if self.strict_types:
                assert u.dtype == ref_param.dtype and u.device == ref_param.device
                u = u.contiguous()
            else:
                u = match_ref(ref_param, u)

            # get sh encoding
            dir_enc = spherical_harmonics_encoding(u, degree = self.sh_degree)

            # concatenate
            return torch.cat([x_enc, dir_enc], dim = -1)
        return x_enc # only positional encoding

    def raw_outputs(self, x_AABB: torch.Tensor) -> torch.Tensor:
        '''
        the networks' raw outputs z (..., n_outputs), before the optional bounds (diagnostics: how far outside the
        LUT range the networks push each field, s = (z - mid) / half)
        '''
        x_in = self.encode(x_AABB)
        if self.layout == 'shared':
            return self.net(x_in)
        return torch.cat([net(x_in) for net in self.nets], dim = -1)

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        '''
        y = mid + half s / sqrt(1 + s^2), s = (z - mid) / half, per output: inside (lo, hi) for every z, identity
        (slope 1) at the midpoint, slope dy/dz = (1 + s^2)^(-3/2) > 0 everywhere
        '''
        s = (z - self.out_mid) / self.out_half
        return self.out_mid + self.out_half * _InvSqrtUnit.apply(s)

    def forward(self, x_AABB: torch.Tensor) -> torch.Tensor:
        '''
        :param x_AABB: (..., 3) position in AABB [-1,1]^3
        :return: (..., n_outputs) log10 plasma fields (output 0 = log10 n_e, output 1 = log10 T_e)
        '''
        z = self.raw_outputs(x_AABB)

        # (..., n_outputs): no squeeze, the renderer unpacks the fields with unpack_plasma_outputs
        if self.output_ranges is None:
            return z
        return self.bound(z)