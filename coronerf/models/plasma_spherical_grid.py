#######################################################################################
### plasma spherical grid (DensitySphericalGrid for any number of plasma fields)
#######################################################################################

'''
Baseline model for the joint inversion: a classical voxel grid, one trainable log-field per plasma field

the multi-field version of DensitySphericalGrid (.density_spherical_grid), which stays as it is:
(a) same PSI (lon, lat, r) axes, same x_AABB -> (lon, lat, r) mapping, same trilinear grid_sample
(b) n_outputs channels instead of one, channel c = log10 of field c, in the order unpack_plasma_outputs reads:
    reconstruction.target = 'ne'   -> [log10 n_e]
    reconstruction.target = 'ne_t' -> [log10 n_e, log10 T_e]
(c) smoothness_loss: DensitySphericalGrid's first-difference penalty on each field separately, summed over fields
'''

import logging
from typing import Any, Union

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..fields.interp_util import match_field, _axis_to_m1p1_nonuniform

class PlasmaSphericalGrid(nn.Module):
    '''
    trainable spherical trilinear grid for generic plasma fields

    model:
    input:  x_AABB (..., 3) in [-1, 1]^3
    output: (..., n_outputs), channel c = log10 of plasma field c

    internally (exactly as DensitySphericalGrid):
    - maps x_AABB -> x_xyz (AABB_scale)
    - maps x_xyz -> x_llr
    - samples every channel at once via trilinear interpolation

    notes:
    - as usual, we send to device outside of the model
    - just take care of typing inside
    '''

    def __init__(
            self,
            lon_axis: torch.Tensor,
            phi_axis: torch.Tensor,
            r_axis: torch.Tensor,
            shared_context: dict[str, Any],
            n_outputs: int = 2,
            init_values: Union[list[float], tuple[float, ...]] = (7.5, 6.0),
            dtype: torch.dtype = torch.float32,
            strict_types: bool = False,
    ):
        super().__init__()

        # init
        self.dtype = dtype
        self.strict_types = strict_types
        self.n_outputs = int(n_outputs)                     # number of plasma fields = number of channels
        if shared_context is None:
            raise ValueError('PlasmaSphericalGrid expects a non-None shared_context dictionary')
        self.shared_context = shared_context

        self.logger = logging.getLogger('coroNeRF.PlasmaSphericalGrid')

        # one starting value per field (log10 cm^-3 for n_e, log10 K for T_e); the renderer later resets each to the
        # midpoint of its clamp range through initialize_density_bias / initialize_temperature_bias
        if self.n_outputs < 1:
            raise ValueError(f'PlasmaSphericalGrid needs n_outputs >= 1, got {n_outputs}')
        init_values = [float(v) for v in init_values]
        if len(init_values) < self.n_outputs:
            raise ValueError(f'PlasmaSphericalGrid needs one init value per field: n_outputs = {self.n_outputs}, '
                             f'init_values = {init_values}')

        # load shared context values
        if 'aabb_scale' not in shared_context:
            raise KeyError('PlasmaSphericalGrid requires shared_context["aabb_scale"]')
        self.aabb_scale = float(shared_context['aabb_scale'])

        # check input type
        self.logger.debug(f'input lon_axis type: {lon_axis.dtype}')
        self.logger.debug(f'input phi_axis type: {phi_axis.dtype}')
        self.logger.debug(f'input r_axis type: {r_axis.dtype}')
        self.logger.debug(f'strict_types: {self.strict_types}')

        # register axes as buffers (shared by every field)
        self.register_buffer('lon_axis', lon_axis.to(dtype = self.dtype).contiguous())
        self.register_buffer('phi_axis', phi_axis.to(dtype = self.dtype).contiguous())
        self.register_buffer('r_axis', r_axis.to(dtype = self.dtype).contiguous())

        # do the usual padding longitude axis for periodicity correctness (same as DensitySphericalGrid)
        if self.lon_axis.numel() > 1: # check > 1 length ...
            dlon = self.lon_axis[1] - self.lon_axis[0]
        else:
            dlon = torch.tensor(2 * math.pi, dtype = self.dtype)

        self.register_buffer('lon_min', self.lon_axis[0])
        self.register_buffer('lon_max_padded', self.lon_axis[-1] + dlon)
        self.register_buffer('lon_axis_pad', torch.cat([self.lon_axis, self.lon_axis[-1:] + dlon], dim = 0))

        # check
        self.logger.debug(f'lon bounds: [{lon_axis[0]:.4f}, {lon_axis[-1]:.4f}], dlon padding: {dlon:.4f}')

        # create trainable fields: one (L, P, R) grid per field, stacked on a leading channel axis
        L = self.lon_axis.numel()
        P = self.phi_axis.numel()
        R = self.r_axis.numel()

        grid = torch.empty((self.n_outputs, L, P, R), dtype = self.dtype)
        for c in range(self.n_outputs):
            grid[c].fill_(init_values[c])                   # channel c starts uniform at its init value
        self.log_plasma_grid = nn.Parameter(grid)           # (C, L, P, R)

        # check
        self.logger.debug(f'log10 plasma grid created, size={(self.n_outputs, L, P, R)}, '
                          f'values={init_values[:self.n_outputs]}')

        # at the end of init, set logger from DEBUG to WARNING
        self.logger.setLevel(logging.WARNING)

    def initialize_density_bias(self, value: float):
        '''
        init the log10 n_e field (channel 0) to one value everywhere (called by the renderer)
        '''
        with torch.no_grad():
            self.log_plasma_grid[0].fill_(float(value))

    def initialize_temperature_bias(self, value: float):
        '''
        init the log10 T_e field (channel 1) to one value everywhere (called by the renderer for target ne_t)
        '''
        if self.n_outputs < 2:
            raise ValueError('tried to initialize temp bias, but PlasmaSphericalGrid does not predict temp')
        with torch.no_grad():
            self.log_plasma_grid[1].fill_(float(value))

    def _wrap_lon(self, lon):
        '''
        compute the lon angle with padded max

        - same function as in spherical.py and DensitySphericalGrid
        '''
        Lspan = self.lon_max_padded - self.lon_min
        return (lon - self.lon_min) % Lspan + self.lon_min

    def forward(self, x_AABB: torch.Tensor) -> torch.Tensor:
        '''
        [INPUTS]
        x_AABB: (..., 3) tensor, cartesian coordinates in normalized AABB space

        [OUTPUTS]
        (..., n_outputs) tensor, predicted log10 plasma fields (channel 0 = log10 n_e, channel 1 = log10 T_e)
        '''
        ref = self.log_plasma_grid # reference to match types and device

        if self.strict_types:
            assert x_AABB.dtype == ref.dtype, f"PlasmaSphericalGrid dtype mismatch: x={x_AABB.dtype}, grid={ref.dtype}"
            assert x_AABB.device == ref.device, f"PlasmaSphericalGrid device mismatch: x={x_AABB.device}, grid={ref.device}"
            x_AABB = x_AABB.contiguous()
        else:
            x_AABB = match_field(ref, x_AABB)

        # leading shape, restored at the end
        orig_shape = x_AABB.shape[:-1]

        ################################################
        ### x_AABB -> x_llr, exactly as DensitySphericalGrid
        ################################################

        # x_AABB -> x_xyz
        x_xyz = x_AABB * self.aabb_scale

        # split coordinates
        x, y, z = x_xyz.unbind(-1)

        # convert (x, y, z) to (lon, phi, r)
        r = torch.linalg.vector_norm(x_xyz, dim = -1).clamp_min(1e-12)

        lon = torch.atan2(y, x) # (-pi, pi]
        lon = (lon + 2*math.pi) % (2*math.pi) # change to [0, 2pi)

        # if we are at pol, force a canonical lon (at lat = +/-pi/2, a cartesian grid learn values at all lons)
        rho = torch.linalg.vector_norm(torch.stack([x, y], dim=-1), dim=-1)
        lon = torch.where(rho < (1e-6 * r), torch.zeros_like(lon), lon)

        # wrap based on padded bounds
        lon = self._wrap_lon(lon)

        phi = torch.asin(torch.clamp(z / r, -1.0, 1.0)) # [-pi/2, pi/2] latitude

        # normalize to grid coordinates in [-1, 1] on the (possibly nonuniform) axes
        gx = _axis_to_m1p1_nonuniform(lon, self.lon_axis_pad)   # W+1
        gy = _axis_to_m1p1_nonuniform(phi, self.phi_axis)       # H
        gz = _axis_to_m1p1_nonuniform(r, self.r_axis)           # D

        # pad every field along longitude, as DensitySphericalGrid pads its one field
        # (C, L, P, R) -> (C, L+1, P, R)
        grid_pad = torch.cat([self.log_plasma_grid, self.log_plasma_grid[:, :1]], dim = 1)

        # organize dimensions
        # grid sample wants (N, C, D, H, W) = (1, C, R, P, Lpad): the fields become grid_sample's channels
        field_5d = grid_pad.permute(0, 3, 2, 1)[None, ...]

        # now we sample points: (1, D_out, H_out, W_out, 3)
        # use W_out = number of query points
        sample_grid = torch.stack([gx, gy, gz], dim = -1).view(1, 1, 1, -1, 3)

        # one grid_sample for all fields: the interpolation weights are computed once and applied to every channel
        vals = F.grid_sample(
            field_5d,
            sample_grid,
            mode = 'bilinear',
            padding_mode = 'border',
            align_corners = True,
        )                                                   # (1, C, 1, 1, N)

        # (1, C, 1, 1, N) -> (N, C) -> (..., C)
        out = vals.view(self.n_outputs, -1).transpose(0, 1)
        return out.reshape(*orig_shape, self.n_outputs)

    def smoothness_loss(self,
                        lambda_lon: float = 1.0,
                        lambda_lat: float = 1.0,
                        lambda_r: float = 1.0,
                        radial_weight_power: float = 0.0,
                        squared: bool = True,
                        channel_weights: Union[list[float], None] = None,
                        ) -> torch.Tensor:
        '''
        DensitySphericalGrid's first-order smoothness penalty, applied to each field separately and summed:

            sum_c w_c [ lambda_lon <(D_lon g_c)^2> + lambda_lat <(D_lat g_c)^2> + lambda_r <(D_r g_c)^2> ]

        so train.lambda_smooth puts the same weight on every field as on density in the density-only grid

        [INPUTS]
        lambdas: relative weights for directional differences (same as DensitySphericalGrid)
        radial_weight_power: must stay 0, radial weighting is not implemented (as in DensitySphericalGrid)
        squared: True = L2, False = L1 regularizer
        channel_weights: optional weight w_c per field (default 1 for every field)
        '''
        if radial_weight_power != 0.0:
            raise NotImplementedError('radial weighting in the regularizer is not implemented (as in DensitySphericalGrid)')

        g = self.log_plasma_grid                            # (C, L, P, R) = (field, lon, lat, r)

        # get diffs, per field
        d_lon = torch.roll(g, shifts = -1, dims = 1) - g    # (C, L, P,   R  ), gets periodicity!
        d_lat = g[:, :, 1:, :] - g[:, :, :-1, :]            # (C, L, P-1, R  )
        d_r = g[:, :, :, 1:] - g[:, :, :, :-1]              # (C, L, P,   R-1)

        # L2 or L1, mean over each field's own nodes -> one value per field
        if squared:
            loss_lon = d_lon.pow(2).mean(dim = (1, 2, 3))
            loss_lat = d_lat.pow(2).mean(dim = (1, 2, 3))
            loss_r = d_r.pow(2).mean(dim = (1, 2, 3))
        else:
            loss_lon = d_lon.abs().mean(dim = (1, 2, 3))
            loss_lat = d_lat.abs().mean(dim = (1, 2, 3))
            loss_r = d_r.abs().mean(dim = (1, 2, 3))

        per_field = float(lambda_lon) * loss_lon + float(lambda_lat) * loss_lat + float(lambda_r) * loss_r  # (C,)

        # sum over fields, optionally weighted
        if channel_weights is None:
            return per_field.sum()

        w = torch.as_tensor(channel_weights, dtype = per_field.dtype, device = per_field.device)
        if w.numel() != self.n_outputs:
            raise ValueError(f'channel_weights needs one weight per field ({self.n_outputs}), got {list(channel_weights)}')
        return (w * per_field).sum()