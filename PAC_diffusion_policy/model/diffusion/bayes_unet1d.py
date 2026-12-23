"""PAC-DP conditional 1-D U-Net with configurable Bayesian layers."""
import contextlib
from itertools import chain
from typing import Union

import einops
import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from omegaconf import ListConfig

from PAC_diffusion_policy.model.diffusion.bayes_conv1d_components import (
    ProbConv1d, ProbConv1dBlock, ProbDownsample1d, ProbLayer, ProbLinear, ProbUpsample1d, prob_layers)
from PAC_diffusion_policy.model.diffusion.conv1d_components import Conv1dBlock, Downsample1d, Upsample1d
from PAC_diffusion_policy.model.diffusion.positional_embedding import SinusoidalPosEmb

_BAYESIAN = (ProbLayer, ProbConv1dBlock, ProbDownsample1d, ProbUpsample1d)


def _call(module, x, stochastic):
    return module(x, stochastic=stochastic) if isinstance(module, _BAYESIAN) else module(x)


def _sequential(modules, x, stochastic):
    for module in modules:
        x = _call(module, x, stochastic)
    return x


class BayesConditionalResidualBlock1D(nn.Module):
    """ConditionalResidualBlock1D where the conv blocks (conv), FiLM layer (film) and residual conv (res) can each be
    Bayesian."""

    def __init__(self, in_channels, out_channels, cond_dim, kernel_size=3, n_groups=8, cond_predict_scale=False,
                 conv=True, film=False, res=True, dropout=0.0, **bayes_kw):
        super().__init__()
        if conv:
            self.blocks = nn.ModuleList([
                ProbConv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups, **bayes_kw),
                ProbConv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups, **bayes_kw),
            ])
        else:
            self.blocks = nn.ModuleList([
                Conv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups),
                Conv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups),
            ])
        # FiLM: per-channel scale and bias, or bias only
        cond_channels = out_channels * 2 if cond_predict_scale else out_channels
        self.cond_predict_scale = cond_predict_scale
        self.out_channels = out_channels
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            ProbLinear(cond_dim, cond_channels, **bayes_kw) if film else nn.Linear(cond_dim, cond_channels),
            Rearrange('batch t -> batch t 1'),
        )
        self.dropout = nn.Dropout(dropout)
        if in_channels == out_channels:
            self.residual_conv = nn.Identity()
        elif res:
            self.residual_conv = ProbConv1d(in_channels, out_channels, kernel_size=1, **bayes_kw)
        else:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, 1)

    def forward(self, x, cond, stochastic=False):
        """x: [batch, in_channels, horizon], cond: [batch, cond_dim] -> [batch, out_channels, horizon]"""
        out = _call(self.blocks[0], x, stochastic)
        embed = _sequential(self.cond_encoder, cond, stochastic)
        if self.cond_predict_scale:
            embed = embed.reshape(embed.shape[0], 2, self.out_channels, 1)
            out = embed[:, 0, ...] * out + embed[:, 1, ...]
        else:
            out = out + embed
        out = _call(self.blocks[1], self.dropout(out), stochastic)
        return out + _call(self.residual_conv, x, stochastic)


PAC_DP_LAYOUT = dict(
    time_encoder=False,
    down=dict(conv=True, film=False, res=True),
    mid=dict(conv=True, film=False, res=True),
    up=dict(conv=True, film=False, res=True),
    samplers=True,
    final_block=True,
    final_conv=True,
)


class BayesianConditionalUnet1D(nn.Module):
    """`bayesian` selects the Bayesian parts; missing keys default to PAC_DP_LAYOUT:
      time_encoder   linear layers of the diffusion-step encoder
      down, mid, up  {conv, film, res} for the residual blocks of a stage, or a list with one dict per level
      samplers       down-/upsampling convs
      final_block    final conv block
      final_conv     final 1x1 conv
    bayes_kw (rho_post, rho_prior, init_post, init_prior, prior_dist, weight_sampling) go to the Bayesian layers.
    """

    def __init__(self, input_dim, output_dim=None, global_cond_dim=None, diffusion_step_embed_dim=256,
                 down_dims=(256, 512, 1024), kernel_size=3, n_groups=8, cond_predict_scale=False, dropout=0.0,
                 bayesian=None, **bayes_kw):
        super().__init__()
        layout = {**PAC_DP_LAYOUT, **(bayesian or {})}
        unknown = set(layout) - set(PAC_DP_LAYOUT)
        if unknown:
            raise ValueError(f"Unknown parts in `bayesian`: {sorted(unknown)} (expected {sorted(PAC_DP_LAYOUT)})")
        output_dim = input_dim if output_dim is None else output_dim
        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]
        dsed = diffusion_step_embed_dim
        linear = (lambda i, o: ProbLinear(i, o, **bayes_kw)) if layout['time_encoder'] else nn.Linear
        diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            linear(dsed, dsed * 4),
            nn.Mish(),
            linear(dsed * 4, dsed),
        )
        cond_dim = dsed + (global_cond_dim or 0)

        def block(stage, level, dim_in, dim_out):
            parts = layout[stage]
            parts = parts[level] if isinstance(parts, (list, tuple, ListConfig)) else parts
            if set(parts) - {'conv', 'film', 'res'}:
                raise ValueError(f"Unknown parts {sorted(set(parts) - {'conv', 'film', 'res'})} in bayesian.{stage}")
            conv, film, res = (bool(parts.get(k, False)) for k in ('conv', 'film', 'res'))
            return BayesConditionalResidualBlock1D(dim_in, dim_out, cond_dim, kernel_size=kernel_size,
                n_groups=n_groups, cond_predict_scale=cond_predict_scale, conv=conv, film=film, res=res,
                dropout=dropout, **bayes_kw)

        def sampler(prob_cls, cls, dim):
            return prob_cls(dim, **bayes_kw) if layout['samplers'] else cls(dim)

        # construction order (step encoder, mid, down, up, final) fixes the initialization
        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([block('mid', 0, mid_dim, mid_dim), block('mid', 1, mid_dim, mid_dim)])
        down_modules = nn.ModuleList([])
        for level, (dim_in, dim_out) in enumerate(in_out):
            down_modules.append(nn.ModuleList([
                block('down', level, dim_in, dim_out),
                block('down', level, dim_out, dim_out),
                sampler(ProbDownsample1d, Downsample1d, dim_out) if level < len(in_out) - 1 else nn.Identity(),
            ]))
        up_modules = nn.ModuleList([])
        for level, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            up_modules.append(nn.ModuleList([
                block('up', level, dim_out * 2, dim_in),
                block('up', level, dim_in, dim_in),
                sampler(ProbUpsample1d, Upsample1d, dim_in),
            ]))
        final_conv = nn.Sequential(
            ProbConv1dBlock(start_dim, start_dim, kernel_size, n_groups=n_groups, **bayes_kw) if layout['final_block']
            else Conv1dBlock(start_dim, start_dim, kernel_size, n_groups=n_groups),
            ProbConv1d(start_dim, output_dim, kernel_size=1, **bayes_kw) if layout['final_conv']
            else nn.Conv1d(start_dim, output_dim, 1),
        )
        self.diffusion_step_encoder = diffusion_step_encoder
        self.up_modules = up_modules
        self.down_modules = down_modules
        self.final_conv = final_conv

    def _units(self):
        """Submodules in the order of weight sampling and KL summation."""
        return [self.diffusion_step_encoder, *self.mid_modules, *chain(*self.down_modules), *chain(*self.up_modules),
                *self.final_conv]

    def sample_weights(self):
        """Draws one sample of the weights, used by stochastic calls until clear_sampled_weights()."""
        for unit in self._units():
            for layer in prob_layers(unit):
                layer.sample_weights()

    def clear_sampled_weights(self):
        for unit in self._units():
            for layer in prob_layers(unit):
                layer.clear_sampled_weights()

    @contextlib.contextmanager
    def one_weight_sample(self):
        """Uses one weight sample for all stochastic calls inside the block (e.g. a whole denoising chain)."""
        self.sample_weights()
        try:
            yield
        finally:
            self.clear_sampled_weights()

    def compute_kl(self):
        """KL divergence of the posterior from the prior, over all Bayesian layers."""
        return sum(sum(layer.compute_kl() for layer in prob_layers(unit)) for unit in self._units())

    @torch.no_grad()
    def weight_snr(self):
        """Median |mu| / sigma across Bayesian weights, excluding biases (Table VI)."""
        ratios = [(layer.weight.mu.abs() / layer.weight.sigma).flatten() for layer in prob_layers(self)]
        return {'snr/median': torch.cat(ratios).median().item()} if ratios else {}

    def forward(self, sample: torch.Tensor, timestep: Union[torch.Tensor, float, int], global_cond=None,
                stochastic=False):
        """sample: (B, T, input_dim), timestep: (B,) or scalar, global_cond: (B, global_cond_dim)
        -> (B, T, output_dim)"""
        sample = einops.rearrange(sample, 'b h t -> b t h')
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        timesteps = timesteps.expand(sample.shape[0])
        global_feature = _sequential(self.diffusion_step_encoder, timesteps, stochastic)
        if global_cond is not None:
            global_feature = torch.cat([global_feature, global_cond], axis=-1)

        x = sample
        h = []
        for resnet, resnet2, downsample in self.down_modules:
            x = resnet(x, global_feature, stochastic=stochastic)
            x = resnet2(x, global_feature, stochastic=stochastic)
            h.append(x)
            x = _call(downsample, x, stochastic)
        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature, stochastic=stochastic)
        for resnet, resnet2, upsample in self.up_modules:
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, global_feature, stochastic=stochastic)
            x = resnet2(x, global_feature, stochastic=stochastic)
            x = _call(upsample, x, stochastic)
        x = _sequential(self.final_conv, x, stochastic)
        return einops.rearrange(x, 'b t h -> b h t')
