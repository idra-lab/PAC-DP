"""Checks for the probability-flow ODE and its conditional likelihood."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from PAC_diffusion_policy.policy.diffusion_unet_lowdim_policy import (
    DiffusionUnetLowdimPolicy,
)
from PAC_diffusion_policy.policy.ode_nll import cosine_schedule, divergence


class GaussianDenoiser(torch.nn.Module):
    """E[noise | noisy action, observation] for actions with mean obs and variance 1/4."""

    def forward(self, sample, timestep, global_cond):
        phase = ((timestep.double() + 1) / 100 + 0.008) * math.pi / 2.016
        alpha = (phase.cos() / math.cos(0.008 * math.pi / 2.016)).square()[:, None, None]
        residual = sample - alpha.sqrt() * global_cond[:, None, :]
        return ((1 - alpha).sqrt() * residual / (1 - 0.75 * alpha)).float()


def test_conditional_gaussian_nll():
    scheduler = DDIMScheduler(num_train_timesteps=100, beta_schedule='squaredcos_cap_v2')
    policy = DiffusionUnetLowdimPolicy(GaussianDenoiser(), scheduler, horizon=2, obs_dim=1, action_dim=1,
                                       n_action_steps=1, n_obs_steps=1).eval()
    limits = torch.tensor([[-1.], [1.]])
    policy.normalizer.fit({'obs': limits, 'action': limits})
    obs = torch.tensor([0.3, -0.5, 0.9]).view(3, 1, 1)
    x = torch.tensor([[0.2, 0.7], [-0.9, 0.], [0.1, -0.4]]).unsqueeze(-1)
    batches = [{'obs': o, 'action': a} for o, a in zip(obs.split(2), x.split(2))]
    actual = policy.ode_nll(batches)

    # The Gaussian flow preserves the standardized residual between the two endpoints.
    start, end = scheduler.alphas_cumprod[[0, -2]].double()
    scale = ((1 - 0.75 * end) / (1 - 0.75 * start)).sqrt() * start.sqrt()
    z = end.sqrt() * obs + scale * (x - obs)
    expected = (0.5 * (z.square().mean() + math.log(2 * math.pi)) - scale.log()) / math.log(2)
    assert abs(actual - expected.item()) < 2e-4, (actual, expected)


def test_cosine_endpoints():
    scheduler = DDIMScheduler(num_train_timesteps=100, beta_schedule='squaredcos_cap_v2')
    timestep, endpoints = cosine_schedule(scheduler)
    # The last beta is capped. Only steps 0 through 98 lie on the continuous curve.
    log_snr = scheduler.alphas_cumprod[:-1].double().logit()
    torch.testing.assert_close(endpoints, log_snr[[0, -1]], atol=1e-4, rtol=0)
    torch.testing.assert_close(timestep(log_snr), torch.arange(99).double(), atol=1e-4, rtol=0)


def test_divergence_per_sequence():
    # Off-diagonal derivatives should make no contribution to the trace.
    z = torch.tensor([[[1., 2.]], [[-2., 4.]]], requires_grad=True)
    x, y = z.unbind(-1)
    velocity = torch.stack([x.square() + 3 * y, x * y], dim=-1)
    torch.testing.assert_close(divergence(velocity, z), torch.tensor([3., -6.]))


if __name__ == '__main__':
    for test in (test_cosine_endpoints, test_divergence_per_sequence, test_conditional_gaussian_nll):
        test()
        print(f'{test.__name__}: ok')
