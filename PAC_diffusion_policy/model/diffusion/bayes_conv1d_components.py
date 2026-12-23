"""Bayesian layers with diagonal Gaussian posterior and fixed Gaussian prior, std = softplus(rho)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sigma_to_rho(sigma):
    """Inverse softplus."""
    sigma_t = torch.as_tensor(sigma, dtype=torch.float32)
    return torch.log(torch.expm1(sigma_t))


class Gaussian(nn.Module):
    """Diagonal Gaussian with mean mu and std softplus(rho); fixed=True freezes it."""

    def __init__(self, mu, rho, fixed=False):
        super().__init__()
        self.mu = nn.Parameter(mu, requires_grad=not fixed)
        self.rho = nn.Parameter(rho, requires_grad=not fixed)

    @property
    def sigma(self):
        return F.softplus(self.rho)

    def sample(self):
        return self.mu + self.sigma * torch.randn_like(self.mu)

    def compute_kl(self, other):
        """KL(self || other) summed over entries; other must be fixed."""
        if other.mu.requires_grad or other.rho.requires_grad:
            raise ValueError("compute_kl(other) gives no gradient to other: other must be fixed (a prior)")
        return _GaussianKL.apply(self.mu, self.rho, other.mu, other.rho)


def _sigma_ratio_minus_one(rho, rho_prior):
    """softplus(rho) / softplus(rho_prior) - 1, without cancellation when rho is close to rho_prior."""
    return torch.log1p(torch.sigmoid(rho_prior) * torch.expm1(rho - rho_prior)) / F.softplus(rho_prior)


def _x_minus_log1p(x):
    """x - log1p(x) for x > -1; for |x| <= 0.1 uses the series in s = x / (2 + x) (log1p(x) = 2 atanh(s))."""
    s = x / (2 + x)
    s2 = s * s
    series = x * x / (2 + x) - 2 * s * s2 * (1 / 3 + s2 * (1 / 5 + s2 / 7))
    return torch.where(x.abs() <= 0.1, series, x - torch.log1p(x))


class _GaussianKL(torch.autograd.Function):
    """KL(N(mu, sigma^2) || N(mu_p, sigma_p^2)) summed over entries, as phi(e) + e^2 / 2 + w^2 / 2 with
    e = sigma / sigma_p - 1, w = (mu - mu_p) / sigma_p, phi(x) = x - log1p(x) (Yang et al., arXiv 2611.30835).
    Unlike the usual form it does not cancel near the prior in float32. Analytic gradients; none for the prior."""

    @staticmethod
    def forward(ctx, mu, rho, mu_p, rho_p):
        ctx.save_for_backward(mu, rho, mu_p, rho_p)
        e = _sigma_ratio_minus_one(rho, rho_p)
        w = (mu - mu_p) / F.softplus(rho_p)
        return (_x_minus_log1p(e) + 0.5 * e * e + 0.5 * w * w).sum()

    @staticmethod
    def backward(ctx, grad):
        mu, rho, mu_p, rho_p = ctx.saved_tensors
        sigma_p = F.softplus(rho_p)
        e = _sigma_ratio_minus_one(rho, rho_p)
        grad_mu = grad * (mu - mu_p) / (sigma_p * sigma_p) if ctx.needs_input_grad[0] else None
        grad_rho = grad * e * (e + 2) / F.softplus(rho) * torch.sigmoid(rho) if ctx.needs_input_grad[1] else None
        return grad_mu, grad_rho, None, None


class ProbLayer(nn.Module):
    """Base Bayesian layer: posterior (weight, bias) and fixed prior (weight_prior, bias_prior) Gaussians.

    After sample_weights(), stochastic forwards reuse that sample until clear_sampled_weights().
    """
    # registration order of the Gaussians (ProbLinear registers the bias first)
    bias_first = False
    channel_dim = 1

    def __init__(self, weight_shape, bias_size, fan_in, rho_post=-4.5, rho_prior=-4.5, prior_dist='gaussian',
                 init_post='random', init_prior='random', weight_sampling='batch'):
        super().__init__()
        if weight_sampling not in ('batch', 'flipout'):
            raise ValueError(f"Unknown weight_sampling {weight_sampling!r}. Expected 'batch' or 'flipout'.")
        self.weight_sampling = weight_sampling
        if prior_dist != 'gaussian':
            raise ValueError(f"Unknown prior_dist {prior_dist!r}: the layers have Gaussian weights")
        self.sampled_weight = None
        self.sampled_bias = None
        sigma_weights = 1. / np.sqrt(fan_in)

        def means(init):
            if init == 'zeros':
                return torch.zeros(weight_shape)
            if init == 'random':
                # Inverse CDF sampling for a Gaussian truncated at ±2 standard deviations.
                tail = 0.5 * math.erfc(math.sqrt(2))
                quantiles = torch.empty(weight_shape).uniform_(tail, 1 - tail)
                scale = sigma_weights * math.sqrt(2)
                return (scale * torch.erfinv(2 * quantiles - 1)).clamp(-2 * sigma_weights, 2 * sigma_weights)
            raise ValueError(f"Unknown initialization {init!r} (expected 'zeros' or 'random')")

        weights_mu_prior = means(init_prior)
        if init_post == 'random' and init_prior == 'random':
            weights_mu_post = weights_mu_prior.clone()
        else:
            weights_mu_post = means(init_post)

        posterior = [
            ('weight', Gaussian(weights_mu_post.clone(), torch.ones(weight_shape) * rho_post)),
            ('bias', Gaussian(torch.zeros(bias_size), torch.ones(bias_size) * rho_post)),
        ]
        for name, gaussian in posterior[::-1] if self.bias_first else posterior:
            setattr(self, name, gaussian)
        self.weight_prior = Gaussian(weights_mu_prior.clone(), torch.ones(weight_shape) * rho_prior, fixed=True)
        self.bias_prior = Gaussian(torch.zeros(bias_size), torch.ones(bias_size) * rho_prior, fixed=True)

    def _op(self, x, weight, bias):
        raise NotImplementedError()

    def sample_weights(self):
        self.sampled_weight = self.weight.sample()
        self.sampled_bias = self.bias.sample()

    def clear_sampled_weights(self):
        self.sampled_weight = None
        self.sampled_bias = None

    def compute_kl(self):
        return self.weight.compute_kl(self.weight_prior) + self.bias.compute_kl(self.bias_prior)

    def forward(self, x, stochastic=False):
        if not stochastic:
            return self._op(x, self.weight.mu, self.bias.mu)
        if self.sampled_weight is not None:
            return self._op(x, self.sampled_weight, self.sampled_bias)
        if not self.training or self.weight_sampling == 'batch':
            return self._op(x, self.weight.sample(), self.bias.sample())

        # Flipout (Wen et al., 2018). Each example has independent input and output
        # channel signs, shared across time so the same kernel applies at every position.
        def signs(tensor):
            shape = [1] * tensor.ndim
            shape[0] = tensor.shape[0]
            shape[self.channel_dim] = tensor.shape[self.channel_dim]
            return tensor.new_empty(shape).bernoulli_(0.5).mul_(2).sub_(1)

        mean = self._op(x, self.weight.mu, self.bias.mu)
        dw = self.weight.sigma * torch.randn_like(self.weight.mu)
        db = self.bias.sigma * torch.randn_like(self.bias.mu)
        return mean + self._op(x * signs(x), dw, db) * signs(mean)


class ProbLinear(ProbLayer):
    bias_first = True
    channel_dim = -1

    def __init__(self, in_features, out_features, **bayes_kw):
        super().__init__((out_features, in_features), out_features, in_features, **bayes_kw)

    def _op(self, x, weight, bias):
        return F.linear(x, weight, bias)


class ProbConv1d(ProbLayer):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, **bayes_kw):
        super().__init__((out_channels, in_channels, kernel_size), out_channels, in_channels * kernel_size, **bayes_kw)
        self.conv_kw = dict(stride=stride, padding=padding, dilation=dilation)

    def _op(self, x, weight, bias):
        return F.conv1d(x, weight, bias, **self.conv_kw)


class ProbConvTranspose1d(ProbLayer):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, dilation=1,
                 **bayes_kw):
        super().__init__((in_channels, out_channels, kernel_size), out_channels, in_channels * kernel_size, **bayes_kw)
        self.conv_kw = dict(stride=stride, padding=padding, output_padding=output_padding, dilation=dilation)

    def _op(self, x, weight, bias):
        return F.conv_transpose1d(x, weight, bias, **self.conv_kw)


class ProbDownsample1d(nn.Module):
    def __init__(self, dim, **bayes_kw):
        super().__init__()
        self.conv = ProbConv1d(dim, dim, kernel_size=3, stride=2, padding=1, **bayes_kw)

    def forward(self, x, stochastic=False):
        return self.conv(x, stochastic=stochastic)


class ProbUpsample1d(nn.Module):
    def __init__(self, dim, **bayes_kw):
        super().__init__()
        self.conv = ProbConvTranspose1d(dim, dim, kernel_size=4, stride=2, padding=1, **bayes_kw)

    def forward(self, x, stochastic=False):
        return self.conv(x, stochastic=stochastic)


class ProbConv1dBlock(nn.Module):
    """Bayesian Conv1d --> GroupNorm --> Mish"""

    def __init__(self, inp_channels, out_channels, kernel_size, n_groups=8, **bayes_kw):
        super().__init__()
        self.block = nn.Sequential(
            ProbConv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2, **bayes_kw),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x, stochastic=False):
        x = self.block[0](x, stochastic=stochastic)
        return self.block[2](self.block[1](x))


def prob_layers(module):
    """Bayesian layers of a module, in registration order."""
    return [m for m in module.modules() if isinstance(m, ProbLayer)]
