"""Tests of the Bayesian U-Net and its layers.

    python tests/test_bayes_unet1d.py
"""
from contextlib import nullcontext
import math
import os
import sys
from unittest.mock import patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import torch
import torch.nn.functional as F

from PAC_diffusion_policy.model.diffusion.bayes_conv1d_components import (
    Gaussian, ProbConv1d, ProbLayer, _GaussianKL, prob_layers, sigma_to_rho)
from PAC_diffusion_policy.model.diffusion.bayes_unet1d import PAC_DP_LAYOUT, BayesianConditionalUnet1D
from PAC_diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from PAC_diffusion_policy.policy.base_pac_policy import BasePacPolicy, predict_action

NET = dict(input_dim=2, global_cond_dim=6, diffusion_step_embed_dim=8, down_dims=(8, 16), kernel_size=3, n_groups=4,
           cond_predict_scale=True)
NOTHING = dict(time_encoder=False, down={}, mid={}, up={}, samplers=False, final_block=False, final_conv=False)
EVERY_PART = dict(conv=True, film=True, res=True)
ALL = dict(time_encoder=True, down=EVERY_PART, mid=EVERY_PART, up=EVERY_PART, samplers=True, final_block=True,
           final_conv=True)


def bayesian_module_names(net):
    return {n for n, m in net.named_modules() if isinstance(m, ProbLayer)}


def inputs():
    gen = torch.Generator().manual_seed(0)
    return (torch.randn(3, 8, 2, generator=gen), torch.tensor([5, 10, 50]),
            torch.randn(3, 6, generator=gen))


@torch.no_grad()
def copy_means(src, dst):
    """Copies src's parameters into dst, using the posterior means for Bayesian layers."""
    params = dict(src.named_parameters())
    for name, p in dst.named_parameters():
        p.copy_(params[name] if name in params else params[name + '.mu'])


def test_no_bayesian_layer_is_the_deterministic_unet():
    net = BayesianConditionalUnet1D(**NET, bayesian=NOTHING).eval()
    assert not prob_layers(net)
    reference = ConditionalUnet1D(**NET).eval()
    reference.load_state_dict(net.state_dict())
    x, t, cond = inputs()
    with torch.no_grad():
        assert torch.equal(net(x, t, global_cond=cond), reference(x, t, global_cond=cond))


def test_posterior_mean_is_the_deterministic_unet():
    for layout in (PAC_DP_LAYOUT, ALL):
        torch.manual_seed(0)
        net = BayesianConditionalUnet1D(**NET, bayesian=layout).eval()
        reference = ConditionalUnet1D(**NET).eval()
        copy_means(net, reference)
        x, t, cond = inputs()
        with torch.no_grad():
            expected = reference(x, t, global_cond=cond)
            assert torch.equal(net(x, t, global_cond=cond), expected)
            for layer in prob_layers(net):
                layer.weight.rho.fill_(-30.)
                layer.bias.rho.fill_(-30.)
            assert torch.allclose(net(x, t, global_cond=cond, stochastic=True), expected, atol=1e-6)


@torch.no_grad()
def test_a_sampled_pass_is_the_deterministic_unet_with_one_weight_sample():
    """Each layer draws its weight and bias once. Replay those draws in the deterministic U-Net."""
    torch.manual_seed(0)
    net = BayesianConditionalUnet1D(**NET, bayesian=ALL, rho_post=-2.0).eval()
    draws = {}
    sample = Gaussian.sample

    def record(gaussian):
        assert gaussian not in draws
        draws[gaussian] = sample(gaussian)
        return draws[gaussian]

    x, t, cond = inputs()
    with patch.object(Gaussian, 'sample', record):
        out = net(x, t, global_cond=cond, stochastic=True)

    reference = ConditionalUnet1D(**NET).eval()
    copy_means(net, reference)
    params = dict(reference.named_parameters())
    for name, layer in net.named_modules():
        if isinstance(layer, ProbLayer):
            params[f'{name}.weight'].copy_(draws.pop(layer.weight))
            params[f'{name}.bias'].copy_(draws.pop(layer.bias))
    assert not draws
    expected = reference(x, t, global_cond=cond)
    assert torch.allclose(out, expected, atol=1e-5)


def test_layouts_place_the_bayesian_layers():
    pac_dp = bayesian_module_names(BayesianConditionalUnet1D(**NET))
    assert pac_dp and not any(n.startswith('diffusion_step_encoder') for n in pac_dp)
    assert not any('cond_encoder' in n for n in pac_dp)  # FiLM is deterministic in PAC-DP
    assert any(n.startswith('final_conv') for n in pac_dp)
    film_only = bayesian_module_names(BayesianConditionalUnet1D(
        **NET, bayesian={**NOTHING, 'down': {'film': True}, 'mid': {'film': True}, 'up': {'film': True}}))
    assert film_only and all('cond_encoder' in n for n in film_only)
    # one setting per level: only the outermost down level
    per_level = bayesian_module_names(BayesianConditionalUnet1D(
        **NET, bayesian={**NOTHING, 'down': [{'conv': True}, {}]}))
    assert per_level and all(n.startswith('down_modules.0.') for n in per_level)
    try:
        BayesianConditionalUnet1D(**NET, bayesian={'encoder': True})
    except ValueError:
        pass
    else:
        raise AssertionError('an unknown part of the layout must be rejected')
    assert set(PAC_DP_LAYOUT) == set(NOTHING)


def test_forward_modes_and_weight_samples():
    torch.manual_seed(0)
    net = BayesianConditionalUnet1D(**NET, rho_post=-2.0, rho_prior=-2.0, init_prior='random').eval()
    x, t, cond = inputs()
    with torch.no_grad():
        mean = net(x, t, global_cond=cond)
        assert torch.equal(mean, net(x, t, global_cond=cond, stochastic=False))
        sample = lambda: net(x, t, global_cond=cond, stochastic=True)
        assert not torch.equal(sample(), sample())
        net.sample_weights()
        a, b = net(x, t, global_cond=cond, stochastic=True), net(x, t, global_cond=cond, stochastic=True)
        assert torch.equal(a, b) and not torch.equal(a, mean)
        assert torch.equal(net(x, t, global_cond=cond, stochastic=False), mean)
        net.clear_sampled_weights()
        assert not torch.equal(net(x, t, global_cond=cond, stochastic=True), a)


def test_kl():
    torch.manual_seed(0)
    # the posterior starts at the prior
    net = BayesianConditionalUnet1D(**NET, rho_post=-2.0, rho_prior=-2.0, init_prior='random')
    assert net.compute_kl().item() == 0.0
    with torch.no_grad():
        for layer in prob_layers(net):
            layer.weight.mu.add_(0.1)
    kl = net.compute_kl()
    assert kl.item() > 0 and kl.requires_grad


def test_pac_bound_and_bdp():
    """Moving one Gaussian mean by two standard deviations gives KL = 2."""
    policy = BasePacPolicy()
    policy.model = ProbConv1d(1, 1, 1)
    bias = policy.model.bias
    with torch.no_grad():
        bias.mu.copy_(2 * bias.sigma)
    risk = torch.tensor(0.25, requires_grad=True)
    loss, kl = policy.pac_bound(risk, n_bound=100, delta=0.05, kl_penalty=0.5)
    assert math.isclose(kl.item(), 2.0, rel_tol=1e-6)
    # Eq. (9) with lambda * KL = 1 and 2 * sqrt(n) / delta = 400.
    k = (1 + math.log(400)) / 100
    expected = 0.25 + math.sqrt(0.5 * k) + 2 * k
    assert math.isclose(loss.item(), expected, rel_tol=1e-6)
    loss.backward()
    assert bias.mu.grad.item() > 0 and risk.grad.item() > 1

    bdp_loss, bdp_kl = policy.pac_bound(risk, n_bound=100, kl_penalty=0)
    assert bdp_loss.item() == risk.item() and bdp_kl.item() == kl.item()
    assert torch.autograd.grad(bdp_loss, risk)[0].item() == 1


def test_kl_near_prior():
    """The float32 KL near the prior matches the float64 closed form (value and gradients) and is never negative."""
    torch.manual_seed(0)
    n = 200_000
    mu_p, rho_p = 0.05 * torch.randn(n), torch.full((n,), -4.5)

    def usual(mu, rho):
        b, b_p = F.softplus(rho) ** 2, F.softplus(rho_p.double()) ** 2
        return 0.5 * (torch.log(b_p / b) + (mu - mu_p.double()) ** 2 / b_p + b / b_p - 1).sum()

    for shift in (1e-6, 1e-5, 1e-4, 1e-2, 0.5):
        q = Gaussian(mu_p + shift * torch.randn(n), rho_p + shift * torch.randn(n))
        p = Gaussian(mu_p, rho_p, fixed=True)
        kl = q.compute_kl(p)
        kl.backward()
        mu64, rho64 = (x.detach().double().requires_grad_() for x in (q.mu, q.rho))
        ref = usual(mu64, rho64)
        ref.backward()
        assert kl.item() >= 0 and abs(kl.item() - ref.item()) <= 1e-6 * ref.item(), (shift, kl.item(), ref.item())
        for g, g_ref in ((q.mu.grad, mu64.grad), (q.rho.grad, rho64.grad)):
            assert (g.double() - g_ref).norm() <= 1e-6 * g_ref.norm(), shift
    assert Gaussian(mu_p, rho_p).compute_kl(Gaussian(mu_p, rho_p, fixed=True)).item() == 0.0
    mu = (mu_p[:20] + 0.01 * torch.randn(20)).double().requires_grad_()
    rho = (rho_p[:20] + 0.3 * torch.randn(20)).double().requires_grad_()
    assert torch.autograd.gradcheck(lambda m, r: _GaussianKL.apply(m, r, mu_p[:20].double(), rho_p[:20].double()),
                                    (mu, rho))


def test_weight_snr():
    assert BayesianConditionalUnet1D(**NET, bayesian=NOTHING).weight_snr() == {}
    net = BayesianConditionalUnet1D(**NET)
    final = prob_layers(net.final_conv)
    with torch.no_grad():
        # |mu| / sigma = 2 everywhere but in the final block, where it is 0.5
        for layer in prob_layers(net):
            layer.weight.mu.fill_(0.05 if any(layer is f for f in final) else -0.2)
            layer.weight.rho.fill_(sigma_to_rho(0.1).item())
    snr = net.weight_snr()
    assert set(snr) == {'snr/median'}
    assert abs(snr['snr/median'] - 2.0) < 1e-4


def smooth_input(batch=1):
    return torch.sin(torch.linspace(0, 3, 16))[None, None].expand(batch, 4, 16).contiguous()


def noise(layer, x):
    """(draws, *output shape): sampled outputs minus the posterior mean's."""
    with torch.no_grad():
        mean = layer(x)
        return torch.stack([layer(x, stochastic=True) - mean for _ in range(2000)])


def correlation(a, b):
    a, b = a.flatten(), b.flatten()
    return ((a * b).mean() / (a.std() * b.std())).item()


def test_sampled_conv_shares_its_noise_across_positions():
    torch.manual_seed(0)
    d = noise(ProbConv1d(4, 4, 3, padding=1), smooth_input())[:, 0, :, 4:12]
    assert correlation(d[..., :-1], d[..., 1:]) > 0.9


def test_one_weight_sample_is_shared_by_the_batch():
    torch.manual_seed(0)
    # two copies of one input move together: one weight sample for the batch
    batch = noise(ProbConv1d(4, 4, 3, padding=1), smooth_input(batch=2))
    assert correlation(batch[:, 0], batch[:, 1]) > 0.99


def test_flipout():
    torch.manual_seed(0)
    layer = ProbConv1d(4, 4, 3, padding=1, weight_sampling='flipout')
    x = smooth_input(batch=2)
    delta = noise(layer, x)
    assert abs(correlation(delta[:, 0], delta[:, 1])) < 0.05
    assert correlation(delta[..., 4:11], delta[..., 5:12]) > 0.9
    # In evaluation a sampled network remains shared across the batch.
    out = layer.eval()(x, stochastic=True)
    torch.testing.assert_close(out[0], out[1])

    net = BayesianConditionalUnet1D(**NET, bayesian=ALL, weight_sampling='flipout')
    net(*inputs(), stochastic=True).square().mean().backward()
    for module in prob_layers(net):
        for posterior in (module.weight, module.bias):
            for param in (posterior.mu, posterior.rho):
                assert param.grad is not None and torch.isfinite(param.grad).all()


@torch.no_grad()
def test_rollout_weight_sampling():
    """Only stochastic rollouts draw weights, once per denoising chain."""
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
    from PAC_diffusion_policy.policy.pac_diffusion_unet_lowdim_policy import PacDiffusionUnetLowdimPolicy

    net = BayesianConditionalUnet1D(**NET)
    policy = PacDiffusionUnetLowdimPolicy(
        net, DDIMScheduler(num_train_timesteps=100), horizon=8, obs_dim=3, action_dim=2,
        n_action_steps=4, n_obs_steps=2, num_inference_steps=2, eta=1.0,
    ).eval()
    x, _, cond = inputs()
    obs = {'obs': cond.reshape(3, 2, 3)}
    policy.normalizer.fit({'action': x, **obs})
    for stochastic in (False, True):
        torch.manual_seed(100)
        with net.one_weight_sample() if stochastic else nullcontext():
            expected = policy._predict_action(obs, model_kwargs={'stochastic': stochastic})
        state = torch.get_rng_state()
        torch.manual_seed(100)
        actual = predict_action(policy, obs, stochastic)
        assert torch.equal(actual['action'], expected['action'])
        assert torch.equal(torch.get_rng_state(), state)
        assert all(layer.sampled_weight is None and layer.sampled_bias is None for layer in prob_layers(net))


def test_dropout_is_the_deterministic_unets():
    # without Bayesian layers, both nets draw the same dropout masks in training mode
    net = BayesianConditionalUnet1D(**NET, bayesian=NOTHING, dropout=0.5)
    reference = ConditionalUnet1D(**NET, dropout=0.5)
    reference.load_state_dict(net.state_dict())
    x, t, cond = inputs()
    with torch.no_grad():
        outs = []
        for model in (net, reference):
            torch.manual_seed(0)
            outs.append(model(x, t, global_cond=cond))
        assert torch.equal(outs[0], outs[1])
        torch.manual_seed(1)
        assert not torch.allclose(reference(x, t, global_cond=cond), outs[0])
        without = ConditionalUnet1D(**NET).eval()
        without.load_state_dict(net.state_dict())
        expected = without(x, t, global_cond=cond)
        assert torch.equal(net.eval()(x, t, global_cond=cond), expected)
        assert torch.equal(reference.eval()(x, t, global_cond=cond), expected)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'{name}: ok')
