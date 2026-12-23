"""Conditional likelihood of normalized actions under the probability-flow ODE."""
import math

import torch


def cosine_schedule(scheduler):
    """Invert the continuous cosine schedule at a given log signal-to-noise ratio."""
    cfg = scheduler.config
    if cfg.prediction_type != 'epsilon' or cfg.beta_schedule != 'squaredcos_cap_v2':
        raise ValueError("Probability-flow ODE NLL requires epsilon prediction and a squaredcos_cap_v2 schedule")
    steps = cfg.num_train_timesteps
    if steps < 3:
        raise ValueError("Probability-flow ODE NLL requires at least three diffusion timesteps")
    # The last beta is capped. End at the preceding point on the cosine curve.
    offset = 0.008
    angle = math.pi / (2 * (1 + offset))
    initial = math.cos(offset * angle) ** 2
    grid = torch.arange(1, steps, dtype=torch.float64)
    alpha = torch.cos((grid / steps + offset) * angle).square() / initial
    if not torch.allclose(alpha, scheduler.alphas_cumprod[:-1].double().cpu(), rtol=1e-5):
        raise ValueError("The diffusion scheduler does not match the continuous cosine schedule")

    def timestep(log_snr):
        phase = torch.acos(torch.sqrt(initial * log_snr.sigmoid())) / angle
        return ((phase - offset) * steps - 1).clamp(0, steps - 2)

    return timestep, torch.logit(alpha[[0, -1]])


def divergence(velocity, state):
    """Trace of each action sequence's Jacobian. The U-Net processes examples independently."""
    flat = velocity.flatten(1)
    trace = state.new_zeros(len(state))
    for i in range(flat.size(1)):
        grad, = torch.autograd.grad(flat[:, i].sum(), state, retain_graph=i + 1 < flat.size(1))
        trace += grad.flatten(1)[:, i]
    return trace


@torch.no_grad()
def sequence_nll(model, actions, cond, schedule, **model_kwargs):
    """Bits per dimension for each sequence, using a fixed network throughout the solve."""
    from torchdiffeq import odeint

    timestep, endpoints = schedule
    start, end = endpoints.tolist()
    dim = actions[0].numel()

    def dynamics(t, state):
        # Integrate from data to noise. The U-Net accepts fractional sinusoidal timesteps.
        a = start + (end - start) * t.double()
        u = timestep(a).to(actions.dtype).expand(len(actions))
        noise_var = torch.sigmoid(-a)
        with torch.enable_grad():
            z = state[0].detach().requires_grad_()
            eps = model(z, u, global_cond=cond, **model_kwargs)
            dz_da = 0.5 * (noise_var * z.double() - noise_var.sqrt() * eps.double())
            velocity = ((end - start) * dz_da).to(z.dtype)
            trace = divergence(velocity, z)
        return velocity.detach(), trace

    # At the first timestep the model describes a slightly smoothed action density.
    # Include the Jacobian of z = sqrt(alpha_bar_0) * x in the change of variables.
    log_scale = -0.5 * math.log1p(math.exp(-start))
    initial = (math.exp(log_scale) * actions, actions.new_zeros(len(actions)))
    # Stop on the last valid cosine timestep instead of interpolating across the endpoint.
    times = actions.new_tensor([0., 1.])
    path, log_det = odeint(dynamics, initial, times, method='dopri5', atol=1e-6, rtol=1e-6,
                           options={'step_t': times[1:]})
    # d log p / dt = -div(v), so the data log density adds the integrated divergence.
    log_normal = -0.5 * (path[-1].double().flatten(1).square().sum(1) + dim * math.log(2 * math.pi))
    return -(log_normal + log_det[-1] + dim * log_scale) / (dim * math.log(2))
