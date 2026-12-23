"""Shared diffusion code of the low-dim U-Net policies (DP, BDP, PAC-DP).

`model_kwargs` are passed to the network (e.g. `stochastic` for the Bayesian U-Net).
"""
import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from einops import reduce

from PAC_diffusion_policy.common.pytorch_util import dict_apply
from PAC_diffusion_policy.model.common.normalizer import LinearNormalizer


class DiffusionUnetLowdimMixin:
    def __init__(self,
            model,
            noise_scheduler,
            horizon,
            obs_dim,
            action_dim,
            n_action_steps,
            n_obs_steps,
            num_inference_steps=None,
            oa_step_convention=False,
            **scheduler_step_kwargs):
        super().__init__()
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.oa_step_convention = oa_step_convention
        self.scheduler_step_kwargs = scheduler_step_kwargs
        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    # ========= observation conditioning ============
    def _action_start(self):
        """Index, in a predicted sequence, of the first action that is executed."""
        return self.n_obs_steps - 1 if self.oa_step_convention else self.n_obs_steps

    def _global_cond(self, nobs):
        """Flattened first n_obs_steps of the normalized observations nobs (B, T, Do)."""
        assert nobs.shape[-1] == self.obs_dim
        return nobs[:, :self.n_obs_steps].reshape(nobs.shape[0], -1)

    # ========= inference  ============
    def _conditional_sample(self, global_cond, model_kwargs):
        """Denoise an action sequence from Gaussian noise given the observation history."""
        scheduler = self.noise_scheduler
        trajectory = torch.randn(
            size=(global_cond.shape[0], self.horizon, self.action_dim),
            dtype=self.dtype,
            device=self.device)
        scheduler.set_timesteps(self.num_inference_steps)
        for t in scheduler.timesteps:
            model_output = self.model(trajectory, t, global_cond=global_cond, **model_kwargs)
            # x_t -> x_t-1
            trajectory = scheduler.step(model_output, t, trajectory, **self.scheduler_step_kwargs).prev_sample
        return trajectory

    def _predict_action(self, obs_dict, model_kwargs):
        assert 'obs' in obs_dict
        nobs = self.normalizer['obs'].normalize(obs_dict['obs'])
        naction_pred = self._conditional_sample(self._global_cond(nobs), model_kwargs)
        action_pred = self.normalizer['action'].unnormalize(naction_pred)
        start = self._action_start()
        return {
            'action': action_pred[:, start:start + self.n_action_steps],
            'action_pred': action_pred,
            'action_pred_normalized': naction_pred
        }

    def _prediction_target(self, trajectory, noise):
        """Use the same scheduler target for the training loss and NLL estimate."""
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            return noise
        if pred_type == 'sample':
            return trajectory
        raise ValueError(f"Unsupported prediction type {pred_type}")

    def _compute_loss(self, batch, model_kwargs):
        """Noise-prediction loss of a batch, with random noise and timesteps."""
        assert 'valid_mask' not in batch
        nbatch = self.normalizer.normalize(batch)
        global_cond = self._global_cond(nbatch['obs'])
        trajectory = nbatch['action']

        noise = torch.randn_like(trajectory)
        bsz = trajectory.shape[0]
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (bsz,),
            device=trajectory.device)

        # forward diffusion
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        pred = self.model(noisy_trajectory, timesteps, global_cond=global_cond, **model_kwargs)

        # Keep the original reduction order for reproducible float32 losses.
        target = self._prediction_target(trajectory, noise)
        loss = F.mse_loss(pred, target, reduction='none')
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        return loss.mean()

    # ========= NLL estimate (Kong et al., 2023) ============
    def dataset_info(self, dataloader):
        """Covariance eigenvalues of the normalized training actions (first batch of `dataloader`, which should hold
        the whole set), defining the reference Gaussian of the NLL estimate."""
        batch = next(iter(dataloader))
        x = self.normalizer['action'].normalize(batch['action']).to(self.device).flatten(start_dim=1)
        assert len(x) > x.shape[1], f"Need more samples ({len(x)}) than action dimensions ({x.shape[1]})"
        eigs = torch.linalg.svd(x - x.mean(dim=0), full_matrices=False)[1]
        self.log_eigs = 2 * torch.log(eigs) - math.log(len(x) - 1)

    def _logsnrs(self, npoints=100, clip=4.):
        """Log-SNRs (sorted) and importance weights: quantiles of a logistic distribution truncated at
        +-clip scales, located at -mean(log lambda) with scale sqrt(1 + 3/pi var(log lambda)). The quantiles
        are drawn with a fixed seed, so that every evaluation uses the same log-SNRs."""
        loc = -self.log_eigs.mean().item()
        scale = torch.sqrt(1 + 3. / math.pi * self.log_eigs.var()).item()
        loc, scale, clip = (torch.tensor(v, device=self.device) for v in (loc, scale, clip))
        generator = torch.Generator(device=self.device).manual_seed(500)
        ps = torch.rand(npoints, dtype=loc.dtype, device=self.device, generator=generator)
        ps = torch.sigmoid(-clip) + (torch.sigmoid(clip) - torch.sigmoid(-clip)) * ps
        logsnr = loc + scale * torch.logit(ps)
        weights = scale * torch.tanh(clip / 2) / (torch.sigmoid((logsnr - loc) / scale)
                                                  * torch.sigmoid(-(logsnr - loc) / scale))
        logsnr, order = logsnr.sort()
        return logsnr, weights[order]

    def _mse(self, naction, global_cond, logsnr, model_kwargs):
        """Squared noise-prediction errors (B, K), summed over the sequence, at the timesteps nearest to the K
        log-SNRs."""
        x = naction.to(self.device)
        B, K = x.shape[0], len(logsnr)
        alpha_bars = self.noise_scheduler.alphas_cumprod.to(self.device)
        t = (torch.sigmoid(logsnr)[:, None] - alpha_bars).abs().argmin(dim=1)
        t = t[None].expand(B, K).flatten()
        x = x[:, None].expand(B, K, *x.shape[1:])
        eps = torch.randn_like(x)
        z = self.noise_scheduler.add_noise(x.flatten(0, 1), eps.flatten(0, 1), t)
        cond = global_cond[:, None].expand(B, K, *global_cond.shape[1:]).flatten(0, 1)
        output = self.model(z, t, global_cond=cond, **model_kwargs)

        target = self._prediction_target(x, eps)
        return ((target.flatten(0, 1) - output) ** 2).flatten(start_dim=1).sum(dim=1).view(B, K)

    @torch.no_grad()
    def _nll_bound(self, batches, model_kwargs):
        """Reproduce the paper's estimate in bits per normalized action dimension.
        In nats, subtract mean_k 0.5 w_k max(0, mmse_G(a_k) - mse(a_t)) from the training
        Gaussian's entropy. The network uses the nearest scheduler level a_t, while G uses
        a_k. This mismatch can bias the estimate downward and invalidates the bound guarantee.
        """
        if self.noise_scheduler.config.prediction_type != 'epsilon':
            raise ValueError("The paper's NLL estimate requires epsilon prediction")
        if self.model.training:
            print("Warning - estimating test NLL but model is in train mode")
        self.log_eigs = self.log_eigs.to(self.device)
        logsnr, weights = self._logsnrs()
        mses = []
        for batch in batches:
            batch = dict_apply(batch, lambda x: x.to(self.device, non_blocking=True))
            nbatch = self.normalizer.normalize(batch)
            mses.append(self._mse(nbatch['action'], self._global_cond(nbatch['obs']), logsnr, model_kwargs))
        mses = torch.cat(mses, dim=0).mean(dim=0)
        mmse_g = torch.sigmoid(logsnr[None, :] + self.log_eigs[:, None]).sum(dim=0)
        d = self.log_eigs.numel()
        h_g = 0.5 * d * math.log(2 * math.pi * math.e) + 0.5 * self.log_eigs.sum().item()
        nll_nats = h_g - torch.mean(0.5 * weights * torch.clamp(mmse_g - mses, 0.))
        return nll_nats / (math.log(2) * d)

    @torch.no_grad()
    def ode_nll(self, batches, stochastic=False):
        """Mean conditional NLL under the probability-flow ODE, in bits per normalized action dimension."""
        from PAC_diffusion_policy.policy.ode_nll import cosine_schedule, sequence_nll

        if self.model.training:
            raise ValueError("Call eval() before computing the probability-flow ODE NLL")
        schedule = cosine_schedule(self.noise_scheduler)
        values = []
        # Disable TF32 rounding during integration and restore the caller's precision settings.
        cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
        previous = cudnn.allow_tf32, matmul.allow_tf32
        try:
            cudnn.allow_tf32 = matmul.allow_tf32 = False
            for batch in batches:
                batch = self.normalizer.normalize(dict_apply(batch, lambda x: x.to(self.device)))
                cond = self._global_cond(batch['obs'])
                # A stochastic solve follows one sampled network from data to noise.
                with self.model.one_weight_sample() if stochastic else nullcontext():
                    kwargs = {'stochastic': True} if stochastic else {}
                    values.append(sequence_nll(self.model, batch['action'], cond, schedule, **kwargs))
        finally:
            cudnn.allow_tf32, matmul.allow_tf32 = previous
        return torch.cat(values).mean().item()
