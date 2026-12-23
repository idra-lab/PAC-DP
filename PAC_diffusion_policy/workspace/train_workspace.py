"""Training workspace for PAC-DP and the DP and BDP baselines.

A PAC policy is trained on the objective of Eq. (9) and evaluated with the posterior mean (_deterministic) and with
sampled weights (_stochastic).
"""
import copy
import json
import math
import os
import pathlib
import random

import hydra
import numpy as np
import torch
import tqdm
import wandb
from mujoco_py.builder import MujocoException
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from PAC_diffusion_policy.common.checkpoint_util import TopKCheckpointManager, load_checkpoint_payload
from PAC_diffusion_policy.common.json_logger import JsonLogger
from PAC_diffusion_policy.common.pytorch_util import dict_apply, optimizer_to, weight_decay_param_groups
from PAC_diffusion_policy.dataset.base_dataset import BaseLowdimDataset
from PAC_diffusion_policy.env_runner.base_lowdim_runner import BaseLowdimRunner
from PAC_diffusion_policy.model.common.lr_scheduler import get_scheduler
from PAC_diffusion_policy.policy.base_pac_policy import BasePacPolicy
from PAC_diffusion_policy.workspace.base_workspace import BaseWorkspace

OmegaConf.register_new_resolver("eval", eval, replace=True)

# evaluation cadences of training.*
EVERY_KEYS = ('rollout_every', 'checkpoint_every', 'val_every', 'nll_every')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_floats(values):
    return {k: v.item() if torch.is_tensor(v) else float(v) for k, v in values.items()}


class TrainWorkspace(BaseWorkspace):
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)
        self.device = torch.device(cfg.training.device)
        seed_all(cfg.training.seed)
        self.model = hydra.utils.instantiate(cfg.policy)
        self.ema_model = None
        if cfg.training.use_ema:
            # requires_grad off as in eval_ckpts.py, so that both run the same kernels
            self.ema_model = copy.deepcopy(self.model).requires_grad_(False)
        self.optimizer = self.build_optimizer()
        self.global_step = 0
        self.epoch = 0

    def setup_validation(self, dataset):
        """Prepare evaluation using the training dataset."""

    def validate(self, policy, step, log):
        """Adds the validation metrics due at `step` to `log`."""

    def build_optimizer(self):
        """Optimizer of cfg.optimizer, with weight decay on the parameters selected by training.weight_decay_on."""
        groups = weight_decay_param_groups(self.model, self.cfg.training.get('weight_decay_on', 'all'))
        kwargs = OmegaConf.to_container(self.cfg.optimizer, resolve=True)
        return hydra.utils.get_class(kwargs.pop('_target_'))(groups, **kwargs)

    def train_step(self, batch):
        loss, log = self.objective(batch)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return log

    # ========= shared ============
    @property
    def is_pac(self):
        return isinstance(self.model, BasePacPolicy)

    @property
    def eval_modes(self):
        """(policy kwargs, log-key suffix) of each evaluation mode."""
        if self.is_pac:
            return [({'stochastic': False}, '_deterministic'), ({'stochastic': True}, '_stochastic')]
        return [({}, '')]

    @property
    def loss_key(self):
        return 'train_loss (pac_bayes bound)' if self.is_pac else 'train_loss'

    @property
    def eval_policy(self):
        return self.ema_model if self.cfg.training.use_ema else self.model

    def every(self, key):
        """Cadence training.<key> (0 if missing or disabled)."""
        return int(float(self.run_cfg.training.get(key, 0) or 0))

    def due(self, key, step):
        every = self.every(key)
        return every > 0 and (step % every == 0 or step == 1)

    def setup_evaluation(self, dataset, val_dataset):
        self.has_val = len(val_dataset) > 0
        if self.has_val:
            self.setup_validation(dataset)

    def evaluate(self, policy, step, log):
        if not self.has_val or not (self.due('val_every', step) or self.due('nll_every', step)):
            return
        # Repeat held-out measurements without resetting the training RNG.
        devices = [self.device] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(self.cfg.training.seed)
            if self.device.type == 'cuda':
                with torch.cuda.device(self.device):
                    torch.cuda.manual_seed(self.cfg.training.seed)
            self.validate(policy, step, log)

    def val_batches(self, desc):
        """Validation batches on the device, at most training.max_val_steps."""
        max_val_steps = self.run_cfg.training.max_val_steps
        with tqdm.tqdm(self.val_dataloader, desc=desc, leave=False,
                mininterval=self.run_cfg.training.tqdm_interval_sec) as batches:
            for i, batch in enumerate(batches):
                yield dict_apply(batch, lambda x: x.to(self.device, non_blocking=True))
                if max_val_steps is not None and i >= max_val_steps - 1:
                    break

    def objective(self, batch):
        """Training objective on a batch: pac_bound for a PAC policy, the policy's loss otherwise.
        Returns the loss and the scalars to log."""
        t = self.run_cfg.training
        if not self.is_pac:
            loss = self.model.compute_loss(batch)
            return loss, {self.loss_key: loss.detach()}
        loss_emp = self.model.compute_loss(batch, stochastic=t.stochastic)
        loss, kl = self.model.pac_bound(loss_emp, self.n_bound, delta=t.delta, kl_penalty=t.kl_penalty)
        log = {self.loss_key: loss.detach(), 'emp_risk_train': loss_emp.detach(), 'kl_train': kl.detach()}
        return loss, log

    def run(self):
        # self.cfg is saved in checkpoints unchanged; run_cfg holds the debug overrides
        self.run_cfg = cfg = copy.deepcopy(self.cfg)
        t = cfg.training
        if t.debug:
            t.num_updates, t.max_train_steps, t.max_val_steps = 1000, 100, 100
            for key in EVERY_KEYS:
                if key in t:
                    t[key] = 100
        for key in ('num_updates', 'lr_warmup_steps') + EVERY_KEYS:
            if key in t:
                t[key] = int(float(t[key]))
        if t.get('stop_at') is not None:
            t.stop_at = int(float(t.stop_at))
        self.env_runner = None
        try:
            self._train(cfg)
        finally:
            try:
                self.wait_for_checkpoint()
            finally:
                if self.env_runner is not None:
                    self.env_runner.env.close()

    def _prepare_run_dir(self):
        """Refuses to start at step 0 in a directory holding another run; on resume from step N, truncates
        logs.json.txt to step N."""
        log_path = pathlib.Path(self.output_dir) / 'logs.json.txt'
        has_log = log_path.is_file() and log_path.stat().st_size > 0
        if self.global_step == 0:
            ckpt_dir = pathlib.Path(self.output_dir) / 'checkpoints'
            has_ckpts = ckpt_dir.is_dir() and any(ckpt_dir.glob('*.ckpt'))
            if has_ckpts or has_log:
                raise FileExistsError(f"{self.output_dir} already contains a run (use training.resume=True)")
        if has_log:
            lines = log_path.read_text().splitlines(keepends=True)
            def step_of(line):
                if not line.endswith('\n'):
                    return math.inf
                try:
                    return json.loads(line).get('global_step', 0)
                except ValueError:
                    return math.inf  # incomplete last line
            kept = [line for line in lines if step_of(line) <= self.global_step]
            if len(kept) < len(lines):
                log_path.write_text(''.join(kept))
                print(f"Removed {len(lines) - len(kept)} log entries after step {self.global_step}")

    def _train(self, cfg):
        t = cfg.training
        device = self.device

        if t.resume:
            path = pathlib.Path(t.desired_ckpt_path or self.get_checkpoint_path())
            if not path.is_file():
                raise FileNotFoundError(f"Cannot resume without a checkpoint at {path}")
            print("Resuming from checkpoint:", path)
            self.load_training_state(load_checkpoint_payload(path))
        self._prepare_run_dir()

        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseLowdimDataset)
        normalizer = dataset.get_normalizer()
        for policy in (self.model, self.ema_model):
            if policy is not None:
                policy.set_normalizer(normalizer)
                policy.to(device)
        optimizer_to(self.optimizer, device)

        self.n_bound = len(dataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)

        # needed by the scheduler when resuming without a saved optimizer state
        for group in self.optimizer.param_groups:
            group.setdefault('initial_lr', group['lr'])
        lr_scheduler = get_scheduler(t.lr_scheduler, optimizer=self.optimizer, num_warmup_steps=t.lr_warmup_steps,
            num_training_steps=t.num_updates, last_epoch=self.global_step - 1)

        ema = None
        if t.use_ema:
            ema = hydra.utils.instantiate(cfg.ema, model=self.ema_model)
            ema.optimization_step = self.global_step

        val_dataset = dataset.get_validation_dataset()
        self.val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)
        print(f"training set: {len(dataset)} samples, validation set: {len(val_dataset)}")
        if t.rollout_every > 0:
            self.env_runner = self._make_env_runner(cfg)
        wandb_run = wandb.init(dir=str(self.output_dir), config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging)
        wandb.config.update({"output_dir": self.output_dir}, allow_val_change=True)
        last_n = TopKCheckpointManager(save_dir=os.path.join(self.output_dir, 'checkpoints'), mode='max',
            **cfg.checkpoint_last_N.topk)
        self.setup_evaluation(dataset, val_dataset)

        # stop_at ends training early, keeping the lr schedule of num_updates
        last_step = min(t.num_updates, t.get('stop_at') or t.num_updates)
        with JsonLogger(os.path.join(self.output_dir, 'logs.json.txt')) as json_logger:
            while self.global_step < last_step:
                with tqdm.tqdm(train_dataloader, desc=f"Training step {self.global_step}", leave=False,
                        mininterval=t.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        log = self.train_step(batch)
                        lr_scheduler.step()
                        if ema is not None:
                            ema.step(self.model)
                        self.global_step += 1
                        step = self.global_step
                        lr = lr_scheduler.get_last_lr()[0]
                        step_log = {**to_floats(log),
                                    'global_step': step, 'lr': lr, 'epoch': self.epoch}

                        checkpoint_due = t.checkpoint_every > 0 and step % t.checkpoint_every == 0
                        tepoch.set_postfix(loss=step_log[self.loss_key], refresh=False)
                        self._evaluate(step, step_log)
                        if checkpoint_due:
                            if cfg.checkpoint_last_N.save_last_ckpt:
                                self.save_checkpoint()
                            # Finish the previous write before rotating retained checkpoints.
                            self.wait_for_checkpoint()
                            path = last_n.get_ckpt_path(step_log)
                            if path is not None:
                                # top-k checkpoints are saved without the optimizer state
                                self.save_checkpoint(path=path,
                                    exclude_keys=tuple(self.exclude_keys) + ('optimizer',))
                        wandb_run.log(step_log, step=step)
                        json_logger.log(step_log)

                        if t.max_train_steps is not None and batch_idx >= t.max_train_steps - 1:
                            break
                        if self.global_step >= last_step:
                            break
                self.epoch += 1
        self.wait_for_checkpoint()
        wandb_run.finish()

    def _evaluate(self, step, log):
        policy = self.eval_policy
        policy.eval()
        if self.env_runner is not None and step % self.every('rollout_every') == 0:
            self._rollouts(policy, step, log)
        if self.is_pac and self.due('val_every', step):
            log.update(policy.model.weight_snr())
        self.evaluate(policy, step, log)
        policy.train()

    def load_training_state(self, payload, exclude_keys=()):
        """Loads a checkpoint payload, keeping this run's output folder."""
        exclude_keys = list(exclude_keys)
        if self.ema_model is None:
            exclude_keys.append('ema_model')
        elif 'ema_model' not in payload['state_dicts']:
            raise ValueError("use_ema is True but the checkpoint has no ema_model")
        if 'optimizer' not in payload['state_dicts']:
            print("No optimizer state in checkpoint, starting a new optimizer")
        output_dir = self._output_dir
        self.load_payload(payload, exclude_keys=exclude_keys)
        self._output_dir = output_dir

    def _make_env_runner(self, cfg):
        try:
            env_runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=self.output_dir)
            assert isinstance(env_runner, BaseLowdimRunner)
            return env_runner
        except Exception as e:
            print(f"Warning: env_runner instantiation failed ({e}). Rollouts will be skipped.")
            return None

    def _rollouts(self, policy, step, log):
        for kwargs, suffix in self.eval_modes:
            try:
                log.update(self.env_runner.run(policy, **kwargs))
            except MujocoException as e:
                print(f"Warning: MuJoCo instability during rollout{suffix} at step {step} ({e}).")
                log[f'rollout_mujoco_error{suffix}'] = str(e)
                log[f'rollout_failed{suffix}'] = 1
                try:
                    self.env_runner.env.close(terminate=True)
                except Exception:
                    pass
                self.env_runner = self._make_env_runner(self.cfg)
                if self.env_runner is None:
                    break
