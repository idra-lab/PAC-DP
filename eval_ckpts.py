"""Evaluates the checkpoints of a training run: rollout success rate, held-out noise-prediction error and NLL estimate.

    python eval_ckpts.py -c <run_dir>/checkpoints [-o <out_dir>] [--override key=value ...] [--last_n N]
    python eval_ckpts.py -c ... --rollouts_only
    python eval_ckpts.py -c ... --val_only --nll_only

Writes <out_dir>/eval_log_<time>[_<tag>].json (default out_dir: <run_dir>/eval).
"""
# import torch before numpy, otherwise torch's CPU kernels can be much slower
import torch
from PAC_diffusion_policy.common.pytorch_util import import_cv2_without_dynamic_openmp
import_cv2_without_dynamic_openmp()
import copy
import json
import logging
import pathlib
import re
import time
from datetime import datetime

import click
import hydra
import numpy as np
from mujoco_py.builder import MujocoException
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from PAC_diffusion_policy.common.checkpoint_util import load_checkpoint_payload
from PAC_diffusion_policy.policy.base_pac_policy import score_suffix

OmegaConf.register_new_resolver("eval", eval, replace=True)

logger = logging.getLogger("eval_ckpts")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")


def step_of(path):
    return int(re.match(r"step=(\d+)", path.name).group(1))


def tag_of(overrides):
    """Short file-name tag for the overrides, e.g. eta-1.0_n_test-300."""
    parts = [f"{key.split('.')[-1]}-{value}" for key, _, value in (o.partition("=") for o in overrides)]
    return re.sub(r"[^A-Za-z0-9.+_-]", "-", "_".join(parts))[:120]


def evaluation_settings(cfg):
    plain = lambda node: OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else node
    t = cfg.training
    return {
        "policy": {k: plain(v) for k, v in cfg.policy.items() if k != "model"},
        "rollouts": plain(cfg.task.env_runner),
        "data": {k: plain(cfg.task.dataset.get(k)) for k in ("seed", "val_ratio", "max_train_episodes")},
        "training_seed": int(t.seed),
        "nll_method": t.get("nll_method", "bound"),
    }


@click.command()
@click.option("-c", "--ckpts_dir", required=True, type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("-o", "--output_dir", default=None, type=click.Path(path_type=pathlib.Path),
              help="Where to write the log (default: <run_dir>/eval)")
@click.option("-d", "--device", default="cuda:0")
@click.option("--override", multiple=True, help="Config overrides, e.g. task.env_runner.n_test=300")
@click.option("--last_n", type=int, default=None, help="Only the last N checkpoints")
@click.option("--rollouts_only", is_flag=True, help="Only the rollouts; several --*_only flags select several parts")
@click.option("--val_only", is_flag=True, help="Only the held-out NPE")
@click.option("--nll_only", is_flag=True,
              help="Only the NLL. Use --override training.nll_method=ode for probability-flow ODE NLL.")
def main(ckpts_dir, output_dir, device, override, last_n, rollouts_only, val_only, nll_only):
    selected = {"rollouts": rollouts_only, "val": val_only, "nll": nll_only}
    parts = {part for part, on in selected.items() if on} or set(selected)
    output_dir = output_dir or ckpts_dir.parent / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = tag_of(override)
    out_path = output_dir / f"eval_log_{datetime.now().strftime('%Y.%m.%d_%H.%M.%S')}{'_' + tag if tag else ''}.json"
    ckpts = {step_of(path): path for path in ckpts_dir.glob("step=*.ckpt")}
    steps = sorted(ckpts)[-last_n:] if last_n else sorted(ckpts)
    if not steps:
        logger.warning("No step=*.ckpt files in %s", ckpts_dir)
        return

    cfg = load_checkpoint_payload(ckpts[steps[-1]])["cfg"]
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(override)))
    workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(output_dir))
    device = torch.device(device)

    dataset = hydra.utils.instantiate(cfg.task.dataset)
    val_dataset = dataset.get_validation_dataset()
    has_val = len(val_dataset) > 0
    if not has_val and parts - {"rollouts"}:
        logger.warning("No validation set (task.dataset.val_ratio = 0): no NPE or NLL")
    # evaluate every checkpoint, whatever the training cadences
    run_cfg = copy.deepcopy(cfg)
    run_cfg.training.val_every = int("val" in parts and has_val)
    run_cfg.training.nll_every = int("nll" in parts and has_val)
    workspace.run_cfg, workspace.device = run_cfg, device
    workspace.val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)
    for policy in (workspace.model, workspace.ema_model):
        if policy is not None:
            policy.set_normalizer(dataset.get_normalizer())
            policy.to(device)
    workspace.setup_evaluation(dataset, val_dataset)

    make_runner = lambda: hydra.utils.instantiate(cfg.task.env_runner, output_dir=str(output_dir))
    env_runner = make_runner() if "rollouts" in parts else None
    computed = {"rollouts": env_runner is not None, "val": bool(run_cfg.training.val_every),
                "nll": bool(run_cfg.training.nll_every)}
    log = {"eval_config": {"overrides": list(override), "tag": tag,
                           "evaluated": sorted(p for p, on in computed.items() if on),
                           "evaluated_network": "ema_model" if cfg.training.use_ema else "model",
                           "checkpoints": steps,
                           "settings": evaluation_settings(cfg)}}
    success = {}    # rollout mode suffix -> {step: success rate}
    for step in steps:
        logger.info("Evaluating %s", ckpts[step].name)
        payload = load_checkpoint_payload(ckpts[step])
        workspace.load_training_state(payload, exclude_keys=["optimizer"] + (["model"] if cfg.training.use_ema else []))
        policy = workspace.eval_policy
        policy.to(device)
        policy.eval()
        entry = {}
        if env_runner is not None:
            for kwargs, suffix in workspace.eval_modes:
                start = time.perf_counter()
                try:
                    runner_log = env_runner.run(policy, **kwargs)
                    key = "test/mean_score" + score_suffix(policy, kwargs.get("stochastic", False))
                    rate = float(runner_log[key]) if key in runner_log else None
                    if rate is None:
                        logger.warning("The runner logged no %s", key)
                except MujocoException as e:
                    logger.warning("MuJoCo instability at step %d%s: %s", step, suffix, e)
                    rate, entry[f"error{suffix}"] = None, str(e)
                    try:
                        env_runner.env.close(terminate=True)
                    except Exception:
                        pass
                    env_runner = make_runner()
                entry[f"success_rate{suffix}"] = rate
                entry[f"eval_time_sec{suffix}"] = time.perf_counter() - start
                success.setdefault(suffix, {})[step] = rate
        workspace.evaluate(policy, step, entry)
        if workspace.is_pac:
            entry.update(policy.model.weight_snr())
        log[f"model_at_step_{step:06d}"] = entry
        del payload
        torch.cuda.empty_cache()

        save(out_path, log)

    for suffix, by_step in success.items():
        rates = [r for r in by_step.values() if r is not None]
        log["num_steps"] = list(by_step)
        log[f"mean_scores{suffix}"] = list(by_step.values())
        log[f"mean_success_rate{suffix}_last_{len(rates)}_checkpoints"] = float(np.mean(rates)) if rates else None
    # early stopping (DP-ES): best checkpoint by success rate and by held-out NPE
    for suffix, by_step in success.items():
        rated = {step: r for step, r in by_step.items() if r is not None}
        if rated:
            best = max(rated, key=rated.get)
            log[f"best_checkpoint_by_success_rate{suffix}"] = {"step": best, "success_rate": rated[best]}
    metric_keys = {key for name, entry in log.items() if name.startswith("model_at_step_") for key in entry}
    for key in sorted(metric_keys):
        if key.startswith("test_loss"):
            npe = {step: log[f"model_at_step_{step:06d}"][key] for step in steps
                   if key in log[f"model_at_step_{step:06d}"]}
            best = min(npe, key=npe.get)
            entry = log[f"model_at_step_{best:06d}"]
            log[f"best_checkpoint_by_{key}"] = {"step": best, key: npe[best],
                **{k: v for k, v in entry.items() if k.startswith("success_rate")}}
    save(out_path, log)
    logger.info("Log written to %s", out_path)


def save(path, log):
    with path.open("w") as f:
        json.dump(log, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
