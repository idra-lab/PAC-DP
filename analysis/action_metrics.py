"""Generalization analysis for one checkpoint and seed (Table VI).

    python analysis/action_metrics.py <run_dir> [--step S] [--out file.json]
"""
import json
import os
import pathlib
import re
import sys
from datetime import datetime

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from PAC_diffusion_policy.common.pytorch_util import dict_apply, import_cv2_without_dynamic_openmp
import_cv2_without_dynamic_openmp()

import click
import hydra
import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, default_collate

from PAC_diffusion_policy.common.checkpoint_util import load_checkpoint_payload
from PAC_diffusion_policy.common.action_metrics_util import (
    best_of_k, energy_score, near_copy_fraction, nearest_episodes, vendi_score)

OmegaConf.register_new_resolver("eval", eval, replace=True)

N_OBSERVATIONS = 1000
CHUNKS_PER_OBSERVATION = 32
DDIM_ETA = 1.0


def npe(workspace, dataset, batch_size):
    """Average noise-prediction error over all windows, including the final partial batch."""
    total = 0.0
    for batch in DataLoader(dataset, batch_size=batch_size):
        batch = dict_apply(batch, lambda x: x.to(workspace.device))
        total += float(workspace.eval_policy.compute_loss(batch)) * len(batch["action"])
    return total / len(dataset)


def generate(policy, obs, batch_size):
    """Draw one normalized action chunk per observation using posterior means for Bayesian policies."""
    chunks = [policy.predict_action({"obs": batch})["action_pred_normalized"]
              for batch in obs.split(batch_size)]
    return torch.cat(chunks).double().flatten(1)


@torch.no_grad()
def evaluate_run(run_dir, step, device):
    checkpoints = {}
    for path in (run_dir / "checkpoints").glob("step=*.ckpt"):
        match = re.match(r"step=(\d+)", path.name)
        if match:
            checkpoints[int(match[1])] = path
    if not checkpoints:
        raise click.ClickException(f"{run_dir}: no step=*.ckpt files")
    if step is None:
        step = max(checkpoints)
    if step not in checkpoints:
        raise click.ClickException(f"{run_dir}: no checkpoint at step {step}")

    payload = load_checkpoint_payload(checkpoints[step], map_location="cpu")
    cfg = payload["cfg"]
    cfg.policy.eta = DDIM_ETA
    train = hydra.utils.instantiate(cfg.task.dataset)
    heldout = train.get_validation_dataset()
    if len(heldout) < N_OBSERVATIONS:
        raise click.ClickException(f"Table VI requires {N_OBSERVATIONS} held-out windows, found {len(heldout)}")

    workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(run_dir))
    workspace.device = device
    policy = workspace.eval_policy
    network = "ema_model" if cfg.training.use_ema else "model"
    policy.set_normalizer(train.get_normalizer())
    policy.load_state_dict(payload["state_dicts"][network])
    del payload
    policy.to(device).eval()
    batch_size = int(cfg.val_dataloader.batch_size)
    train_npe = npe(workspace, train, batch_size)
    heldout_npe = npe(workspace, heldout, batch_size)

    # Windows from the same training demonstration count as one neighbour.
    ends = np.asarray(train.replay_buffer.episode_ends[:])
    episodes = np.searchsorted(ends, train.sampler.indices[:, 0], side="right")
    episode_ids, episode_index = np.unique(episodes, return_inverse=True)
    actions = torch.cat([batch["action"] for batch in DataLoader(train, batch_size=batch_size)])
    normalizer = policy.normalizer["action"]
    ref = normalizer.normalize(actions.to(device)).double().flatten(1)

    indices = np.linspace(0, len(heldout) - 1, N_OBSERVATIONS).round().astype(int)
    query = default_collate([heldout[int(i)] for i in indices])
    obs = query["obs"][:, :cfg.n_obs_steps].to(device)
    truth = normalizer.normalize(query["action"].to(device)).double().flatten(1)
    t1, t2 = nearest_episodes(truth, ref, episode_index, len(episode_ids))
    bandwidth = float(t1.median())

    # Near-copies use an independent draw before the 32 draws for the other scores.
    single = generate(policy, obs, batch_size)
    chunks = torch.stack([generate(policy, obs, batch_size) for _ in range(CHUNKS_PER_OBSERVATION)], dim=1)
    d1, d2 = nearest_episodes(single, ref, episode_index, len(episode_ids))
    metrics = {
        "heldout_over_train_npe": heldout_npe / train_npe,
        "near_copy_fraction": near_copy_fraction(d1, d2),
        "vendi_h1": {"mean": float(np.mean([vendi_score(x, bandwidth) for x in chunks]))},
        "best_of_k": {"mean": float(np.mean([best_of_k(x, y) for x, y in zip(chunks, truth)]))},
        "energy_score": {"mean": float(np.mean([energy_score(x, y) for x, y in zip(chunks, truth)]))},
    }
    mode = "deterministic" if workspace.is_pac else "dp"
    return {
        "run": str(run_dir), "step": step, "seed": int(cfg.training.seed),
        "evaluated_network": network,
        "settings": {"n_obs": len(obs), "k": CHUNKS_PER_OBSERVATION, "eta": DDIM_ETA},
        "bandwidth": bandwidth,
        "truth": {"near_copy_fraction": near_copy_fraction(t1, t2)},
        "modes": {mode: metrics},
    }


@click.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path))
@click.option("--step", type=int, help="Checkpoint step (defaults to the last checkpoint)")
@click.option("--out", type=click.Path(dir_okay=False, path_type=pathlib.Path))
@click.option("-d", "--device", default="cuda:0")
def main(run_dir, step, out, device):
    result = evaluate_run(run_dir.resolve(), step, torch.device(device))
    out = out or run_dir / "eval" / f"action_metrics_{datetime.now():%Y.%m.%d_%H.%M.%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    click.echo(f"Step {result['step']} written to {out}")


if __name__ == "__main__":
    main()
