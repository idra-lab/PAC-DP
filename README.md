# PAC-DP: PAC-Bayesian Diffusion Policy Learning

[Paper](https://ieeexplore.ieee.org/abstract/document/11839626) · [Project page](https://mohammadyg.github.io/PAC-DP) · [Video](https://youtu.be/0DElB7hlshk)

Mohammad Hasan Yeganegi, Dian Yu, Andrea Del Prete, Majid Khadiv, Matteo Saveriano.
IEEE Robotics and Automation Letters (RA-L), 2026.

PAC-DP models the noise-prediction network of a Diffusion Policy as a Bayesian neural network with a Gaussian posterior
$Q$ over its weights, and trains it with an objective that follows the form of a PAC-Bayes generalization bound: the
standard denoising loss plus a Kullback–Leibler divergence regularizer between $Q$ and a fixed prior $P$ (Eq. 9 of the
paper),

$$\mathcal{L}_{\mathrm{PAC\text{-}DP}} = \hat R(Q) + \sqrt{\frac{2\hat R(Q)\left(\lambda D_{\mathrm{KL}}(Q\|P) + \ln\frac{2\sqrt N}{\delta}\right)}{N}} + \frac{2\left(\lambda D_{\mathrm{KL}}(Q\|P) + \ln\frac{2\sqrt N}{\delta}\right)}{N}.$$

The [`PAC_diffusion_policy`](PAC_diffusion_policy/) package implements PAC-DP and the paper’s baselines
for PushT and five Robomimic tasks (Lift, Can, Square, Transport and ToolHang) using state observations.
The baselines include Diffusion Policy (DP), the Bayesian network trained on the denoising loss alone (BDP),
and DP with dropout (DP-D), weight decay (DP-WD) or early stopping (DP-ES).

The code is adapted from the original [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) repository
(Chi et al.), and the Bayesian layers and PAC-Bayes training from [PBB](https://github.com/mperezortiz/PBB)
(Pérez-Ortiz et al., "Tighter risk certificates for neural networks", JMLR 2021).

## Installation

Tested on Ubuntu 24.04 with Miniforge, an NVIDIA GPU and the CUDA toolkit installed.

```console
sudo apt install -y build-essential git libosmesa6-dev libgl1 libglfw3 patchelf
conda env create -f conda_environment.yaml
conda activate pac_dp
MAX_JOBS=3 pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@stable"
```

The environment includes MuJoCo 2.1 through `free-mujoco-py`. Training logs to
[Weights & Biases](https://wandb.ai) (`wandb login`, or `logging.mode=offline`) and to `<run>/logs.json.txt`.

## Data

Download the simulation datasets as described in the
[Diffusion Policy repository](https://github.com/real-stanford/diffusion_policy) and place them under `data/` in the
same layout: the configs read `data/pusht/pusht_cchi_v7_replay.zarr` and
`data/robomimic/datasets/<task>/ph/low_dim_abs.hdf5`.

## Training

Everything runs on a single GPU. One run trains one method with one seed:

```console
PAC=pac/train_pac_diffusion_unet_ddim_lowdim_workspace
DP=train_diffusion_unet_ddim_lowdim_workspace

python train.py --config-name=$PAC task=pusht_lowdim training.seed=100 training.num_updates=1e6 training.kl_penalty=1e-4  # PAC-DP
python train.py --config-name=$PAC task=pusht_lowdim training.seed=100 training.num_updates=1e6 training.kl_penalty=0     # BDP
python train.py --config-name=$DP  task=pusht_lowdim training.seed=100 training.num_updates=1e6                           # DP
```

The experiments with a validation set use `task.dataset.val_ratio=0.3`. PushT has 206 demonstrations.
The original runs used 144 for training and 62 for validation, although the paper lists 140 and 60.
Robomimic uses 140 for training and 60 for validation. Each training seed determines its own split.
For experiments without validation, set `task.dataset.val_ratio=0` and choose the training set size with
`task.dataset.max_train_episodes`.

The default prior scale is $\rho_0=-4.5$. Checkpoints are saved every 5,000 steps. Evaluation uses the
exponential moving average of the weights and 10 DDIM steps with `policy.eta=1.0`.
The number of gradient steps and $\lambda$ depend on the task (Sec. IV).

Run folders default to `data/outputs/<date>/<time>_<name>_<task>`, where `<name>` is `PAC-DP`, `BDP` or `DP`.
Use `hydra.run.dir=<run>` to choose a folder and `training.resume=True` to continue a run.
Use `training.device=cuda:1` to pick another GPU and `logging.mode=offline` to train without a W&B account.

The PAC-DP config is the DP config plus [`config/pac/pac.yaml`](PAC_diffusion_policy/config/pac/pac.yaml). The Bayesian
layers are in [`bayes_conv1d_components.py`](PAC_diffusion_policy/model/diffusion/bayes_conv1d_components.py) and
[`bayes_unet1d.py`](PAC_diffusion_policy/model/diffusion/bayes_unet1d.py), and the objective in
[`base_pac_policy.py`](PAC_diffusion_policy/policy/base_pac_policy.py).

## Evaluation

```console
python eval_ckpts.py -c <run>/checkpoints                 # SR, NPE and the paper's NLL bound for each checkpoint
python analysis/action_metrics.py <run>                   # generalization analysis (Table VI)
```

`eval_ckpts.py` writes `<run>/eval/eval_log_<time>.json`. By default, it reports success rate over
1,000 episodes, held-out noise-prediction error (`test_loss`) and the metric reported in the paper as
the NLL bound (`test_nll_bpd`).
For BDP and PAC-DP it evaluates both mean inference (`_deterministic`) and stochastic inference
(`_stochastic`). It also reports mean SR across the evaluated checkpoints and the best checkpoint by SR
and by held-out NPE (used for DP-ES).

## New Options

The paper uses the **NLL bound** (`training.nll_method=bound`) and **one weight sample per minibatch**
(`policy.model.weight_sampling=batch`) for Bayesian training. These remain the defaults. We added the following
two options.

### Flipout

To train PAC-DP or BDP with [Flipout](PAC_diffusion_policy/model/diffusion/bayes_conv1d_components.py) (Wen et al., 2018), add
`policy.model.weight_sampling=flipout` to the training command. Each Bayesian layer uses weights $W_n$ and bias $b_n$
for the $n$-th example in a minibatch.

$$W_n = \mu + (\sigma \odot \epsilon) \odot (r_n s_n^\top), \qquad b_n = \mu_b + r_n \odot (\sigma_b \odot \epsilon_b).$$

Here $\mu$ and $\sigma$ are the posterior mean and standard deviation. The minibatch shares Gaussian noise
$\epsilon, \epsilon_b \sim \mathcal{N}(0,I)$. Each example draws independent random $\pm 1$ vectors
$r_n$ and $s_n$ for the output and input channels. The signs stay fixed along the action sequence, so each
example uses one set of weights drawn from $Q$. This reduces gradient variance while leaving the KL term
unchanged. In experiments, we observed that Flipout can improve rollout success rates.

### Probability-Flow ODE NLL

We evaluate the conditional likelihood of a normalized action sequence $x$ given observations $o$
using the [probability-flow ODE](PAC_diffusion_policy/policy/ode_nll.py) with exact divergence computation
(Song et al., 2021).
Rollouts use a separate 10-step DDIM sampler.

For cumulative signal power $\bar\alpha$, let $a = \ln(\bar\alpha/(1-\bar\alpha))$ be the log signal-to-noise ratio.
The cosine schedule maps $a$ to a fractional timestep $u(a)$. The noise predictor defines the velocity

$$\frac{dz}{da} = v_\theta(z,a,o) = \frac{1}{2}\left(s^2 z - s\,\epsilon_\theta(z,u(a),o)\right), \qquad s^2 = \frac{1}{1+e^a}.$$

Let $a_i$ and $z_i$ denote the log signal-to-noise ratio and state at step $i$. We start at
$z_0 = \sqrt{\bar\alpha_0}\,x$ and integrate toward noise, so $a$ decreases. We stop at step 98 of the
100-step schedule because the scheduler caps the variance increment at step 99, where the schedule
departs from the cosine curve.
With a standard Gaussian density $\phi$ at step 98, the change of variables gives

$$\ln p_\theta(x\mid o) = \ln\phi(z_{98}) + \int_{a_0}^{a_{98}}\nabla_z\cdot v_\theta(z(a),a,o)\,da + \frac{d}{2}\ln\bar\alpha_0.$$

Here $d$ counts all scalar entries in the action sequence. The last term accounts for the initial rescaling.
We integrate the ODE numerically and report the mean of
$-\ln p_\theta(x\mid o)/(d\ln 2)$ over validation sequences. In stochastic mode, we hold one weight sample
fixed throughout each batch's solve and average the resulting NLLs. This estimates the expected NLL over
posterior weight draws, which generally differs from the NLL of the posterior predictive mixture.

To evaluate the last checkpoint on held-out data, run

```console
python eval_ckpts.py -c <run>/checkpoints --last_n 1 --nll_only --override training.nll_method=ode
```

For validation during training, add `training.nll_method=ode` to the training command. Both commands log
`test_ode_nll_bpd` in bits per normalized action dimension, with the usual mode suffixes for BDP and PAC-DP.

## Tests

Run the scripts from the repository root. The PushT split check and the Lift integration test skip
automatically if their datasets are missing. Both the Lift integration test and the weight decay test
require MuJoCo because they use the training workspace.

```console
for t in tests/test_*.py; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$t" || exit 1
done
```

## Citation

```bibtex
@article{yeganegi2026pacdp,
  title   = {{PAC-DP}: {PAC}-{B}ayesian Diffusion Policy Learning},
  author  = {Yeganegi, Mohammad Hasan and Yu, Dian and Del Prete, Andrea and Khadiv, Majid and Saveriano, Matteo},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026},
  pages   = {1--8},
  doi     = {10.1109/LRA.2026.3761597},
  url     = {https://ieeexplore.ieee.org/abstract/document/11839626}
}
```

## Acknowledgments

Funded by the European Union project INVERSE (Grant Agreement no. 101136067).
