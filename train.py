"""
Train PAC-DP or a baseline on a simulation task.

python train.py --config-name=pac/train_pac_diffusion_unet_ddim_lowdim_workspace task=lift_lowdim_abs  # PAC-DP
python train.py --config-name=train_diffusion_unet_ddim_lowdim_workspace task=lift_lowdim_abs          # DP
"""

import sys
# import torch before numpy, otherwise torch's CPU kernels can be much slower
from PAC_diffusion_policy.common.pytorch_util import import_cv2_without_dynamic_openmp
import_cv2_without_dynamic_openmp()
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import hydra
from omegaconf import OmegaConf, DictConfig
from PAC_diffusion_policy.workspace.base_workspace import BaseWorkspace

# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)

@hydra.main(
    version_base=None,
    config_path='PAC_diffusion_policy/config'
)
def main(cfg: DictConfig):
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)

    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
