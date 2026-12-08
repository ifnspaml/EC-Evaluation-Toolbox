'''
Starts the training and/or validation process of pytorch lightning. Arguments are given via Hydra.
https://hydra.cc/docs/tutorials/intro/
'''

import os
import glob

from pytorch_lightning import seed_everything, loggers

import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf

from speechlightning.utils.path_utils import register_resolvers

register_resolvers()  # before Hydra composes the config (paths.root_dir)


def slurm_job_id():
    """SLURM job id ('<job>_<task>' for array jobs), None outside SLURM."""
    array_job_id = os.getenv("SLURM_ARRAY_JOB_ID")
    if array_job_id is not None:
        return f"{array_job_id}_{os.getenv('SLURM_ARRAY_TASK_ID')}"
    return os.getenv("SLURM_JOB_ID")


def find_last_checkpoint(trainer):
    """Most recent 'last*.ckpt' in the directory of the trainer's checkpoint callback, None if there is none."""
    ckpt_callback = trainer.checkpoint_callback
    if ckpt_callback is None or ckpt_callback.dirpath is None:
        return None
    ckpts = glob.glob(os.path.join(ckpt_callback.dirpath, ckpt_callback.CHECKPOINT_NAME_LAST + '*' + ckpt_callback.FILE_EXTENSION))
    return max(ckpts, key=os.path.getmtime) if ckpts else None


@hydra.main(version_base=None, config_path="./../config", config_name="config")
def runner(cfg):

    # set seed
    seed_everything(cfg.seed_everything, workers=True)

    callbacks = list(instantiate(cfg.callbacks).values()) if cfg.get('callbacks') else None

    # in SLURM jobs, name the TensorBoard version after the job id (unless a logger is configured)
    trainer_kwargs = {}
    job_id = slurm_job_id()
    if job_id is not None and cfg.trainer.get('logger') is None:
        trainer_kwargs['logger'] = loggers.TensorBoardLogger(save_dir=cfg.trainer.default_root_dir, version=job_id)

    trainer = instantiate(cfg.trainer, callbacks=callbacks, **trainer_kwargs)
    data_module = instantiate(cfg.data)
    model = instantiate(cfg.model)

    ckpt_path = cfg.ckpt_path

    # start training/validation/test
    if cfg.trainer_mode in ["fit", "train"]:

        # resolved config of this run (the overrides are also stored by Hydra in hydra_logs/.../.hydra/)
        os.makedirs(cfg.trainer.default_root_dir, exist_ok=True)
        OmegaConf.save(cfg, os.path.join(cfg.trainer.default_root_dir, 'config.yaml'), resolve=True)

        # continue an interrupted run from its last checkpoint, unless a checkpoint is given explicitly
        if ckpt_path is None and cfg.get('auto_resume', True):
            ckpt_path = find_last_checkpoint(trainer)
            if ckpt_path is not None:
                print(f'Resuming training from {ckpt_path} (set auto_resume=false to start from scratch).')

        trainer.fit(model, data_module, ckpt_path=ckpt_path)

    elif cfg.trainer_mode == "validate":
        trainer.validate(model, data_module, ckpt_path=ckpt_path)
    elif cfg.trainer_mode == "test":
        trainer.test(model, data_module, ckpt_path=ckpt_path)
    else:
        raise ValueError(f"{cfg.trainer_mode} is not a valid option for trainer_mode (fit, validate, test).")


if __name__ == "__main__":
    runner()
