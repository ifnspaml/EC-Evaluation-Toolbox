import re
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import get_object, instantiate
from omegaconf import open_dict

from speechlightning.utils.path_utils import get_resources, get_root, register_resolvers

CONFIG_DIR = get_root() / "config"
MODEL_CONFIGS = sorted(p.stem for p in (CONFIG_DIR / "model").glob("*.yaml"))
DATA_CONFIGS = sorted(p.stem for p in (CONFIG_DIR / "data").glob("*.yaml"))
EXPERIMENTS = sorted(p.stem for p in (CONFIG_DIR / "experiment").glob("*.yaml"))
W2V2_WEIGHTS = get_root() / "speechlightning/models/other_models/wav2vec2/pytorch_model.bin"
MINIMAL_DATASET = get_resources() / "test_resources/AEC_dataset_minimal_version"


def compose_config(output_dir, overrides=(), data_dir=None, datasets=("AEC_dataset_minimal_version",) * 2, without_pretrained=False):
    """Compose the Hydra config as hydra_runner.py does, by default on the bundled minimal AEC dataset."""
    register_resolvers()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose("config", overrides=[
            *(["run_name=test"] if not any(o.startswith(("run_name=", "+experiment=")) for o in overrides) else []),
            f"paths.output_dir={output_dir}",
            f"paths.cache_dir={output_dir}/cache",
            f"paths.data_dir={data_dir or MINIMAL_DATASET.parent}",
            f"model.framework_config.dataset={datasets[0]}",
            f"++model.framework_config.dataset2={datasets[1]}",  # 2nd dataset of the mixed data configs
            "++model.framework_config.audio_dir2=${paths.data_dir}/${model.framework_config.dataset2}",
            *overrides,
        ])
    with open_dict(cfg):
        # the LPS metric needs the wav2vec2 weights downloaded by install.py
        if not W2V2_WEIGHTS.is_file():
            cfg.model.metrics.pop("LPS", None)
            if cfg.model.metric_list.test:
                cfg.model.metric_list.test.pop("LPS", None)
        # weights of preceding experiments do not exist when only instantiating
        if without_pretrained:
            for module in cfg.model.net_modules.values():
                module.pop("pretrained_weights", None)
    return cfg


def make_mixed_dataset(root: Path):
    """Two-dataset layout of config/data/train_data_mixed*.yaml, built from the minimal AEC dataset."""
    shutil.copytree(MINIMAL_DATASET, root / "ds2")
    for split in ["train", "eval"]:
        for folder in ["nearend_speech", "farend_speech", "echo", "nearend_noise"]:
            shutil.copytree(MINIMAL_DATASET / split / folder, root / "ds1" / split / folder)
        shutil.copytree(MINIMAL_DATASET / split / "echo", root / "ds1" / split / "echo_dC")
    for folder in ["nearend_mic", "farend_speech"]:
        shutil.copytree(MINIMAL_DATASET / "test" / folder, root / "ds1" / folder)


class TestConfigs(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_targets_resolve(self):
        """Every _target_ in the configs points to an importable object."""
        for path in sorted(CONFIG_DIR.rglob("*.yaml")):
            for n, line in enumerate(path.read_text().splitlines(), 1):
                match = re.match(r"\s*_target_:\s*([\w.]+)", line)
                if match:
                    with self.subTest(f"{path.relative_to(CONFIG_DIR)}:{n}"):
                        get_object(match.group(1))

    def test_model_configs_instantiate(self):
        for model in MODEL_CONFIGS:
            with self.subTest(model=model), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cfg = compose_config(self.tmp.name, [f"model={model}"], without_pretrained=True)
                instantiate(cfg.model)

    def test_data_configs_instantiate(self):
        for data in DATA_CONFIGS:
            with self.subTest(data=data), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cfg = compose_config(self.tmp.name, [f"data={data}"])
                instantiate(cfg.data)

    def test_experiments_instantiate(self):
        for experiment in EXPERIMENTS:
            with self.subTest(experiment=experiment), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cfg = compose_config(self.tmp.name, [f"+experiment={experiment}"], without_pretrained=True)
                self.assertEqual(cfg.run_name, experiment)
                instantiate(cfg.model)
                instantiate(cfg.data)


class TestTraining(unittest.TestCase):

    def _fit(self, cfg):
        trainer = instantiate(cfg.trainer, callbacks=list(instantiate(cfg.callbacks).values()))
        trainer.fit(instantiate(cfg.model), instantiate(cfg.data))
        self.assertEqual(trainer.state.status.value, "finished")
        self.assertTrue(all(v.isfinite() for k, v in trainer.callback_metrics.items() if k.endswith("loss")))

    def test_fit_one_batch(self):
        """Default config: one training and one validation batch on CPU, incl. checkpoint callbacks."""
        with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._fit(compose_config(tmp, [
                "trainer.accelerator=cpu", "trainer.fast_dev_run=true", "trainer.logger=false",
                "trainer.profiler=null", "trainer.enable_progress_bar=false", "data.batch_size=2",
            ]))

    def test_test_stage(self):
        """Test stage of the default config on the minimal dataset: evaluation section from the meta data, metrics CSV."""
        with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = compose_config(tmp, [
                "trainer.accelerator=cpu", "trainer.logger=false", "trainer.profiler=null",
                "trainer.enable_progress_bar=false", "data.batch_size=1", "~model.metrics.PESQ", "~model.metric_list.test.PESQ",
            ])
            trainer = instantiate(cfg.trainer)
            trainer.test(instantiate(cfg.model), instantiate(cfg.data))
            csv = Path(cfg.model.framework_config.audio_path) / "test_metrics.csv"
            self.assertTrue(csv.is_file())
            self.assertEqual(len(csv.read_text().strip().splitlines()), 1 + 4)  # header + 4 test files

    def test_distillation_chain(self):
        """Teacher post-filter (with linear AEC stage on two datasets), then KD with the frozen teacher loaded from its run."""
        with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            make_mixed_dataset(Path(tmp) / "data")
            fast = ["trainer.accelerator=cpu", "trainer.max_epochs=1", "trainer.limit_train_batches=1",
                    "trainer.limit_val_batches=1", "trainer.logger=false", "trainer.profiler=null",
                    "trainer.enable_progress_bar=false", "data.batch_size=[2,1]", "data.num_workers=0"]
            out = Path(tmp) / "out"
            for experiment in ["PF_CGGN_Teacher_GT", "PF_CGGN_KDm"]:
                cfg = compose_config(out, [f"+experiment={experiment}", f"run_name={experiment}", *fast],
                                     data_dir=Path(tmp) / "data", datasets=("ds1", "ds2"))
                self._fit(cfg)

            teacher = torch.load(out / "PF_CGGN_Teacher_GT/checkpoints/modular/CGGN16_PF.ckpt", weights_only=True)
            teacher_after_kd = torch.load(out / "PF_CGGN_KDm/checkpoints/modular/CGGN16_Teacher.ckpt", weights_only=True)
            # frozen teacher: neither weights nor BatchNorm statistics change during distillation
            self.assertTrue(any("running_mean" in k for k in teacher))
            for k in teacher:
                self.assertTrue(torch.equal(teacher[k], teacher_after_kd[k]), k)


if __name__ == "__main__":
    unittest.main()
