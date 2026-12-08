# speechlightning

A modular [PyTorch Lightning](https://lightning.ai) framework for speech enhancement and acoustic echo
cancellation (AEC), configured with [Hydra](https://hydra.cc). Networks, losses, metrics and data
transforms are wired into processing graphs in YAML, so that models can be trained as a whole or as
separate parts (e.g. encoder / bottleneck / decoder) and exchanged without code changes.

This repository accompanies the article listed under [Citation](#citation).

## Contents

**Models** (`speechlightning/models/AEC_models`)

| Model | Classes | Config | Reference |
|---|---|---|---|
| CGGN | `CGGN` (full), `CGGNEncoder`, `CGGNBottleneck`, `CGGNDecoder` | `train_CGGN.yaml`, `train_PF_CGGN*.yaml` | Seidel et al., https://doi.org/10.1109/IWAENC53105.2022.9914758 |
| DeepVQE | `VQE` (full), `VQEEncoder`, `VQEBottleneck`, `VQEDecoder` | `train_DeepVQE.yaml`, `train_E2E_DeepVQE.yaml` (5 blocks), `train_DeepVQEs.yaml`, `train_E2E_DeepVQEs.yaml` (4 blocks) | Indenbom et al., https://www.isca-archive.org/interspeech_2023/ristea23_interspeech.html |
| FDKF | `FDKF_AEC_model` (frequency-domain adaptive Kalman filter) | `test_FDKF.yaml` | Seidel et al., IEEE/ACM TASLP 2024, [doi:10.1109/TASLP.2024.3402552](https://doi.org/10.1109/TASLP.2024.3402552) |
| ULCNet | `ULCNet` | `train_PF_ULCNet.yaml` | Shetu et al., https://arxiv.org/abs/2410.13620 |
| EchoFree | `EchoFree` | `train_PF_EchoFree.yaml` | Li et al., https://arxiv.org/abs/2508.06271 |
| DLAC | `DLAC_model` | `train_AEC_DLAC.yaml` | Haubner et al., https://ieeexplore.ieee.org/document/10288049 |
| NLMS | `NLMS_filter` (time domain), `SubbandNLMSTransform` (JO-NLMS per STFT bin; data transform) | – | Ciochină et al., ISSCS 2015 |

**Metrics** (`speechlightning/metrics`): PESQ (ITU-T P.862.2 incl. corrigendum 2, via `pesqc2`), DNSMOS,
AECMOS, ERLE, LSD, ΔSNR, LPS (phoneme similarity from a wav2vec2 phoneme recognizer) and black-box
component separation for component-wise evaluation.

**Losses** (`speechlightning/losses`): Braun loss (Braun & Tashev, 2021), knowledge-distillation losses,
generic wrappers (`LossWrapper`, `LossWrapperLog`, `LossProcessor`).

**Data** (`speechlightning/dataloader`): datasets for pre-mixed or on-the-fly mixed AEC data with caching,
transforms (STFT/iSTFT, gains, mixing, nonlinearities, reverberation, ...), and C bindings to the ITU-T
tools for active speech level (P.56) and resampling.

## Installation

Requirements: Linux (x86-64), [conda](https://docs.conda.io), optionally an NVIDIA GPU (CUDA 12.4 build of PyTorch).

```bash
git clone <repository URL> speechlightning
cd speechlightning
conda create -n speechlightning python=3.11
conda activate speechlightning
python install.py              # CUDA 12.4 build of PyTorch
# python install.py --torch cpu  # CPU-only build of PyTorch
```

`install.py` installs the compiler toolchain (conda-forge), PyTorch, all Python dependencies
(`pip install -e .`), builds the ITU-T tools in `executables/`, and downloads the wav2vec2 weights used by
the LPS metric (`--skip-weights` to skip the 1.3 GB download).

Check the installation with

```bash
python -m pytest test_speechlightning
```

## Quick start

A minimal AEC dataset is included for testing. From the repository root:

```bash
python speechlightning/hydra_runner.py \
    paths.data_dir=resources/test_resources \
    model.framework_config.dataset=AEC_dataset_minimal_version \
    trainer.fast_dev_run=true data.batch_size=2
```

This trains the default model (`train_CGGN`) for one batch and writes checkpoints and logs to `output/train_CGGN/`.

## Data

Paths are configured in `config/paths/default.yaml`:

| Key | Default | Environment variable |
|---|---|---|
| `paths.data_dir` | `<repo>/data` | `SL_DATA_DIR` |
| `paths.output_dir` | `<repo>/output` | `SL_OUTPUT_DIR` |
| `paths.cache_dir` | `<repo>/cache` (caching is disabled if it does not exist) | `SL_CACHE_DIR` |

A model config selects its dataset below `paths.data_dir` with `model.framework_config.dataset`.
The default data config (`config/data/train_data_premade.yaml`) expects pre-mixed AEC data:

```
<paths.data_dir>/<dataset>/
├── train/ eval/ test/
│   ├── nearend_speech/<speaker>/<utterance>.wav
│   ├── farend_speech/<speaker>/<utterance>.wav
│   ├── echo/<speaker>/<utterance>.wav          # echo of the far-end file with the same name
│   └── nearend_noise/<noise type>/<file>.wav
└── test/meta/<speaker>/<utterance>.mat          # local_SER, local_SNR, FE_IR, section_lengths
```

Microphone signals are mixed on the fly (`clean + echo + noise`). In the test set, the meta data
`section_lengths` (lengths of the sections of a file in samples) selects the evaluated part: the last section,
after the convergence section(s) of the adaptive filters. In the bundled minimal dataset, the second half of each
file is evaluated.

## Training and evaluation

All settings can be overridden on the command line ([Hydra syntax](https://hydra.cc/docs/advanced/override_grammar/basic/)):

```bash
# train DeepVQE on your data
python speechlightning/hydra_runner.py model=train_DeepVQE paths.data_dir=/path/to/data \
    model.framework_config.dataset=<dataset> run_name=deepvqe_run1

# evaluate a checkpoint on the test set (metrics are written to <run folder>/test_results/test_metrics.csv)
python speechlightning/hydra_runner.py model=train_DeepVQE trainer_mode=test \
    ckpt_path=output/deepvqe_run1/checkpoints/epoch_042.ckpt run_name=deepvqe_run1
```

- Every run writes to `paths.output_dir/<run_name>` (default `run_name`: name of the model config):
  checkpoints, TensorBoard logs, the resolved `config.yaml` and the Hydra logs.
- An interrupted training run continues from `checkpoints/last.ckpt` of its run folder; set
  `auto_resume=false` to start from scratch, or `ckpt_path=...` to start from a specific checkpoint.
- `train_slurm.sh` is an example SLURM job that passes overrides through: `sbatch train_slurm.sh model=train_CGGN`.

### Configuration

`config/config.yaml` composes the following groups:

| Group | Content |
|---|---|
| `paths` | file system locations (see [Data](#data)) |
| `data` | datasets, data transforms and their processing graph |
| `model` | networks (`net_modules`), processing graph, losses, metrics, optimizers (`framework_config`) |
| `trainer` | arguments of the Lightning `Trainer` |
| `callbacks` | checkpointing (incl. separate weights per network module), early stopping |
| `experiment` | optional, see [Experiments of the article](#experiments-of-the-article) |

## Experiments of the article

Each experiment in `config/experiment/` selects data and model configs and overrides what differs; its run
folder is `paths.output_dir/<experiment name>`:

```bash
python speechlightning/hydra_runner.py +experiment=PF_CGGN_Teacher_GT \
    paths.data_dir=/path/to/data model.framework_config.dataset=<dataset> model.framework_config.dataset2=<dataset 2>
```

| Experiment | Description | Requires |
|---|---|---|
| `PF_CGGN_Teacher_GT`, `PF_CGGN_Student_GT` | CGGN post-filter (teacher F=24 / student F=8) after the linear AEC, trained on ground truth | – |
| `PF_CGGN_KDm`, `PF_CGGN_KDa` | reference knowledge distillation methods | `PF_CGGN_Teacher_GT` |
| `PF_CGGN_KDi` | proposed feature interoperable distillation | `PF_CGGN_Teacher_GT`, `PF_CGGN_Student_GT` |
| `PF_CGGN_KDmGT`, `PF_CGGN_KDaGT`, `PF_CGGN_KDiGT` | fine-tuning of the distilled students on ground truth | the respective KD experiment |
| `PF_EchoFree`, `PF_ULCNet` | other post-filters after the linear AEC | – |
| `E2E_DeepVQE`, `E2E_DeepVQEs` | end-to-end AEC (DeepVQE with 5 / 4 blocks) | – |
| `AEC_DLAC` | DLAC | – |

Experiments that require others load the weights from the run folders of those experiments, so run them
in the order of the table. Training mixes two datasets (`dataset`, `dataset2`, layout as in [Data](#data); `dataset`
additionally with delay-compensated echoes in `echo_dC/`). The post-filter experiments use a linear AEC stage
in the data pipeline (`SubbandNLMSTransform`: per-bin NLMS in the STFT domain with jointly optimized step size and
regularization, JO-NLMS; four parallel filters of 4, 8, 16 and 32 frames, per bin the smallest error; during
training with random PSD smoothing factors β ∼ U[0.5, 2], cf. arXiv:2404.11621).

**Note**: Due to license restrictions, we unfortunately cannot share our original subband NLMS and OSFB implementations. All example configs use standard STFT and the stand-in JO-NLMS.

For testing, set the test set via `model.framework_config.dataset` (expects `nearend_mic/` and `farend_speech/`)
and the evaluated section via `model.framework_config.eval_section` (`Chall_DT`, `Chall_STFE`, `Chall_STNE` for
the AEC Challenge test sets):

```bash
python speechlightning/hydra_runner.py +experiment=PF_CGGN_KDiGT trainer_mode=test \
    ckpt_path=output/PF_CGGN_KDiGT/checkpoints/last.ckpt model.framework_config.dataset=<test set> \
    model.framework_config.eval_section=Chall_DT
```

Several optimizers can train different modules with different losses (`optimizer_list` with
`module_list` and `target_loss`); modules not covered by an optimizer are frozen.

### Pretrained weights and model parts

Each network module can load weights via `pretrained_weights` (path or list of paths). Lightning
checkpoints, the per-module checkpoints in `checkpoints/modular/`, and plain state dicts are accepted.
Full models (`CGGN`, `VQE`) and their parts load each other's weights, e.g. a full `CGGN` from the
checkpoint of a run that trained `CGGNEncoder`/`CGGNBottleneck`/`CGGNDecoder` separately. Loading is
strict: missing or mismatching weights raise an error unless partial loading is allowed explicitly.

### Real-time processing

With `rt_mode: true`, the CGGN modules process streams chunk- or frame-wise and keep their recurrent
state between calls (`reset_state()` starts a new stream); the result equals offline processing. The
`StoreONNX` callback exports modules with real-valued inputs (e.g. `CGGNBottleneck`) to ONNX with the
recurrent states as explicit inputs/outputs for frame-wise inference; modules taking complex STFTs cannot
be exported by the PyTorch ONNX exporter.

## Metrics as a library

All metrics share the interface `measure(sample, reference=None, aux=None) -> dict` on 1-D numpy arrays:

```python
import soundfile
from speechlightning.metrics import PESQ

sample, fs = soundfile.read("enhanced.wav")
reference, _ = soundfile.read("clean.wav")
print(PESQ(sampling_rate=fs).measure(sample, reference))   # {'PESQ-wb': ...}
```

## Repository structure

```
config/                 Hydra configuration (see above)
executables/            ITU-T tools (C sources, built by install.py)
resources/              model files of DNSMOS/AECMOS, Bark matrices, test signals, minimal AEC dataset
speechlightning/
├── hydra_runner.py     entry point (training / validation / test)
├── lit_framework.py    LightningModule executing the processing, loss and metric graphs
├── dataloader/         datasets, data module, transforms, caching
├── losses/  metrics/   loss functions and quality measures
├── models/             AEC models, modular model base class (weight loading, ONNX export)
└── utils/
test_speechlightning/   unit and integration tests
```

## Citation

If you use this code, please cite:

```bibtex
@article{Seidel2026,
  author  = {Ernst Seidel and Pejman Mowlaee and Tim Fing\-scheidt},
  title   = {{A Feature-Interoperable Knowledge Distillation for Efficient Acoustic Echo Control Postfiltering}},
  journal = {IEEE Transactions on Audio, Speech, and Language Processing},
  year    = {2026},
  doi     = {TBA}
}
```

## Acknowledgement

We want to acknowledge the contributions of the internal SpeechLightning authors:
Jan Pirklbauer, Marvin Sach, Ernst Seidel

## License

MIT License, see `LICENSE`. Third-party components keep their own licenses, see `THIRD_PARTY_NOTICES.md`.
