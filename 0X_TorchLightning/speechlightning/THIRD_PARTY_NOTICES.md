# Third-party notices

This repository is licensed under the MIT License (see `LICENSE`). The components listed below are
included in or derived from third-party work and remain under their original licenses.

| Component | Source | License |
|---|---|---|
| `executables/actlev_source_code/`, `executables/resampling_source_code/` | ITU-T Software Tool Library (ITU-T Rec. G.191), https://github.com/openitu/STL | ITU-T General Public License (see the headers of the source files) |
| `speechlightning/models/other_models/wav2vec2/` (configuration; weights are downloaded by `install.py`) | `facebook/wav2vec2-lv-60-espeak-cv-ft`, revision `ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4`, see `SOURCE.md` there | Apache-2.0 (`LICENSE` in that folder) |
| `resources/DNSMOS/`, `speechlightning/metrics/dnsmos_measure.py` | Microsoft DNS Challenge, https://github.com/microsoft/DNS-Challenge (commit 5582dcf) | CC-BY-4.0 |
| `resources/AECMOS/`, `speechlightning/metrics/aecmos_measure.py` | Microsoft AEC Challenge, https://github.com/microsoft/AEC-Challenge | MIT |
| `speechlightning/models/AEC_models/ULCNet.py` | https://github.com/kooBH/ULCNet | MIT |
| `speechlightning/models/AEC_models/DLAC.py` | https://github.com/ThomasHaubner/e2e_dnn_ad_control_for_lin_aec | BSD-4-Clause |
| `speechlightning/dataloader/transforms/windmixing.py` | https://github.com/sp-uhh/storm (`preprocessing/nonlinear_mixing.py`) | MIT |
| `istft()` in `speechlightning/dataloader/transforms/stft.py` | Python translation of `torch.istft`, https://github.com/pytorch/pytorch | BSD-3-Clause |

Dependencies installed by `install.py` (not included in this repository) have their own licenses.
