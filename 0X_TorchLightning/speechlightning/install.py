"""
Install speechlightning and all its dependencies into the currently active conda environment.

    conda create -n <env_name> python=3.11
    conda activate <env_name>
    python install.py                 # CUDA 12.4 build of PyTorch
    python install.py --torch cpu     # CPU-only build of PyTorch

Steps: compiler toolchain (conda-forge) -> PyTorch -> pesqc2 -> speechlightning (editable) + pytest
-> ITU-T tools (actlev, filter) -> wav2vec2 weights for the LPS metric.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

TORCH_PACKAGES = ['torch==2.6.0', 'torchaudio==2.6.0', 'torchvision==0.21.0']
TORCH_INDEX = {
    'cu124': 'https://download.pytorch.org/whl/cu124',
    'cpu': 'https://download.pytorch.org/whl/cpu',
}

# pesqc2 is only available as sdist and declares its build requirements via legacy setup_requires
PESQ_BUILD_REQUIREMENTS = ['numpy>=1.26,<2', 'cython>=3.0.10', 'setuptools<81', 'wheel']
PESQ_PACKAGE = 'pesqc2==0.0.4'

# phoneme recognizer used by the LPS metric (Apache-2.0, see wav2vec2/SOURCE.md)
W2V2_REPO = 'facebook/wav2vec2-lv-60-espeak-cv-ft'
W2V2_REVISION = 'ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4'
W2V2_FILE = 'pytorch_model.bin'
W2V2_DIR = ROOT / 'speechlightning' / 'models' / 'other_models' / 'wav2vec2'

ITU_TOOLS = ['actlev_source_code', 'resampling_source_code']


def run(cmd):
    print('>>', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def pip_install(*args):
    run([sys.executable, '-m', 'pip', 'install', *args])


def download_w2v2_weights():
    if (W2V2_DIR / W2V2_FILE).is_file():
        print(f'{W2V2_FILE} already present, skipping download.')
        return
    # run in a fresh interpreter: huggingface_hub was only installed in the previous step
    run([sys.executable, '-c',
         'from huggingface_hub import hf_hub_download; '
         f'hf_hub_download({W2V2_REPO!r}, {W2V2_FILE!r}, revision={W2V2_REVISION!r}, local_dir={str(W2V2_DIR)!r})'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--torch', choices=sorted(TORCH_INDEX), default='cu124', help='PyTorch build (default: cu124)')
    parser.add_argument('--skip-weights', action='store_true', help='do not download the wav2vec2 weights (LPS metric unavailable)')
    args = parser.parse_args()

    if not os.environ.get('CONDA_PREFIX'):
        sys.exit('No active conda environment. Run "conda activate <env_name>" first.')

    # compiler toolchain for pesqc2 and the ITU-T tools
    run([os.environ.get('CONDA_EXE', 'conda'), 'install', '-y', '-c', 'conda-forge', 'gcc', 'make'])

    # numpy first, so no later step pulls in numpy 2
    pip_install(*PESQ_BUILD_REQUIREMENTS)

    # pip ignores the poetry source in pyproject.toml, so PyTorch is installed from its own index
    pip_install(*TORCH_PACKAGES, '--index-url', TORCH_INDEX[args.torch])

    pip_install('--no-build-isolation', PESQ_PACKAGE)

    pip_install('-e', ROOT)
    pip_install('pytest>=8')

    for tool in ITU_TOOLS:
        run(['make', '-C', ROOT / 'executables' / tool])

    if not args.skip_weights:
        download_w2v2_weights()

    print('Installation finished.')


if __name__ == '__main__':
    main()
