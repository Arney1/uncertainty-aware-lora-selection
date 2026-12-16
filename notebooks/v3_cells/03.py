import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import scipy.stats as stats
import torch
import torch.nn as nn
import nevergrad as ng

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

RUN_VERSION = 'v3.0-2026-12-16'

try:
    GIT_COMMIT = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'],
        cwd=str(Path.cwd()),
        stderr=subprocess.DEVNULL,
    ).decode('utf-8').strip()
except Exception:
    GIT_COMMIT = None

print('=' * 70)
print('AUDIT LINGKUNGAN EKSEKUSI GOOGLE COLAB — NOTEBOOK v3 (BACS)')
print('=' * 70)
print(f'Run version       : {RUN_VERSION}')
print(f'Git commit        : {GIT_COMMIT}')
print(f'Python Executable : {sys.executable}')
print(f'Python Version    : {sys.version.split()[0]}')
print(f'PyTorch Version   : {torch.__version__}')
print(f'CUDA Available    : {torch.cuda.is_available()}')
print(f'System RAM        : {psutil.virtual_memory().total / (1024 ** 3):.2f} GB')

if not torch.cuda.is_available():
    raise RuntimeError('CUDA tidak terdeteksi. Pilih Runtime > Change runtime type > T4 GPU.')

DEVICE = torch.device('cuda:0')
GPU_NAME = torch.cuda.get_device_name(0)
GPU_PROPS = torch.cuda.get_device_properties(0)
GPU_TOTAL_VRAM_GB = GPU_PROPS.total_memory / (1024 ** 3)
# Hanya ambang pelaporan; bukan enforcement dan bukan kapasitas fisik GPU.
VRAM_REPORT_BUDGET_MB = 8192
print(f'Active GPU Device : {GPU_NAME}')
print(f'GPU VRAM          : {GPU_TOTAL_VRAM_GB:.2f} GB')
print(f'Pelaporan anggaran: {VRAM_REPORT_BUDGET_MB / 1024:.1f} GiB (tidak di-enforce)')
if 'T4' not in GPU_NAME:
    print('PERINGATAN: runtime bukan T4; catat GPU aktual dan jangan gabungkan timing lintas tipe GPU.')
print('=' * 70)


def get_pkg_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


PACKAGE_VERSIONS = {
    name: get_pkg_version(name)
    for name in [
        'transformers', 'datasets', 'peft', 'huggingface-hub',
        'nevergrad', 'cma', 'scipy', 'numpy', 'pandas', 'torch'
    ]
}
