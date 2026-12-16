# Jalankan di runtime baru. Setelah perubahan paket, restart session lalu jalankan notebook dari awal.
# torchao tidak digunakan di eksperimen ini dan versi stale di runtime bisa membuat PEFT gagal.
%pip -q uninstall -y torchao
%pip -q install --upgrade 'transformers>=5.0,<6' 'datasets>=4,<5' 'peft>=0.18,<1' 'huggingface_hub>=1.32,<2' 'nevergrad>=1,<2' 'cma>=3.4,<4' 'pandas==2.2.3' scipy matplotlib psutil

import os
import subprocess
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
# Folder baru v3: jangan mencampur artefak dengan hasil v1/v2.
OUTPUT_DIR = Path(os.environ.get(
    'LORA_RESULTS_DIR',
    '/content/drive/MyDrive/uncertainty-aware-lora-selection/results_v3'
))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'Artifacts/checkpoints v3: {OUTPUT_DIR}')
