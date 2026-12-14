# Menjalankan di Google Colab (GPU T4)

mamba-ssm butuh Linux + GPU NVIDIA, jadi training tidak bisa di Windows/GPU AMD.
Resep versi di bawah berasal dari laporan pengguna (Maret 2026,
https://github.com/state-spaces/mamba/issues/857). Versi Colab bisa sudah berubah,
jadi cek dulu `!python -V` (wheel ini untuk Python 3.12).

**Penting:** Runtime -> Change runtime type -> T4 GPU, dan pilih **Runtime version** yang
memakai Python 3.12 (versi terbaru memakai 3.13 dan wheel di bawah tidak cocok).

## 1. Instalasi
```
!pip install uv
!uv pip install --system torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128
!uv pip install --system https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.1.post4/causal_conv1d-1.6.1+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
!uv pip install --system https://github.com/state-spaces/mamba/releases/download/v2.3.1/mamba_ssm-2.3.1+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```
Restart runtime, lalu cek: `!python -c "from mamba_ssm import Mamba; print('ok')"`

## 2. Kode dan data
```
!git clone https://github.com/theTinyKnight/MSCA-Mamba.git
%cd MSCA-Mamba
!pip install -r requirements.txt
!wget -c -O /content/ptbxl.zip https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip
!unzip -q /content/ptbxl.zip -d /content/ptbxl
!python -m src.data --root "$(dirname $(find /content/ptbxl -name ptbxl_database.csv))" --out data/ptbxl100.npz
```
Ketiga baris split harus berstatus `cocok`.

## 3. Training
Simpan hasil ke Drive supaya tidak hilang saat sesi putus. Seed yang sudah selesai dilewati.
```
from google.colab import drive; drive.mount('/content/drive')
!python -m tests.test_model
!python train.py --out /content/drive/MyDrive/msca_results
!python -m experiments.bimamba_shared.train --out /content/drive/MyDrive/msca_results
!mkdir -p results && cp -r /content/drive/MyDrive/msca_results/* results/
!python -m experiments.compare
```
Coba 1 seed dulu (`--seeds 42`) untuk melihat lama per epoch sebelum menjalankan semuanya.
