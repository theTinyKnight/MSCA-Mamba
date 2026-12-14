# MSCA-Mamba: Arsitektur untuk Klasifikasi EKG Multi-Label (PTB-XL)

Ringkasan arsitektur, hyperparameter, dan celah informasi dari makalah:

> D. Cetintas, "MSCA-Mamba: A Compact Multi-Scale Mamba Network for Multi-Label ECG Classification," *Diagnostics* 2026, 16(19), 3135. https://doi.org/10.3390/diagnostics16193135

Dokumen ini dibuat untuk membantu reproduksi. Bagian "Yang dijelaskan" bersumber langsung dari makalah. Bagian "Yang tidak dijelaskan" berisi hal yang harus diputuskan sendiri saat implementasi.

---

## Hasil Reproduksi (test set, 5 seed, mean ± std)

| Metrik | Paper | Kami | Capaian |
|---|---|---|---|
| Macro ROC-AUC | 0,8998 ± 0,0022 | 0,8997 ± 0,0032 | 100,0% |
| Micro ROC-AUC | 0,9119 ± 0,0052 | 0,9198 ± 0,0017 | 100,9% |
| Macro PR-AUC | 0,7651 ± 0,0036 | 0,7629 ± 0,0060 | 99,7% |
| Macro F1 | 0,7038 ± 0,0045 | 0,6987 ± 0,0072 | 99,3% |
| Micro F1 | 0,7474 ± 0,0074 | 0,7451 ± 0,0044 | 99,7% |
| Weighted F1 | 0,7494 ± 0,0039 | 0,7450 ± 0,0065 | 99,4% |
| Subset accuracy | 0,5691 ± 0,0143 | 0,5697 ± 0,0139 | 100,1% |

## Eksperimen

| Eksperimen | Parameter | Macro ROC-AUC | Selisih vs baseline (CI 95%) |
|---|---|---|---|
| [bimamba_shared](experiments/bimamba_shared/) | 121.245 | 0,8975 ± 0,0020 | −0,0022 [−0,0043; −0,0002] |
| [dil8](experiments/dil8/) | 188.325 | 0,8999 ± 0,0011 | +0,0002 [−0,0037; +0,0040] |
| [augment_ema](experiments/augment_ema/) | 121.149 | 0,9027 ± 0,0024 | +0,0031 [−0,0003; +0,0065] |
| ↳ ablasi augmentasi saja (`augment_only`) | 121.149 | 0,9020 ± 0,0032 | +0,0023 [−0,0011; +0,0058] |
| ↳ ablasi EMA saja (`ema_only`) | 121.149 | 0,8999 ± 0,0022 | +0,0003 [−0,0013; +0,0018] |
| [clip_patience](experiments/clip_patience/) | 121.149 | 0,8981 ± 0,0022 | −0,0016 [−0,0036; +0,0005] |

## Menjalankan

Instalasi dan unduh data: [docs/COLAB.md](docs/COLAB.md). Setelah itu:

```
python -m tests.test_model
python train.py
python -m experiments.bimamba_shared.train
python -m experiments.dil8.train
python -m experiments.augment_ema.train
python -m experiments.clip_patience.train
python -m experiments.compare bimamba_shared
python -m experiments.compare dil8
python -m experiments.compare augment_ema
python -m experiments.compare clip_patience
```

Peta paper ke kode: [PAPER_TO_CODE.md](PAPER_TO_CODE.md). Asumsi: [docs/ASUMSI.md](docs/ASUMSI.md).

## 1. Gambaran Umum

MSCA-Mamba (Multi-Scale Channel-Attentive Mamba) adalah model kompak (**121.149 parameter**, ~0,46 MB FP32) dengan desain *morphology-to-sequence*: fitur morfologi multi-skala diekstrak, direkalibrasi per cabang, digabung, lalu diproses oleh satu blok Mamba searah.

Tugas: klasifikasi multi-label 5 diagnostic superclass pada PTB-XL (NORM, MI, STTC, CD, HYP). Tiap kelas diprediksi independen.

## 2. Arsitektur (yang dijelaskan makalah)

```
Input [B, 12, 1000]            (12 lead, 100 Hz x 10 detik, z-score per lead per rekaman)
 |
 +-- Conv1D k=7, dilation=1 -> 32 ch -> SE --+
 +-- Conv1D k=7, dilation=2 -> 32 ch -> SE --+--> Concat (channel) -> [B, 96, T]
 +-- Conv1D k=7, dilation=4 -> 32 ch -> SE --+
 |
Transpose -> [B, T, 96]
 |
LayerNorm -> Mamba(d_state=16, d_conv=4, expand=2) -> Dropout -> + residual (x1 + H)
 |
LayerNorm (final)
 |
GAP (96) || GMP (96) -> concat -> 192
 |
MLP classifier -> 5 logit (tanpa sigmoid di output)
```

### Komponen

| Tahap | Detail dari makalah |
|---|---|
| Multi-scale Conv1D | 3 cabang paralel, kernel tetap k=7, dilation d ∈ {1, 2, 4}; masing-masing 32 feature map. Receptive field efektif ± 70 ms, 130 ms, 250 ms pada 100 Hz. |
| Branch-wise SE | Modul Squeeze-and-Excitation per cabang, sebelum fusi; menimbang ulang channel laten (bukan lead asli). |
| Fusi | Concatenation sepanjang channel (bukan penjumlahan): `F_fusion = Concat(F1, F2, F3)`, hasil [B,96,T]. |
| Mamba block | `x2 = LN(x1); H = Mamba(x2); H = Dropout(H); Y = x1 + H; O = LN_final(Y)`. Satu Mamba searah (unidirectional), d_state=16, d_conv=4, expand=2. |
| Pooling | GAP dan GMP paralel pada urutan temporal, lalu digabung menjadi 192 dimensi. |
| Klasifier | MLP -> 5 logit. |

### Training dan evaluasi

- Loss: `BCEWithLogitsLoss` tanpa class weight atau resampling
- Optimizer: AdamW, lr 1e-4, weight decay 1e-4
- Batch size 16, maksimum 30 epoch
- Early stopping: validation Macro ROC-AUC, patience 7, min_delta 1e-4; checkpoint terbaik dipakai
- Seed: 42, 123, 456, 789, 2025 (hasil = mean ± std sampel)
- Threshold: per kelas, dicari di validation set pada rentang 0,05–0,95 (langkah 0,01) untuk memaksimalkan F1, lalu dipakai tetap di test set
- Metrik: ROC-AUC, PR-AUC, F1, precision, recall, subset accuracy

### Hasil yang menjadi target reproduksi (test set, 5 seed)

| Metrik | Nilai |
|---|---|
| Macro ROC-AUC | 0,8998 ± 0,0022 |
| Micro ROC-AUC | 0,9119 ± 0,0052 |
| Macro PR-AUC | 0,7651 ± 0,0036 |
| Macro F1 | 0,7038 ± 0,0045 |
| Micro F1 | 0,7474 ± 0,0074 |
| Weighted F1 | 0,7494 ± 0,0039 |
| Subset accuracy | 0,5691 ± 0,0143 |

Temuan ablasi utama: multi-scale memberi manfaat paling jelas pada metrik makro; SE dan Mamba memberi kontribusi kecil/tidak konsisten. Model dengan parameter setara (Conv1D, GRU, LSTM) sedikit lebih tinggi Macro ROC-AUC (0,9043 / 0,9062 / 0,9044), Transformer lebih rendah (0,8971). BiMamba: 0,9047 dengan 214.077 parameter.

## 3. Yang TIDAK dijelaskan di makalah

Hal-hal berikut perlu diputuskan sendiri (atau ditebak dari batasan jumlah parameter) saat mereproduksi:

| Hal | Status | Catatan |
|---|---|---|
| Kode sumber / repositori | Tidak ada tautan | Tidak ada pernyataan ketersediaan kode. |
| Aktivasi dan normalisasi setelah Conv (ReLU/GELU, BatchNorm?) | Tidak disebut | Pilihan umum: BatchNorm + ReLU. |
| Padding Conv1D | Tidak disebut | Kemungkinan "same" sehingga T = 1000. |
| Reduction ratio SE | r = 4 (hanya di Gambar 2) | Cocok dengan selisih parameter: 552 per modul (32→8→32). |
| Struktur MLP | Ada di Gambar 2 | 192→128→64→5, GELU + Dropout; nilai dropout tidak disebut. |
| Nilai dropout setelah Mamba | Tidak disebut | |
| Jumlah layer Mamba | Ambigu | Teks menyebut "Mamba stack", tetapi hitungan parameter lebih cocok dengan **satu** layer. |
| Detail Mamba lain (dt_rank, versi dan implementasi `mamba-ssm`) | Tidak disebut | Default `mamba-ssm` memberi dt_rank = ceil(96/16) = 6. |
| Inisialisasi bobot | Tidak disebut | |
| Learning-rate scheduler, gradient clipping, mixed precision | Tidak disebut | Hanya AdamW dengan lr tetap yang disebut. |
| Augmentasi data | Tidak disebut | Tampaknya tidak ada. |
| Pemetaan label superclass | Hanya "superclass diagnostik" | Cara pemetaan `scp_codes` (mis. ambang likelihood, penanganan rekaman tanpa label) tidak dirinci. Jumlah sampel per split di Tabel 1 bisa dipakai sebagai pemeriksaan. |
| Susunan kanal single-scale (untuk ablasi) | Tidak disebut | Selisih 6.336 parameter, struktur persisnya tidak dijelaskan. |
| Pengaturan benchmark inferensi selain GPU (L4, batch 1) | Sebagian | Jumlah warm-up/iterasi tidak disebut. |
| Waktu training dan perangkat keras training | Tidak disebut | Hanya GPU NVIDIA L4 untuk inferensi. |
| Perbandingan dengan literatur | Terbatas | Penulis menyatakan perbandingan langsung terbatas karena preprocessing dan protokol berbeda. |

Catatan: makalah juga menyatakan bahwa arsitektur ini **tidak** kausal/streaming, karena GAP/GMP butuh seluruh rekaman 10 detik.

## 4. Dataset

**PTB-XL**: 21.837 rekaman EKG 12 lead dari 18.885 pasien, durasi 10 detik, dianotasi hingga dua kardiolog.

- Link (v1.0.3): https://physionet.org/content/ptb-xl/1.0.3/
- Paper dataset: Wagner dkk., *Sci. Data* 7, 154 (2020)
- Versi sampling yang dipakai: **100 Hz** (folder `records100/`)
- Split resmi per pasien (kolom `strat_fold`): fold 1–8 train, fold 9 validasi, fold 10 test
- Kelas: NORM, MI, STTC, CD, HYP (label-wise, tidak saling eksklusif)

| Kelas | Train | Validasi | Test |
|---|---|---|---|
| NORM | 7596 (44,46%) | 955 (44,50%) | 963 (44,62%) |
| MI | 4379 (25,63%) | 540 (25,16%) | 550 (25,49%) |
| STTC | 4186 (24,50%) | 528 (24,60%) | 521 (24,14%) |
| CD | 3907 (22,87%) | 495 (23,07%) | 496 (22,98%) |
| HYP | 2119 (12,40%) | 268 (12,49%) | 262 (12,14%) |

Preprocessing: z-score per lead dalam tiap rekaman; tanpa filtering dan segmentasi.
