# Eksperimen: Augmentasi Sinyal + EMA Bobot

**Latar belakang.** Ada tiga petunjuk di paper bahwa masalah utamanya overfitting, bukan
kapasitas model:
1. Gambar 3: Macro F1 training terus naik (sekitar 0,735), sedangkan validation berhenti
   di sekitar 0,70 sejak epoch 12–13.
2. Tabel 4: Multi-Scale CNN tanpa SE dan Mamba (51.141 parameter) mendapat Macro ROC-AUC
   0,9012, setara dengan model penuh (0,8998). Menambah parameter tidak menambah performa.
3. Tabel 6: varian berukuran sama (GRU 0,9062, LSTM 0,9044, Conv1D 0,9043) lebih tinggi
   dari Mamba. Selisih antar-model kecil dan masih bisa dipengaruhi cara training.

Paper tidak menyebut augmentasi, scheduler, atau perataan bobot; baseline kita juga
tidak memakainya (lihat `docs/ASUMSI.md`).

**Ide.** Arsitektur dan jumlah parameter **tidak diubah** (121.149, model dari `src/model.py`).
Yang ditambahkan hanya dua regularisasi saat training:
- **Augmentasi sinyal** (`augment.py`), tiap jenis dipilih acak per rekaman dengan p = 0,5:

  | Augmentasi | Nilai | Alasan |
  |---|---|---|
  | Skala amplitudo per lead | x U(0,9; 1,1) | variasi penempatan elektroda |
  | Baseline wander | sinus 0,05–0,5 Hz, amplitudo ≤ 0,1 std | napas/gerak pasien |
  | Noise Gaussian | std 0,05 | noise otot/elektroda |
  | Time mask | 0–0,5 s dinolkan | sinyal terputus sesaat; pola beat berulang tiap ~1 s |
  | Lead dropout | tiap lead 10% dinolkan | lead lepas/rusak |

  Tidak memakai crop atau geser waktu, supaya input tetap 10 s seperti di paper.
- **EMA bobot** (decay 0,999, horizon sekitar 1 epoch). Model EMA yang dipakai untuk early
  stopping, pemilihan threshold, dan evaluasi test. Tidak menambah parameter yang dilatih.

**Hipotesis.** Dengan parameter yang sama, Macro ROC-AUC naik di atas baseline dan mendekati
atau melampaui BiMamba di paper (0,9047), tanpa menambah latensi inferensi.

**Skenario.**

| Kode | Augmentasi | EMA | Folder hasil | Peran |
|---|---|---|---|---|
| R0 | - | - | `results/baseline` | pembanding (`train.py`) |
| R1 | ✔ | - | `results/augment_ema_aug` | ablasi |
| R2 | - | ✔ | `results/augment_ema_ema` | ablasi |
| R3 | ✔ | ✔ | `results/augment_ema_aug_ema` | **skenario utama** |
| R4 (opsional) | ✔ | ✔ | `results/augment_ema_aug_ema_bimamba_shared` | digabung dengan eksperimen Shared BiMamba |

Pola 2 x 2 (R0–R3) dipakai supaya efek augmentasi dan efek EMA bisa dipisahkan.
Kalau waktu GPU terbatas, jalankan R3 dulu, lalu R1 dan R2.

**Kontrol.** Data, split, 5 seed, AdamW (lr 1e-4, wd 1e-4), batch 16, maksimal 30 epoch,
early stopping (patience 7, min_delta 1e-4), dan threshold dari validation sama dengan
baseline. Augmentasi hanya saat training; validation dan test memakai sinyal asli.

**Kejujuran eksperimen.**
- Nilai augmentasi dan EMA ditetapkan sebelum training dan tidak di-tuning ke test set.
  Kalau perlu penyesuaian, lakukan hanya dengan validation set dan seed 42, lalu catat di sini.
- Pembanding utama adalah baseline hasil reproduksi kita sendiri (selisih berpasangan per
  seed), karena angka paper bisa berbeda akibat asumsi implementasi. Angka paper dipakai
  sebagai pembanding kedua.

**Kriteria.** Dianggap berhasil jika selisih Macro ROC-AUC berpasangan R3 − R0 positif dan
CI 95%-nya tidak mencakup nol. Target tambahan, kalau tercapai:

| Pembanding (paper) | Macro ROC-AUC | Parameter |
|---|---|---|
| MSCA-Mamba | 0,8998 | 121.149 |
| BiMamba | 0,9047 | 214.077 |
| GRU (terbaik di Tabel 6) | 0,9062 | 120.906 |

Kalau hasilnya tidak lebih baik, atau lebih buruk, tetap dilaporkan apa adanya. Hasil
negatif berarti hambatannya bukan overfitting, dan itu juga temuan yang berguna.

**Cara menjalankan** (setelah langkah instalasi dan data di `docs/COLAB.md`):
```
!python -m experiments.augment_ema.train --variant aug_ema --out /content/drive/MyDrive/msca_results
!python -m experiments.augment_ema.train --variant aug     --out /content/drive/MyDrive/msca_results
!python -m experiments.augment_ema.train --variant ema     --out /content/drive/MyDrive/msca_results
!cp -r /content/drive/MyDrive/msca_results/* results/
!python -m experiments.compare augment_ema_aug_ema
!python -m experiments.compare augment_ema_aug
!python -m experiments.compare augment_ema_ema
```
Opsional R4: tambahkan `--model bimamba_shared` pada perintah `aug_ema`.
