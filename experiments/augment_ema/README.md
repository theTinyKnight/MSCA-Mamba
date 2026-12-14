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

**Skenario.** Hanya satu skenario: augmentasi + EMA, hasil di `results/augment_ema`.
Pembandingnya adalah baseline (`train.py`) yang sudah tersimpan di `results/baseline`.

**Kontrol.** Data, split, 5 seed, AdamW (lr 1e-4, wd 1e-4), batch 16, maksimal 30 epoch,
early stopping (patience 7, min_delta 1e-4), dan threshold dari validation sama dengan
baseline. Augmentasi hanya saat training; validation dan test memakai sinyal asli.

**Kejujuran eksperimen.**
- Nilai augmentasi dan EMA ditetapkan sebelum training dan tidak di-tuning ke test set.
  Kalau perlu penyesuaian, lakukan hanya dengan validation set dan seed 42, lalu catat di sini.
- Pembanding utama adalah baseline hasil reproduksi kita sendiri (selisih berpasangan per
  seed), karena angka paper bisa berbeda akibat asumsi implementasi. Angka paper dipakai
  sebagai pembanding kedua.

**Kriteria.** Dianggap berhasil jika selisih Macro ROC-AUC berpasangan (augment_ema − baseline) positif dan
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
!python -m experiments.augment_ema.train --out /content/drive/MyDrive/msca_results
!cp -r /content/drive/MyDrive/msca_results/augment_ema results/
!python -m experiments.compare augment_ema
```
Salin folder `augment_ema` saja, jangan seluruh isi Drive, supaya `results/baseline` dari repo
tidak tertimpa baseline lain yang mungkin tersimpan di Drive.

## Hasil (5 seed)
| Metrik | Baseline | Augment + EMA | Selisih (CI 95%) |
|---|---|---|---|
| Macro ROC-AUC | 0,8997 ± 0,0032 | 0,9027 ± 0,0024 | +0,0031 [−0,0003; +0,0065] |
| Micro ROC-AUC | 0,9198 ± 0,0017 | 0,9233 ± 0,0017 | +0,0035 [+0,0011; +0,0058] |
| Macro PR-AUC | 0,7629 ± 0,0060 | 0,7707 ± 0,0040 | +0,0079 [+0,0017; +0,0141] |
| Macro F1 | 0,6987 ± 0,0072 | 0,7059 ± 0,0052 | +0,0072 [−0,0006; +0,0150] |
| Micro F1 | 0,7451 ± 0,0044 | 0,7520 ± 0,0054 | +0,0069 [+0,0015; +0,0124] |
| Subset accuracy | 0,5697 ± 0,0139 | 0,5870 ± 0,0063 | +0,0173 [−0,0003; +0,0350] |

Parameter sama (121.149). Latensi: 2,40 -> 2,27 ms/rekaman (diukur di Colab, bervariasi
antar-sesi; augmentasi dan EMA tidak menambah komputasi saat inferensi).

Macro ROC-AUC lebih tinggi dari baseline pada kelima seed, dan naik di semua kelas
(NORM +0,0027, MI +0,0048, STTC +0,0018, CD +0,0036, HYP +0,0024). Early stopping terjadi
lebih lambat (rata-rata epoch 26,2 vs 19,2), sesuai dugaan bahwa regularisasi menunda overfitting.

**Kesimpulan.** Kriteria utama belum terpenuhi: selisih Macro ROC-AUC positif, tetapi batas
bawah CI 95% sedikit di bawah nol (−0,0003). Meski begitu, arah perbaikannya konsisten
(5 dari 5 seed, semua kelas), dan Micro ROC-AUC, Macro PR-AUC, serta Micro F1 naik dengan CI
di atas nol, tanpa tambahan parameter maupun latensi. Ini mendukung dugaan bahwa sebagian
hambatan model adalah overfitting. Hasilnya (0,9027) melewati MSCA-Mamba di paper (0,8998),
tetapi masih di bawah BiMamba (0,9047) dan GRU (0,9062) dari paper. Kontribusi masing-masing
komponen dipisahkan di bagian Ablasi di bawah. CI dari 5 seed bersifat deskriptif.

## Ablasi (5 seed)

Augmentasi dan EMA dilatih terpisah dengan pengaturan yang sama:
```
python -m experiments.augment_ema.train --no-ema       # augmentasi saja -> results/augment_only
python -m experiments.augment_ema.train --no-augment   # EMA saja        -> results/ema_only
python -m experiments.compare augment_only
python -m experiments.compare ema_only
```

| Skenario | Augmentasi | EMA | Macro ROC-AUC | Selisih vs baseline (CI 95%) | Seed > baseline | Macro PR-AUC | Epoch rata-rata |
|---|---|---|---|---|---|---|---|
| baseline | - | - | 0,8997 ± 0,0032 | - | - | 0,7629 ± 0,0060 | 19,2 |
| augment_only | ✔ | - | 0,9020 ± 0,0032 | +0,0023 [−0,0011; +0,0058] | 4/5 | 0,7671 ± 0,0053 | 26,6 |
| ema_only | - | ✔ | 0,8999 ± 0,0022 | +0,0003 [−0,0013; +0,0018] | 3/5 | 0,7650 ± 0,0049 | 21,4 |
| augment_ema | ✔ | ✔ | 0,9027 ± 0,0024 | +0,0031 [−0,0003; +0,0065] | 5/5 | 0,7707 ± 0,0040 | 26,2 |

Selisih berpasangan antar-skenario (augment_ema dikurangi ablasinya):

| Pembanding | Macro ROC-AUC | Macro PR-AUC |
|---|---|---|
| augment_ema − augment_only (efek menambah EMA) | +0,0007 [−0,0003; +0,0018], 5/5 seed | +0,0037 [+0,0009; +0,0064], 5/5 seed |
| augment_ema − ema_only (efek menambah augmentasi) | +0,0028 [−0,0004; +0,0060], 4/5 seed | +0,0058 [+0,0013; +0,0102], 5/5 seed |

Tabel lengkap tiap ablasi: `results/comparison_augment_only.md` dan `results/comparison_ema_only.md`.

**Kesimpulan ablasi.**
- **Augmentasi adalah komponen utama.** Sendirian, augmentasi memberi sebagian besar kenaikan
  Macro ROC-AUC (+0,0023 dari +0,0031) dan menunda early stopping sama banyaknya dengan
  gabungannya (26,6 vs 26,2 epoch). Macro F1 dan Weighted F1-nya naik dengan CI di atas nol,
  tetapi Macro ROC-AUC-nya sendiri belum (CI mencakup nol).
- **EMA sendirian hampir tidak berpengaruh** (+0,0003, 3 dari 5 seed; tidak ada metrik
  dengan CI di atas nol).
- **EMA membantu ketika dipasangkan dengan augmentasi.** Menambahkan EMA di atas augmentasi
  menaikkan Macro PR-AUC +0,0037 dengan CI di atas nol (5/5 seed), dan menurunkan variasi
  antar-seed (std Macro ROC-AUC 0,0032 -> 0,0024). Dugaan kami (belum diuji): augmentasi
  membuat pembaruan bobot lebih berisik, dan EMA meratakannya.
- Tidak ada skenario yang memenuhi kriteria utama (CI Macro ROC-AUC di atas nol). Selisih
  antar-skenario kecil dibanding variasi antar-seed, jadi urutan di atas perlu dibaca sebagai
  kecenderungan, bukan bukti kuat.
