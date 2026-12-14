# Eksperimen: Cabang dilasi 8 (dilasi 1, 2, 4, 8)

**Latar belakang.** Di paper, ekstraksi multi-skala adalah komponen dengan manfaat paling jelas
(+0,0034 Macro ROC-AUC dibanding single-scale; CI 95% tidak memuat nol). Baseline memakai tiga cabang
Conv1D (kernel 7) dengan dilasi 1, 2, dan 4, yang melihat rentang 70, 130, dan 250 ms pada 100 Hz.

**Ide.** Tambah cabang keempat dengan dilasi 8 (rentang d × (k − 1) + 1 = 49 sampel = 490 ms).
Channel hasil fusi menjadi 4 × 32 = 128, sehingga `proj`, Mamba (d_model 128), dan MLP ikut menyesuaikan.
Perubahannya hanya satu argumen: `dilations=(1, 2, 4, 8)`.

**Hipotesis.** Skala yang lebih lebar menangkap konteks segmen ST–T yang lebih panjang,
sehingga Macro ROC-AUC naik.

**Biaya.** Parameter naik dari 121.149 menjadi 188.325 (+67.176, +55%). Kenaikan ini berasal dari
bertambahnya channel (96 → 128), bukan dari dilasinya (filter tetap berukuran 7).

**Kontrol.** Data, split, seed, optimizer, early stopping, dan pemilihan threshold sama dengan baseline.
Hanya argumen `dilations` yang berbeda.

**Kriteria.** Dianggap berhasil jika selisih Macro ROC-AUC berpasangan (5 seed) positif dan interval
kepercayaan 95%-nya tidak mencakup nol. Hasil negatif tetap dilaporkan.

## Hasil

Lima seed (42, 123, 456, 789, 2025), diuji pada fold 10. Nilai: rata-rata ± simpangan baku sampel.
Selisih dihitung berpasangan per seed (dil8 − baseline), CI 95% memakai distribusi t dengan n = 5.
Kolom Paper adalah Tabel 2 paper.

| Metrik | Paper | Baseline | dil8 | Selisih | CI 95% |
|---|---|---|---|---|---|
| Macro ROC-AUC | 0,8998 ± 0,0022 | 0,8997 ± 0,0032 | 0,8999 ± 0,0011 | +0,0002 | [−0,0037, +0,0040] |
| Micro ROC-AUC | 0,9119 ± 0,0052 | 0,9198 ± 0,0017 | 0,9199 ± 0,0011 | +0,0001 | [−0,0025, +0,0027] |
| Macro PR-AUC | 0,7651 ± 0,0036 | 0,7629 ± 0,0060 | 0,7651 ± 0,0021 | +0,0023 | [−0,0050, +0,0095] |
| Macro F1 | 0,7038 ± 0,0045 | 0,6987 ± 0,0072 | 0,7028 ± 0,0024 | +0,0042 | [−0,0050, +0,0133] |
| Micro F1 | 0,7474 ± 0,0074 | 0,7451 ± 0,0044 | 0,7487 ± 0,0027 | +0,0036 | [−0,0034, +0,0106] |
| Weighted F1 | 0,7494 ± 0,0039 | 0,7450 ± 0,0065 | 0,7487 ± 0,0019 | +0,0037 | [−0,0040, +0,0113] |
| Subset accuracy | 0,5691 ± 0,0143 | 0,5697 ± 0,0139 | 0,5751 ± 0,0087 | +0,0054 | [−0,0103, +0,0210] |

| | Baseline | dil8 | Selisih |
|---|---|---|---|
| Parameter | 121.149 | 188.325 | +67.176 (+55%) |
| Latensi (ms/rekaman, batch 1, GPU T4) | 2,398 | 2,434 | +0,036 |

Latensi paper diukur pada GPU berbeda, jadi tidak dibandingkan langsung.

## Kesimpulan

- **Kriteria tidak terpenuhi.** CI 95% selisih memuat nol pada ketujuh metrik, termasuk Macro ROC-AUC
  (+0,0002; CI [−0,0037, +0,0040]).
- Selisih F1, PR-AUC, dan subset accuracy yang sedikit positif masih berada dalam rentang noise antar-seed
  sehingga tidak diklaim sebagai peningkatan.
- Menambah cabang dilasi 8 tidak memberi manfaat terukur, dengan biaya +55% parameter.
- Simpangan baku dil8 tampak lebih kecil daripada baseline pada sebagian besar metrik. Dengan hanya 5 seed,
  ini dicatat sebagai pengamatan deskriptif, bukan klaim.
- Kemungkinan penjelasan (belum diuji): dilasi 1, 2, 4 sudah menutup rentang yang relevan untuk QRS dan ST–T;
  Mamba setelah front-end sudah menangkap konteks panjang sehingga skala tambahan redundan; kapasitas
  tambahan tanpa data tambahan tidak membantu.

## Cara menjalankan

```
python -m experiments.dil8.train --data data/ptbxl100.npz --seeds 42 123 456 789 2025
```

Hasil per seed tersimpan di `results/dil8/seed_<seed>.json`. Seed yang sudah selesai dilewati.
Baseline pembanding ada di `results/baseline/`.

## Berkas

- `model.py`: `Dil8`, subclass `MSCAMamba` dengan `dilations=(1, 2, 4, 8)`.
- `train.py`: menjalankan `src.engine.run` dengan model tersebut.
