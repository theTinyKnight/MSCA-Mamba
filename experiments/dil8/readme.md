## Hasil (5 seed, selisih berpasangan dil8 − baseline)

| Metrik        | Baseline        | dil8            | Selisih | CI 95%             |
| ------------- | --------------- | --------------- | ------- | ------------------ |
| Macro ROC-AUC | 0.8997 ± 0.0032 | 0.8999 ± 0.0011 | +0.0002 | [-0.0037, +0.0040] |
| Macro PR-AUC  | 0.7629 ± 0.0060 | 0.7651 ± 0.0021 | +0.0023 | [-0.0050, +0.0095] |
| Macro F1      | 0.6987 ± 0.0072 | 0.7028 ± 0.0024 | +0.0042 | [-0.0050, +0.0133] |

Parameter: 121.149 -> 188.325 (+55%). Latensi: 2,40 -> 2,43 ms/rekaman.

**Kesimpulan.** Kriteria tidak terpenuhi: CI 95% selisih Macro ROC-AUC memuat nol pada semua
metrik. Menambah cabang dilasi 8 tidak memberi manfaat terukur dengan biaya +55% parameter.
Hasil negatif ini dilaporkan apa adanya.
