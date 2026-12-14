# Eksperimen: Shared-Weight BiMamba

**Latar belakang.** Di paper, BiMamba menaikkan Macro ROC-AUC (0,8998 -> 0,9047) tetapi
parameter naik dari 121.149 menjadi 214.077. Paper menyarankan penelitian lanjutan
tentang formulasi dua arah yang lebih hemat parameter.

**Ide.** Satu blok Mamba dipakai dua kali (urutan maju dan urutan terbalik), lalu kedua
keluaran digabung dengan gate per channel yang dipelajari:
`H = a * H_maju + (1 - a) * H_mundur`, dengan `a = sigmoid(g)`, `g` berukuran 96.

**Hipotesis.** Macro ROC-AUC naik mendekati BiMamba dengan hanya +96 parameter (121.245).

**Biaya.** Mamba dijalankan dua kali, jadi latensi diperkirakan naik.

**Kontrol.** Data, split, seed, optimizer, early stopping, dan pemilihan threshold sama
dengan baseline; hanya method `sequence()` yang berbeda.

**Kriteria.** Dianggap berhasil jika selisih Macro ROC-AUC berpasangan (5 seed) positif
dan interval kepercayaan 95%-nya tidak mencakup nol. Hasil negatif tetap dilaporkan.

## Hasil (5 seed)
| Metrik | Baseline | Shared BiMamba | Selisih (CI 95%) |
|---|---|---|---|
| Macro ROC-AUC | 0,8997 ± 0,0032 | 0,8975 ± 0,0020 | −0,0022 [−0,0043; −0,0002] |
| Macro PR-AUC | 0,7629 ± 0,0060 | 0,7607 ± 0,0034 | −0,0022 [−0,0071; +0,0028] |
| Macro F1 | 0,6987 ± 0,0072 | 0,6987 ± 0,0024 | +0,0001 [−0,0062; +0,0064] |

Latensi: 2,40 -> 3,45 ms/rekaman (diukur di Colab, bervariasi antar-seed).

**Kesimpulan.** Hipotesis tidak terbukti. Macro ROC-AUC sedikit turun dan latensi naik.
Kemungkinan penyebab (belum diuji): satu set bobot harus melayani dua arah sekaligus, atau
GAP/GMP sudah merangkum seluruh rekaman sehingga konteks dua arah tidak banyak menambah.
Selisihnya kecil dan CI dari 5 seed bersifat deskriptif.
