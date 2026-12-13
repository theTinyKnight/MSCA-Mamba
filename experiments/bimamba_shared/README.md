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
