# Asumsi Implementasi Baseline

## Dicek lewat jumlah parameter
`tests/test_model.py` mereproduksi tiga angka di Tabel 4 paper secara persis.

| Bagian | Parameter | Sumber |
|---|---|---|
| 3 x Conv1d(12->32, k=7, bias) | 8.160 | teks paper |
| 3 x BatchNorm1d(32) | 192 | **asumsi** |
| 3 x SE (32->8->32, bias) | 1.656 | r=4 ada di Gambar 2 |
| Linear(96->96) setelah concat | 9.312 | **asumsi** |
| 2 x LayerNorm(96) | 384 | Pers. 2 dan 6 |
| Mamba (d_state=16, d_conv=4, expand=2) | 68.160 | teks paper |
| MLP 192->128->64->5 | 33.285 | Gambar 2 |
| **Total** | **121.149** | Tabel 4 |

- Tanpa SE: 119.493 (cocok).
- Tanpa SE dan Mamba: 51.141 (cocok; hanya LayerNorm akhir yang tersisa).

**Catatan jujur soal Linear(96->96).** Teks paper (3.5) menyebut hasil fusi langsung masuk
ke tahap sekuensial dan tidak menyebut proyeksi. Tanpa lapisan ini jumlah parameter tidak
cocok. Kecocokan angka mendukung asumsi ini, tetapi tidak membuktikan penulis memakainya
(Conv1d 1x1 akan memberi jumlah yang sama).

## Asumsi yang tidak bisa dicek lewat parameter
| Hal | Pilihan |
|---|---|
| Aktivasi cabang conv | ReLU, urutan Conv -> BatchNorm -> ReLU -> SE |
| Padding | "same" (3 x dilation), T tetap 1000 |
| Dropout setelah Mamba | 0,1 |
| Dropout MLP | 0,3 |
| Inisialisasi | default PyTorch / mamba-ssm |
| Scheduler, gradient clipping, AMP, augmentasi | tidak dipakai |
| Label | semua kode diagnostik (termasuk likelihood 0); rekaman tanpa superclass dibuang |
| Batch evaluasi | 64 (tidak memengaruhi metrik) |

## Yang tidak direproduksi
Ablasi single-scale (114.813) dan BiMamba versi paper (214.077) tidak diimplementasikan
karena struktur persisnya tidak dijelaskan.
