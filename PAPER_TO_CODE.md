# Peta Paper ke Kode

Paper: D. Cetintas, "MSCA-Mamba", *Diagnostics* 2026, 16(19), 3135.

## Data dan protokol
| Paper | Isi | File : fungsi/kelas |
|---|---|---|
| §3.1 | 5 superclass, multi-label, PTB-XL 100 Hz | `src/data.py` : `build_labels`, `main` |
| §3.1 | Split per pasien: fold 1–8 / 9 / 10 | `src/data.py` : `split_masks` |
| Tabel 1 | Jumlah label per split | `src/data.py` : `PAPER_COUNTS`, `check_counts` |
| §3.2 | z-score per lead per rekaman, tanpa filter | `src/data.py` : `zscore` |

## Arsitektur (Gambar 2)
| Paper | Isi | File : fungsi/kelas |
|---|---|---|
| §3.3 | 3 Conv1d k=7, dilasi 1/2/4, 32 channel | `src/model.py` : `MSCAMamba.branches` |
| §3.4 | SE per cabang, r=4 | `src/model.py` : `SEBlock` |
| Pers. 1 | `F = Concat(F1,F2,F3)` | `MSCAMamba.forward` : `torch.cat(..., dim=1)` |
| §3.5 | Transpose [B,96,T] -> [B,T,96] | `forward` : `f.transpose(1, 2)` |
| (tidak di teks) | Linear 96->96, asumsi dari jumlah parameter | `MSCAMamba.proj` |
| Pers. 2 | `x2 = LN(x1)` | `forward` : `self.norm(z)` |
| Pers. 3 | `H = Mamba(x2)`, d_state=16, d_conv=4, expand=2 | `sequence`, `src/mamba_layer.py` : `make_mamba` |
| Pers. 4 | `H = Dropout(H)` | `forward` : `self.dropout` |
| Pers. 5 | `Y = x1 + H` | `forward` : `z + ...` |
| Pers. 6 | `O = LN_final(Y)` | `forward` : `self.norm_final` |
| §3.7 | GAP dan GMP -> 192 | `forward` : `z.mean`, `z.amax` |
| Gambar 2 (7) | MLP 192->128->64->5 | `MSCAMamba.head` |

## Training dan evaluasi
| Paper | Isi | File : fungsi |
|---|---|---|
| §4 | AdamW 1e-4, wd 1e-4, batch 16, 30 epoch | `src/engine.py` : `train_one` |
| §4 | BCEWithLogitsLoss tanpa bobot kelas | `train_one` |
| §4 | Early stopping val Macro ROC-AUC, patience 7, min_delta 1e-4 | `train_one` |
| §4 | Seed 42, 123, 456, 789, 2025 | `src/engine.py` : `SEEDS`, `set_seed`, `run` |
| §3.7 | Threshold per kelas 0,05–0,95 dari validation | `src/metrics.py` : `best_thresholds` |
| §4 | ROC-AUC, PR-AUC, F1, precision, recall, subset accuracy | `src/metrics.py` : `evaluate` |
| Tabel 8 | Latensi batch 1 | `src/engine.py` : `latency_ms` |
| Tabel 4 | Jumlah parameter 121.149 / 119.493 / 51.141 | `tests/test_model.py` |

Tanpa algoritma pseudocode di paper. Ablasi Tabel 4–7 tidak dilatih ulang (hanya jumlah
parameter Tabel 4 yang diperiksa). Asumsi lengkap: `docs/ASUMSI.md`.
