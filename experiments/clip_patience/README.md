# Eksperimen: gradient clipping + patience 10

**Perubahan** terhadap baseline: `clip_grad_norm_` dengan max_norm 1.0, dan patience early
stopping 7 -> 10. Data, split, seed, arsitektur (121.149 parameter), dan optimizer sama.

**Menjalankan:** `python -m experiments.clip_patience.train`

`Eksperimen1_MSCA_Mamba.ipynb` adalah notebook asli tempat hasil ini diperoleh di Colab.
`train.py` ditulis ulang setelahnya dari dua perubahan yang sama agar bisa dijalankan dari
repo ini.

## Hasil (5 seed, dibandingkan dengan `results/baseline`)
Lihat [comparison_clip_patience.md](../../results/comparison_clip_patience.md).
