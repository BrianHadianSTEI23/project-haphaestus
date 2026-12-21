# Fase 6A — Evaluasi Knowledge Distillation vs Tanpa-KD (B11)

## Status: `DONE` (kombinasi terbaik B10: `LIF + SDSA + Multi-LRA`)

| Strategi | $\lambda_f$ | $\lambda_p$ | $\lambda_a$ | `val_mse` | Cosine Sim | Firing Rate |
|---|---:|---:|---:|---:|---:|---:|
| **`no_kd`** | `0.0` | `0.0` | `0.0` | **`0.9456`** | `0.4261` | **`0.433`** |
| `kd` | `0.5` | `1.0` | `0.0` | `0.9624` | **`0.4378`** | `0.455` |

## Analisis
- **KD meningkatkan penyelarasan arah kosinus (`+0.0117`)**, sedangkan **Tanpa-KD menghasilkan MSE sedikit lebih rendah (`0.9456` vs `0.9624`)** karena ukuran himpunan kalibrasi AntMaze terbatas (32 window).
- `lambda_attn = 0.0` diterapkan sesuai Bab II.9 karena SDSA tidak membentuk matriks perhatian $N \times N$ eksplisit.

## Artefak
- `results/stage1/pretrained_hjepa/phase_06a_kd_b11/b11_results.csv`
