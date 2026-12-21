# Fase 5B — 8 Kombinasi Arsitektur Internal SNN (B10)

## Status: `DONE` (seluruh $2 \times 2 \times 2 = 8$ kombinasi pada `P1`, fixed `yao_spike_mlp`)

| Neuron | Attention | Residual | `val_mse` | Cosine Sim | Firing Rate |
|---|---|---|---:|---:|---:|
| **`lif`** | **`sdsa`** | **`multi_lra`** | **`0.9456`** | **`0.4261`** | `0.433` |
| `lif` | `qk` | `multi_lra` | `0.9533` | `0.4239` | `0.533` |
| `lnm` | `qk` | `multi_lra` | `0.9662` | `0.4256` | `0.530` |
| `lnm` | `sdsa` | `multi_lra` | `0.9715` | `0.4186` | `0.459` |
| `lif` | `sdsa` | `yao_ms` | `0.9902` | `0.4055` | `0.315` |
| `lnm` | `sdsa` | `yao_ms` | `1.0354` | `0.3868` | `0.306` |
| `lif` | `qk` | `yao_ms` | `1.0374` | `0.3952` | `0.349` |
| `lnm` | `qk` | `yao_ms` | `1.0576` | `0.3894` | `0.324` |

## Temuan Utama
- **`Multi-LRA` secara konsisten mengungguli `Yao-MS`** di keempat pasangan `(neuron, attention)` pada `P1`.
- Kombinasi pemenang MSE adalah **`LIF + SDSA + Multi-LRA`** (`0.9456`).

## Artefak
- `results/stage1/pretrained_hjepa/phase_05b_internal_snn_b10/b10_results.csv`
