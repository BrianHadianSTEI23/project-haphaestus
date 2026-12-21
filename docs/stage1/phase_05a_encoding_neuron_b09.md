# Fase 5A — Pengodean Masukan Visual & Dinamika Neuron (B09)

## Status: `DONE`

| Modul | Visual Encoding | Neuron | `val_mse` | Cosine Sim | Firing Rate |
|---|---|---|---:|---:|---:|
| `E1` | `direct` | `lif` | `0.9172` | `0.4776` | `0.347` |
| `E1` | `direct` | **`lnm`** | **`0.8980`** | **`0.4831`** | **`0.303`** |
| `E1` | `rate` | `lif` | `1.1938` | `0.2497` | `0.293` |
| `E1` | `rate` | `lnm` | `1.1200` | `0.3086` | `0.251` |
| `E1` | `ttfs` | `lif` | `1.0398` | `0.3745` | `0.305` |
| `E1` | `ttfs` | `lnm` | `1.0158` | `0.3846` | `0.266` |
| `E2` | n/a | `lif` | `0.4911` | `0.7021` | `0.342` |
| `E2` | n/a | **`lnm`** | **`0.4807`** | **`0.7037`** | **`0.331`** |
| `P1` | n/a | **`lif`** | **`0.9902`** | **`0.4055`** | `0.315` |
| `P1` | n/a | `lnm` | `1.0354` | `0.3868` | `0.306` |

## Temuan Utama
- **`direct` mengungguli `ttfs` dan `rate`** pada kedua model neuron.
- **LNM (polinomial derajat 2, Horner)** meningkatkan akurasi sekaligus menekan firing rate pada encoder (`E1` & `E2`).

## Artefak
- `results/stage1/pretrained_hjepa/phase_05a_encoding_neuron_b09/b09_results.csv`
