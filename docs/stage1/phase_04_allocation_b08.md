# Fase 4 — Penyaringan Alokasi Modul ANN/SNN (B08)

## Status: `DONE` (1.024 Konfigurasi Nyata pada `ant_hjepa_l3`)

## Hasil Per-Modul Baseline SNN (`LIF + SDSA + Yao-MS + Yao MLP`, $T=4$)
| Modul | Encoding | `val_mse` | Cosine Sim | Firing Rate | Sparsitas |
|---|---|---:|---:|---:|---:|
| `A1` | n/a | **`0.1093`** | **`0.9611`** | `0.273` | **72.7%** |
| `A2` | n/a | `0.3657` | `0.8238` | `0.347` | 65.3% |
| `E3` | n/a | `0.4735` | `0.7515` | `0.362` | 63.8% |
| `E2` | n/a | `0.4911` | `0.7021` | `0.342` | 65.8% |
| `P2` | n/a | `0.6640` | `0.5647` | `0.308` | 69.2% |
| `P3` | n/a | `0.7198` | `0.5153` | `0.307` | 69.3% |
| `A3` | n/a | `0.8157` | `0.8859` | `0.491` | 50.9% |
| `E1` | `direct` | `0.9172` | `0.4776` | `0.347` | 65.3% |
| `P1` | n/a | `0.9902` | `0.4055` | `0.315` | 68.5% |
| `E1` | `ttfs` | `1.0398` | `0.3745` | `0.305` | 69.5% |
| `E1` | `rate` | `1.1938` | `0.2497` | `0.293` | 70.7% |

## Shortlist Pareto Teratas
- `000100000` (1 SNN: `A1`) — `eps_pred_agg=0.3403` (`1.12x ANN`), sparsitas `72.7%`
- `000110000` (2 SNN: `A1, A2`) — `eps_pred_agg=0.4622`, sparsitas `69.0%`
- `001110000` (3 SNN: `E3, A1, A2`) — `eps_pred_agg=0.6201`, sparsitas `67.3%`
- `001110011` (5 SNN: `E3, A1, A2, P2, P3`) — `eps_pred_agg=1.0814`, sparsitas `68.1%`

## Artefak
- `results/stage1/pretrained_hjepa/phase_04_allocation_b08/all_candidates.csv` (1.024 baris)
- `results/stage1/pretrained_hjepa/phase_04_allocation_b08/shortlist.json`
- `results/stage1/pretrained_hjepa/phase_04_allocation_b08/pareto_front.png`
