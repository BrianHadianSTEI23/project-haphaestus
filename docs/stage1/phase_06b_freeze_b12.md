# Fase 6B — Seleksi Akhir & Pembekuan Arsitektur Tahap I (B12)

## Status: `DONE`

## Arsitektur Final Terbekukan (`pretrained_hjepa`)
- **Alokasi shortlist teratas:** `000100000` (1 modul SNN: `A1`, `eps_pred_agg=0.3403`, sparsitas `72.7%`, `1.12x` baseline ANN `0.3039`)
- **Konfigurasi internal SNN pemenang (`P1`):** `LIF + SDSA + Multi-LRA + Yao MLP (fixed)`, `no_kd`, $T=4$
- **SHA-256 bobot beku:** `3ba14cbcc2bb87c4b163723990f28a9cb55f6f301bf77eb273eb006d63a3fa53`
- **`ready_for_b13_profiling`:** `true`

## Artefak
- `results/stage1/pretrained_hjepa/frozen_stage1_model/frozen_config.yaml`
- `results/stage1/pretrained_hjepa/frozen_stage1_model/frozen_weights.safetensors`
- `results/stage1/pretrained_hjepa/frozen_stage1_model/final_comparison_table.csv`
- `results/stage1/pretrained_hjepa/frozen_stage1_model/final_comparison_table.md`
