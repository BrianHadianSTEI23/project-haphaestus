# STAGE 1 MASTER LOG — Seleksi Arsitektur Hibrida ANN–SNN untuk World Model H-JEPA

**Proyek:** Perancangan dan Evaluasi Akselerator FPGA Berbasis Arsitektur Hibrida ANN–SNN untuk World Model H-JEPA pada Navigasi Kendaraan Otonom  
**Mahasiswa:** Brian Albar Hadian (NIM 13523048, STEI ITB)  
**Repositori / Branch:** `project-haphaestus` / `phase-1` (lokal, tanpa commit/push)  
**Tanggal Eksekusi:** 2026-12-19  
**Source Tag Aktif:** `pretrained_hjepa` (**checkpoint resmi Zhang et al., 2026 terunduh & tervalidasi**)  
**Checkpoint Resmi:** `checkpoints/raw/pretrained_hjepa/ant/ant_hjepa_l3/seed42/ant_hjepa_l3_object.ckpt` (`SHA-256: c55d9835d6c774da4363c45f8c390c8abed5a496282dd5b9815615e417f69f99`)  
**Dataset Evaluasi:** `jepa-world-models/h-jepa :: eval_trajs/ant/expert_grid_d3_n50.pt` (50 episode Visual AntMaze nyata; `cal` ep 0–19 [32 window], held-out `val` ep 20–49 [48 window])  
**Perangkat:** NVIDIA GeForce RTX 3050 Laptop GPU (CUDA)  

---

## Ringkasan Status Eksekusi (Fase 0 – Fase 6)

| Fase | Paket Kerja | Status | Bukti Utama |
|---|---|---|---|
| **Fase 0** | B01 (Kontrak Bundle, Validator, Spec Karol, Protokol) | `DONE` | 8/8 unit test PASS, [HJEPA_PARAMETER_FORMAT_SPEC_FOR_KAROL.md](file:///home/brian-hadian/vs-code-data/hdl/project-haphaestus/docs/stage1/HJEPA_PARAMETER_FORMAT_SPEC_FOR_KAROL.md) |
| **Fase 1** | B02 (Baseline ANN Pretrained `ant_hjepa_l3`) | `DONE` | `eps_pred_ann`: L1=`0.3729`, L2=`0.1931`, L3=`0.3458`, **agg=`0.3039`**; `erank`: 81.9 / 60.8 / 46.0 |
| **Fase 2A–2D** | B03–B06 (LIF/LNM, Encoders, Conversion, 8 Spiking Transformer) | `DONE` | 25/25 unit test PASS |
| **Fase 3** | B07 (HybridHJEPA & Harness Swappable) | `DONE` | 3/3 unit test PASS (termasuk *zero-code-change bundle swap*) |
| **Fase 4** | B08 (Penyaringan 512 Alokasi / 1.024 Kombinasi Visual) | `DONE` | `all_candidates.csv` (1.024 baris), `shortlist.json` (8 kandidat), `pareto_front.png` |
| **Fase 5A** | B09 (Direct/Rate/TTFS & LIF/LNM Horner) | `DONE` | `direct + LNM` terbaik pada `E1` (`0.8980`, FR=`0.303`) |
| **Fase 5B** | B10 (8 Kombinasi Internal SNN, fixed Yao MLP) | `DONE` | Terbaik: **`LIF + SDSA + Multi-LRA`** (`val_mse=0.9456`, `cos=0.4261`, FR=`0.433`) |
| **Fase 6A** | B11 (Tanpa-KD vs KD, teacher beku) | `DONE` | Tanpa-KD: `0.9456` (`cos=0.4261`) vs KD: `0.9624` (`cos=0.4378`, +0.0117) |
| **Fase 6B** | B12 (Seleksi Akhir & Pembekuan Tahap I) | `DONE` | `results/stage1/pretrained_hjepa/frozen_stage1_model/` (`ready_for_b13_profiling: true`) |

---

## Checklist Transisi ke Parameter Karol (`karol_jetauto_v1`)

1. Kirim [HJEPA_PARAMETER_FORMAT_SPEC_FOR_KAROL.md](file:///home/brian-hadian/vs-code-data/hdl/project-haphaestus/docs/stage1/HJEPA_PARAMETER_FORMAT_SPEC_FOR_KAROL.md) kepada Karol.
2. Validasi bundle:
   ```bash
   python -m src.stage1.checkpoints.validate_bundle --bundle checkpoints/bundles/karol_jetauto_v1
   ```
3. Jalankan ulang Tahap I tanpa mengubah satu baris pun kode inti:
   ```bash
   python -m src.stage1.harness.run_stage1 \
     --checkpoint-bundle checkpoints/bundles/karol_jetauto_v1 \
     --protocol configs/stage1/protocol_b01.yaml
   ```
