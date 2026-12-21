# Fase 0 — Audit Workspace, Kontrak Parameter Kanonik, & Protokol B01

## 1. Identitas & Referensi Proposal
- **Fase:** Fase 0 | **Paket Kerja:** B01 | **`source_tag`:** `pretrained_hjepa` (aset eksternal belum tersedia)
- **Acuan Proposal:** Bab I.4 (Batasan Masalah), Bab II.3 (H-JEPA), Lampiran A.1 (B01), Lampiran A.2 (Spesifikasi JetAuto).

## 2. Tujuan Langkah
Membangun kontrak parameter kanonik (*plug-and-play*) antara checkpoint pretrained H-JEPA, parameter pelatihan Karol (MuJoCo/JetAuto), dan seluruh pipeline Tahap I; menyediakan validator CLI, adapter, protokol beku `protocol_b01.yaml`, serta dokumen handoff untuk Karol.

## 3. Artefak Kode & Konfigurasi
- `configs/stage1/schemas/model_manifest.schema.json` — skema formal JSON Schema untuk `model_manifest.yaml`.
- `configs/stage1/protocol_b01.yaml` — protokol beku B01 (seed, metrik, stride `(1,2,2)`, `active_checkpoint_bundle`).
- `src/stage1/checkpoints/schema.py` — dataclasses, validasi skema, dan generator kunci kanonik 9 modul (`E1..E3`, `A1..A3`, `P1..P3`).
- `src/stage1/checkpoints/ann_hjepa.py` — model ANN H-JEPA 3-tingkat dinamis berbasis manifest.
- `src/stage1/checkpoints/loader.py` — loader kanonik `strict=True` untuk `.safetensors` / `.pt` (`weights_only=True`).
- `src/stage1/checkpoints/validate_bundle.py` — CLI validator mandiri.
- `src/stage1/checkpoints/adapters/pretrained_hjepa_adapter.py` — adapter konversi checkpoint mentah H-JEPA (Zhang et al., 2026) ke bundle kanonik.
- `docs/stage1/HJEPA_PARAMETER_FORMAT_SPEC_FOR_KAROL.md` — spesifikasi lengkap siap kirim untuk Karol.

## 4. Rancangan & Eksekusi Pengujian
Command:
```bash
.venv/bin/pytest tests/stage1/test_phase0_protocol_and_bundle_contract.py -v
```
Test cases: validitas skema & protokol, bundle valid PASS, missing key FAIL, wrong shape FAIL, stride bukan `(1,2,2)` FAIL, NaN weights FAIL, **Zero-Code-Change Swap** (64×64 4-DoF vs JetAuto 120×160 3-DoF), dan penolakan prototipe lama 2-tingkat.

## 5. Hasil Aktual & Bukti
- **PASS:** 8/8 pengujian lulus (`2.05s`) menggunakan fixture `[SYNTHETIC_UNIT_TEST_ONLY]`.
- **Audit aset lokal:** `world_models_fpga/checkpoints_v4/hjepa_best.pt` teridentifikasi sebagai prototipe lama 2-tingkat Conv+MLP (bukan H-JEPA 3-tingkat Zhang et al., 2026).

## 6. Status Gerbang Verifikasi (Gate Check)
- [x] Skema & `protocol_b01.yaml` valid
- [x] Adapter & loader kanonik dinamis bebas hardcode
- [x] Validator CLI berfungsi & menolak bundle cacat
- [x] `HJEPA_PARAMETER_FORMAT_SPEC_FOR_KAROL.md` siap kirim
- [x] Semua test Fase 0 PASS
