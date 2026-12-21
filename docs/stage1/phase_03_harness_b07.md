# Fase 3 — Harness Eksperimen Swappable & Perakitan Model Hibrida (B07)

## 1. Identitas & Referensi Proposal
- **Fase:** Fase 3 | **Paket Kerja:** B07 | **Acuan:** Bab III.2.1, Lampiran A.1 (B07), Lampiran C.1.

## 2. Tujuan Langkah
Membangun `HybridHJEPA` builder ($2^9 = 512$ alokasi; $1.024$ konfigurasi visual) dan *single entry-point runner* `run_stage1.py` yang mendukung *zero-code-change bundle swap*.

## 3. Artefak Kode & Konfigurasi
- `src/stage1/hybrid_model.py`
- `src/stage1/metrics.py`
- `src/stage1/harness/run_stage1.py`
- `tests/stage1/test_phase3_harness_b07.py`

## 4. Rancangan & Eksekusi Pengujian
```bash
.venv/bin/pytest tests/stage1/test_phase3_harness_b07.py -v
```

## 5. Hasil Aktual & Bukti
- **PASS:** Enumerasi tepat 512 alokasi & 1.024 konfigurasi visual unik, lintas-batas all-ANN/all-SNN/mixed valid, serta uji **end-to-end bundle swap** (`synthetic_pretrained_like` vs `synthetic_karol_jetauto_like`) berhasil dengan output terisolasi per `source_tag`.

## 6. Cara Menjalankan Ulang Tahap I Saat Parameter Karol Tersedia
```bash
python -m src.stage1.harness.run_stage1 \
  --checkpoint-bundle checkpoints/bundles/karol_jetauto_v1 \
  --protocol configs/stage1/protocol_b01.yaml
```
