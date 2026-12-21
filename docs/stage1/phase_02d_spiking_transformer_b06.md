# Fase 2D — Alternatif Spiking Transformer (B06)

## 1. Identitas & Referensi Proposal
- **Fase:** Fase 2D | **Paket Kerja:** B06 | **Acuan:** Bab II.10, Lampiran B.1, B.4–B.6.

## 2. Tujuan Langkah
Mengimplementasikan `SpikingSDSA`, `SpikeQKAttention` (`qkta`/`qkca` tanpa `v_proj`), fixed `YaoSpikeMLP`, `YaoMembraneShortcut`, dan `MultiLRA` (`AND`, `OR`, `XOR`, `IAND`) untuk seluruh $2 \times 2 \times 2 = 8$ kombinasi internal.

## 3. Artefak Kode & Konfigurasi
- `src/stage1/spiking_transformer/attention.py`
- `src/stage1/spiking_transformer/mlp.py`
- `src/stage1/spiking_transformer/residual.py`
- `src/stage1/spiking_transformer/blocks.py`
- `tests/stage1/test_phase2d_spiking_transformer_b06.py`

## 4. Rancangan & Eksekusi Pengujian
```bash
.venv/bin/pytest tests/stage1/test_phase2d_spiking_transformer_b06.py -v
```

## 5. Hasil Aktual & Bukti
- **PASS:** 14/14 test lulus (8 kombinasi internal forward+backward tanpa NaN/Inf, kausalitas ketat `diff == 0.0` pada SDSA & Q-K, tidak adanya `v_proj` pada Q-K, dan keluaran biner `{0,1}` pada kedua jenis residual).

## 6. Status Gerbang Verifikasi (Gate Check)
- [x] Seluruh 8 kombinasi Spiking Transformer PASS
