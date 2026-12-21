# Fase 2B — Jalur State Encoder, Action Encoder SNN & Pengodean Visual (B04)

## 1. Identitas & Referensi Proposal
- **Fase:** Fase 2B | **Paket Kerja:** B04 | **Acuan:** Bab II.6, Lampiran B.1–B.3 (Gambar B.1–B.3).

## 2. Tujuan Langkah
Mengimplementasikan `DirectInputEncoder`, `RateCodingEncoder`, `TTFSEncoder`, serta `LatentEncoderMLPSNN` ($E^{(2)}, E^{(3)}$) dan `ActionEncoderMLPSNN` ($A^{(1..3)}$) berbasis manifest.

## 3. Artefak Kode & Konfigurasi
- `src/stage1/encoders/visual_encoding.py`
- `src/stage1/encoders/state_encoders.py`
- `src/stage1/encoders/action_encoders.py`
- `tests/stage1/test_phase2b_encoders_b04.py`

## 4. Rancangan & Eksekusi Pengujian
```bash
.venv/bin/pytest tests/stage1/test_phase2b_encoders_b04.py -v
```

## 5. Hasil Aktual & Bukti
- **PASS:** 5/5 test lulus (termasuk uji kompatibilitas bentuk tensor pada dua spesifikasi manifest berbeda: `pretrained_like` dan `jetauto_like`).

## 6. Status Gerbang Verifikasi (Gate Check)
- [x] Ketiga pengodean visual & seluruh encoder SNN PASS
