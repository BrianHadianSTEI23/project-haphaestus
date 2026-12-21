# Fase 2C — Konversi ANN-ke-SNN, Kalibrasi Per Lapisan & Continuous Readout (B05)

## 1. Identitas & Referensi Proposal
- **Fase:** Fase 2C | **Paket Kerja:** B05 | **Acuan:** Bab II.8 (Pers. II.17–II.18), Lampiran A.1 (B05).

## 2. Tujuan Langkah
Memetakan bobot kanonik ANN ke modul SNN padanannya dan mengkalibrasi `v_th`, `u0`, `readout_scale`, dan bias untuk meminimalkan $\|A^{(\ell)} - \Phi^{(\ell)}\|_2^2$.

## 3. Artefak Kode & Konfigurasi
- `src/stage1/conversion/weight_mapping.py`
- `src/stage1/conversion/calibration.py`
- `tests/stage1/test_phase2c_conversion_b05.py`

## 4. Rancangan & Eksekusi Pengujian
```bash
.venv/bin/pytest tests/stage1/test_phase2c_conversion_b05.py -v
```

## 5. Hasil Aktual & Bukti
- **PASS:** 2/2 test lulus (pemetaan bobot seluruh keluarga modul tanpa mismatch, penurunan MSE pasca-kalibrasi, dan uji variasi $T \in \{2, 4, 8\}$).

## 6. Status Gerbang Verifikasi (Gate Check)
- [x] Pemetaan bobot & kalibrasi B05 PASS
