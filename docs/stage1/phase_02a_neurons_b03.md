# Fase 2A — Primitif Neuron SNN: LIF & Polynomial LNM (B03)

## 1. Identitas & Referensi Proposal
- **Fase:** Fase 2A | **Paket Kerja:** B03 | **Acuan:** Bab II.6, Bab II.7 (Pers. II.15–II.16), Lampiran A.1 (B03).

## 2. Tujuan Langkah
Mengimplementasikan neuron LIF (*reset-by-subtraction*) dan polynomial LNM ($N \in \{2,3\}$) dengan evaluasi skema Horner dan mode `freeze_coefficients()`.

## 3. Artefak Kode & Konfigurasi
- `src/stage1/neurons/surrogate.py`
- `src/stage1/neurons/lif.py`
- `src/stage1/neurons/lnm.py`
- `tests/stage1/test_phase2a_neurons_b03.py`

## 4. Rancangan & Eksekusi Pengujian
```bash
.venv/bin/pytest tests/stage1/test_phase2a_neurons_b03.py -v
```

## 5. Hasil Aktual & Bukti
- **PASS:** 4/4 test lulus (spike biner `{0,1}`, reset-by-subtraction, ekuivalensi Horner vs polinomial langsung `< 1e-5`, ekuivalensi LNM $N=1, c_0=0, c_1=\beta$ terhadap LIF `< 1e-6`, aliran gradien ATan tanpa NaN/Inf, dan `freeze_coefficients()`).

## 6. Status Gerbang Verifikasi (Gate Check)
- [x] LIF & LNM terverifikasi 100% PASS
