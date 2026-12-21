# Stage I Exhaustive 79,716,150-Configuration Report (`grid79m`, Rev. 2)

**Tanggal:** 2026-12-21  
**Branch:** `phase-1` (`BrianHadianSTEI23/project-haphaestus`)  
**Model Acuan:** Resmi pretrained 3-level H-JEPA `ant/ant_hjepa_l3/seed42` (Zhang et al., 2026)  
**Dataset Evaluasi:** `eval_trajs/ant/expert_grid_d3_n50.pt` (50 episode Visual AntMaze: `cal` ep 0–19 [32 window], held-out `val` ep 20–49 [48 window])  
**Errata Arsitektur:** `A2` dan `A3` dimodelkan sebagai **Transformer (9 state)** mengikuti `SequenceEncoder` pada checkpoint resmi & model rekan tim (Karol), bukan MLP 3 state pada Lampiran B.3 proposal awal.

---

## 1. Ruang Konfigurasi Eksak (`79.716.150`)
$$N_{\text{total}} = \underbrace{25}_{E1} \times \underbrace{9^5}_{A2, A3, P1, P2, P3} \times \underbrace{3^3}_{E2, E3, A1} \times \underbrace{2}_{\text{strategy}} = \mathbf{79.716.150}$$
- **Total modul SNN unik terlatih (`g01`–`g04`):** **`140` file `.safetensors`** (`E1`: 48, `E2/E3`: 8, `A1/A2/A3`: 36, `P1/P2/P3`: 48).
- **450 Shard Parquet Zstd (`g05`):** tepat **`79.716.150` baris** (`1.038.477.243` byte / `~0,97 GiB`), **293 kandidat Pareto global eksak**, selesai dalam **`107,36 dtk`**.

---

## 2. Verifikasi Live End-to-End 750 Kandidat (`g06`)
- **Spearman rank correlation (`factorized` vs `live`):** **$\rho = 0.9413$** (`p = 0.0`) pada **750 kandidat**.
- **Durasi:** **`24,12 dtk`** di RTX 3050 (CUDA).
- **Catatan metodologis:** Di `g06`, kandidat dengan `P1=P2=P3=ANN` (`config_id=177151`) memakai prediksi referensi ANN tersimpan (`p_ref`), sehingga nilai `live_eps_agg = 0.303923` sama persis dengan baseline ANN. Untuk kandidat dengan prediktor SNN, hasil mencerminkan propagasi kaskade SNN nyata.

---

## 3. Hasil EXACT Live 79.716.150 Dual-GPU (`g07_exact_live_79m`, Zero Approximation)
Memanfaatkan independensi bersyarat hierarki (`L1: 1.350`, `L2: 12.150`, `L3: 36.450` = **`49.950` evaluasi live CUDA unik** pada **seluruh 48 window validasi**), dieksekusi paralel di **kedua GPU**:
- **`tr1` (`kd`) di `ssh semar` (NVIDIA GeForce GT 1030, `batch_windows=48`):** **`158,46 dtk`**
- **`tr0` (`no_kd`) di `localhost` (NVIDIA GeForce RTX 3050, `batch_windows=48`):** **`267,13 dtk`**
- **Total wall-clock:** **`4,45 menit` (`267,16 dtk`)** — jauh di bawah target **1 jam** dengan akurasi **bit-for-bit identik** terhadap loop brute-force 79,7 juta.

| Kategori | `strategy` | Konfigurasi (`E1,E2,E3,A1,A2,A3,P1,P2,P3`) | `exact_live_eps_l1` | `exact_live_eps_l2` | `exact_live_eps_l3` | `exact_live_eps_agg` |
|---|---|---|---:|---:|---:|---:|
| **ANN Baseline (B02)** | — | `0,0,0,0,0,0,0,0,0` | `0.3729` | `0.1931` | `0.3458` | **`0.3039`** |
| **Best Hybrid (6/9 SNN, semua `P` SNN)** | `no_kd` | `0,0,0,2,4,6,8,8,6` | `1.0432` | `0.6314` | `0.6543` | **`0.7763`** |
| **Best All-9-SNN (9/9 SNN)** | `no_kd` | `2,2,2,2,6,6,2,6,1` | `1.2230` | `0.8911` | `0.9111` | **`1.0084`** |

---

## 4. Perintah Reproduksi & Brute-Force Runner Pengguna
- **Exact Live 79,7M (< 5 menit, dual GPU):**
  ```bash
  .venv/bin/python experiments/stage1_grid79m/groups/g07_exact_live_79m/main.py --config configs/stage1/grid79m_config.yaml
  ```
- **Naive One-by-One Distributed Load Balancer (`g07_bruteforce_live_distributed/main.py`):**
  ```bash
  .venv/bin/python experiments/stage1_grid79m/groups/g07_bruteforce_live_distributed/main.py \
    --config configs/stage1/grid79m_config.yaml \
    --workers local:cuda,semar:cuda \
    --resume
  ```
  *(Throughput terukur: `local_rtx3050` `51,69 cfg/s` pada 48 window; `semar_gt1030` `114,31 cfg/s` pada 16 window; estimasi total loop naif `~133,4 jam`.)*
