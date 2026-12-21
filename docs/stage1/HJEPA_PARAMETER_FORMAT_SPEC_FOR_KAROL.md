# Spesifikasi Standar Format Parameter H-JEPA (Handoff untuk Karol Yangqian Poetracahya)

**Dokumen ID:** `STAGE1-SPEC-KAROL-V1.0.0`  
**Skema Manifest:** `configs/stage1/schemas/model_manifest.schema.json` (`schema_version: "1.0.0"`)  
**Dari:** Brian Albar Hadian (NIM 13523048 — Tahap I Seleksi Arsitektur Hibrida ANN–SNN & Tahap II Akselerator FPGA KR260)  
**Untuk:** Karol Yangqian Poetracahya (NIM 13523093 — Pelatihan Offline H-JEPA pada MuJoCo & Hiwonder JetAuto)  

---

## 1. Ringkasan Alur Kolaborasi (*Plug-and-Play*)

Pipeline Tahap I dirancang **100% berbasis kontrak parameter kanonik** tanpa *hardcode* dimensi citra, dimensi laten, dimensi aksi, jumlah blok, maupun statistik normalisasi. Begitu Anda selesai melatih model H-JEPA tiga tingkat di MuJoCo/JetAuto:

1. **Ekspor** bobot & metadata dari skrip pelatihan Anda ke folder `checkpoints/bundles/karol_jetauto_v1/` memakai format pada dokumen ini.
2. **Validasi lokal** dengan `validate_bundle.py` sampai seluruh pemeriksaan berstatus `PASS`.
3. **Serahkan** folder bundle ke Brian. Brian cukup menjalankan satu perintah:
   ```bash
   python -m src.stage1.harness.run_stage1 \
     --checkpoint-bundle checkpoints/bundles/karol_jetauto_v1 \
     --protocol configs/stage1/protocol_b01.yaml
   ```
   **Tidak ada satu baris pun kode inti Tahap I yang perlu diubah.** Seluruh hasil evaluasi otomatis terisolasi di `results/stage1/karol_jetauto_v1/`.

---

## 2. Struktur Folder *Checkpoint Bundle* Wajib

Setiap bundle disimpan di `checkpoints/bundles/<source_tag>/` (mis. `karol_jetauto_v1`):

```text
checkpoints/bundles/karol_jetauto_v1/
├── model_manifest.yaml      # [WAJIB] Metadata arsitektur, normalisasi, provenance, SHA-256
├── weights.safetensors      # [WAJIB] Tensor murni state_dict (atau weights.pt weights_only=True)
└── reference_metrics.json   # [OPSIONAL] Metrik baseline ANN hasil pelatihan Karol untuk verifikasi
```

> **Catatan Format Bobot:** Sangat disarankan menggunakan **`weights.safetensors`**. Jika terpaksa menggunakan `.pt`, wajib menyimpan `state_dict` murni yang dapat dimuat dengan `torch.load(..., weights_only=True)`.

---

## 3. Larangan Keras pada File Checkpoint

Hal-hal berikut **TIDAK BOLEH** ada dalam file bobot dan akan langsung ditolak oleh `validate_bundle.py`:

- ❌ `torch.save(model, "model.pt")` (menyimpan objek/kelas Python kustom via *pickle*).
- ❌ Optimizer state, scheduler state, epoch counter, atau logger di dalam file bobot.
- ❌ Nilai `NaN`, `+Inf`, atau `-Inf` pada tensor mana pun.
- ❌ Masukan *depth* (kanal ke-4). Pipeline mewajibkan **RGB monokular 3 kanal** (`in_channels: 3`, `use_depth: false`).
- ❌ `temporal_strides` selain `[1, 2, 2]`.
- ❌ Prediktor non-kausal (`causal: false`).
- ❌ Nama kunci *state_dict* di luar tabel kanonik di Bagian 4.

---

## 4. Konvensi Penamaan Kunci Kanonik (`state_dict`) & Bentuk Tensor

Seluruh **9 modul** wajib memiliki awalan kunci `E1.`, `E2.`, `E3.`, `A1.`, `A2.`, `A3.`, `P1.`, `P2.`, `P3.` dengan bentuk tensor sebagai berikut.

Notasi:
- $C = 3$ (RGB monokular), $p$ = `E1.patch_size`, $d_1$ = `E1.embed_dim`, $h_1 = \text{round}(d_1 \cdot \text{mlp\_ratio})$
- $N_p = (H / p) \times (W / p)$ jumlah patch, $S_{E1} = N_p + 1$ (jika `use_cls_token: true`) atau $N_p$
- $i \in \{0, \dots, L-1\}$ indeks blok Transformer
- $M_{\text{ada}} \in \{4, 6\}$ (`adaln_spec.modulation_outputs`)

### 4.1 `E1` — State Encoder Visual (ViT)

| Kunci Kanonik | Bentuk Tensor | Keterangan |
|---|---|---|
| `E1.patch_embed.proj.weight` | `[d1, 3, p, p]` | Konvolusi patch embedding (`stride=p`) |
| `E1.patch_embed.proj.bias` | `[d1]` | Bias patch embedding |
| `E1.cls_token` | `[1, 1, d1]` | Wajib hanya jika `use_cls_token: true` |
| `E1.pos_embed` | `[1, S_E1, d1]` | Positional embedding |
| `E1.blocks.{i}.norm1.weight` / `.bias` | `[d1]` | LayerNorm pra-attention |
| `E1.blocks.{i}.attn.q_proj.weight` / `.bias` | `[d1, d1]` / `[d1]` | Proyeksi Query (bias opsional jika `qkv_bias: false`) |
| `E1.blocks.{i}.attn.k_proj.weight` / `.bias` | `[d1, d1]` / `[d1]` | Proyeksi Key (bias opsional jika `qkv_bias: false`) |
| `E1.blocks.{i}.attn.v_proj.weight` / `.bias` | `[d1, d1]` / `[d1]` | Proyeksi Value (bias opsional jika `qkv_bias: false`) |
| `E1.blocks.{i}.attn.out_proj.weight` / `.bias` | `[d1, d1]` / `[d1]` | Proyeksi keluaran attention (`W_O`) |
| `E1.blocks.{i}.norm2.weight` / `.bias` | `[d1]` | LayerNorm pra-MLP |
| `E1.blocks.{i}.mlp.fc1.weight` / `.bias` | `[h1, d1]` / `[h1]` | Linear 1 MLP |
| `E1.blocks.{i}.mlp.fc2.weight` / `.bias` | `[d1, h1]` / `[d1]` | Linear 2 MLP |
| `E1.norm.weight` / `.bias` | `[d1]` | LayerNorm akhir |
| `E1.out_proj.weight` / `.bias` | `[out_dim, d1]` / `[out_dim]` | Proyeksi ke ruang laten $z^{(1)}$ |

### 4.2 `E2`, `E3` — State Encoder Laten Komposisional (MLP, stride $s_2=s_3=2$)

Untuk `M` $\in \{\text{E2}, \text{E3}\}$ dengan `in_dim` = $D_{\ell-1} \times w_\ell$:

| Kunci Kanonik | Bentuk Tensor | Keterangan |
|---|---|---|
| `{M}.in_norm.weight` / `.bias` | `[in_dim]` | LayerNorm masukan |
| `{M}.fc1.weight` / `.bias` | `[hidden_dim, in_dim]` / `[hidden_dim]` | Linear 1 |
| `{M}.fc2.weight` / `.bias` | `[out_dim, hidden_dim]` / `[out_dim]` | Linear 2 |
| `{M}.out_norm.weight` / `.bias` | `[out_dim]` | LayerNorm keluaran $z^{(\ell)}$ |

### 4.3 `A1`, `A2`, `A3` — Action Encoder (MLP, stride $(1,2,2)$)

Untuk `M` $\in \{\text{A1}, \text{A2}, \text{A3}\}$:
- `A1.in_dim = action_dim * A1.interval_size`
- `A2.in_dim = A1.out_dim * A2.interval_size`
- `A3.in_dim = A2.out_dim * A3.interval_size`

| Kunci Kanonik | Bentuk Tensor | Keterangan |
|---|---|---|
| `{M}.fc1.weight` / `.bias` | `[hidden_dim, in_dim]` / `[hidden_dim]` | Linear 1 |
| `{M}.fc2.weight` / `.bias` | `[out_dim, hidden_dim]` / `[out_dim]` | Linear 2 |
| `{M}.out_norm.weight` / `.bias` | `[out_dim]` | LayerNorm keluaran $a^{(\ell)}$ |

### 4.4 `P1`, `P2`, `P3` — Causal Action-Conditioned Predictor (Transformer)

Untuk `M` $\in \{\text{P1}, \text{P2}, \text{P3}\}$ dengan $d_p$ = `embed_dim`, $h_p = \text{round}(d_p \cdot \text{mlp\_ratio})$:

| Kunci Kanonik | Bentuk Tensor | Keterangan |
|---|---|---|
| `{M}.in_proj.weight` / `.bias` | `[dp, in_dim]` / `[dp]` | Proyeksi $z^{(\ell)}$ ke embedding |
| `{M}.pos_embed` | `[1, max_seq_len, dp]` | Positional embedding temporal |
| `{M}.action_proj.weight` / `.bias` | `[dp, action_dim]` / `[dp]` | Proyeksi $a^{(\ell)}$ ke kondisi AdaLN |
| `{M}.blocks.{i}.norm1.weight` / `.bias` | `[dp]` | LayerNorm 1 |
| `{M}.blocks.{i}.adaln.linear.weight` / `.bias` | `[M_ada * dp, dp]` / `[M_ada * dp]` | Wajib jika `adaln_spec.enabled: true` |
| `{M}.blocks.{i}.attn.{q,k,v,out}_proj.weight` / `.bias` | `[dp, dp]` / `[dp]` | Attention kausal ($j \le i$) |
| `{M}.blocks.{i}.norm2.weight` / `.bias` | `[dp]` | LayerNorm 2 |
| `{M}.blocks.{i}.mlp.fc1.weight` / `.bias` | `[hp, dp]` / `[hp]` | Linear 1 MLP |
| `{M}.blocks.{i}.mlp.fc2.weight` / `.bias` | `[dp, hp]` / `[dp]` | Linear 2 MLP |
| `{M}.norm.weight` / `.bias` | `[dp]` | LayerNorm akhir |
| `{M}.out_proj.weight` / `.bias` | `[out_dim, dp]` / `[out_dim]` | Proyeksi keluaran prediksi $\hat{z}_{t+\Delta_\ell}^{(\ell)}$ |

---

## 5. Contoh `model_manifest.yaml` Lengkap untuk Target JetAuto/MuJoCo

```yaml
schema_version: "1.0.0"
source_tag: "karol_jetauto_v1"
synthetic_test_only: false
provenance:
  origin: "mujoco_jetauto_offline_training"
  author: "Karol Yangqian Poetracahya (13523093)"
  repo_url: "https://github.com/BrianHadianSTEI23/project-haphaestus"
  commit_or_version: "git-sha-or-tag"
  source_checkpoint_path: "runs/hjepa_jetauto_v1/best.pt"
  source_checkpoint_sha256: "<64-hex-sha256-of-training-ckpt>"
  training_domain: "MuJoCo JetAuto FPV Asymmetric P-loop (RGB 160x120, no depth)"
  created_at: "2027-01-15T00:00:00Z"
  description: "3-level H-JEPA trained offline for Hiwonder JetAuto Mecanum navigation."

weights_file: "weights.safetensors"
weights_sha256: "<64-hex-sha256-of-weights.safetensors>"
dtype: "float32"

hierarchy:
  num_levels: 3
  temporal_strides: [1, 2, 2]
  latent_dims: [192, 192, 192]
  action_embed_dims: [64, 64, 64]
  window_sizes: [1, 1, 1]
  action_offsets: [0, 0, 0]
  horizons: [1, 2, 4]

input_spec:
  modality: "rgb_monocular"
  in_channels: 3
  image_height: 120
  image_width: 160
  use_depth: false
  value_range: [0.0, 1.0]
  mean: [0.485, 0.456, 0.406]
  std: [0.229, 0.224, 0.225]

action_spec:
  action_dim: 3
  names: ["v_x", "v_y", "omega_z"]
  low: [-0.30, -0.30, -1.00]
  high: [0.30, 0.30, 1.00]
  mean: [0.0, 0.0, 0.0]
  std: [0.15, 0.15, 0.50]

adaln_spec:
  enabled: true
  modulation_outputs: 6
  cond_activation: "silu"
  eps: 1.0e-6

modules:
  E1:
    arch_type: "vit"
    patch_size: 20
    embed_dim: 192
    num_blocks: 4
    num_heads: 4
    mlp_ratio: 4.0
    out_dim: 192
    use_cls_token: true
    norm_eps: 1.0e-6
    qkv_bias: true
  E2:
    arch_type: "mlp"
    in_dim: 192
    hidden_dim: 256
    out_dim: 192
    window_size: 1
    stride: 2
    norm_eps: 1.0e-6
  E3:
    arch_type: "mlp"
    in_dim: 192
    hidden_dim: 256
    out_dim: 192
    window_size: 1
    stride: 2
    norm_eps: 1.0e-6
  A1:
    arch_type: "mlp"
    in_dim: 3
    hidden_dim: 64
    out_dim: 64
    interval_size: 1
    stride: 1
    norm_eps: 1.0e-6
  A2:
    arch_type: "mlp"
    in_dim: 128
    hidden_dim: 128
    out_dim: 64
    interval_size: 2
    stride: 2
    norm_eps: 1.0e-6
  A3:
    arch_type: "mlp"
    in_dim: 128
    hidden_dim: 128
    out_dim: 64
    interval_size: 2
    stride: 2
    norm_eps: 1.0e-6
  P1:
    arch_type: "causal_transformer"
    in_dim: 192
    action_dim: 64
    embed_dim: 192
    num_blocks: 3
    num_heads: 4
    mlp_ratio: 4.0
    out_dim: 192
    max_seq_len: 32
    causal: true
    norm_eps: 1.0e-6
    qkv_bias: true
  P2:
    arch_type: "causal_transformer"
    in_dim: 192
    action_dim: 64
    embed_dim: 192
    num_blocks: 3
    num_heads: 4
    mlp_ratio: 4.0
    out_dim: 192
    max_seq_len: 16
    causal: true
    norm_eps: 1.0e-6
    qkv_bias: true
  P3:
    arch_type: "causal_transformer"
    in_dim: 192
    action_dim: 64
    embed_dim: 192
    num_blocks: 3
    num_heads: 4
    mlp_ratio: 4.0
    out_dim: 192
    max_seq_len: 8
    causal: true
    norm_eps: 1.0e-6
    qkv_bias: true
```

---

## 6. Contoh Kode PyTorch Siap Pakai (*Export Helper Snippet*)

Salin fungsi berikut ke akhir skrip pelatihan Anda:

```python
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import torch
import yaml
from safetensors.torch import save_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_karol_bundle(
    canonical_state_dict: dict[str, torch.Tensor],
    manifest_template: dict,
    out_dir: str | Path = "checkpoints/bundles/karol_jetauto_v1",
    reference_metrics: dict | None = None,
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Pastikan hanya tensor murni, CPU, contiguous, bebas NaN/Inf
    clean_sd = {}
    for k, v in canonical_state_dict.items():
        if not isinstance(v, torch.Tensor):
            raise TypeError(f"Key {k} bukan tensor: {type(v)}")
        if not torch.isfinite(v).all():
            raise ValueError(f"Tensor {k} mengandung NaN/Inf!")
        clean_sd[k] = v.detach().cpu().contiguous()

    # 2. Simpan bobot sebagai safetensors
    weights_path = out_path / "weights.safetensors"
    save_file(clean_sd, str(weights_path))
    w_sha = sha256_file(weights_path)

    # 3. Lengkapi manifest dan simpan YAML
    manifest = dict(manifest_template)
    manifest["schema_version"] = "1.0.0"
    manifest["weights_file"] = "weights.safetensors"
    manifest["weights_sha256"] = w_sha
    manifest["provenance"]["created_at"] = datetime.now(timezone.utc).isoformat()
    with (out_path / "model_manifest.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False, allow_unicode=True)

    # 4. Opsional: simpan reference_metrics.json
    if reference_metrics is not None:
        with (out_path / "reference_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(reference_metrics, f, indent=2)

    return out_path
```

---

## 7. Menjalankan Validator Lokal & Pemecahan Masalah

Jalankan dari root repositori `project-haphaestus`:

```bash
python -m src.stage1.checkpoints.validate_bundle \
  --bundle checkpoints/bundles/karol_jetauto_v1
```

Pemeriksaan yang dilakukan validator:
1. `manifest_schema`: Validitas field wajib, tipe data, dan konsistensi dimensi antar-modul.
2. `temporal_strides`: Wajib `[1, 2, 2]`.
3. `weights_exists`: File `weights.safetensors`/`weights.pt` tersedia.
4. `weights_sha256`: Checksum SHA-256 cocok 100% dengan `model_manifest.yaml`.
5. `weights_safe_load`: File dapat dimuat tanpa *pickle* objek kustom (`weights_only=True`).
6. `canonical_keys_shapes_finite`: Seluruh kunci 9 modul lengkap 1-to-1, bentuk cocok, bebas NaN/Inf.
7. `forward_smoke_test`: Forward pass seluruh 9 modul menghasilkan tensor *finite*.
8. `causality_smoke_test`: Mengubah token masa depan $j > i$ pada `P1, P2, P3` menghasilkan selisih `<= 1e-6` pada langkah $i$.

### Solusi Error Umum
- **`Missing canonical keys`**: Pastikan nama layer Q/K/V/O menggunakan `q_proj, k_proj, v_proj, out_proj` (bukan `qkv` gabungan; pecah terlebih dahulu via `.chunk(3, dim=0)`).
- **`Shape mismatch`**: Periksa `E2/E3.in_dim == latent_dims[l-2] * window_size` dan `A2/A3.in_dim == A{l-1}.out_dim * interval_size`.
- **`SHA-256 mismatch`**: Regenerasi checksum setelah ekspor ulang `weights.safetensors`.
- **`image_size must be divisible by E1.patch_size`**: Untuk 160×120 gunakan `patch_size` pembagi keduanya (mis. `10`, `20`, atau `40`).
- **`Causality violated`**: Pastikan mask segitiga atas `triu(diagonal=1)` diterapkan sebelum softmax pada `P1..P3`.
