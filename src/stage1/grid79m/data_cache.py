"""Real ANN activation cache builder & loader for ant_hjepa_l3 (Group g00)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .storage import atomic_write_json, check_disk_budget, sha256_file, write_group_manifest

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def _effective_rank(z: torch.Tensor) -> float:
    zc = z.float().reshape(-1, z.shape[-1])
    zc = zc - zc.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zc)
    p = s / (s.sum() + 1e-12)
    p = p[p > 1e-12]
    ent = -(p * torch.log(p)).sum()
    return float(torch.exp(ent).item())


def _extract_packed(trajs: dict, norm_dict: dict, ep_start: int, ep_end: int, window_len: int, max_windows: int, device: torch.device):
    stats = norm_dict["stats"]
    act_mean = torch.tensor(stats["action"]["mean"], dtype=torch.float32).view(1, 1, -1)
    act_std = torch.tensor(stats["action"]["std"], dtype=torch.float32).view(1, 1, -1)
    pro_mean = torch.tensor(stats["proprio"]["mean"], dtype=torch.float32).view(1, 1, -1)
    pro_std = torch.tensor(stats["proprio"]["std"], dtype=torch.float32).view(1, 1, -1)

    pix_raw, pro_l, act_pack = [], [], []
    for idx in range(ep_start, min(ep_end, len(trajs["data"]))):
        ep = trajs["data"][idx]
        pix = ep["pixels"]
        pro = ep["proprio"]
        act = ep["action"]
        L = min(pix.shape[0] - 1, act.shape[0])
        if L < window_len:
            continue
        starts = list(range(0, L - window_len + 1, max(1, (L - window_len) // 2 + 1)))[:3]
        for st in starts:
            pix_raw.append(pix[st : st + window_len])
            pro_l.append(pro[st : st + window_len])
            segs = []
            for t in range(window_len):
                a_win = [act[min(st + t + k, act.shape[0] - 1)] for k in range(5)]
                segs.append(torch.cat(a_win, dim=-1))
            act_pack.append(torch.stack(segs, dim=0))
            if len(pix_raw) >= max_windows:
                break
        if len(pix_raw) >= max_windows:
            break

    pr = torch.stack(pix_raw, dim=0).float() / 255.0
    pn = (pr - IMAGENET_MEAN) / IMAGENET_STD
    prt = (torch.stack(pro_l, dim=0).float() - pro_mean) / (pro_std + 1e-6)
    am = act_mean.repeat(1, 1, 5)
    asd = act_std.repeat(1, 1, 5)
    at = (torch.stack(act_pack, dim=0).float() - am) / (asd + 1e-6)
    return {
        "pixels": pn.to(device),
        "proprio": prt.to(device),
        "actions40": at.to(device),
    }


def _run_upstream_forward(model, batch: Dict[str, torch.Tensor]):
    B, S = batch["pixels"].shape[0], batch["pixels"].shape[1]
    pix, pro, act40 = batch["pixels"], batch["proprio"], batch["actions40"]
    with torch.no_grad():
        j0, j1, j2 = model.jepas[0], model.jepas[1], model.jepas[2]
        e1_out = j0.encoder.encode_info({"pixels": pix, "proprio": pro}, key="pixels")
        z1 = e1_out["embed"]
        if z1.dim() == 2:
            z1 = z1.view(B, S, -1)
        a_conv = j0.action_embed.patch_embed(act40.transpose(1, 2)).transpose(1, 2)
        a1 = j0.action_embed.embed(a_conv)
        p1 = j0.predictor(z1[:, :3], a1[:, :3])

        z1_sub = z1[:, ::2].contiguous()
        z2 = j1.encoder(z1_sub.view(-1, z1_sub.shape[-1])).view(B, z1_sub.shape[1], -1)
        z1_pairs = z1.view(B, S // 2, 2, -1)
        a2_lat = j1.action_encoder(z1_pairs)
        if isinstance(a2_lat, tuple):
            a2_lat = a2_lat[0]
        a2 = j1.action_embed.embed(a2_lat)
        p2 = j1.predictor(z2[:, :3], a2[:, :3])

        z2_sub = z2[:, ::2].contiguous()
        z3 = j2.encoder(z2_sub.view(-1, z2_sub.shape[-1])).view(B, z2_sub.shape[1], -1)
        z2_pairs = z2.view(B, z2.shape[1] // 2, 2, -1)
        a3_lat = j2.action_encoder(z2_pairs)
        if isinstance(a3_lat, tuple):
            a3_lat = a3_lat[0]
        a3 = j2.action_embed.embed(a3_lat)
        p3 = j2.predictor(z3[:, :3], a3[:, :3])

    return {"z": (z1, z2, z3), "a": (a1, a2, a3), "z_hat": (p1, p2, p3)}


def _e1_compact_input(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    px = batch["pixels"]
    B, S = px.shape[0], px.shape[1]
    pooled = F.adaptive_avg_pool2d(px.reshape(B * S, 3, 64, 64), (4, 4)).reshape(B, S, 48)
    return torch.cat([pooled, batch["proprio"]], dim=-1)


def build_ann_cache(config: dict, repo_root: Path, device: torch.device) -> Path:
    """Build g00_ann_cache/ann_io_cache.safetensors and baseline_b02_metrics.json."""
    out_dir = repo_root / config["results_root"] / "g00_ann_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    check_disk_budget(out_dir, float(config["storage"]["min_free_disk_gb"]))

    upstream = repo_root / "checkpoints/raw/H-JEPA-upstream"
    for p in (str(upstream / "h_jepa"), str(upstream)):
        if p not in sys.path:
            sys.path.insert(0, p)

    ckpt_path = repo_root / config["checkpoint_path"]
    norm_path = repo_root / config["normalizer_path"]
    eval_path = repo_root / config["eval_trajs_path"]

    ckpt_sha = sha256_file(ckpt_path)
    ann_model = torch.load(ckpt_path, map_location=device, weights_only=False)
    ann_model.eval()
    norm_dict = torch.load(norm_path, map_location="cpu", weights_only=False)
    trajs = torch.load(eval_path, map_location="cpu", weights_only=False)

    dc = config["data"]
    cal_b = _extract_packed(trajs, norm_dict, dc["cal_ep_start"], dc["cal_ep_end"], dc["window_len"], dc["cal_max_windows"], device)
    val_b = _extract_packed(trajs, norm_dict, dc["val_ep_start"], dc["val_ep_end"], dc["window_len"], dc["val_max_windows"], device)

    cal_io = _run_upstream_forward(ann_model, cal_b)
    val_io = _run_upstream_forward(ann_model, val_b)

    tensors: Dict[str, torch.Tensor] = {}
    for split, batch, io_out in (("cal", cal_b, cal_io), ("val", val_b, val_io)):
        z1, z2, z3 = io_out["z"]
        a1, a2, a3 = io_out["a"]
        p1, p2, p3 = io_out["z_hat"]
        tensors[f"{split}_e1_in"] = _e1_compact_input(batch).detach().cpu().contiguous()
        tensors[f"{split}_act40"] = batch["actions40"].detach().cpu().contiguous()
        tensors[f"{split}_z1"] = z1.detach().cpu().contiguous()
        tensors[f"{split}_z2"] = z2.detach().cpu().contiguous()
        tensors[f"{split}_z3"] = z3.detach().cpu().contiguous()
        tensors[f"{split}_a1"] = a1.detach().cpu().contiguous()
        tensors[f"{split}_a2"] = a2.detach().cpu().contiguous()
        tensors[f"{split}_a3"] = a3.detach().cpu().contiguous()
        tensors[f"{split}_p1"] = p1.detach().cpu().contiguous()
        tensors[f"{split}_p2"] = p2.detach().cpu().contiguous()
        tensors[f"{split}_p3"] = p3.detach().cpu().contiguous()

    cache_path = out_dir / "ann_io_cache.safetensors"
    save_file(tensors, str(cache_path))

    z1_v, z2_v, z3_v = val_io["z"]
    p1_v, p2_v, p3_v = val_io["z_hat"]
    eps_ann = [
        float(F.mse_loss(p1_v, z1_v[:, 1:4]).item()),
        float(F.mse_loss(p2_v, z2_v[:, 1:4]).item()),
        float(F.mse_loss(p3_v, z3_v[:, 1:4]).item()),
    ]
    eranks = [_effective_rank(z1_v), _effective_rank(z2_v), _effective_rank(z3_v)]
    b02 = {
        "source_tag": config["source_tag"],
        "checkpoint": config["checkpoint_path"],
        "checkpoint_sha256": ckpt_sha,
        "temporal_strides": [1, 2, 2],
        "num_cal_windows": int(cal_b["pixels"].shape[0]),
        "num_val_windows": int(val_b["pixels"].shape[0]),
        "eps_pred_ann_l1": eps_ann[0],
        "eps_pred_ann_l2": eps_ann[1],
        "eps_pred_ann_l3": eps_ann[2],
        "eps_pred_ann_aggregate": float(np.mean(eps_ann)),
        "erank_l1": eranks[0],
        "erank_l2": eranks[1],
        "erank_l3": eranks[2],
    }
    b02_path = atomic_write_json(b02, out_dir / "baseline_b02_metrics.json")
    write_group_manifest(out_dir, "g00_ann_cache", [cache_path, b02_path], b02)
    return out_dir


def load_ann_cache(cache_path: Path, device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
    return load_file(str(cache_path), device=str(device))


def get_module_io_from_cache(
    cache: Dict[str, torch.Tensor], module_name: str
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (x_cal, y_cal, x_val, y_val) for any of the 9 modules."""
    def _pair(split: str):
        if module_name == "E1":
            return cache[f"{split}_e1_in"], cache[f"{split}_z1"]
        if module_name == "E2":
            return cache[f"{split}_z1"][:, ::2].contiguous(), cache[f"{split}_z2"]
        if module_name == "E3":
            return cache[f"{split}_z2"][:, ::2].contiguous(), cache[f"{split}_z3"]
        if module_name == "A1":
            return cache[f"{split}_act40"], cache[f"{split}_a1"]
        if module_name == "A2":
            z1 = cache[f"{split}_z1"]
            return z1.reshape(z1.shape[0], z1.shape[1] // 2, -1).contiguous(), cache[f"{split}_a2"]
        if module_name == "A3":
            z2 = cache[f"{split}_z2"]
            return z2.reshape(z2.shape[0], z2.shape[1] // 2, -1).contiguous(), cache[f"{split}_a3"]
        if module_name in ("P1", "P2", "P3"):
            lvl = module_name[1]
            z = cache[f"{split}_z{lvl}"][:, :3]
            a = cache[f"{split}_a{lvl}"][:, :3]
            return torch.cat([z, a], dim=-1).contiguous(), cache[f"{split}_p{lvl}"]
        raise ValueError(f"Unknown module_name: {module_name!r}")

    xc, yc = _pair("cal")
    xv, yv = _pair("val")
    return xc, yc, xv, yv
