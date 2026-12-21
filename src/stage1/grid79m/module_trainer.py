"""Modular single-module SNN trainer & artifact manager for groups g01..g04."""

from __future__ import annotations

import time
import zlib
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from ..neurons import LNMNeuron
from ..run_pretrained_experiments import SNNModuleWrapper
from .data_cache import get_module_io_from_cache, load_ann_cache
from .space import ModuleStateSpec, get_module_states
from .storage import (
    atomic_write_json,
    atomic_write_parquet,
    check_disk_budget,
    write_group_manifest,
)


def build_snn_module_from_spec(
    spec: ModuleStateSpec,
    in_dim: int,
    out_dim: int,
    snn_cfg: dict,
) -> SNNModuleWrapper:
    return SNNModuleWrapper(
        module_name=spec.module_name,
        in_dim=in_dim,
        out_dim=out_dim,
        hidden_dim=int(snn_cfg["hidden_dim"]),
        timesteps=int(snn_cfg["timesteps_T"]),
        neuron_type=spec.neuron_type,
        attention_type=spec.attention_type if spec.is_transformer else "sdsa",
        residual_type=spec.residual_type if spec.is_transformer else "yao_ms",
        visual_encoding=spec.visual_encoding if spec.module_name == "E1" else "direct",
        lnm_degree=int(snn_cfg["lnm_degree"]),
        beta=float(snn_cfg["lif_beta"]),
        v_th=float(snn_cfg["lif_vth"]),
        is_transformer=spec.is_transformer,
        causal=spec.causal,
    )


def run_module_group(
    group_name: str,
    module_names: Sequence[str],
    config: dict,
    repo_root: Path,
    device: torch.device,
    resume: bool = True,
) -> Dict[str, object]:
    """Train/calibrate all unique (module, state_id, strategy_id) variants in a group."""
    results_root = repo_root / config["results_root"]
    cache_path = results_root / "g00_ann_cache" / "ann_io_cache.safetensors"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing g00 ANN cache: {cache_path}. Run g00_ann_cache/main.py first.")

    group_dir = results_root / group_name
    weights_dir = group_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    check_disk_budget(group_dir, float(config["storage"]["min_free_disk_gb"]))

    cache = load_ann_cache(cache_path, device=device)
    snn_cfg = config["snn"]
    base_seed = int(config["seeds"]["base_seed"])
    strategies = [("no_kd", config["training"]["no_kd"]), ("kd", config["training"]["kd"])]

    rows: List[Dict[str, object]] = []
    artifacts: List[Path] = []

    for mod_name in module_names:
        xc, yc, xv, yv = get_module_io_from_cache(cache, mod_name)
        in_dim, out_dim = int(xc.shape[-1]), int(yc.shape[-1])
        states = get_module_states(mod_name)

        for strat_name, tr_cfg in strategies:
            strat_id = int(tr_cfg["strategy_id"])
            for st in states:
                if not st.is_snn:
                    rows.append(
                        {
                            "module_name": mod_name,
                            "state_id": int(st.state_id),
                            "strategy_id": strat_id,
                            "strategy_name": strat_name,
                            "is_snn": False,
                            "is_transformer": bool(st.is_transformer),
                            "causal": bool(st.causal),
                            "visual_encoding": st.visual_encoding,
                            "neuron_type": st.neuron_type,
                            "attention_type": st.attention_type,
                            "residual_type": st.residual_type,
                            "val_mse": 0.0,
                            "val_cos": 1.0,
                            "firing_rate": 0.0,
                            "sparsity": 0.0,
                            "num_params": 0,
                            "train_time_s": 0.0,
                            "weights_file": "",
                        }
                    )
                    continue

                w_path = weights_dir / f"{mod_name}_s{st.state_id:02d}_tr{strat_id}.safetensors"
                seed = base_seed + (zlib.crc32(f"{mod_name}:{st.state_id}:{strat_id}".encode()) % 100_000)
                torch.manual_seed(seed)

                mod = build_snn_module_from_spec(st, in_dim, out_dim, snn_cfg).to(device)
                t0 = time.time()
                if resume and w_path.exists():
                    from safetensors.torch import load_file

                    mod.load_state_dict(load_file(str(w_path), device=str(device)), strict=True)
                    train_s = 0.0
                else:
                    steps = int(tr_cfg["steps"])
                    lr = float(tr_cfg["lr"])
                    lf = float(tr_cfg["lambda_feat"])
                    lp = float(tr_cfg["lambda_pred"])
                    opt = torch.optim.Adam(mod.parameters(), lr=lr)
                    sched = (
                        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
                        if tr_cfg.get("scheduler") == "cosine"
                        else None
                    )
                    mod.train()
                    for _ in range(steps):
                        opt.zero_grad()
                        pred = mod(xc)
                        l_pred = F.mse_loss(pred, yc)
                        if lf > 0.0:
                            l_feat = (
                                1.0
                                - F.cosine_similarity(
                                    pred.reshape(-1, pred.shape[-1]),
                                    yc.reshape(-1, yc.shape[-1]),
                                    dim=-1,
                                )
                            ).mean()
                            loss = lp * l_pred + lf * l_feat
                        else:
                            loss = l_pred
                        loss.backward()
                        opt.step()
                        if sched is not None:
                            sched.step()

                    for sub in mod.modules():
                        if isinstance(sub, LNMNeuron):
                            sub.freeze_coefficients()

                    clean_sd = {k: v.detach().cpu().contiguous() for k, v in mod.state_dict().items()}
                    tmp = w_path.with_suffix(".safetensors.tmp")
                    save_file(clean_sd, str(tmp))
                    tmp.replace(w_path)
                    train_s = time.time() - t0

                mod.eval()
                with torch.no_grad():
                    vp = mod(xv)
                    val_mse = float(F.mse_loss(vp, yv).item())
                    val_cos = float(
                        F.cosine_similarity(
                            vp.reshape(-1, vp.shape[-1]), yv.reshape(-1, yv.shape[-1]), dim=-1
                        )
                        .mean()
                        .item()
                    )
                    fr = float(mod.last_firing_rate)
                n_params = int(sum(p.numel() for p in mod.parameters()))
                artifacts.append(w_path)
                rows.append(
                    {
                        "module_name": mod_name,
                        "state_id": int(st.state_id),
                        "strategy_id": strat_id,
                        "strategy_name": strat_name,
                        "is_snn": True,
                        "is_transformer": bool(st.is_transformer),
                        "causal": bool(st.causal),
                        "visual_encoding": st.visual_encoding,
                        "neuron_type": st.neuron_type,
                        "attention_type": st.attention_type,
                        "residual_type": st.residual_type,
                        "val_mse": val_mse,
                        "val_cos": val_cos,
                        "firing_rate": fr,
                        "sparsity": 1.0 - fr,
                        "num_params": n_params,
                        "train_time_s": float(train_s),
                        "weights_file": str(w_path.relative_to(group_dir)),
                    }
                )
                print(
                    f"  [{group_name}] {mod_name} s{st.state_id:02d} ({strat_name:5s}) "
                    f"{st.visual_encoding}/{st.neuron_type}/{st.attention_type}/{st.residual_type}: "
                    f"mse={val_mse:.4f} cos={val_cos:.4f} FR={fr:.3f}"
                )
                del mod
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    table = pa.Table.from_pylist(rows)
    pq_path = atomic_write_parquet(
        table,
        group_dir / "metrics.parquet",
        compression=config["storage"]["parquet_compression"],
        compression_level=int(config["storage"]["parquet_compression_level"]),
    )
    js_path = atomic_write_json(rows, group_dir / "metrics.json")
    artifacts.extend([pq_path, js_path])

    num_snn_files = sum(1 for r in rows if r["is_snn"])
    write_group_manifest(
        group_dir,
        group_name,
        artifacts,
        {"num_rows": len(rows), "num_snn_weights": num_snn_files, "modules": list(module_names)},
    )
    return {"group_name": group_name, "num_rows": len(rows), "num_snn_weights": num_snn_files}
