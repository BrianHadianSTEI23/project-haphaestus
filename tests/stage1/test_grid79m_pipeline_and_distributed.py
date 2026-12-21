"""Pipeline smoke tests & distributed queue verification for grid79m."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file

from src.stage1.grid79m.distributed import SQLiteWorkQueue
from src.stage1.grid79m.live_cascade import evaluate_live_candidates
from src.stage1.grid79m.module_trainer import run_module_group
from src.stage1.grid79m.space import decode_config_id, encode_config_id


def _make_tiny_cache(results_root: Path):
    g00 = results_root / "g00_ann_cache"
    g00.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    tensors = {}
    for split, B in (("cal", 2), ("val", 2)):
        tensors[f"{split}_e1_in"] = torch.randn(B, 16, 12)
        tensors[f"{split}_act40"] = torch.randn(B, 16, 8)
        tensors[f"{split}_z1"] = torch.randn(B, 16, 16)
        tensors[f"{split}_z2"] = torch.randn(B, 8, 16)
        tensors[f"{split}_z3"] = torch.randn(B, 4, 16)
        tensors[f"{split}_a1"] = torch.randn(B, 16, 16)
        tensors[f"{split}_a2"] = torch.randn(B, 8, 16)
        tensors[f"{split}_a3"] = torch.randn(B, 4, 16)
        tensors[f"{split}_p1"] = torch.randn(B, 3, 16)
        tensors[f"{split}_p2"] = torch.randn(B, 3, 16)
        tensors[f"{split}_p3"] = torch.randn(B, 3, 16)
    save_file(tensors, str(g00 / "ann_io_cache.safetensors"))


def test_live_cascade_memo_equivalence(tmp_path: Path):
    """Memoized live cascade must match unmemoized live cascade numerically (< 1e-6)."""
    res_root = tmp_path / "results"
    _make_tiny_cache(res_root)
    cfg = {
        "results_root": str(res_root.relative_to(tmp_path)),
        "seeds": {"base_seed": 42},
        "snn": {"timesteps_T": 2, "hidden_dim": 16, "lif_beta": 0.875, "lif_vth": 0.5, "lnm_degree": 2},
        "training": {
            "no_kd": {"strategy_id": 0, "steps": 1, "lr": 0.004, "scheduler": "none", "lambda_feat": 0.0, "lambda_pred": 0.0},
            "kd": {"strategy_id": 1, "steps": 1, "lr": 0.004, "scheduler": "none", "lambda_feat": 0.5, "lambda_pred": 1.0},
        },
        "storage": {"parquet_compression": "zstd", "parquet_compression_level": 3, "min_free_disk_gb": 0.01},
    }
    dev = torch.device("cpu")
    run_module_group("g01_e1_visual", ["E1"], cfg, tmp_path, dev)
    run_module_group("g02_latent_encoders", ["E2", "E3"], cfg, tmp_path, dev)
    run_module_group("g03_action_encoders", ["A1", "A2", "A3"], cfg, tmp_path, dev)
    run_module_group("g04_predictors", ["P1", "P2", "P3"], cfg, tmp_path, dev)

    cands = []
    for combo in (
        dict(strategy_id=0, e1_id=1, a2_id=1, a3_id=0, p1_id=1, p2_id=0, p3_id=0, e2_id=1, e3_id=0, a1_id=1),
        dict(strategy_id=0, e1_id=1, a2_id=1, a3_id=2, p1_id=2, p2_id=1, p3_id=1, e2_id=1, e3_id=2, a1_id=1),
        dict(strategy_id=0, e1_id=0, a2_id=0, a3_id=0, p1_id=0, p2_id=0, p3_id=0, e2_id=0, e3_id=0, a1_id=0),
    ):
        cid = encode_config_id(**combo)
        cands.append({"config_id": cid, **combo})

    r_memo = evaluate_live_candidates(cands, res_root, cfg["snn"], dev, batch_windows=2, use_stage_memo=True)
    r_raw = evaluate_live_candidates(cands, res_root, cfg["snn"], dev, batch_windows=2, use_stage_memo=False)
    for a, b in zip(r_memo, r_raw):
        assert a["config_id"] == b["config_id"]
        assert abs(a["live_eps_agg"] - b["live_eps_agg"]) < 1e-6


def test_sqlite_work_queue_stealing_and_recovery(tmp_path: Path):
    q = SQLiteWorkQueue(tmp_path / "q.sqlite")
    assert q.seed_range(0, 10, 4) == 3  # [0,4), [4,8), [8,10)
    assert q.seed_range(0, 10, 4) == 0  # idempotent

    c1 = q.lease_next("local_rtx3050")
    c2 = q.lease_next("semar_gt1030")
    assert c1 == (1, 0, 4)
    assert c2 == (2, 4, 8)
    # Simulate worker crash on c2 -> recover stale leases
    q.mark_done(c1[0], 4, 1.0, "local.parquet", "abc")
    assert q.recover_stale_leases() == 1
    c2_retry = q.lease_next("local_rtx3050")
    assert c2_retry == (2, 4, 8)
    q.mark_done(c2_retry[0], 4, 0.5, "local2.parquet", "def")
    c3 = q.lease_next("semar_gt1030")
    assert c3 == (3, 8, 10)
    q.mark_done(c3[0], 2, 1.0, "semar.parquet", "ghi")
    assert q.lease_next("local_rtx3050") is None
    summ = q.summary()
    assert summ["by_status"]["done"]["rows"] == 10
    q.close()
