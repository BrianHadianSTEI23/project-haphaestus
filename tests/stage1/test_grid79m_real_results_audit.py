"""Audit test verifying real generated grid79m artifacts (140 weights, 450 shards = 79.7M rows, 750 live, exact live DP)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[2]
GRID_ROOT = REPO_ROOT / "results/stage1/pretrained_hjepa/grid79m"


@pytest.mark.skipif(not GRID_ROOT.exists(), reason="grid79m results not present")
def test_audit_140_snn_module_weights():
    expected = {
        "g01_e1_visual": (48, 50),
        "g02_latent_encoders": (8, 12),
        "g03_action_encoders": (36, 42),
        "g04_predictors": (48, 54),
    }
    total_w = 0
    for gname, (exp_w, exp_rows) in expected.items():
        gdir = GRID_ROOT / gname
        assert (gdir / "manifest.json").exists()
        w_files = list((gdir / "weights").glob("*.safetensors"))
        assert len(w_files) == exp_w, f"{gname}: got {len(w_files)}, expected {exp_w}"
        tbl = pq.read_table(gdir / "metrics.parquet")
        assert tbl.num_rows == exp_rows
        total_w += len(w_files)
    assert total_w == 140


@pytest.mark.skipif(not (GRID_ROOT / "g05_exhaustive_79m_eval/global_summary.json").exists(), reason="g05 not run")
def test_audit_g05_450_shards_exact_79716150_rows():
    g05 = GRID_ROOT / "g05_exhaustive_79m_eval"
    shards = sorted((g05 / "shards").glob("*.parquet"))
    assert len(shards) == 450
    total_rows = sum(pq.read_metadata(s).num_rows for s in shards)
    assert total_rows == 79_716_150

    sel = pq.read_table(g05 / "selected_750_candidates.parquet")
    assert sel.num_rows == 750


@pytest.mark.skipif(not (GRID_ROOT / "g06_live_cascade_verify/rank_correlation.json").exists(), reason="g06 not run")
def test_audit_g06_750_live_and_frozen_model():
    g06 = GRID_ROOT / "g06_live_cascade_verify"
    live = pq.read_table(g06 / "live_verified_candidates.parquet")
    assert live.num_rows == 750
    corr = json.loads((g06 / "rank_correlation.json").read_text(encoding="utf-8"))
    assert corr["num_candidates"] == 750
    assert -1.0 <= corr["spearman_rho"] <= 1.0

    fr = GRID_ROOT / "frozen_stage1_grid79m"
    assert (fr / "frozen_config.yaml").exists()
    assert (fr / "frozen_weights.safetensors").exists()
    sd = load_file(str(fr / "frozen_weights.safetensors"))
    assert len(sd) > 0


@pytest.mark.skipif(not (GRID_ROOT / "g07_exact_live_79m/exact_live_79m_summary.json").exists(), reason="g07 exact live not run")
def test_audit_g07_exact_live_tables_finite():
    g07 = GRID_ROOT / "g07_exact_live_79m"
    summ = json.loads((g07 / "exact_live_79m_summary.json").read_text(encoding="utf-8"))
    assert summ["zero_approximation"] is True
    assert summ["total_configs_covered"] == 79_716_150
    assert summ["batch_windows_both_gpus"] == 48
    for tr in (0, 1):
        t = load_file(str(g07 / "tables" / f"live_tables_tr{tr}.safetensors"))
        assert tuple(t["l1_mse"].shape) == (25, 3, 9)
        assert tuple(t["l2_mse"].shape) == (25, 3, 9, 9)
        assert tuple(t["l3_mse"].shape) == (25, 3, 3, 9, 9)
        assert np.isfinite(t["l1_mse"].numpy()).all()
        assert np.isfinite(t["l2_mse"].numpy()).all()
        assert np.isfinite(t["l3_mse"].numpy()).all()
