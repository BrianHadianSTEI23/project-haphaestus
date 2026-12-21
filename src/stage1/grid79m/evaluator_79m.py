"""Vectorized 450-shard evaluator for all 79,716,150 configurations (Group g05)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .space import (
    MODULE_ORDER,
    NUM_E1_STATES,
    NUM_MLP_STATES,
    NUM_SHARDS,
    NUM_STRATEGIES,
    NUM_TRANSF_STATES,
    ROWS_PER_SHARD,
    TOTAL_CONFIGS,
    generate_shard_index_arrays,
    shard_id_to_prefix,
)
from .storage import (
    SHARD_ARROW_SCHEMA,
    atomic_write_json,
    atomic_write_parquet,
    check_disk_budget,
    sha256_file,
    write_group_manifest,
)

GROUP_FOR_MODULE = {
    "E1": "g01_e1_visual",
    "E2": "g02_latent_encoders",
    "E3": "g02_latent_encoders",
    "A1": "g03_action_encoders",
    "A2": "g03_action_encoders",
    "A3": "g03_action_encoders",
    "P1": "g04_predictors",
    "P2": "g04_predictors",
    "P3": "g04_predictors",
}

STATE_COUNT = {
    "E1": NUM_E1_STATES,
    "E2": NUM_MLP_STATES,
    "E3": NUM_MLP_STATES,
    "A1": NUM_MLP_STATES,
    "A2": NUM_TRANSF_STATES,
    "A3": NUM_TRANSF_STATES,
    "P1": NUM_TRANSF_STATES,
    "P2": NUM_TRANSF_STATES,
    "P3": NUM_TRANSF_STATES,
}


def load_metric_lookups(results_root: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Load real measured val_mse and firing_rate lookups from g00..g04 into tiny float32 arrays."""
    b02 = json.loads((results_root / "g00_ann_cache" / "baseline_b02_metrics.json").read_text(encoding="utf-8"))
    eps_ann = np.array(
        [b02["eps_pred_ann_l1"], b02["eps_pred_ann_l2"], b02["eps_pred_ann_l3"]],
        dtype=np.float32,
    )
    mse_lut: Dict[str, np.ndarray] = {}
    fr_lut: Dict[str, np.ndarray] = {}
    for m in MODULE_ORDER:
        gdir = results_root / GROUP_FOR_MODULE[m]
        rows = pq.read_table(gdir / "metrics.parquet").to_pylist()
        m_arr = np.zeros((NUM_STRATEGIES, STATE_COUNT[m]), dtype=np.float32)
        f_arr = np.zeros((NUM_STRATEGIES, STATE_COUNT[m]), dtype=np.float32)
        for r in rows:
            if r["module_name"] == m:
                m_arr[int(r["strategy_id"]), int(r["state_id"])] = float(r["val_mse"])
                f_arr[int(r["strategy_id"]), int(r["state_id"])] = float(r["firing_rate"])
        mse_lut[m] = m_arr
        fr_lut[m] = f_arr
    return mse_lut, fr_lut, eps_ann


def _fast_pareto_indices(eps: np.ndarray, fr: np.ndarray, n_snn: np.ndarray) -> np.ndarray:
    """Compute exact non-dominated frontier minimizing (eps, fr) and maximizing n_snn."""
    # Group by exact n_snn (only 10 values 0..9!) -> exact 2D Pareto inside each bucket first
    keep_all = []
    for k in range(10):
        idx = np.flatnonzero(n_snn == k)
        if idx.size == 0:
            continue
        ek = eps[idx]
        fk = fr[idx]
        order = np.lexsort((fk, ek))
        best_fr = np.inf
        bucket_keep = []
        for pos in order:
            if fk[pos] < best_fr:
                best_fr = fk[pos]
                bucket_keep.append(idx[pos])
        if bucket_keep:
            keep_all.append(np.array(bucket_keep, dtype=np.int64))
    if not keep_all:
        return np.array([], dtype=np.int64)
    cand = np.concatenate(keep_all)
    # Final exact dominance pass on the small candidate set
    ec, fc, nc = eps[cand], fr[cand], n_snn[cand]
    keep = np.ones(len(cand), dtype=bool)
    for i in range(len(cand)):
        if not keep[i]:
            continue
        dom = (
            (ec <= ec[i])
            & (fc <= fc[i])
            & (nc >= nc[i])
            & ((ec < ec[i]) | (fc < fc[i]) | (nc > nc[i]))
        )
        if np.any(dom):
            keep[i] = False
    return cand[keep]


def run_exhaustive_79m_eval(
    config: dict,
    repo_root: Path,
    shard_start: int = 0,
    shard_end: int = NUM_SHARDS,
    resume: bool = True,
) -> Dict[str, object]:
    """Generate all 450 Zstd Parquet shards (79,716,150 rows), exact Pareto, and Top-750 selection."""
    t0 = time.time()
    results_root = repo_root / config["results_root"]
    out_dir = results_root / "g05_exhaustive_79m_eval"
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    min_free = float(config["storage"]["min_free_disk_gb"])
    comp = config["storage"]["parquet_compression"]
    comp_lvl = int(config["storage"]["parquet_compression_level"])

    mse_lut, fr_lut, eps_ann = load_metric_lookups(results_root)

    local_pareto_tables: List[pa.Table] = []
    best_per_n_tables: List[pa.Table] = []
    shard_stats: List[Dict[str, object]] = []
    per_n_min_eps = np.full(10, np.inf, dtype=np.float64)
    per_n_sum_eps = np.zeros(10, dtype=np.float64)
    per_n_cnt = np.zeros(10, dtype=np.int64)

    target_750 = int(config["live_cascade_g06"]["target_candidates"])
    top_k_per_n = int(config["live_cascade_g06"]["top_k_per_snn_count"])

    total_rows = 0
    for sid in range(shard_start, min(shard_end, NUM_SHARDS)):
        check_disk_budget(shards_dir, min_free)
        strat_id, e1_id, a2_id = shard_id_to_prefix(sid)
        shard_path = shards_dir / f"shard_{sid:03d}_tr{strat_id}_e1_{e1_id:02d}_a2_{a2_id}.parquet"

        if resume and shard_path.exists():
            tbl = pq.read_table(shard_path)
            cols = {c: tbl[c].to_numpy() for c in tbl.column_names}
            eps_agg = cols["factorized_eps_agg"]
            mean_fr = cols["factorized_mean_fr"]
            n_snn = cols["num_snn_modules"]
        else:
            arrs = generate_shard_index_arrays(sid)
            e1_e = mse_lut["E1"][strat_id, e1_id]
            a2_e = mse_lut["A2"][strat_id, a2_id]
            e2_e = mse_lut["E2"][strat_id, arrs["e2_id"]]
            e3_e = mse_lut["E3"][strat_id, arrs["e3_id"]]
            a1_e = mse_lut["A1"][strat_id, arrs["a1_id"]]
            a3_e = mse_lut["A3"][strat_id, arrs["a3_id"]]
            p1_e = mse_lut["P1"][strat_id, arrs["p1_id"]]
            p2_e = mse_lut["P2"][strat_id, arrs["p2_id"]]
            p3_e = mse_lut["P3"][strat_id, arrs["p3_id"]]

            eps_l1 = (eps_ann[0] + e1_e + a1_e + p1_e).astype(np.float32)
            eps_l2 = (eps_ann[1] + 0.5 * e1_e + e2_e + a2_e + p2_e).astype(np.float32)
            eps_l3 = (eps_ann[2] + 0.25 * e1_e + 0.5 * e2_e + e3_e + a3_e + p3_e).astype(np.float32)
            eps_agg = ((eps_l1 + eps_l2 + eps_l3) / np.float32(3.0)).astype(np.float32)

            fr_sum = (
                fr_lut["E1"][strat_id, e1_id]
                + fr_lut["A2"][strat_id, a2_id]
                + fr_lut["E2"][strat_id, arrs["e2_id"]]
                + fr_lut["E3"][strat_id, arrs["e3_id"]]
                + fr_lut["A1"][strat_id, arrs["a1_id"]]
                + fr_lut["A3"][strat_id, arrs["a3_id"]]
                + fr_lut["P1"][strat_id, arrs["p1_id"]]
                + fr_lut["P2"][strat_id, arrs["p2_id"]]
                + fr_lut["P3"][strat_id, arrs["p3_id"]]
            )
            n_snn = arrs["num_snn_modules"]
            mean_fr = np.where(n_snn > 0, fr_sum / np.maximum(n_snn, 1), 0.0).astype(np.float32)
            sparsity = np.where(n_snn > 0, 1.0 - mean_fr, 0.0).astype(np.float32)

            cols = {
                **arrs,
                "factorized_eps_l1": eps_l1,
                "factorized_eps_l2": eps_l2,
                "factorized_eps_l3": eps_l3,
                "factorized_eps_agg": eps_agg,
                "factorized_mean_fr": mean_fr,
                "factorized_sparsity": sparsity,
            }
            tbl = pa.table(cols, schema=SHARD_ARROW_SCHEMA)
            atomic_write_parquet(tbl, shard_path, compression=comp, compression_level=comp_lvl)

        assert tbl.num_rows == ROWS_PER_SHARD
        total_rows += tbl.num_rows

        # Update streaming per-num_snn stats
        for k in range(10):
            mask = n_snn == k
            c = int(mask.sum())
            if c > 0:
                ek = eps_agg[mask]
                per_n_cnt[k] += c
                per_n_sum_eps[k] += float(ek.sum(dtype=np.float64))
                per_n_min_eps[k] = min(per_n_min_eps[k], float(ek.min()))

        # Local exact Pareto frontier (small!)
        p_idx = _fast_pareto_indices(eps_agg, mean_fr, n_snn)
        if p_idx.size > 0:
            local_pareto_tables.append(tbl.take(pa.array(p_idx)))

        # Keep local top-8 per num_snn to build diverse 750 candidate pool
        pool_idx = []
        for k in range(1, 10):
            ik = np.flatnonzero(n_snn == k)
            if ik.size > 0:
                take_m = min(8, ik.size)
                top_local = ik[np.argpartition(eps_agg[ik], take_m - 1)[:take_m]]
                pool_idx.append(top_local)
        if pool_idx:
            best_per_n_tables.append(tbl.take(pa.array(np.concatenate(pool_idx))))

        shard_stats.append(
            {
                "shard_id": sid,
                "file": shard_path.name,
                "rows": int(tbl.num_rows),
                "size_bytes": int(shard_path.stat().st_size),
                "eps_min": float(eps_agg.min()),
                "eps_max": float(eps_agg.max()),
                "num_local_pareto": int(p_idx.size),
            }
        )
        if (sid + 1) % 50 == 0 or sid == shard_end - 1:
            elapsed = time.time() - t0
            print(f"  [g05] Shard {sid + 1:03d}/{NUM_SHARDS} ({total_rows:,} rows, {elapsed:.1f}s)")

    # Global Exact Pareto Frontier
    merged_p = pa.concat_tables(local_pareto_tables)
    gp_idx = _fast_pareto_indices(
        merged_p["factorized_eps_agg"].to_numpy(),
        merged_p["factorized_mean_fr"].to_numpy(),
        merged_p["num_snn_modules"].to_numpy(),
    )
    global_pareto = merged_p.take(pa.array(gp_idx))
    pareto_pq = atomic_write_parquet(global_pareto, out_dir / "global_pareto.parquet", comp, comp_lvl)
    pareto_js = atomic_write_json(global_pareto.to_pylist(), out_dir / "global_pareto.json")

    # Build deterministic exact 750-candidate pool (Global Pareto SNN + Top-per-num_snn + Top overall)
    pool_tbl = pa.concat_tables([global_pareto] + best_per_n_tables)
    pool_rows = pool_tbl.to_pylist()
    seen = set()
    unique_rows = []
    for r in pool_rows:
        cid = int(r["config_id"])
        if cid not in seen:
            seen.add(cid)
            unique_rows.append(r)

    selected: List[Dict[str, object]] = []
    sel_ids = set()

    def _add(r: Dict[str, object]):
        cid = int(r["config_id"])
        if cid not in sel_ids and len(selected) < target_750:
            sel_ids.add(cid)
            selected.append(r)

    # 1. Include all global Pareto candidates
    for r in sorted(global_pareto.to_pylist(), key=lambda x: (x["factorized_eps_agg"], -x["num_snn_modules"])):
        _add(r)
    # 2. Include top_k_per_snn_count for each num_snn in 1..9
    for k in range(1, 10):
        rk = sorted([r for r in unique_rows if int(r["num_snn_modules"]) == k], key=lambda x: x["factorized_eps_agg"])
        for r in rk[:top_k_per_n]:
            _add(r)
    # 3. Fill remainder up to 750 with best overall SNN candidates
    for r in sorted([r for r in unique_rows if int(r["num_snn_modules"]) > 0], key=lambda x: x["factorized_eps_agg"]):
        _add(r)
        if len(selected) >= target_750:
            break

    sel_tbl = pa.table(
        {col: [r[col] for r in selected] for col in SHARD_ARROW_SCHEMA.names},
        schema=SHARD_ARROW_SCHEMA,
    )
    sel_pq = atomic_write_parquet(sel_tbl, out_dir / "selected_750_candidates.parquet", comp, comp_lvl)
    sel_js = atomic_write_json(selected, out_dir / "selected_750_candidates.json")

    # Summary by num_snn
    sum_rows = []
    for k in range(10):
        if per_n_cnt[k] > 0:
            sum_rows.append(
                {
                    "num_snn_modules": k,
                    "count": int(per_n_cnt[k]),
                    "min_eps_agg": float(per_n_min_eps[k]),
                    "mean_eps_agg": float(per_n_sum_eps[k] / per_n_cnt[k]),
                }
            )
    import csv

    sum_csv = out_dir / "summary_by_num_snn.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["num_snn_modules", "count", "min_eps_agg", "mean_eps_agg"])
        w.writeheader()
        w.writerows(sum_rows)

    # Overview plot (using summary + global pareto + selected 750)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([r["num_snn_modules"] for r in sum_rows], [r["mean_eps_agg"] for r in sum_rows], "o--", color="gray", label="Mean across all 79.7M")
    ax.plot([r["num_snn_modules"] for r in sum_rows], [r["min_eps_agg"] for r in sum_rows], "s-", color="tab:blue", label="Global min per #SNN")
    ax.scatter([r["num_snn_modules"] for r in selected], [r["factorized_eps_agg"] for r in selected], s=14, alpha=0.5, color="tab:orange", label=f"Selected {len(selected)} for Live g06")
    gp_list = global_pareto.to_pylist()
    ax.scatter([r["num_snn_modules"] for r in gp_list], [r["factorized_eps_agg"] for r in gp_list], s=42, marker="D", color="red", edgecolor="black", label=f"Exact Global Pareto ({len(gp_list)})")
    ax.axhline(float(np.mean(eps_ann)), color="black", linestyle=":", linewidth=1.2, label="ANN Baseline")
    ax.set_xlabel("Number of SNN Modules (0..9)")
    ax.set_ylabel("Factorized Prediction Error (eps_pred MSE)")
    ax.set_title(f"Stage I g05: Exact Exhaustive Space ({total_rows:,} Configs)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    plot_path = out_dir / "pareto_79m_overview.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    summary = {
        "total_shards": len(shard_stats),
        "total_rows": int(total_rows),
        "expected_total_configs": TOTAL_CONFIGS,
        "global_pareto_count": int(global_pareto.num_rows),
        "selected_live_count": len(selected),
        "elapsed_s": round(time.time() - t0, 2),
        "total_shard_bytes": sum(int(s["size_bytes"]) for s in shard_stats),
        "shards": shard_stats,
    }
    sum_js = atomic_write_json(summary, out_dir / "global_summary.json")
    write_group_manifest(out_dir, "g05_exhaustive_79m_eval", [pareto_pq, pareto_js, sel_pq, sel_js, sum_csv, plot_path, sum_js], {
        "total_shards": len(shard_stats),
        "total_rows": int(total_rows),
        "selected_live_count": len(selected),
    })
    return summary
