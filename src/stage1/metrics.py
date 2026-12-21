"""Evaluation metrics and Pareto shortlist selection for Stage I (B01, B02, B08–B12)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch


def compute_prediction_errors(
    z_hat_cand: Sequence[torch.Tensor],
    z_target_ref: Sequence[torch.Tensor],
    weights: Sequence[float] = (1.0, 1.0, 1.0),
) -> Dict[str, float]:
    """Compute per-level latent MSE (eps_pred_l) and weighted aggregate."""
    per_level = []
    for lvl in range(3):
        n = min(z_hat_cand[lvl].shape[1], z_target_ref[lvl].shape[1])
        mse = float(torch.mean((z_hat_cand[lvl][:, :n] - z_target_ref[lvl][:, :n]) ** 2).item())
        per_level.append(mse)
    w_sum = sum(weights)
    agg = sum(w * e for w, e in zip(weights, per_level)) / max(w_sum, 1e-12)
    return {
        "eps_pred_l1": per_level[0],
        "eps_pred_l2": per_level[1],
        "eps_pred_l3": per_level[2],
        "eps_pred_aggregate": float(agg),
    }


def select_pareto_shortlist(
    records: List[Dict[str, object]], max_size: int = 8
) -> List[Dict[str, object]]:
    """Select non-dominated candidates minimizing (eps_pred_aggregate, mean_firing_rate)
    and maximizing num_snn_modules.
    """
    pareto: List[Dict[str, object]] = []
    for i, a in enumerate(records):
        dominated = False
        for j, b in enumerate(records):
            if i == j:
                continue
            b_better_or_eq = (
                float(b["eps_pred_aggregate"]) <= float(a["eps_pred_aggregate"])
                and float(b["mean_firing_rate"]) <= float(a["mean_firing_rate"])
                and int(b["num_snn_modules"]) >= int(a["num_snn_modules"])
            )
            b_strict = (
                float(b["eps_pred_aggregate"]) < float(a["eps_pred_aggregate"])
                or float(b["mean_firing_rate"]) < float(a["mean_firing_rate"])
                or int(b["num_snn_modules"]) > int(a["num_snn_modules"])
            )
            if b_better_or_eq and b_strict:
                dominated = True
                break
        if not dominated:
            pareto.append(a)
    pareto.sort(key=lambda r: (float(r["eps_pred_aggregate"]), -int(r["num_snn_modules"])))
    return pareto[:max_size]
