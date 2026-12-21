"""Knowledge Distillation loss for H-JEPA ANN-to-SNN transfer (Bab II.9, B11):

    L_KD = lambda_f * L_feat + lambda_p * L_pred + lambda_a * L_attn

where:
  - teacher ANN H-JEPA parameters are strictly frozen (requires_grad=False).
  - L_attn is enabled ONLY when teacher and student expose comparable attention tensors;
    when SDSA/Q-K lacks an explicit N x N matrix, lambda_a is set to 0 or projected safely.
  - No-KD baseline corresponds to lambda_f = lambda_p = lambda_a = 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class KDWeights:
    lambda_feat: float = 1.0
    lambda_pred: float = 1.0
    lambda_attn: float = 0.0

    @property
    def is_no_kd(self) -> bool:
        return self.lambda_feat == 0.0 and self.lambda_pred == 0.0 and self.lambda_attn == 0.0


def freeze_teacher(teacher: nn.Module) -> nn.Module:
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


class HJEPADistillationLoss(nn.Module):
    """Composite Stage I distillation objective."""

    def __init__(self, weights: KDWeights = KDWeights()):
        super().__init__()
        self.weights = weights

    def forward(
        self,
        student_out: Dict[str, object],
        teacher_out: Dict[str, object],
    ) -> Dict[str, torch.Tensor]:
        z_s: Sequence[torch.Tensor] = student_out["z"]  # type: ignore[assignment]
        z_t: Sequence[torch.Tensor] = teacher_out["z"]  # type: ignore[assignment]
        p_s: Sequence[torch.Tensor] = student_out["z_hat"]  # type: ignore[assignment]
        p_t: Sequence[torch.Tensor] = teacher_out["z_hat"]  # type: ignore[assignment]

        device = p_s[0].device
        dtype = p_s[0].dtype

        # Feature-level distillation L_feat (MSE across z^(1..3))
        l_feat = torch.zeros((), device=device, dtype=dtype)
        for zs, zt in zip(z_s, z_t):
            n = min(zs.shape[1], zt.shape[1])
            l_feat = l_feat + F.mse_loss(zs[:, :n], zt[:, :n].detach())
        l_feat = l_feat / 3.0

        # Predictive-response distillation L_pred (MSE across z_hat^(1..3))
        l_pred = torch.zeros((), device=device, dtype=dtype)
        for ps, pt in zip(p_s, p_t):
            n = min(ps.shape[1], pt.shape[1])
            l_pred = l_pred + F.mse_loss(ps[:, :n], pt[:, :n].detach())
        l_pred = l_pred / 3.0

        # Attention distillation L_attn (strictly guarded for mathematical comparability)
        l_attn = torch.zeros((), device=device, dtype=dtype)
        attn_active = False
        if (
            self.weights.lambda_attn > 0.0
            and "intermediates" in student_out
            and "intermediates" in teacher_out
        ):
            s_inter = student_out["intermediates"]
            t_inter = teacher_out["intermediates"]
            terms = []
            for key in ("P1", "P2", "P3"):
                sa_list = s_inter.get(key, {}).get("attns", [])
                ta_list = t_inter.get(key, {}).get("attns", [])
                for sa, ta in zip(sa_list, ta_list):
                    # Only align if exact tensor shapes are comparable (e.g., matching N x N)
                    if sa.shape == ta.shape:
                        terms.append(F.mse_loss(sa, ta.detach()))
            if terms:
                l_attn = sum(terms) / len(terms)
                attn_active = True

        total = (
            self.weights.lambda_feat * l_feat
            + self.weights.lambda_pred * l_pred
            + (self.weights.lambda_attn * l_attn if attn_active else 0.0)
        )
        return {
            "total": total,
            "l_feat": l_feat,
            "l_pred": l_pred,
            "l_attn": l_attn,
            "attn_active": torch.tensor(1.0 if attn_active else 0.0, device=device),
        }
