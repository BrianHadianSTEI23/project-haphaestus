"""Fase 6A (B11) tests: Knowledge Distillation loss, frozen teacher, and No-KD mode."""

from __future__ import annotations

from pathlib import Path

import torch

from src.stage1.checkpoints.loader import load_bundle
from src.stage1.distillation import HJEPADistillationLoss, KDWeights, freeze_teacher
from src.stage1.hybrid_model import HybridConfig, HybridHJEPA


def test_kd_loss_terms_frozen_teacher_and_no_kd(pretrained_like_bundle: Path):
    teacher, manifest = load_bundle(pretrained_like_bundle, device="cpu")
    freeze_teacher(teacher)
    assert all(not p.requires_grad for p in teacher.parameters())

    cfg = HybridConfig(module_mask=(0, 1, 0, 0, 0, 0, 1, 1, 1), timesteps=2, attention_type="sdsa")
    student = HybridHJEPA(teacher, manifest, cfg, copy_weights=True)

    imgs = torch.rand(1, 8, 3, manifest.input_spec.image_height, manifest.input_spec.image_width)
    acts = torch.randn(1, 8, manifest.action_spec.action_dim)

    with torch.no_grad():
        t_out = teacher(imgs, acts, return_intermediates=True)
    s_out = student(imgs, acts, return_intermediates=True)

    # KD active (L_attn disabled safely when shapes don't match explicit NxN)
    kd_fn = HJEPADistillationLoss(KDWeights(lambda_feat=1.0, lambda_pred=1.0, lambda_attn=0.5))
    losses = kd_fn(s_out, t_out)
    assert torch.isfinite(losses["total"])
    assert losses["l_feat"].item() >= 0.0
    assert losses["l_pred"].item() >= 0.0
    assert losses["attn_active"].item() == 0.0  # SDSA vector != NxN matrix
    losses["total"].backward()

    # No-KD mode: lambda_f = lambda_p = lambda_a = 0 -> total == 0
    no_kd_fn = HJEPADistillationLoss(KDWeights(lambda_feat=0.0, lambda_pred=0.0, lambda_attn=0.0))
    z_loss = no_kd_fn(s_out, t_out)
    assert z_loss["total"].item() == 0.0
