"""Hybrid ANN-SNN H-JEPA builder supporting all 2^9 = 512 module allocations
and 1,024 visual-encoding configurations (B07, Lampiran C.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .checkpoints.ann_hjepa import HJEPAANN
from .checkpoints.schema import MODULE_NAMES, BundleManifest
from .conversion import collect_spike_stats, map_module_ann_to_snn
from .encoders import ActionEncoderMLPSNN, LatentEncoderMLPSNN
from .spiking_transformer import CausalPredictorSNN, E1ViTEncoderSNN


@dataclass(frozen=True)
class HybridConfig:
    module_mask: Tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0, 0)  # E1..E3, A1..A3, P1..P3
    visual_encoding: str = "direct"   # direct | rate | ttfs (used only when E1=SNN)
    neuron_type: str = "lif"          # lif | lnm
    lnm_degree: int = 2               # 2 | 3
    attention_type: str = "sdsa"      # sdsa | qk
    qk_mode: str = "qkta"             # qkta | qkca
    residual_type: str = "yao_ms"     # yao_ms | multi_lra
    timesteps: int = 4
    beta: float = 0.875
    v_th: float = 1.0

    def __post_init__(self):
        if len(self.module_mask) != 9 or any(b not in (0, 1) for b in self.module_mask):
            raise ValueError(f"module_mask must be 9 binary ints, got {self.module_mask}")
        if self.visual_encoding not in ("direct", "rate", "ttfs"):
            raise ValueError(f"Invalid visual_encoding: {self.visual_encoding}")

    @property
    def mask_bits(self) -> str:
        return "".join(str(b) for b in self.module_mask)

    @property
    def mask_id(self) -> int:
        return int(self.mask_bits, 2)

    @property
    def num_snn_modules(self) -> int:
        return sum(self.module_mask)

    @property
    def is_e1_snn(self) -> bool:
        return self.module_mask[0] == 1


def enumerate_allocations() -> List[Tuple[int, ...]]:
    """Deterministically enumerate all 2^9 = 512 binary module allocations."""
    return [tuple((i >> (8 - bit)) & 1 for bit in range(9)) for i in range(512)]


def enumerate_visual_configurations() -> List[Tuple[Tuple[int, ...], str]]:
    """Enumerate all 256*3 + 256*1 = 1,024 allocation + visual-encoding configurations."""
    configs: List[Tuple[Tuple[int, ...], str]] = []
    for mask in enumerate_allocations():
        if mask[0] == 1:  # E1 is SNN -> compare direct, rate, ttfs
            for enc in ("direct", "rate", "ttfs"):
                configs.append((mask, enc))
        else:  # E1 is ANN -> keep conventional input
            configs.append((mask, "conventional"))
    return configs


class HybridHJEPA(nn.Module):
    """Unified 3-level Hybrid ANN-SNN H-JEPA with continuous latent interfaces."""

    def __init__(
        self,
        ann_ref: HJEPAANN,
        manifest: BundleManifest,
        cfg: HybridConfig,
        copy_weights: bool = True,
    ):
        super().__init__()
        self.manifest = manifest
        self.cfg = cfg

        for idx, name in enumerate(MODULE_NAMES):
            is_snn = cfg.module_mask[idx] == 1
            ann_mod = ann_ref.get_module(name)
            if not is_snn:
                import copy

                mod = copy.deepcopy(ann_mod)
            else:
                if name == "E1":
                    mod = E1ViTEncoderSNN(
                        manifest.e1,
                        manifest.input_spec,
                        timesteps=cfg.timesteps,
                        visual_encoding=cfg.visual_encoding,
                        neuron_type=cfg.neuron_type,
                        attention_type=cfg.attention_type,
                        residual_type=cfg.residual_type,
                        qk_mode=cfg.qk_mode,
                        beta=cfg.beta,
                        v_th=cfg.v_th,
                        lnm_degree=cfg.lnm_degree,
                    )
                elif name in ("E2", "E3"):
                    lvl = int(name[1])
                    mod = LatentEncoderMLPSNN(
                        manifest.get_state_encoder_spec(lvl),
                        timesteps=cfg.timesteps,
                        neuron_type=cfg.neuron_type,
                        beta=cfg.beta,
                        v_th=cfg.v_th,
                        lnm_degree=cfg.lnm_degree,
                    )
                elif name in ("A1", "A2", "A3"):
                    lvl = int(name[1])
                    mod = ActionEncoderMLPSNN(
                        manifest.get_action_encoder_spec(lvl),
                        timesteps=cfg.timesteps,
                        neuron_type=cfg.neuron_type,
                        beta=cfg.beta,
                        v_th=cfg.v_th,
                        lnm_degree=cfg.lnm_degree,
                    )
                else:
                    lvl = int(name[1])
                    mod = CausalPredictorSNN(
                        manifest.get_predictor_spec(lvl),
                        manifest.adaln_spec,
                        timesteps=cfg.timesteps,
                        neuron_type=cfg.neuron_type,
                        attention_type=cfg.attention_type,
                        residual_type=cfg.residual_type,
                        qk_mode=cfg.qk_mode,
                        beta=cfg.beta,
                        v_th=cfg.v_th,
                        lnm_degree=cfg.lnm_degree,
                    )
                if copy_weights:
                    map_module_ann_to_snn(name, mod, ann_mod)
            setattr(self, name, mod)

    def get_module(self, name: str) -> nn.Module:
        return getattr(self, name)

    def encode_states(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z1 = self.E1(images)
        z2 = self.E2(z1)
        z3 = self.E3(z2)
        return z1, z2, z3

    def encode_actions(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        offs = self.manifest.hierarchy.action_offsets
        a1 = self.A1(actions, offset=offs[0])
        a2 = self.A2(a1, offset=offs[1])
        a3 = self.A3(a2, offset=offs[2])
        return a1, a2, a3

    def forward(
        self,
        images: torch.Tensor,
        actions: torch.Tensor,
        return_intermediates: bool = False,
    ) -> Dict[str, object]:
        z1, z2, z3 = self.encode_states(images)
        a1, a2, a3 = self.encode_actions(actions)

        def _align_predict(pred_mod, z, a):
            n = min(z.shape[1], a.shape[1])
            return pred_mod(z[:, :n], a[:, :n], return_intermediates=return_intermediates)

        if return_intermediates:
            p1, i1 = _align_predict(self.P1, z1, a1)
            p2, i2 = _align_predict(self.P2, z2, a2)
            p3, i3 = _align_predict(self.P3, z3, a3)
            return {
                "z": (z1, z2, z3),
                "a": (a1, a2, a3),
                "z_hat": (p1, p2, p3),
                "intermediates": {"P1": i1, "P2": i2, "P3": i3},
            }
        p1 = _align_predict(self.P1, z1, a1)
        p2 = _align_predict(self.P2, z2, a2)
        p3 = _align_predict(self.P3, z3, a3)
        return {"z": (z1, z2, z3), "a": (a1, a2, a3), "z_hat": (p1, p2, p3)}

    def collect_all_spike_stats(self) -> Dict[str, object]:
        per_module: Dict[str, Dict[str, float]] = {}
        rates = []
        total_spikes = 0.0
        total_count = 0
        for idx, name in enumerate(MODULE_NAMES):
            if self.cfg.module_mask[idx] == 1:
                st = collect_spike_stats(self.get_module(name))
                per_module[name] = st
                rates.append(st["mean_firing_rate"])
                total_spikes += st["total_spike_sum"]
                total_count += st["total_spike_count"]
        mean_rate = float(sum(rates) / len(rates)) if rates else 0.0
        return {
            "per_module": per_module,
            "mean_firing_rate": mean_rate,
            "spike_sparsity": 1.0 - mean_rate,
            "total_spike_sum": total_spikes,
            "total_spike_count": total_count,
        }
