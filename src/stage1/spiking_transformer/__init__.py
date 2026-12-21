"""Spiking Transformer alternatives (B06): SDSA, Q-K, fixed Yao MLP, Yao-MS, Multi-LRA."""

from .attention import SpikeQKAttention, SpikingSDSA, build_spiking_attention
from .blocks import CausalPredictorSNN, E1ViTEncoderSNN, SpikingTransformerBlock
from .mlp import YaoSpikeMLP
from .residual import MultiLRA, YaoMembraneShortcut, build_residual

__all__ = [
    "SpikingSDSA",
    "SpikeQKAttention",
    "build_spiking_attention",
    "YaoSpikeMLP",
    "YaoMembraneShortcut",
    "MultiLRA",
    "build_residual",
    "SpikingTransformerBlock",
    "E1ViTEncoderSNN",
    "CausalPredictorSNN",
]
