"""Exact mixed-radix encoding & lookup tables for all 79,716,150 H-JEPA Stage I configs.

Revised architecture (matching official ant_hjepa_l3 & teammate's model):
  - E1 (ViT Transformer):         25 states (0=ANN, 1..24=3 enc x 2 neuron x 2 attn x 2 res)
  - A2, A3 (Transformer SeqEnc):   9 states each (0=ANN, 1..8=2 neuron x 2 attn x 2 res)
  - P1, P2, P3 (Causal Transf.):   9 states each (0=ANN, 1..8=2 neuron x 2 attn x 2 res)
  - E2, E3, A1 (MLP):              3 states each (0=ANN, 1=LIF, 2=LNM)
  - strategy (global):             2 states (0=no_kd, 1=kd)

Total = 2 * 25 * 9^5 * 3^3 = 79,716,150
Shards = 2 * 25 * 9 = 450 (indexed by (strategy, e1, a2))
Rows per shard = 9^4 * 3^3 = 177,147
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

VISUAL_ENCODINGS: Tuple[str, ...] = ("direct", "rate", "ttfs")
NEURON_TYPES: Tuple[str, ...] = ("lif", "lnm")
ATTENTION_TYPES: Tuple[str, ...] = ("sdsa", "qk")
RESIDUAL_TYPES: Tuple[str, ...] = ("yao_ms", "multi_lra")

NUM_STRATEGIES = 2
NUM_E1_STATES = 25
NUM_TRANSF_STATES = 9
NUM_MLP_STATES = 3

MODULE_ORDER: Tuple[str, ...] = ("E1", "E2", "E3", "A1", "A2", "A3", "P1", "P2", "P3")
TRANSFORMER_MODULES: Tuple[str, ...] = ("E1", "A2", "A3", "P1", "P2", "P3")
CAUSAL_MODULES: Tuple[str, ...] = ("P1", "P2", "P3")
MLP_MODULES: Tuple[str, ...] = ("E2", "E3", "A1")

# Mixed-radix order (most significant -> least significant)
DIGIT_NAMES: Tuple[str, ...] = (
    "strategy_id",
    "e1_id",
    "a2_id",
    "a3_id",
    "p1_id",
    "p2_id",
    "p3_id",
    "e2_id",
    "e3_id",
    "a1_id",
)
RADICES: Tuple[int, ...] = (2, 25, 9, 9, 9, 9, 9, 3, 3, 3)

NUM_SHARDS = 2 * 25 * 9          # 450
ROWS_PER_SHARD = 9**4 * 3**3     # 177,147
TOTAL_CONFIGS = NUM_SHARDS * ROWS_PER_SHARD  # 79,716,150


@dataclass(frozen=True)
class ModuleStateSpec:
    module_name: str
    state_id: int
    is_snn: bool
    is_transformer: bool
    causal: bool
    visual_encoding: str  # 'conventional' for ANN, 'direct'|'rate'|'ttfs' for E1 SNN, 'direct' otherwise
    neuron_type: str      # 'ann' | 'lif' | 'lnm'
    attention_type: str   # 'ann' | 'sdsa' | 'qk' | 'none'
    residual_type: str    # 'ann' | 'yao_ms' | 'multi_lra' | 'none'


def get_module_states(module_name: str) -> List[ModuleStateSpec]:
    """Return deterministic ordered list of all valid ModuleStateSpecs for a module."""
    if module_name == "E1":
        states = [
            ModuleStateSpec("E1", 0, False, True, False, "conventional", "ann", "ann", "ann")
        ]
        sid = 1
        for enc in VISUAL_ENCODINGS:
            for neuron in NEURON_TYPES:
                for attn in ATTENTION_TYPES:
                    for res in RESIDUAL_TYPES:
                        states.append(
                            ModuleStateSpec("E1", sid, True, True, False, enc, neuron, attn, res)
                        )
                        sid += 1
        return states

    if module_name in ("A2", "A3", "P1", "P2", "P3"):
        is_causal = module_name in CAUSAL_MODULES
        states = [
            ModuleStateSpec(module_name, 0, False, True, is_causal, "conventional", "ann", "ann", "ann")
        ]
        sid = 1
        for neuron in NEURON_TYPES:
            for attn in ATTENTION_TYPES:
                for res in RESIDUAL_TYPES:
                    states.append(
                        ModuleStateSpec(
                            module_name, sid, True, True, is_causal, "direct", neuron, attn, res
                        )
                    )
                    sid += 1
        return states

    if module_name in MLP_MODULES:
        return [
            ModuleStateSpec(module_name, 0, False, False, False, "conventional", "ann", "none", "none"),
            ModuleStateSpec(module_name, 1, True, False, False, "direct", "lif", "none", "none"),
            ModuleStateSpec(module_name, 2, True, False, False, "direct", "lnm", "none", "none"),
        ]

    raise ValueError(f"Unknown module name: {module_name!r}")


def encode_config_id(
    strategy_id: int,
    e1_id: int,
    a2_id: int,
    a3_id: int,
    p1_id: int,
    p2_id: int,
    p3_id: int,
    e2_id: int,
    e3_id: int,
    a1_id: int,
) -> int:
    """Bijectively encode 10 mixed-radix digits -> unique config_id in [0, 79,716,149]."""
    digits = (strategy_id, e1_id, a2_id, a3_id, p1_id, p2_id, p3_id, e2_id, e3_id, a1_id)
    cid = 0
    for d, r, name in zip(digits, RADICES, DIGIT_NAMES):
        if not (0 <= d < r):
            raise ValueError(f"{name}={d} out of range [0, {r - 1}]")
        cid = cid * r + d
    return int(cid)


def decode_config_id(config_id: int) -> Dict[str, int]:
    """Bijectively decode config_id in [0, 79,716,149] -> dict of 10 digits."""
    if not (0 <= config_id < TOTAL_CONFIGS):
        raise ValueError(f"config_id={config_id} out of range [0, {TOTAL_CONFIGS - 1}]")
    rem = int(config_id)
    out: Dict[str, int] = {}
    for name, r in zip(reversed(DIGIT_NAMES), reversed(RADICES)):
        out[name] = rem % r
        rem //= r
    return out


def shard_id_to_prefix(shard_id: int) -> Tuple[int, int, int]:
    """Decode shard_id in [0, 449] -> (strategy_id, e1_id, a2_id)."""
    if not (0 <= shard_id < NUM_SHARDS):
        raise ValueError(f"shard_id={shard_id} out of range [0, {NUM_SHARDS - 1}]")
    a2_id = shard_id % NUM_TRANSF_STATES
    rem = shard_id // NUM_TRANSF_STATES
    e1_id = rem % NUM_E1_STATES
    strategy_id = rem // NUM_E1_STATES
    return strategy_id, e1_id, a2_id


def generate_shard_index_arrays(shard_id: int) -> Dict[str, np.ndarray]:
    """Vectorized index arrays for all 177,147 rows of a single shard."""
    strategy_id, e1_id, a2_id = shard_id_to_prefix(shard_id)
    local = np.arange(ROWS_PER_SHARD, dtype=np.uint32)
    config_id = np.uint32(shard_id * ROWS_PER_SHARD) + local

    rem = local.copy()
    a1_id = (rem % 3).astype(np.uint8)
    rem //= 3
    e3_id = (rem % 3).astype(np.uint8)
    rem //= 3
    e2_id = (rem % 3).astype(np.uint8)
    rem //= 3
    p3_id = (rem % 9).astype(np.uint8)
    rem //= 9
    p2_id = (rem % 9).astype(np.uint8)
    rem //= 9
    p1_id = (rem % 9).astype(np.uint8)
    rem //= 9
    a3_id = (rem % 9).astype(np.uint8)

    s_arr = np.full(ROWS_PER_SHARD, strategy_id, dtype=np.uint8)
    e1_arr = np.full(ROWS_PER_SHARD, e1_id, dtype=np.uint8)
    a2_arr = np.full(ROWS_PER_SHARD, a2_id, dtype=np.uint8)

    num_snn = (
        (e1_arr > 0).astype(np.uint8)
        + (e2_id > 0).astype(np.uint8)
        + (e3_id > 0).astype(np.uint8)
        + (a1_id > 0).astype(np.uint8)
        + (a2_arr > 0).astype(np.uint8)
        + (a3_id > 0).astype(np.uint8)
        + (p1_id > 0).astype(np.uint8)
        + (p2_id > 0).astype(np.uint8)
        + (p3_id > 0).astype(np.uint8)
    )

    return {
        "config_id": config_id,
        "strategy_id": s_arr,
        "e1_id": e1_arr,
        "a2_id": a2_arr,
        "a3_id": a3_id,
        "p1_id": p1_id,
        "p2_id": p2_id,
        "p3_id": p3_id,
        "e2_id": e2_id,
        "e3_id": e3_id,
        "a1_id": a1_id,
        "num_snn_modules": num_snn,
    }
