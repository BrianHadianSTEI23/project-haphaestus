"""Exhaustive 79,716,150-configuration Stage I grid exploration package (Rev. 2).

Space: E1(25) x A2(9) x A3(9) x P1(9) x P2(9) x P3(9) x E2(3) x E3(3) x A1(3) x strategy(2)
     = 79,716,150 unique configurations (450 Parquet shards x 177,147 rows/shard).
"""

from .space import (
    MODULE_ORDER,
    NUM_E1_STATES,
    NUM_MLP_STATES,
    NUM_SHARDS,
    NUM_STRATEGIES,
    NUM_TRANSF_STATES,
    ROWS_PER_SHARD,
    TOTAL_CONFIGS,
    ModuleStateSpec,
    decode_config_id,
    encode_config_id,
    generate_shard_index_arrays,
    get_module_states,
    shard_id_to_prefix,
)

__all__ = [
    "MODULE_ORDER",
    "NUM_E1_STATES",
    "NUM_TRANSF_STATES",
    "NUM_MLP_STATES",
    "NUM_STRATEGIES",
    "NUM_SHARDS",
    "ROWS_PER_SHARD",
    "TOTAL_CONFIGS",
    "ModuleStateSpec",
    "get_module_states",
    "encode_config_id",
    "decode_config_id",
    "shard_id_to_prefix",
    "generate_shard_index_arrays",
]
