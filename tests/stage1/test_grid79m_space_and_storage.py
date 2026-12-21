"""Unit tests for grid79m exact mixed-radix space (79,716,150) and atomic storage."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.stage1.grid79m.space import (
    NUM_E1_STATES,
    NUM_MLP_STATES,
    NUM_SHARDS,
    NUM_STRATEGIES,
    NUM_TRANSF_STATES,
    ROWS_PER_SHARD,
    TOTAL_CONFIGS,
    decode_config_id,
    encode_config_id,
    generate_shard_index_arrays,
    get_module_states,
    shard_id_to_prefix,
)
from src.stage1.grid79m.storage import (
    SHARD_ARROW_SCHEMA,
    atomic_write_parquet,
    check_disk_budget,
    is_group_complete,
    write_group_manifest,
)


def test_exact_space_constants_and_state_counts():
    assert NUM_STRATEGIES == 2
    assert NUM_E1_STATES == 25
    assert NUM_TRANSF_STATES == 9
    assert NUM_MLP_STATES == 3
    assert NUM_SHARDS == 450
    assert ROWS_PER_SHARD == 177_147
    assert TOTAL_CONFIGS == 79_716_150
    assert len(get_module_states("E1")) == 25
    assert len(get_module_states("A2")) == 9
    assert len(get_module_states("A3")) == 9
    assert len(get_module_states("P1")) == 9
    assert len(get_module_states("P2")) == 9
    assert len(get_module_states("P3")) == 9
    assert len(get_module_states("E2")) == 3
    assert len(get_module_states("E3")) == 3
    assert len(get_module_states("A1")) == 3


def test_bijective_encode_decode_boundaries_and_random():
    boundaries = [
        0,
        1,
        ROWS_PER_SHARD - 1,
        ROWS_PER_SHARD,
        TOTAL_CONFIGS // 2 - 1,
        TOTAL_CONFIGS // 2,
        TOTAL_CONFIGS - 1,
    ]
    rng = random.Random(42)
    samples = boundaries + [rng.randrange(TOTAL_CONFIGS) for _ in range(1000)]
    for cid in samples:
        d = decode_config_id(cid)
        assert encode_config_id(**d) == cid


def test_shard_partition_exact_and_disjoint():
    arr0 = generate_shard_index_arrays(0)
    arr1 = generate_shard_index_arrays(1)
    arr_last = generate_shard_index_arrays(NUM_SHARDS - 1)

    assert len(arr0["config_id"]) == ROWS_PER_SHARD
    assert int(arr0["config_id"][0]) == 0
    assert int(arr0["config_id"][-1]) == ROWS_PER_SHARD - 1
    assert int(arr1["config_id"][0]) == ROWS_PER_SHARD
    assert int(arr_last["config_id"][-1]) == TOTAL_CONFIGS - 1
    assert shard_id_to_prefix(0) == (0, 0, 0)
    assert shard_id_to_prefix(NUM_SHARDS - 1) == (1, 24, 8)
    # Cross-check vectorized row matches scalar decode_config_id
    for row_idx in (0, 123, 99999, ROWS_PER_SHARD - 1):
        cid = int(arr_last["config_id"][row_idx])
        dec = decode_config_id(cid)
        for k, v in dec.items():
            assert int(arr_last[k][row_idx]) == v


def test_atomic_parquet_manifest_and_disk_guard(tmp_path: Path):
    arrs = generate_shard_index_arrays(0)
    zeros = np.zeros(ROWS_PER_SHARD, dtype=np.float32)
    cols = {
        **arrs,
        "factorized_eps_l1": zeros,
        "factorized_eps_l2": zeros,
        "factorized_eps_l3": zeros,
        "factorized_eps_agg": zeros,
        "factorized_mean_fr": zeros,
        "factorized_sparsity": zeros,
    }
    table = pa.table(cols, schema=SHARD_ARROW_SCHEMA)
    out = tmp_path / "shard_00.parquet"
    atomic_write_parquet(table, out)
    assert out.exists()
    meta = pq.read_metadata(out)
    assert meta.num_rows == ROWS_PER_SHARD

    write_group_manifest(tmp_path, "test_group", [out], {"rows": ROWS_PER_SHARD})
    assert is_group_complete(tmp_path, ["shard_00.parquet"]) is True
    assert is_group_complete(tmp_path, ["missing.parquet"]) is False

    # Disk guard must fail when required space is impossibly high
    with pytest.raises(RuntimeError, match="Disk budget guard"):
        check_disk_budget(tmp_path, min_free_gb=1e9)
