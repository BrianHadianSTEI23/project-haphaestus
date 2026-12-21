"""Atomic Parquet/JSON storage, SHA-256 manifests, resume checks, and disk guards."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

SHARD_ARROW_SCHEMA = pa.schema(
    [
        ("config_id", pa.uint32()),
        ("strategy_id", pa.uint8()),
        ("e1_id", pa.uint8()),
        ("a2_id", pa.uint8()),
        ("a3_id", pa.uint8()),
        ("p1_id", pa.uint8()),
        ("p2_id", pa.uint8()),
        ("p3_id", pa.uint8()),
        ("e2_id", pa.uint8()),
        ("e3_id", pa.uint8()),
        ("a1_id", pa.uint8()),
        ("num_snn_modules", pa.uint8()),
        ("factorized_eps_l1", pa.float32()),
        ("factorized_eps_l2", pa.float32()),
        ("factorized_eps_l3", pa.float32()),
        ("factorized_eps_agg", pa.float32()),
        ("factorized_mean_fr", pa.float32()),
        ("factorized_sparsity", pa.float32()),
    ]
)

LIVE_CHUNK_ARROW_SCHEMA = pa.schema(
    [
        ("config_id", pa.uint32()),
        ("strategy_id", pa.uint8()),
        ("e1_id", pa.uint8()),
        ("a2_id", pa.uint8()),
        ("a3_id", pa.uint8()),
        ("p1_id", pa.uint8()),
        ("p2_id", pa.uint8()),
        ("p3_id", pa.uint8()),
        ("e2_id", pa.uint8()),
        ("e3_id", pa.uint8()),
        ("a1_id", pa.uint8()),
        ("num_snn_modules", pa.uint8()),
        ("live_eps_l1", pa.float32()),
        ("live_eps_l2", pa.float32()),
        ("live_eps_l3", pa.float32()),
        ("live_eps_agg", pa.float32()),
        ("live_cos_mean", pa.float32()),
        ("live_mean_fr", pa.float32()),
        ("live_sparsity", pa.float32()),
    ]
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_disk_budget(path: Path | str, min_free_gb: float = 1.5) -> float:
    """Raise RuntimeError if free disk space on target filesystem drops below min_free_gb."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    usage = shutil.disk_usage(p)
    free_gb = usage.free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Disk budget guard triggered on {p}: {free_gb:.2f} GiB free < {min_free_gb:.2f} GiB required."
        )
    return free_gb


def atomic_write_json(obj: Any, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(obj, indent=2)
    with tmp.open("w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def atomic_write_parquet(
    table: pa.Table,
    path: Path,
    compression: str = "zstd",
    compression_level: int = 3,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(
        table,
        tmp,
        compression=compression,
        compression_level=compression_level,
        use_dictionary=False,
    )
    os.replace(tmp, path)
    return path


def write_group_manifest(
    group_dir: Path,
    group_name: str,
    artifacts: Sequence[Path],
    metadata: Dict[str, Any] | None = None,
) -> Path:
    group_dir = Path(group_dir)
    art_entries = []
    for a in artifacts:
        a = Path(a)
        if a.exists():
            art_entries.append(
                {
                    "path": str(a.relative_to(group_dir)) if a.is_relative_to(group_dir) else str(a),
                    "size_bytes": int(a.stat().st_size),
                    "sha256": sha256_file(a),
                }
            )
    manifest = {
        "group_name": group_name,
        "status": "DONE",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "num_artifacts": len(art_entries),
        "artifacts": art_entries,
        "metadata": metadata or {},
    }
    return atomic_write_json(manifest, group_dir / "manifest.json")


def is_group_complete(group_dir: Path, expected_files: Sequence[str]) -> bool:
    group_dir = Path(group_dir)
    manifest_path = group_dir / "manifest.json"
    if not manifest_path.exists():
        return False
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if m.get("status") != "DONE":
            return False
    except Exception:
        return False
    return all((group_dir / rel).exists() for rel in expected_files)
