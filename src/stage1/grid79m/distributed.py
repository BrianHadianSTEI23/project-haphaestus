"""Dynamic work-stealing distributed load balancer (localhost RTX 3050 + ssh semar GT 1030).

Uses a SQLite queue on the host to dynamically assign chunks of config_id in [0, 79,716,150)
proportional to each GPU's real speed:
  - local RTX 3050 (4 GB VRAM): larger chunks (default 4,096)
  - remote semar GT 1030 (2 GB VRAM, 667 GB disk): smaller chunks (default 1,024)
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pyarrow as pa
import torch

from .live_cascade import evaluate_live_candidates
from .space import TOTAL_CONFIGS, decode_config_id
from .storage import LIVE_CHUNK_ARROW_SCHEMA, atomic_write_parquet, sha256_file


class SQLiteWorkQueue:
    """Thread-safe persistent work-stealing queue for distributed brute-force runs."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_id INTEGER NOT NULL,
                end_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                worker_name TEXT,
                lease_ts REAL,
                rows_done INTEGER DEFAULT 0,
                elapsed_s REAL DEFAULT 0.0,
                output_path TEXT,
                sha256 TEXT,
                UNIQUE(start_id, end_id)
            )
            """
        )
        self._conn.commit()

    def seed_range(self, start_id: int, end_id: int, chunk_size: int) -> int:
        """Populate pending chunks deterministically if queue is empty."""
        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) FROM chunks")
            if cur.fetchone()[0] > 0:
                return 0
            rows = []
            s = start_id
            while s < end_id:
                e = min(s + chunk_size, end_id)
                rows.append((s, e, "pending"))
                s = e
            self._conn.executemany("INSERT OR IGNORE INTO chunks(start_id, end_id, status) VALUES (?, ?, ?)", rows)
            self._conn.commit()
            return len(rows)

    def recover_stale_leases(self) -> int:
        with self._lock:
            cur = self._conn.execute("UPDATE chunks SET status='pending', worker_name=NULL, lease_ts=NULL WHERE status='leased'")
            self._conn.commit()
            return cur.rowcount

    def lease_next(self, worker_name: str) -> Optional[Tuple[int, int, int]]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT chunk_id, start_id, end_id FROM chunks WHERE status='pending' ORDER BY chunk_id LIMIT 1"
            )
            row = cur.fetchone()
            if row is None:
                return None
            cid, s, e = row
            self._conn.execute(
                "UPDATE chunks SET status='leased', worker_name=?, lease_ts=? WHERE chunk_id=?",
                (worker_name, time.time(), cid),
            )
            self._conn.commit()
            return cid, s, e

    def mark_done(self, chunk_id: int, rows_done: int, elapsed_s: float, output_path: str, sha256: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE chunks SET status='done', rows_done=?, elapsed_s=?, output_path=?, sha256=? WHERE chunk_id=?",
                (rows_done, elapsed_s, output_path, sha256, chunk_id),
            )
            self._conn.commit()

    def mark_failed(self, chunk_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE chunks SET status='pending', worker_name=NULL, lease_ts=NULL WHERE chunk_id=?",
                (chunk_id,),
            )
            self._conn.commit()

    def summary(self) -> Dict[str, object]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT status, COUNT(*), COALESCE(SUM(rows_done), 0), COALESCE(SUM(elapsed_s), 0.0) FROM chunks GROUP BY status"
            )
            by_status = {s: {"chunks": c, "rows": r, "elapsed_s": t} for s, c, r, t in cur.fetchall()}
            cur2 = self._conn.execute(
                "SELECT worker_name, COUNT(*), COALESCE(SUM(rows_done), 0), COALESCE(SUM(elapsed_s), 0.0) FROM chunks WHERE status='done' GROUP BY worker_name"
            )
            by_worker = {
                w: {
                    "chunks": c,
                    "rows": r,
                    "elapsed_s": round(t, 2),
                    "configs_per_sec": round(r / max(t, 1e-6), 2),
                }
                for w, c, r, t in cur2.fetchall()
            }
            return {"by_status": by_status, "by_worker": by_worker}

    def close(self) -> None:
        self._conn.close()


def run_single_live_chunk(
    start_id: int,
    end_id: int,
    results_root: Path,
    snn_cfg: dict,
    out_path: Path,
    device: str = "cuda",
    batch_windows: int = 48,
) -> Dict[str, object]:
    """Execute live cascaded CUDA evaluation for config_id in [start_id, end_id) and write Parquet."""
    t0 = time.time()
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    candidates = []
    for cid in range(start_id, end_id):
        d = decode_config_id(cid)
        d["config_id"] = cid
        candidates.append(d)

    rows = evaluate_live_candidates(
        candidates, results_root, snn_cfg, device=dev, batch_windows=batch_windows, use_stage_memo=True
    )
    tbl = pa.table(
        {col: [r[col] for r in rows] for col in LIVE_CHUNK_ARROW_SCHEMA.names},
        schema=LIVE_CHUNK_ARROW_SCHEMA,
    )
    atomic_write_parquet(tbl, out_path, compression="zstd", compression_level=3)
    elapsed = time.time() - t0
    return {
        "start_id": start_id,
        "end_id": end_id,
        "rows": len(rows),
        "elapsed_s": round(elapsed, 3),
        "configs_per_sec": round(len(rows) / max(elapsed, 1e-6), 2),
        "output_path": str(out_path),
        "sha256": sha256_file(out_path),
        "device": str(dev),
    }


def bootstrap_semar(config: dict, repo_root: Path) -> Dict[str, object]:
    """Install 5 tiny deps if missing on semar and rsync ONLY g00..g04 cache/weights (~47 MB)
    into the existing git repo directory on semar (never overwrites tracked git files).
    """
    sw = config["distributed_g07"]["semar_worker"]
    host = sw["host"]
    rdir = sw["remote_dir"]
    rpy = sw["python"]

    # 1. Check SSH & ensure dirs
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"mkdir -p {rdir}/{config['results_root']} ~/stage1_grid79m_results"],
        check=True,
    )
    # 2. Install only missing light packages in existing ai-engineering conda env
    subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            host,
            f"{rpy} -c 'import pyarrow, safetensors, yaml, tqdm, einops' 2>/dev/null || {rpy} -m pip install --quiet pyarrow safetensors pyyaml tqdm einops",
        ],
        check=True,
    )
    # 3. Sync ONLY g00..g04 cache/weights (untracked runtime artifacts; code comes from git branch phase-1)
    for gname in ("g00_ann_cache", "g01_e1_visual", "g02_latent_encoders", "g03_action_encoders", "g04_predictors"):
        lpath = repo_root / config["results_root"] / gname
        if lpath.exists():
            dst = f"{host}:{rdir}/{config['results_root']}/{gname}/"
            subprocess.run(["rsync", "-az", "--exclude=__pycache__", f"{lpath}/", dst], check=True)

    return {"status": "BOOTSTRAPPED", "host": host, "remote_dir": rdir}


def run_distributed_coordinator(
    config: dict,
    repo_root: Path,
    workers: List[str],
    start_id: int = 0,
    max_configs: Optional[int] = None,
    resume: bool = True,
    benchmark_only: bool = False,
) -> Dict[str, object]:
    """Coordinate local RTX 3050 and remote ssh semar GT 1030 via dynamic work-stealing."""
    dg = config["distributed_g07"]
    results_root = repo_root / config["results_root"]
    g07_dir = results_root / "g07_bruteforce_live_distributed"
    g07_dir.mkdir(parents=True, exist_ok=True)
    local_chunks_dir = g07_dir / "local_chunks"
    local_chunks_dir.mkdir(parents=True, exist_ok=True)

    lw = dg["local_worker"]
    sw = dg["semar_worker"]

    if benchmark_only:
        bench_n = 512
        out: Dict[str, object] = {}
        threads = []
        results_box: Dict[str, dict] = {}

        def _bench_local():
            results_box["local_rtx3050"] = run_single_live_chunk(
                0, bench_n, results_root, config["snn"], local_chunks_dir / "bench_local.parquet",
                device=lw["device"], batch_windows=int(lw["eval_batch_windows"]),
            )

        def _bench_semar():
            cmd = (
                f"cd {sw['remote_dir']} && PYTHONPATH=. {sw['python']} "
                f"experiments/stage1_grid79m/groups/g07_bruteforce_live_distributed/main.py "
                f"--worker-mode --start-id 0 --end-id {bench_n} "
                f"--out-path ~/stage1_grid79m_results/bench_semar.parquet "
                f"--config configs/stage1/grid79m_config.yaml "
                f"--device {sw['device']} --batch-windows {int(sw['eval_batch_windows'])}"
            )
            p = subprocess.run(["ssh", "-o", "BatchMode=yes", sw["host"], cmd], capture_output=True, text=True)
            if p.returncode != 0:
                results_box["semar_gt1030"] = {"error": p.stderr.strip()[-400:]}
            else:
                last_line = [ln for ln in p.stdout.strip().splitlines() if ln.strip().startswith("{")][-1]
                results_box["semar_gt1030"] = json.loads(last_line)

        if "local:cuda" in workers or "local" in workers:
            t = threading.Thread(target=_bench_local)
            t.start()
            threads.append(t)
        if "semar:cuda" in workers or "semar" in workers:
            t = threading.Thread(target=_bench_semar)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()

        combined_cps = sum(float(v.get("configs_per_sec", 0.0)) for v in results_box.values())
        eta_hours = (TOTAL_CONFIGS / max(combined_cps, 1e-6)) / 3600.0
        out = {
            "benchmark_configs_per_worker": bench_n,
            "workers": results_box,
            "combined_configs_per_sec": round(combined_cps, 2),
            "estimated_full_79m_eta_hours": round(eta_hours, 2),
        }
        (g07_dir / "benchmark_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    # Full or bounded distributed work-stealing run
    end_id = TOTAL_CONFIGS if max_configs is None else min(start_id + int(max_configs), TOTAL_CONFIGS)
    q = SQLiteWorkQueue(repo_root / dg["queue_db"])
    if resume:
        q.recover_stale_leases()
    q.seed_range(start_id, end_id, int(sw["chunk_size"]))  # fine-grained 1,024-config chunks for smooth balancing

    def _local_loop():
        while True:
            item = q.lease_next(lw["name"])
            if item is None:
                break
            cid, s, e = item
            try:
                res = run_single_live_chunk(
                    s, e, results_root, config["snn"],
                    local_chunks_dir / f"chunk_{cid:06d}_{s}_{e}.parquet",
                    device=lw["device"], batch_windows=int(lw["eval_batch_windows"]),
                )
                q.mark_done(cid, res["rows"], res["elapsed_s"], res["output_path"], res["sha256"])
                print(f"  [g07][local] chunk {cid} [{s},{e}) {res['configs_per_sec']} cfg/s")
            except Exception as exc:
                print(f"  [g07][local] chunk {cid} FAILED: {exc}")
                q.mark_failed(cid)
                break

    def _semar_loop():
        while True:
            item = q.lease_next(sw["name"])
            if item is None:
                break
            cid, s, e = item
            rpath = f"~/stage1_grid79m_results/chunk_{cid:06d}_{s}_{e}.parquet"
            cmd = (
                f"cd {sw['remote_dir']} && PYTHONPATH=. {sw['python']} "
                f"experiments/stage1_grid79m/groups/g07_bruteforce_live_distributed/main.py "
                f"--worker-mode --start-id {s} --end-id {e} --out-path {rpath} "
                f"--config configs/stage1/grid79m_config.yaml "
                f"--device {sw['device']} --batch-windows {int(sw['eval_batch_windows'])}"
            )
            p = subprocess.run(["ssh", "-o", "BatchMode=yes", sw["host"], cmd], capture_output=True, text=True)
            if p.returncode != 0:
                print(f"  [g07][semar] chunk {cid} FAILED: {p.stderr.strip()[-200:]}")
                q.mark_failed(cid)
                break
            try:
                last_line = [ln for ln in p.stdout.strip().splitlines() if ln.strip().startswith("{")][-1]
                res = json.loads(last_line)
                q.mark_done(cid, res["rows"], res["elapsed_s"], f"{sw['host']}:{rpath}", res["sha256"])
                print(f"  [g07][semar] chunk {cid} [{s},{e}) {res['configs_per_sec']} cfg/s")
            except Exception as exc:
                print(f"  [g07][semar] parse error on chunk {cid}: {exc}")
                q.mark_failed(cid)
                break

    threads = []
    if any(w.startswith("local") for w in workers):
        t = threading.Thread(target=_local_loop)
        t.start()
        threads.append(t)
    if any(w.startswith("semar") for w in workers):
        t = threading.Thread(target=_semar_loop)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    summ = q.summary()
    (g07_dir / "distributed_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    q.close()
    return summ
