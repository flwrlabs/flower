"""Evaluation result types and results.json helpers.

Overall success is computed from total successes and episodes so suites
with different sizes are weighted correctly.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.2"


@dataclass
class TaskResult:
    """Rollout outcome of one task."""

    task_id: int
    task_name: str
    n_episodes: int
    n_success: int
    success_rate: float


@dataclass
class BenchmarkSuiteResult:
    """Rollout outcome of one suite, with its per-task results."""

    n_episodes: int
    n_success: int
    success_rate: float
    per_task: list[TaskResult] = field(default_factory=list)


@dataclass
class BenchmarkResult:
    """Rollout outcomes of every evaluated suite, keyed by suite name."""

    suites: dict[str, BenchmarkSuiteResult]


@dataclass
class DeviceInfo:
    """Device the evaluation ran on."""

    type: str
    name: str
    count: int = 1


@dataclass
class RunResults:  # pylint: disable=too-many-instance-attributes
    """Top-level results JSON."""

    schema_version: str
    run_id: str
    backend: str
    checkpoint: str | None
    benchmark: str
    config_hash: str
    git_commit: str | None
    started_at: str
    finished_at: str
    wall_time_s: float
    device: DeviceInfo
    n_episodes_per_task: int
    seed: int
    suites: dict[str, dict[str, Any]]
    overall: dict[str, Any]
    # Seen/held-out aggregates and partition provenance.
    aggregates: dict[str, Any] = field(default_factory=dict)
    partition_manifest_hash: str | None = None
    # Checkpoint, action horizon and configuration used for evaluation.
    provenance: dict[str, Any] | None = None


def config_hash(config: dict | str) -> str:
    """SHA256 of the canonicalized config. Accepts a dict or a JSON string."""
    if isinstance(config, dict):
        config = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(config.encode("utf-8")).hexdigest()


def git_commit(repo_dir: str | Path | None = None) -> str | None:
    """Return the short git commit of `repo_dir` (or CWD), or None outside git."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir) if repo_dir else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def write_results(path: str | Path, results: RunResults) -> None:
    """Write `results` to `path` as JSON, atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(results)
    # Atomic write (tmp + rename), like the per-suite eval JSONs and the server
    # checkpoints — a crash mid-write never leaves a torn results.json.
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=False)
    tmp.replace(path)


def tag_suites(suites: dict, heldout_eval_ids: dict[str, set[int]]) -> dict:
    """Attach tags=['seen'|'held_out'] to every per_task entry."""
    for sname, s in suites.items():
        held = heldout_eval_ids.get(sname, set())
        for t in s.get("per_task", []):
            t["tags"] = ["held_out"] if t["task_id"] in held else ["seen"]
    return suites


def compute_aggregates(suites: dict) -> dict[str, Any]:
    """Compute success rates as totals/episodes, never average-of-averages."""
    buckets: dict[str, list[dict[str, Any]]] = {
        "overall": [],
        "seen": [],
        "held_out": [],
    }
    for s in suites.values():
        for t in s.get("per_task", []):
            buckets["overall"].append(t)
            for tag in t.get("tags", []):
                if tag in buckets:
                    buckets[tag].append(t)

    def _agg(tasks, with_ntasks=False):
        n_eps = sum(t["n_episodes"] for t in tasks)
        n_suc = sum(t["n_success"] for t in tasks)
        out = {
            "n_episodes": n_eps,
            "n_success": n_suc,
            "success_rate": (n_suc / n_eps) if n_eps else None,
        }
        if with_ntasks:
            out["n_tasks"] = len(tasks)
        return out

    return {
        "overall": _agg(buckets["overall"]),
        "seen": _agg(buckets["seen"], with_ntasks=True),
        "held_out": _agg(buckets["held_out"], with_ntasks=True),
    }


def now_iso() -> str:
    """Return the current UTC time in ISO 8601 format, to the second."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
