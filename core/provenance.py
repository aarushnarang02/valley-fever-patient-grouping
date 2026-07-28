"""Run provenance: make every result in this repository reproducible and attributable.

The design assumption is that a research result is not a number, it is a number
plus the exact conditions that produced it. Every pipeline in this repository
opens a :class:`RunManifest` before doing work and writes it beside the output,
so any figure or table can be traced back to a commit, a seed, a configuration
and a content hash of the inputs.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

TRACKED_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy")


def content_hash(obj: Any) -> str:
    """Return a stable SHA256 over an arbitrary JSON-ish object or DataFrame.

    Stability matters more than speed here. Dict key order, float formatting and
    row order are all normalised so that the same logical input always produces
    the same digest across machines and Python versions.
    """
    payload = _canonical(obj)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical(obj: Any) -> str:
    # Imported lazily so that `core` stays usable in environments without pandas.
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover - pandas is a hard dep in practice
        pd = None

    if pd is not None and isinstance(obj, pd.DataFrame):
        frame = obj.sort_index(axis=1)
        rows = [
            "|".join(_scalar(v) for v in row)
            for row in frame.itertuples(index=False, name=None)
        ]
        return "\n".join([",".join(map(str, frame.columns)), *sorted(rows)])
    if pd is not None and isinstance(obj, pd.Series):
        return _canonical(obj.to_frame())
    return json.dumps(obj, sort_keys=True, default=_scalar, separators=(",", ":"))


def _scalar(value: Any) -> str:
    if value is None:
        return "<NA>"
    if isinstance(value, float):
        # Collapse -0.0/0.0 and pin precision so platform float repr cannot drift.
        if value != value:
            return "<NaN>"
        return f"{value + 0.0:.12g}"
    return str(value)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def _git_dirty() -> bool | None:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(out.stdout.strip()) if out.returncode == 0 else None


def _package_versions() -> dict[str, str]:
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


@dataclass
class RunManifest:
    """Everything needed to re-run a pipeline and expect the same answer."""

    pipeline: str
    seed: int
    config: dict[str, Any] = field(default_factory=dict)
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    git_commit: str | None = field(default_factory=_git_commit)
    git_dirty: bool | None = field(default_factory=_git_dirty)
    python: str = field(default_factory=lambda: sys.version.split()[0])
    platform: str = field(default_factory=platform.platform)
    packages: dict[str, str] = field(default_factory=_package_versions)

    def record_input(self, name: str, obj: Any) -> str:
        digest = content_hash(obj)
        self.inputs[name] = digest
        return digest

    def record_output(self, name: str, obj: Any) -> str:
        digest = content_hash(obj)
        self.outputs[name] = digest
        return digest

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    def summary_line(self) -> str:
        dirty = "" if not self.git_dirty else " (uncommitted changes)"
        commit = (self.git_commit or "no-git")[:8]
        return f"run {self.run_id} | {self.pipeline} | seed={self.seed} | {commit}{dirty}"
