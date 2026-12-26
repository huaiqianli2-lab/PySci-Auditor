"""Isolated dynamic probe worker (runs inside bwrap when available) with CPU/file/fd limits."""

from __future__ import annotations

import json
import resource
import sys
from pathlib import Path

from pysci_auditor.probes.dynamic_microprobe import run_target_probes


def _apply_soft_rlimits() -> None:
    """Apply soft OS resource caps without limiting RLIMIT_AS (avoids killing PyTorch/OpenBLAS mmap)."""
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (14, 15))
        resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024 * 1024, 32 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    except (ValueError, OSError):
        pass


def main() -> None:
    _apply_soft_rlimits()
    file_path, dest = map(Path, sys.argv[1:3])
    targets = json.load(sys.stdin)
    # Append target parent at the end of sys.path so AST-mounted sibling .py modules import cleanly without shadowing stdlib/plugin packages
    parent_str = str(file_path.resolve().parent)
    if parent_str not in sys.path:
        sys.path.append(parent_str)
    try:
        hits, names, skipped = run_target_probes(file_path, targets)
        result = {"hits": [h.model_dump(mode="json") for h in hits], "names": names, "skipped": skipped}
    except (Exception, SystemExit) as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"[:240]}
    dest.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
