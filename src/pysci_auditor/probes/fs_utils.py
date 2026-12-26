"""Read-only file discovery, git diff filtering, and context slice extraction helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path

_SKIP_DIRS = {".venv", ".git", "__pycache__", ".agent_logs", ".pytest_cache", "node_modules", ".ruff_cache"}


def is_test_file(path: Path) -> bool:
    """Return True if the path looks like a test file or sits inside a tests directory."""
    return path.name.startswith("test_") or path.name.endswith("_test.py") or "tests" in path.parts


def discover_source_files(workspace_dir: Path, include_tests: bool = False) -> list[Path]:
    """Collect Python source files under workspace_dir (skipping .venv/.git/__pycache__/tests by default)."""
    ws = workspace_dir.resolve()
    if ws.is_file():
        return [ws] if ws.suffix == ".py" else []
    results: list[Path] = []
    for p in sorted(ws.rglob("*.py")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(ws)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        if not include_tests and is_test_file(rel):
            continue
        results.append(p)
    return results


def discover_git_changed_python_files(workspace_dir: Path) -> list[Path]:
    """Collect only added/modified Python files in the current Git working tree (PR-Agent / Qodo style)."""
    ws = workspace_dir.resolve()
    root = ws if ws.is_dir() else ws.parent
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return []
        top_proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        repo_root = Path(top_proc.stdout.strip()) if top_proc.returncode == 0 else root
    except Exception:
        return []
    out: list[Path] = []
    for line in proc.stdout.splitlines():
        if len(line) < 4:
            continue
        raw = line[3:].strip()
        if " -> " in raw:
            raw = raw.split(" -> ", 1)[1].strip()
        p = (repo_root / raw).resolve()
        if p.is_file() and p.suffix == ".py" and not p.is_symlink():
            if not any(part in _SKIP_DIRS for part in p.parts):
                out.append(p)
    return sorted(set(out))


def extract_context_slice(file_path: str | Path, line_no: int, window: int = 4) -> str:
    """Extract a numbered ±window line snippet around line_no for fast host-LLM verification."""
    p = Path(file_path)
    if not p.is_file():
        return ""
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if not lines:
        return ""
    start = max(1, line_no - window)
    end = min(len(lines), line_no + window)
    out: list[str] = []
    for ln in range(start, end + 1):
        marker = ">>" if ln == line_no else "  "
        out.append(f"{marker} {ln:4d} | {lines[ln - 1]}")
    return "\n".join(out)
