"""Global path and read-only two-layer audit limit configuration (never modifies user code)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class PathConfig(BaseModel):
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])

    @property
    def logs_dir(self) -> Path:
        return self.project_root / ".agent_logs"

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def ledger_db(self) -> Path:
        return self.data_dir / "auditor_ledger.db"

    @property
    def memory_index_file(self) -> Path:
        return self.data_dir / "MEMORY.md"

    def ensure_dirs(self) -> None:
        for d in (self.logs_dir, self.data_dir):
            d.mkdir(parents=True, exist_ok=True)


class AuditConfig(BaseModel):
    """Execution limits for Layer 1 (Ruff / BasedPyright / built-in AST) and Layer 2 (silent-bug probes)."""

    ruff_timeout_seconds: int = 25
    pyright_timeout_seconds: int = 45
    probe_timeout_seconds: int = 15
    max_dynamic_files: int = 12
    max_issues_returned: int = 80
    context_window_lines: int = 5
    auto_dream_max_bytes: int = 25_000
    mcp_http_port: int = 8766


class AppConfig(BaseModel):
    paths: PathConfig = Field(default_factory=PathConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)


DEFAULT_CONFIG = AppConfig()
