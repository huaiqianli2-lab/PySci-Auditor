"""Multi-host MCP configuration exporter for Codex CLI, ChatGPT Developer Mode, and DeepSeek Harness."""

from __future__ import annotations

import json
from pathlib import Path


def generate_multi_host_configs(
    project_root: Path,
    output_dir: Path,
    http_port: int = 8766,
) -> dict[str, Path]:
    """Export ready-to-use MCP configuration snippets for supported AI host applications."""
    output_dir.mkdir(parents=True, exist_ok=True)
    mcp_bin = project_root / ".venv" / "bin" / "pysci-auditor-mcp"

    codex_toml = output_dir / "codex_mcp_snippet.toml"
    codex_toml.write_text(
        f'''# Append to ~/.codex/config.toml to register PySci-Auditor in OpenAI Codex CLI (read-only audit)
[mcp_servers.pysci_auditor]
command = "{mcp_bin}"
args = []

[mcp_servers.pysci_auditor.env]
PYTHONUNBUFFERED = "1"
''',
        encoding="utf-8",
    )

    chatgpt_cfg = output_dir / "chatgpt_developer_mode.json"
    chatgpt_cfg.write_text(
        json.dumps(
            {
                "name": "PySci-Auditor",
                "mode": "read_only_audit_and_llm_triage",
                "transport": "streamable_http",
                "start_command": f"{mcp_bin} --transport streamable-http --port {http_port}",
                "local_bind": f"http://127.0.0.1:{http_port}/mcp",
                "endpoint_example": "https://<your-secure-tunnel>/mcp",
                "notes": f"Strictly read-only two-layer diagnostics (Ruff/BasedPyright + scientific silent-bug probes). Default port {http_port}.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    dsh_cfg = output_dir / "deepseek_harness_plugin.json"
    dsh_cfg.write_text(
        json.dumps(
            {
                "plugin": "pysci-auditor",
                "mode": "read_only_audit_and_llm_triage",
                "runtime": "cordis-mcp",
                "stdio_command": str(mcp_bin),
                "prefix_cache_zones": ["zone1_static", "zone2_deferred_tools", "zone3_semi_static", "zone4_dynamic"],
                "shared_ledger": str(project_root / "data" / "auditor_ledger.db"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "codex": codex_toml,
        "chatgpt": chatgpt_cfg,
        "deepseek_harness": dsh_cfg,
    }
