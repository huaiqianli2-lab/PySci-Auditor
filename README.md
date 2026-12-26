<div align="center">
  <img src="antigravity-plugin/assets/logo.svg" width="96" height="96" alt="PySci-Auditor logo" />
  <h1>PySci-Auditor</h1>
  <p><strong>Strictly read-only two-layer Python code auditor (Ruff --no-fix / BasedPyright / AST + scientific silent-bug probes in a <code>bwrap</code> sandbox) with structured host-LLM triage handoff.</strong></p>
</div>

## Overview

PySci-Auditor finds Python defects across two complementary layers without ever modifying user code:

- **Layer 1 (General Python, zero execution)**: `ruff check --no-fix`, `basedpyright`, and a built-in zero-dependency AST fallback with per-file noisy-rule collapsing.
- **Layer 2 (Scientific / ML / Robotics Silent Bugs)**: 6-lineage static AST checks plus 8 `bubblewrap (bwrap)`-sandboxed dynamic micro-probes (`run_dynamic_probe="auto"`).

## Quickstart

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q -rs
```

Run the MCP server:

```bash
pysci-auditor-mcp --transport stdio
```

## License

MIT License — see [LICENSE](LICENSE).
