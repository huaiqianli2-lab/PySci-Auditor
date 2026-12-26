<div align="center">
  <img src="antigravity-plugin/assets/logo.svg" width="96" height="96" alt="PySci-Auditor logo" />
  <h1>PySci-Auditor</h1>
  <p><strong>Strictly read-only two-layer Python code auditor (Ruff --no-fix / BasedPyright / AST + scientific silent-bug probes in a <code>bwrap</code> sandbox) with structured host-LLM triage handoff.</strong></p>
  <p>
    <a href="https://github.com/walmfml88886666/PySci-Auditor/actions/workflows/ci.yml"><img src="https://github.com/walmfml88886666/PySci-Auditor/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-emerald.svg" alt="MIT License" /></a>
    <img src="https://img.shields.io/badge/python-3.12%2B-blue.svg" alt="Python 3.12+" />
    <img src="https://img.shields.io/badge/mode-read--only-0f766e.svg" alt="Strictly Read-Only" />
    <img src="https://img.shields.io/badge/protocol-MCP-7c3aed.svg" alt="MCP" />
  </p>
</div>

## Overview

PySci-Auditor separates **defect discovery and evidence collection** from **code modification**. It never passes `--fix` and never edits any user source or test file. Instead, it emits normalized findings, numbered `±5`-line context slices, and targeted `llm_verify_question` prompts for the host LLM to verify independently before reporting.

## Architecture & Workflow

See [docs/architecture.md](docs/architecture.md) for the full design rationale, research lineage, and trade-offs.

### End-to-End Audit Workflow
![PySci-Auditor End-to-End Workflow](docs/pysci_auditor_workflow.png)

### Architecture & Detection Taxonomy
![PySci-Auditor Architecture](docs/pysci_auditor_architecture.png)

## Quickstart

```bash
git clone https://github.com/walmfml88886666/PySci-Auditor.git
cd PySci-Auditor
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pysci-auditor-mcp --transport stdio
```

## Contributing & Security

- [CONTRIBUTING.md](CONTRIBUTING.md)
- [SECURITY.md](SECURITY.md)
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)

## License

MIT License — see [LICENSE](LICENSE).
