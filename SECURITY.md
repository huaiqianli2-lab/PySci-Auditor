# Security Policy

## Reporting a Vulnerability
If you discover a sandbox escape, environment leak, unintended file write, or command-injection risk in PySci-Auditor, please **do not** disclose it in a public issue before a fix is available.

Instead, open a [GitHub Security Advisory](https://github.com/walmfml88886666/PySci-Auditor/security/advisories/new) with:
- A minimal reproducible example
- Host OS, Python version, and `bwrap --version` output
- Impact assessment

## Security Model Summary
- **Static layer (Layer 1 & Layer 2A)**: Zero execution of target code; never invokes `ruff --fix`.
- **Dynamic layer (Layer 2B)**: Defaults to `run_dynamic_probe="auto"`. Executes inside Linux `bubblewrap (bwrap)` with `--unshare-all`, `--clearenv`, `--new-session`, `--die-with-parent`, read-only OS/Python mounts, and least-privilege AST-imported sibling `.py` mounts only.
- **Fallback behavior**: If `bwrap` is unavailable, `auto` disables dynamic execution completely. Do not pass `run_dynamic_probe="true"` on untrusted repositories when `bwrap` is missing.
- **Resource limits**: `RLIMIT_CPU=14s`, `RLIMIT_FSIZE=32MB`, `RLIMIT_NOFILE=256`, 15s wall timeout, max 12 candidate files per audit run.
