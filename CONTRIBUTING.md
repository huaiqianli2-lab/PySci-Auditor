# Contributing to PySci-Auditor

Thank you for your interest in contributing! PySci-Auditor is a **strictly read-only** two-layer Python code auditor focused on high-SNR diagnostics for both general Python and scientific/ML/robotics codebases.

## Core Principles
1. **Never modify user code**: PRs must never add `--fix` flags, automated patching loops, or writes outside the plugin's own `data/` and ephemeral temp directories.
2. **Preserve sandbox least privilege**: Any change to `probes/sandbox.py` or `probes/worker.py` must maintain `--unshare-all`, `--clearenv`, read-only mounts, and AST-only sibling `.py` binding.
3. **Avoid benchmark overfitting**: Rules should capture general language, autograd, numerical, or geometry invariants—not hardcoded filenames or synthetic benchmark quirks.

## Local Development Setup
```bash
git clone https://github.com/walmfml88886666/PySci-Auditor.git
cd PySci-Auditor
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional runtime engines for full Layer 2 dynamic probing tests:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install mujoco
```

## Running Checks
```bash
pytest -q -rs
ruff check --no-fix --select E9,F,B src tests
```

## Pull Request Process
1. Open an issue first for substantial rules, probe changes, or false-positive reports.
2. Branch from `main`, keep commits focused, and link the issue (`Closes #<number>`).
3. Include both positive (buggy) and negative (clean) test cases for new static or dynamic rules.
