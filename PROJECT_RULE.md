# PySci-Auditor Project Rules (PROJECT_RULE.md)

1. **Strictly Read-Only — Never Modify User Code**: PySci-Auditor only discovers Python code issues, collects diagnostic evidence, and hands structured verification prompts to the host LLM. It never passes `--fix` and never modifies any user source or test file. Whether and how to edit code is decided solely by the user with the host LLM outside this plugin.
2. **Two-Layer Auditing + LLM Triage Loop**:
   - **Layer 1**: `ruff --no-fix` + `basedpyright` + built-in zero-dependency AST safety/bug rules (syntax, undefined symbols, typing, security, style, and noisy-rule collapsing).
   - **Layer 2**: 6-lineage scientific silent-bug `static_ast` + 8 `bwrap`-sandboxed dynamic micro-probes (data leakage, RNG contamination, autograd breakage, broadcasting/reduction, numerical stability, and multi-engine robotics simulation contracts).
   - Every candidate finding should be verified by the host LLM using `context_slice` and cross-file context before reporting to the user.
3. **`bubblewrap (bwrap)` Sandbox Boundary**: `run_dynamic_probe` defaults to `"auto"`. When `bwrap` is usable, probes execute offline (`--unshare-all`, `--clearenv`, read-only mounts of AST-imported sibling `.py` files only, ephemeral writable temp dir, resource limits, 15s timeout). If `bwrap` is unavailable, it automatically falls back to static-only (`dynamic_isolation="disabled"`).
4. **Honest Engine & Coverage Reporting**: `ruff`, `basedpyright`, `bwrap`, `torch`, and `mujoco` independently report `ok` / `missing` / `timeout` / `failed`. `dynamic_status` strictly distinguishes `disabled` / `not_applicable` / `completed` / `incomplete`; skipped targets or errors are never reported as passed.
5. **Keep Plugin Artifacts Self-Contained**: Store documentation, diagrams, runtime logs, and the triage ledger inside `{docs,data,.agent_logs}/`.
