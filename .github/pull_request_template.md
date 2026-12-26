## Summary
<!-- Briefly describe what this PR changes and which issue it closes (e.g., Closes #1). -->

## Type of Change
- [ ] Bug fix
- [ ] New rule / probe / feature
- [ ] Documentation / diagram update
- [ ] CI / packaging / maintenance

## Checklist
- [ ] Preserves **strictly read-only** behavior (never passes `--fix`, never writes user code)
- [ ] Tested with `pytest -q`
- [ ] Verified with `ruff check --no-fix`
- [ ] No hardcoded secrets, personal paths, or private data included
- [ ] Documentation / `CHANGELOG.md` updated where relevant
