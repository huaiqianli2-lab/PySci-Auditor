"""Unit tests for bwrap AST least-privilege local import discovery and demo/example hygiene."""

from __future__ import annotations

import json
from pathlib import Path

from pysci_auditor.probes.report import run_silent_bug_audit
from pysci_auditor.probes.sandbox import discover_local_python_imports


def test_discover_local_python_imports_least_privilege(tmp_path: Path) -> None:
    proj = tmp_path / "pkg"
    sub = proj / "sub"
    sub.mkdir(parents=True)
    helper = proj / "helper.py"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    unused = proj / "unused.py"
    unused.write_text("UNUSED = 2\n", encoding="utf-8")
    secret = proj / ".env"
    secret.write_text("API_KEY=DO_NOT_MOUNT\n", encoding="utf-8")
    nested_init = sub / "__init__.py"
    nested_init.write_text("", encoding="utf-8")
    nested_mod = sub / "math_ops.py"
    nested_mod.write_text("SCALE = 3\n", encoding="utf-8")

    entry = proj / "entry.py"
    entry.write_text(
        "import helper\n"
        "from sub import math_ops\n"
        "def f(x):\n"
        "    return x * helper.VALUE + math_ops.SCALE\n",
        encoding="utf-8",
    )

    mounted = set(discover_local_python_imports(entry))
    assert helper.resolve() in mounted
    assert nested_init.resolve() in mounted
    assert unused.resolve() not in mounted
    assert secret.resolve() not in mounted
    assert all(p.suffix == ".py" for p in mounted)


def test_examples_bad_sci_triggers_expected_static_lineages() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    demo = repo_root / "examples" / "bad_sci.py"
    assert demo.is_file()
    rep = run_silent_bug_audit(demo, run_dynamic_probe=False)
    assert rep.read_only is True and rep.modifies_code is False
    assert not rep.passed
    cats = {e.category for e in rep.evidences}
    assert {"data_leakage", "numerical_instability", "rng_contamination"}.issubset(cats)


def test_example_host_configs_are_valid_and_sanitized() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg_dir = repo_root / "examples" / "host_configs"
    for name in ("chatgpt_developer_mode.json", "deepseek_harness_plugin.json"):
        data = json.loads((cfg_dir / name).read_text(encoding="utf-8"))
        assert data["mode"] == "read_only_audit_and_llm_triage"
        raw = json.dumps(data)
        assert "/home/" not in raw
        assert "192.168." not in raw
    toml_txt = (cfg_dir / "codex_mcp_snippet.toml").read_text(encoding="utf-8")
    assert "[mcp_servers.pysci_auditor]" in toml_txt
    assert "/home/" not in toml_txt
