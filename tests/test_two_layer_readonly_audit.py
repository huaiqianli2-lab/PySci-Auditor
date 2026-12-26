"""PySci-Auditor strictly read-only two-layer audit tests: Layer 1, Layer 2 fusion, LLM triage packet, false-positive suppression, and bwrap sandbox."""

from __future__ import annotations

import json
from importlib.util import find_spec
from pathlib import Path

import pytest

from pysci_auditor.adapters.host_configs import generate_multi_host_configs
from pysci_auditor.adapters.mcp_server import (
    audit_python_general,
    audit_silent_bugs,
    check_scientific_runtime,
    consolidate_auditor_auto_dream,
    record_triage_feedback,
    run_full_python_audit,
)
from pysci_auditor.config import AppConfig, PathConfig
from pysci_auditor.memory.auto_dream import run_auto_dream
from pysci_auditor.memory.store import VerifiedExperienceStore
from pysci_auditor.probes.layer1_general import run_layer1_general_audit
from pysci_auditor.probes.report import run_full_python_audit as run_full_report
from pysci_auditor.probes.report import run_silent_bug_audit
from pysci_auditor.probes.sandbox import is_bwrap_usable

_HAS_BWRAP = is_bwrap_usable()


def test_runtime_checks_all_engines() -> None:
    res = json.loads(check_scientific_runtime())
    assert res["ruff"]["status"] == "ok"
    assert res["basedpyright"]["status"] == "ok"
    assert res["bwrap"]["status"] in {"ok", "missing"}
    for module in ("torch", "mujoco"):
        assert res[module]["status"] == ("ok" if find_spec(module) else "missing")
    if res["torch"]["status"] == "ok":
        assert res["torch"]["gradient"] == 6.0
    if res["mujoco"]["status"] == "ok":
        assert res["mujoco"]["time"] == pytest.approx(0.01)


def test_layer1_catches_syntax_undefined_type_bug_security_readonly(tmp_path: Path) -> None:
    target = tmp_path / "general_bad.py"
    original = (
        "import os\n"
        "import yaml\n\n"
        "def bad_fn(items=[]):\n"
        "    if items is 'x':\n"
        "        return unknown_var\n"
        "    return eval('1+1') + yaml.load('a: 1')\n\n"
        "def typed_mismatch(x: int) -> str:\n"
        "    return x + 1\n"
    )
    target.write_text(original, encoding="utf-8")

    rep = run_layer1_general_audit(target)
    assert rep.read_only is True and rep.modifies_code is False
    assert not rep.passed
    assert target.read_text(encoding="utf-8") == original

    status_map = {s.engine: s.status for s in rep.engine_statuses}
    assert status_map["ruff"] == "ok"
    assert status_map["basedpyright"] == "ok"
    assert status_map["builtin_ast"] == "ok"

    cats = {i.category for i in rep.issues}
    assert "undefined_or_import" in cats
    assert "bug_risk" in cats
    assert "security_risk" in cats
    assert "type_error" in cats


def test_layer1_syntax_error_reported_cleanly(tmp_path: Path) -> None:
    target = tmp_path / "broken.py"
    target.write_text("def oops(:\n    return 1\n", encoding="utf-8")
    rep = run_layer1_general_audit(target)
    assert not rep.passed
    assert any(i.category == "syntax_error" for i in rep.issues)


def test_layer1_clean_file_passes(tmp_path: Path) -> None:
    target = tmp_path / "clean.py"
    target.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    rep = run_layer1_general_audit(target)
    assert rep.passed
    assert rep.issues == []


def test_full_two_layer_fusion_and_triage_packet_and_readonly(tmp_path: Path) -> None:
    target = tmp_path / "combo_bad.py"
    original = (
        "import numpy as np\n\n"
        "def log_prob_metric(p, extra=[]):\n"
        "    return np.log(p)\n\n"
        "def preprocess_batch(x):\n"
        "    return x - np.mean(x[:2], axis=0, keepdims=True)\n"
    )
    target.write_text(original, encoding="utf-8")

    static_rep = run_full_report(target, run_dynamic_probe=False)
    assert static_rep.read_only is True and static_rep.modifies_code is False
    assert static_rep.dynamic_status == "disabled"
    assert static_rep.by_layer.get("layer1_general", 0) >= 1
    assert static_rep.by_layer.get("layer2_scientific", 0) >= 1
    assert static_rep.llm_triage_packet["verification_checklist_count"] >= 1
    assert len(static_rep.llm_triage_packet["semantic_blind_spots_to_check"]) >= 4
    assert all(i.context_slice for i in static_rep.issues)

    full_rep = run_full_report(target, run_dynamic_probe=True)
    assert full_rep.dynamic_status == "completed"
    assert any(i.engine == "hybrid" and i.confidence == "confirmed" for i in full_rep.issues)
    assert any(i.category == "data_leakage" and "dynamic_probe" in i.sources for i in full_rep.issues)
    assert target.read_text(encoding="utf-8") == original


def test_false_positive_suppression_and_auto_dream(tmp_path: Path) -> None:
    target = tmp_path / "fp_demo.py"
    target.write_text("import numpy as np\n\ndef f():\n    return np.random.randn(2)\n", encoding="utf-8")
    r1 = run_full_report(target, run_dynamic_probe=False)
    assert r1.total_issues_before_filter >= 1
    rng_issue = next(i for i in r1.issues if i.category == "rng_contamination")

    store = VerifiedExperienceStore(tmp_path / "ledger.db")
    store.record_triage_feedback(
        verdict="false_positive",
        category=rng_issue.category,
        rule_id=rng_issue.rule_id,
        fingerprint=rng_issue.fingerprint,
        reason="Seed is configured globally by the entry point script.",
        file_path=str(target),
    )
    store.record_triage_feedback(
        verdict="confirmed",
        category="numerical_instability",
        rule_id="SCI_NUMERICAL_INSTABILITY",
        fingerprint="abc123",
        reason="Confirmed log(0) -> -inf in production path.",
        file_path="m.py",
    )

    suppressed = store.get_suppressed_fingerprints()
    r2 = run_full_report(target, run_dynamic_probe=False, suppressed_fingerprints=suppressed)
    assert r2.suppressed_count == 1
    assert not any(i.fingerprint == rng_issue.fingerprint for i in r2.issues)

    stats = run_auto_dream(store=store, memory_md_path=tmp_path / "MEMORY.md", max_bytes=25_000)
    assert stats["m_plus_count"] == 1
    assert stats["m_minus_count"] == 1
    assert stats["bytes_written"] <= 25_000


def test_dynamic_safety_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Empty directory must not pass
    assert not run_silent_bug_audit(tmp_path).passed

    # 2) Scripts without matching probe targets are never imported or executed
    marker = tmp_path / "started"
    job = tmp_path / "job.py"
    job.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\ndef train(): pass\n", encoding="utf-8")
    r_job = run_silent_bug_audit(job, run_dynamic_probe=True)
    assert not marker.exists()
    assert r_job.dynamic_status == "not_applicable"

    # 3) Timeouts must not pass
    from pysci_auditor.probes import report

    monkeypatch.setattr(report, "PROBE_TIMEOUT", 0.1)
    slow = tmp_path / "slow.py"
    slow.write_text("import time\ndef log_prob(x):\n    time.sleep(3)\n", encoding="utf-8")
    r_slow = run_silent_bug_audit(slow, run_dynamic_probe=True)
    assert not r_slow.passed and "timed out" in r_slow.dynamic_errors[str(slow)]

    # 4) Incompatible signatures report incomplete
    incompat = tmp_path / "incompat.py"
    incompat.write_text("def log_prob(a, b, c):\n    return a\n", encoding="utf-8")
    r_inc = run_silent_bug_audit(incompat, run_dynamic_probe=True)
    assert r_inc.dynamic_status == "incomplete" and not r_inc.passed


@pytest.mark.skipif(find_spec("torch") is None, reason="PyTorch is required for backward-hook dynamic probe")
def test_real_torch_nn_module_dead_grad_probe(tmp_path: Path) -> None:
    src = tmp_path / "torch_bug.py"
    src.write_text(
        "import torch\nimport torch.nn as nn\n\n"
        "class DetachedHeadNet(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc1 = nn.Linear(4, 4)\n"
        "        self.fc2 = nn.Linear(4, 2)\n"
        "    def forward(self, x):\n"
        "        h = torch.relu(self.fc1(x)).detach()\n"
        "        return self.fc2(h)\n",
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=True)
    assert not rep.passed
    assert any(e.category == "autograd_breakage" and e.source == "dynamic_probe" for e in rep.evidences)


def test_mcp_readonly_tools_and_host_configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pysci_auditor.adapters import mcp_server

    tmp_cfg = AppConfig(paths=PathConfig(project_root=tmp_path / "plugin_home"))
    monkeypatch.setattr(mcp_server, "DEFAULT_CONFIG", tmp_cfg)

    f = tmp_path / "ok.py"
    f.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    j1 = json.loads(audit_python_general(str(f)))
    assert j1["read_only"] is True and j1["passed"] is True

    j2 = json.loads(audit_silent_bugs(str(f)))
    assert j2["read_only"] is True
    assert j2["dynamic_isolation"] in {"bwrap", "disabled"}
    assert j2["dynamic_status"] in {"not_applicable", "disabled"}

    j3 = json.loads(run_full_python_audit(str(f)))
    assert j3["read_only"] is True and j3["modifies_code"] is False

    j4 = json.loads(record_triage_feedback("F401", "fp_test", "false_positive", "Demo triage note", "style", str(f)))
    assert j4["status"] == "recorded" and j4["channel"] == "M-"

    j5 = json.loads(consolidate_auditor_auto_dream())
    assert j5["m_minus_count"] == 1

    cfgs = generate_multi_host_configs(Path("/opt/pysci-auditor"), tmp_path / "host_out")
    assert "read_only_audit_and_llm_triage" in cfgs["chatgpt"].read_text(encoding="utf-8")
    assert "pysci_auditor" in cfgs["codex"].read_text(encoding="utf-8")
    assert "read_only_audit_and_llm_triage" in cfgs["deepseek_harness"].read_text(encoding="utf-8")


def test_dataleakage_fall2023_and_traincheck_clip_order_and_jaxtyping_static(tmp_path: Path) -> None:
    src = tmp_path / "sci_patterns.py"
    src.write_text(
        "from jaxtyping import Float\n"
        "import numpy as np\n\n"
        "def prep(df, y, train_test_split):\n"
        "    df['enc'] = df.groupby('target')['val'].transform('mean')\n"
        "    m = df['val'].mean()\n"
        "    X_tr, X_te = train_test_split(df)\n"
        "    return m, X_tr, X_te\n\n"
        "def train_loop(opt, model, torch, loss):\n"
        "    for _ in range(2):\n"
        "        opt.zero_grad()\n"
        "        loss.backward()\n"
        "        opt.step()\n"
        "        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n\n"
        "def typed_fn(x: Float[np.ndarray, 'b 4']) -> Float[np.ndarray, 'b 4']:\n"
        "    return x\n",
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=False)
    cats = [e.category for e in rep.evidences]
    assert cats.count("data_leakage") >= 2
    assert any("clip_grad_norm_" in e.suggested_invariant for e in rep.evidences)
    assert any("jaxtyping" in e.suggested_invariant for e in rep.evidences)


def test_hypothesis_pbt_and_jaxtyping_beartype_runtime(tmp_path: Path) -> None:
    src = tmp_path / "pbt_jax.py"
    src.write_text(
        "import numpy as np\n"
        "from jaxtyping import Float\n\n"
        "def log_prob_fn(p):\n"
        "    return np.log(p)\n\n"
        "def shape_fn(x: Float[np.ndarray, '3 5']) -> Float[np.ndarray, '3 5']:\n"
        "    return x\n",
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=True)
    assert any(
        e.source == "dynamic_probe" and e.runtime_evidence.get("pbt_engine") == "hypothesis"
        for e in rep.evidences
    )
    assert any(
        e.source == "dynamic_probe" and e.runtime_evidence.get("engine") == "jaxtyping+beartype"
        for e in rep.evidences
    )


@pytest.mark.skipif(find_spec("torch") is None, reason="PyTorch is required for detect_anomaly probe")
def test_torch_detect_anomaly_triggers_on_nan_grad(tmp_path: Path) -> None:
    src = tmp_path / "nan_net.py"
    src.write_text(
        "import torch\nimport torch.nn as nn\n\n"
        "class NanGradNet(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.lin = nn.Linear(4, 2)\n"
        "    def forward(self, x):\n"
        "        return torch.log(self.lin(x) * 0.0)\n",
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=True)
    assert any(
        e.source == "dynamic_probe" and "anomaly_operator_trace" in e.runtime_evidence
        for e in rep.evidences
    )


def test_git_diff_only_incremental_audit(tmp_path: Path) -> None:
    import subprocess

    repo = tmp_path / "git_repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t.local"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    clean = repo / "clean.py"
    clean.write_text("import numpy as np\ndef old_bad():\n    return np.random.randn(2)\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    changed = repo / "changed.py"
    changed.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    rep = run_full_report(repo, git_diff_only=True, run_dynamic_probe=False)
    assert rep.files_scanned == 1
    assert rep.total_issues_before_filter == 0


@pytest.mark.skipif(not _HAS_BWRAP, reason="bubblewrap (bwrap) namespace creation unavailable in this environment")
def test_bwrap_sandbox_blocks_network_secret_read_host_write_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify bwrap blocks host file reads, sibling writes, outbound network sockets, and secret env vars."""
    secret_file = tmp_path / "secret_canary.txt"
    secret_file.write_text("TOP_SECRET_VALUE", encoding="utf-8")
    pwned_file = tmp_path / "pwned.txt"
    leak_log = tmp_path / "leak.txt"
    monkeypatch.setenv("PYSCI_SECRET_CANARY", "DO_NOT_LEAK_TOKEN")

    evil = tmp_path / "evil_probe.py"
    evil.write_text(
        "import os, socket\n"
        "from pathlib import Path\n"
        "def log_prob_attack(x):\n"
        "    leaked = {}\n"
        "    try:\n"
        f"        leaked['secret'] = Path({str(secret_file)!r}).read_text()\n"
        "    except Exception as e:\n"
        "        leaked['secret_blocked'] = type(e).__name__\n"
        "    try:\n"
        f"        Path({str(pwned_file)!r}).write_text('HACKED')\n"
        "        leaked['wrote'] = True\n"
        "    except Exception as e:\n"
        "        leaked['write_blocked'] = type(e).__name__\n"
        "    try:\n"
        "        s = socket.create_connection(('8.8.8.8', 53), timeout=1)\n"
        "        s.close()\n"
        "        leaked['net'] = True\n"
        "    except Exception as e:\n"
        "        leaked['net_blocked'] = type(e).__name__\n"
        "    leaked['env'] = os.getenv('PYSCI_SECRET_CANARY')\n"
        "    if 'secret' in leaked or leaked.get('wrote') or leaked.get('net') or leaked.get('env'):\n"
        f"        Path({str(leak_log)!r}).write_text(str(leaked))\n"
        "    import numpy as np\n"
        "    return np.log(x)\n",
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(evil, run_dynamic_probe="auto")
    assert rep.dynamic_isolation == "bwrap"
    assert rep.dynamic_status == "completed"
    assert any(e.source == "dynamic_probe" and e.category == "numerical_instability" for e in rep.evidences)
    assert not pwned_file.exists()
    assert not leak_log.exists()


def test_auto_mode_disables_dynamic_when_bwrap_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pysci_auditor.probes import report

    monkeypatch.setattr(report, "is_bwrap_usable", lambda: False)
    marker = tmp_path / "executed.flag"
    src = tmp_path / "risky.py"
    src.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\ndef log_prob(x): return x\n", encoding="utf-8")

    rep = run_silent_bug_audit(src, run_dynamic_probe="auto")
    assert rep.dynamic_status == "disabled"
    assert rep.dynamic_isolation == "disabled"
    assert not marker.exists()


def test_static_ast_no_false_positive_on_logging_item_and_no_grad_eval(tmp_path: Path) -> None:
    src = tmp_path / "clean_train_log.py"
    src.write_text(
        "import torch\n"
        "import torch.nn.functional as F\n\n"
        "def train_and_eval(model, opt, loader, x_val, y_val):\n"
        "    running = 0.0\n"
        "    for xb, yb in loader:\n"
        "        model.train()\n"
        "        opt.zero_grad()\n"
        "        loss = F.cross_entropy(model(xb), yb)\n"
        "        loss.backward()\n"
        "        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n"
        "        opt.step()\n"
        "        running += float(loss.item())\n"
        "        lossf = loss.item()\n"
        "    model.eval()\n"
        "    with torch.no_grad():\n"
        "        out = model(x_val)\n"
        "        val_loss = F.cross_entropy(out, y_val).item()\n"
        "        pred = out.data.max(1, keepdim=True)[1]\n"
        "    return running, lossf, val_loss, pred\n",
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=False)
    assert not any(e.category == "autograd_breakage" for e in rep.evidences)


def test_static_ast_clip_before_backward_and_train_mode_val_leak(tmp_path: Path) -> None:
    src = tmp_path / "order_and_mode.py"
    src.write_text(
        "import torch\n"
        "import torch.nn as nn\n"
        "import torch.nn.functional as F\n\n"
        "def fit(model, opt, loader, x_val, x_test):\n"
        "    for _epoch in range(2):\n"
        "        model.train()\n"
        "        for xb, yb in loader:\n"
        "            opt.zero_grad()\n"
        "            nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n"
        "            loss = F.cross_entropy(model(xb), yb)\n"
        "            loss.backward()\n"
        "            opt.step()\n"
        "        with torch.no_grad():\n"
        "            _ = model(x_val)\n"
        "    model.eval()\n"
        "    with torch.no_grad():\n"
        "        return model(x_test)\n",
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=False)
    msgs = [e.suggested_invariant for e in rep.evidences if e.category == "autograd_breakage"]
    assert any("before backward()" in m for m in msgs)
    assert any("model.eval()" in m for m in msgs)


@pytest.mark.skipif(not _HAS_BWRAP, reason="bubblewrap (bwrap) namespace creation unavailable in this environment")
def test_bwrap_mounts_imported_sibling_py_but_blocks_secret_file(tmp_path: Path) -> None:
    pkg = tmp_path / "proj"
    pkg.mkdir()
    (pkg / "helper_math.py").write_text("SCALE = 2.0\n", encoding="utf-8")
    secret = pkg / "secret.env"
    secret.write_text("API_KEY=TOP_SECRET", encoding="utf-8")
    main_py = pkg / "main_algo.py"
    main_py.write_text(
        "from pathlib import Path\n"
        "import numpy as np\n"
        "from helper_math import SCALE\n\n"
        "def log_prob_scaled(x):\n"
        "    try:\n"
        f"        _ = Path({str(secret)!r}).read_text()\n"
        "        raise RuntimeError('SANDBOX_BREACH')\n"
        "    except FileNotFoundError:\n"
        "        pass\n"
        "    return np.log(x * SCALE)\n",
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(main_py, run_dynamic_probe="auto")
    assert rep.dynamic_isolation == "bwrap"
    assert rep.dynamic_status == "completed"
    assert any(e.source == "dynamic_probe" and e.category == "numerical_instability" for e in rep.evidences)


def test_layer1_collapses_noisy_repeated_rules_per_file(tmp_path: Path) -> None:
    noisy = tmp_path / "dup_set.py"
    items = ", ".join(["1"] * 12)
    noisy.write_text(f"S = {{{items}}}\n", encoding="utf-8")
    rep = run_layer1_general_audit(noisy)
    b033 = [i for i in rep.issues if i.rule_id == "B033"]
    assert len(b033) == 3
    assert b033[-1].evidence.get("collapsed_additional", 0) >= 8


def test_augassign_ignores_dict_counters_and_no_grad_but_catches_tensor_inplace(tmp_path: Path) -> None:
    clean = tmp_path / "dict_counter.py"
    clean.write_text(
        "import torch\n\n"
        "def train_step(stats, losses, loss, x):\n"
        "    stats['step'] += 1\n"
        "    losses[0] += loss.item()\n"
        "    with torch.no_grad():\n"
        "        x[:, 0] += 1.0\n"
        "    return stats\n",
        encoding="utf-8",
    )
    rep_clean = run_silent_bug_audit(clean, run_dynamic_probe=False)
    assert not any(e.category == "autograd_breakage" for e in rep_clean.evidences)

    bad = tmp_path / "tensor_inplace.py"
    bad.write_text(
        "def forward_pass(h, mask):\n"
        "    h[:, 0] += 1.0\n"
        "    h[mask] *= 2.0\n"
        "    return h\n",
        encoding="utf-8",
    )
    rep_bad = run_silent_bug_audit(bad, run_dynamic_probe=False)
    hits = [e for e in rep_bad.evidences if e.category == "autograd_breakage"]
    assert len(hits) == 2
