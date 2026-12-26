"""Non-intrusive runtime dynamic micro-probes (asymmetric broadcast / numerical stability / gradient health / metamorphic leakage / quaternion manifold)."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from pysci_auditor.core.state import SilentBugEvidence


def _load_module_isolated(module_path: Path) -> Any:
    mod_name = f"_probe_target_{hashlib.md5(str(module_path).encode()).hexdigest()[:10]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load target module: {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _dyn_evidence(
    *,
    file_path: Path,
    symbol: str,
    category: str,
    snippet: str,
    runtime_evidence: dict[str, Any],
    invariant: str,
) -> SilentBugEvidence:
    fp = hashlib.md5(f"dyn:{file_path}:{category}:{symbol}:{invariant}".encode()).hexdigest()[:12]
    return SilentBugEvidence(
        evidence_id=f"dyn_{fp[:8]}",
        file_path=str(file_path),
        line_no=1,
        symbol=symbol,
        category=category,  # type: ignore[arg-type]
        severity="high",
        source="dynamic_probe",
        code_snippet=snippet,
        runtime_evidence=runtime_evidence,
        suggested_invariant=invariant,
        fingerprint=fp,
        confidence="confirmed",
        llm_verify_question="Dynamic micro-probe reproduced this behavior at runtime; verify against real input domains whether production paths are affected.",
    )


def probe_asymmetric_broadcast(
    fn: Callable[..., Any],
    file_path: Path,
    symbol: str,
) -> list[SilentBugEvidence]:
    """Dynamic probe 1: test binary residual/loss functions with shapes (B=3, 1) and (B=3,) for unintended broadcasting."""
    evidences: list[SilentBugEvidence] = []
    rng = np.random.default_rng(42)
    pred = rng.normal(size=(3, 1)).astype(np.float64)
    target = rng.normal(size=(3,)).astype(np.float64)
    out = fn(pred, target)
    arr = np.asarray(out)
    if arr.ndim == 2 and arr.shape == (3, 3):
        evidences.append(
            _dyn_evidence(
                file_path=file_path,
                symbol=symbol,
                category="broadcast_reduction",
                snippet=f"{symbol}(pred(3,1), target(3,)) -> shape={arr.shape}",
                runtime_evidence={"pred_shape": [3, 1], "target_shape": [3], "out_shape": list(arr.shape)},
                invariant="Explicitly align/squeeze binary loss or residual inputs so (B,1) and (B,) never silently broadcast to (B,B).",
            )
        )
    return evidences


def probe_numerical_boundary(
    fn: Callable[[np.ndarray], Any],
    file_path: Path,
    symbol: str,
) -> list[SilentBugEvidence]:
    """Dynamic probe 2: inject 0.0 and extreme logits (1000.0 / -1000.0) to detect NaN or Inf propagation."""
    evidences: list[SilentBugEvidence] = []
    probes = {
        "zero_prob": np.array([[0.0, 1.0], [0.5, 0.5]], dtype=np.float64),
        "large_logits": np.array([[1000.0, 1001.0], [-1000.0, 0.0]], dtype=np.float64),
    }
    completed = False
    for pname, arr_in in probes.items():
        try:
            out = fn(arr_in)
            arr_out = np.asarray(out, dtype=np.float64)
            completed = True
            if np.isnan(arr_out).any() or np.isinf(arr_out).any():
                evidences.append(
                    _dyn_evidence(
                        file_path=file_path,
                        symbol=symbol,
                        category="numerical_instability",
                        snippet=f"{symbol}({pname}) produced NaN/Inf",
                        runtime_evidence={
                            "probe_input": pname,
                            "has_nan": bool(np.isnan(arr_out).any()),
                            "has_inf": bool(np.isinf(arr_out).any()),
                        },
                        invariant="Outputs must remain finite (np.isfinite) under extreme inputs such as 0.0 probabilities or large logits.",
                    )
                )
                break
        except Exception:
            continue
    if not completed:
        raise ValueError("No checkable numeric output produced")
    return evidences


def probe_batch_permutation_metamorphic(
    fn: Callable[[np.ndarray], np.ndarray],
    file_path: Path,
    symbol: str,
) -> list[SilentBugEvidence]:
    """Dynamic probe 3 (metamorphic): permute rows inside a batch to detect cross-sample contamination or leakage."""
    evidences: list[SilentBugEvidence] = []
    rng = np.random.default_rng(7)
    x = rng.normal(size=(5, 4)).astype(np.float64)
    perm = np.array([3, 0, 4, 1, 2])
    try:
        y1 = np.asarray(fn(x.copy()), dtype=np.float64)
        y2 = np.asarray(fn(x[perm].copy()), dtype=np.float64)
        if y1.shape == y2.shape and y1.shape[0] == 5:
            diff = float(np.max(np.abs(y1[perm] - y2)))
            if diff > 1e-6:
                evidences.append(
                    _dyn_evidence(
                        file_path=file_path,
                        symbol=symbol,
                        category="data_leakage",
                        snippet=f"{symbol} batch permutation invariance violated: max_diff={diff:.3e}",
                        runtime_evidence={"max_permutation_diff": diff},
                        invariant="Per-sample preprocessing/inference must not depend on other samples in the same batch (unless explicitly aggregating across samples).",
                    )
                )
    except Exception:
        pass
    return evidences


def probe_quaternion_manifold(
    fn: Callable[..., Any],
    file_path: Path,
    symbol: str,
) -> list[SilentBugEvidence]:
    """Dynamic probe 4: verify unit-norm conservation ||q|| = 1.0 on quaternion interfaces."""
    evidences: list[SilentBugEvidence] = []
    # Pure 90-deg rotation around Z axis in wxyz: [cos(45), 0, 0, sin(45)]
    q_wxyz = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], dtype=np.float64)
    res = fn(q_wxyz.copy())
    arr = np.asarray(res, dtype=np.float64)
    if not arr.ndim or not arr.size or arr.shape[-1] != 4:
        raise ValueError("Not a quaternion output")
    norms = np.linalg.norm(arr.reshape(-1, 4), axis=-1)
    norm = float(norms[np.argmax(np.abs(norms - 1.0))])
    if not np.isfinite(norm) or abs(norm - 1.0) > 1e-4:
        evidences.append(
            _dyn_evidence(
                file_path=file_path,
                symbol=symbol,
                category="sim_geometry_contract",
                snippet=f"{symbol}(unit_quat) norm={norm:.6f} != 1.0",
                runtime_evidence={"output_norm": norm if np.isfinite(norm) else str(norm)},
                invariant="Quaternion transforms/integrators must preserve the unit manifold ||q|| = 1.0 (tolerance < 1e-4).",
            )
        )
    return evidences


def probe_numpy_finite_diff_grad(
    loss_and_grad_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    file_path: Path,
    symbol: str,
) -> list[SilentBugEvidence]:
    """Dynamic probe 5: validate analytic (loss, grad) functions against central finite differences."""
    evidences: list[SilentBugEvidence] = []
    rng = np.random.default_rng(11)
    x = rng.normal(size=(4,)).astype(np.float64)
    _, analytic = loss_and_grad_fn(x)
    analytic_arr = np.asarray(analytic, dtype=np.float64)
    eps = 1e-6
    num_grad = np.zeros_like(x)
    for i in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[i] += eps
        xm[i] -= eps
        lp, _ = loss_and_grad_fn(xp)
        lm, _ = loss_and_grad_fn(xm)
        num_grad[i] = (float(lp) - float(lm)) / (2.0 * eps)
    if not np.isfinite(analytic_arr).all() or not np.isfinite(num_grad).all() or analytic_arr.shape != x.shape:
        return [
            _dyn_evidence(
                file_path=file_path,
                symbol=symbol,
                category="autograd_breakage",
                snippet=f"{symbol} gradient shape mismatch or non-finite values",
                runtime_evidence={"gradient_shape": list(analytic_arr.shape), "input_shape": list(x.shape)},
                invariant="Analytic gradients must match input shape and both analytic and numeric gradients must be finite.",
            )
        ]
    max_err = float(np.max(np.abs(analytic_arr - num_grad)))
    if np.allclose(analytic_arr, 0.0) and not np.allclose(num_grad, 0.0, atol=1e-5):
        evidences.append(
            _dyn_evidence(
                file_path=file_path,
                symbol=symbol,
                category="autograd_breakage",
                snippet=f"{symbol} analytic gradient is all zeros while numeric gradient is non-zero (max_num={np.max(np.abs(num_grad)):.3e})",
                runtime_evidence={"analytic_zero": True, "max_numeric_grad": float(np.max(np.abs(num_grad)))},
                invariant="Gradient flow must not be broken by detach/no_grad; analytic gradients must match central finite differences within atol=1e-4.",
            )
        )
    elif max_err > 1e-3:
        evidences.append(
            _dyn_evidence(
                file_path=file_path,
                symbol=symbol,
                category="autograd_breakage",
                snippet=f"{symbol} finite-difference gradient mismatch: max_err={max_err:.3e}",
                runtime_evidence={"max_grad_error": max_err},
                invariant="Analytic gradients must align with central finite differences (max_err <= 1e-3).",
            )
        )
    return evidences


def probe_torch_autograd_and_broadcast(
    obj: Any,
    file_path: Path,
    symbol: str,
) -> tuple[list[SilentBugEvidence], list[str]]:
    """Dynamic probe 6 (PyTorch): detect dead layers, broken autograd, and NaN/Inf gradients via backward hooks."""
    evidences: list[SilentBugEvidence] = []
    executed: list[str] = []
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return evidences, executed

    is_mod_cls = isinstance(obj, type) and issubclass(obj, nn.Module) and obj is not nn.Module
    if is_mod_cls:
        try:
            model = obj()
        except Exception:
            try:
                model = obj(4, 4)
            except Exception:
                return evidences, executed

        hook_nans: list[str] = []
        handles = []
        for mod_name, sub in model.named_modules():
            def _bw_hook(_m, _gin, gout, mname=mod_name or symbol):
                for g in gout:
                    if g is not None and (torch.isnan(g).any() or torch.isinf(g).any()):
                        hook_nans.append(mname)

            handles.append(sub.register_full_backward_hook(_bw_hook))

        try:
            x = torch.randn(3, 4, dtype=torch.float32, requires_grad=True)
            out = model(x)
            loss = out.sum() if isinstance(out, torch.Tensor) else out[0].sum()
            if not loss.requires_grad:
                evidences.append(
                    _dyn_evidence(
                        file_path=file_path,
                        symbol=symbol,
                        category="autograd_breakage",
                        snippet=f"{symbol}.forward(x).requires_grad == False",
                        runtime_evidence={"loss_requires_grad": False},
                        invariant="PyTorch nn.Module forward outputs must retain the autograd graph (requires_grad=True) during training.",
                    )
                )
            else:
                model.zero_grad()
                loss.backward()
                dead_params = [
                    pname
                    for pname, p in model.named_parameters()
                    if p.requires_grad and (p.grad is None or float(p.grad.abs().max()) == 0.0)
                ]
                nonfinite = [
                    name
                    for name, p in model.named_parameters()
                    if p.grad is not None and not torch.isfinite(p.grad).all()
                ]
                if dead_params or hook_nans or nonfinite:
                    anomaly_trace = ""
                    if hook_nans or nonfinite:
                        # Enable detect_anomaly only on demand after NaN/Inf is caught (zero overhead on healthy paths)
                        try:
                            with torch.autograd.detect_anomaly(check_nan=True):
                                x_an = torch.randn(3, 4, dtype=torch.float32, requires_grad=True)
                                out_an = model(x_an)
                                loss_an = out_an.sum() if isinstance(out_an, torch.Tensor) else out_an[0].sum()
                                model.zero_grad()
                                loss_an.backward()
                        except RuntimeError as exc:
                            anomaly_trace = str(exc)[:320]
                    runtime_ev: dict[str, Any] = {
                        "dead_or_none_params": dead_params,
                        "nan_modules": hook_nans,
                        "nonfinite_params": nonfinite,
                    }
                    if anomaly_trace:
                        runtime_ev["anomaly_operator_trace"] = anomaly_trace
                    evidences.append(
                        _dyn_evidence(
                            file_path=file_path,
                            symbol=symbol,
                            category="autograd_breakage",
                            snippet=(
                                f"{symbol} detected dead/disconnected params {dead_params[:3]} or non-finite grads {(hook_nans + nonfinite)[:2]}"
                                + (f" [detect_anomaly: {anomaly_trace[:100]}]" if anomaly_trace else "")
                            ),
                            runtime_evidence=runtime_ev,
                            invariant="All trainable parameters should receive finite, non-zero gradients after backward().",
                        )
                    )
            executed.append(f"torch_nn_module_hook:{symbol}")
        finally:
            for h in handles:
                h.remove()
        return evidences, executed

    if callable(obj) and any(k in symbol.lower() for k in ("loss", "forward", "step", "torch")):
        try:
            x = torch.randn(3, 4, dtype=torch.float32, requires_grad=True)
            y = torch.randn(3, 4, dtype=torch.float32)
            try:
                out = obj(x, y)
            except TypeError:
                out = obj(x)
            if isinstance(out, torch.Tensor):
                scalar = out.sum()
                if not scalar.requires_grad:
                    evidences.append(
                        _dyn_evidence(
                            file_path=file_path,
                            symbol=symbol,
                            category="autograd_breakage",
                            snippet=f"{symbol}(x) returned requires_grad=False (detached or no_grad path)",
                            runtime_evidence={"requires_grad": False},
                            invariant="Differentiable loss/forward functions must preserve requires_grad for gradient-bearing inputs.",
                        )
                    )
                else:
                    scalar.backward()
                    if x.grad is None or float(x.grad.abs().max()) == 0.0 or not torch.isfinite(x.grad).all():
                        evidences.append(
                            _dyn_evidence(
                                file_path=file_path,
                                symbol=symbol,
                                category="autograd_breakage",
                                snippet=f"{symbol} input gradient is None, all-zero, or NaN/Inf",
                                runtime_evidence={"x_grad_none": x.grad is None},
                                invariant="Input gradients must be finite and non-zero.",
                            )
                        )
                executed.append(f"torch_fn_grad:{symbol}")
        except Exception:
            pass
    return evidences, executed


def probe_hypothesis_numerical_pbt(
    fn: Callable[[np.ndarray], Any],
    file_path: Path,
    symbol: str,
) -> list[SilentBugEvidence]:
    """Dynamic probe 7 (inspired by agentic-pbt): bounded deterministic Hypothesis PBT for minimal numerical counterexamples."""
    try:
        from hypothesis import HealthCheck, given, settings
        from hypothesis import strategies as st
    except Exception:
        return []

    found: dict[str, Any] = {}
    vec_strat = st.lists(
        st.one_of(
            st.just(0.0),
            st.just(1e-30),
            st.just(1e3),
            st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False),
        ),
        min_size=2,
        max_size=4,
    )

    @settings(
        max_examples=12,
        derandomize=True,
        deadline=None,
        suppress_health_check=list(HealthCheck),
    )
    @given(vals=vec_strat)
    def _check(vals: list[float]) -> None:
        arr = np.array([vals], dtype=np.float64)
        try:
            out = np.asarray(fn(arr), dtype=np.float64)
        except Exception:
            return
        if not np.isfinite(out).all():
            found["counterexample"] = vals
            found["has_nan"] = bool(np.isnan(out).any())
            found["has_inf"] = bool(np.isinf(out).any())
            raise AssertionError("non-finite output")

    try:
        _check()
    except AssertionError:
        pass
    if found:
        return [
            _dyn_evidence(
                file_path=file_path,
                symbol=symbol,
                category="numerical_instability",
                snippet=f"{symbol} Hypothesis PBT found non-finite minimal counterexample: {found['counterexample']}",
                runtime_evidence={"minimal_counterexample": found["counterexample"], "pbt_engine": "hypothesis"},
                invariant="Outputs must remain finite (np.isfinite) across valid bounded non-negative inputs.",
            )
        ]
    return []


def probe_jaxtyping_beartype(
    fn: Callable[..., Any],
    file_path: Path,
    symbol: str,
) -> list[SilentBugEvidence]:
    """Dynamic probe 8 (jaxtyping + beartype): enforce runtime symbolic shape and dtype contracts."""
    try:
        from beartype import beartype
        from beartype.roar import BeartypeCallHintParamViolation, BeartypeCallHintReturnViolation
        from jaxtyping import jaxtyped
    except Exception:
        return []
    anns = getattr(fn, "__annotations__", None) or {}
    if not any("jaxtyping" in repr(v) or "[" in str(v) for v in anns.values()):
        return []
    wrapped = jaxtyped(typechecker=beartype)(fn)
    rng = np.random.default_rng(19)
    try:
        wrapped(rng.normal(size=(3, 4)).astype(np.float32))
    except (BeartypeCallHintParamViolation, BeartypeCallHintReturnViolation, TypeError) as exc:
        msg = str(exc)[:260]
        if "missing" in msg and "positional argument" in msg:
            return []
        return [
            _dyn_evidence(
                file_path=file_path,
                symbol=symbol,
                category="broadcast_reduction",
                snippet=f"{symbol} violated jaxtyping/beartype shape or dtype contract: {msg[:100]}",
                runtime_evidence={"contract_error": msg, "engine": "jaxtyping+beartype"},
                invariant="Input and output tensors must satisfy the declared jaxtyping symbolic shape and dtype contract.",
            )
        ]
    except Exception:
        return []
    return []


_PROBES = {
    "asymmetric_broadcast": (("loss", "residual", "diff", "error"), probe_asymmetric_broadcast),
    "numerical_boundary": (("softmax", "entropy", "log_prob", "kl_div", "normalize"), probe_numerical_boundary),
    "hypothesis_pbt": (("softmax", "entropy", "log_prob", "kl_div", "normalize"), probe_hypothesis_numerical_pbt),
    "batch_permutation_metamorphic": (("preprocess", "transform", "normalize", "scale_batch", "standardize"), probe_batch_permutation_metamorphic),
    "quaternion_manifold": (("quat", "pose", "rot"), probe_quaternion_manifold),
    "finite_diff_grad": (("grad",), probe_numpy_finite_diff_grad),
}
_TORCH_NAMES = ("loss", "forward", "step", "torch")


def _matching_probes(name):
    for label, (keys, probe) in _PROBES.items():
        if label == "finite_diff_grad" and "step" in name.lower():
            continue
        if any(k in name.lower() for k in keys):
            yield label, probe


def probe_targets(tree):
    """Only consider module-level definitions. Do not import unrelated scripts."""
    import ast

    torch_used = any(
        (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "torch")
        or (isinstance(n, ast.Import) and any(a.name.split(".")[0] == "torch" for a in n.names))
        for n in ast.walk(tree)
    )
    jaxtyping_used = any(
        (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "jaxtyping")
        or (isinstance(n, ast.Import) and any(a.name.split(".")[0] == "jaxtyping" for a in n.names))
        for n in ast.walk(tree)
    )
    targets = {}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or node.name.startswith("_"):
            continue
        is_class = isinstance(node, ast.ClassDef)
        if is_class:
            pytorch = torch_used and any(ast.unparse(base).endswith("Module") for base in node.bases)
        else:
            pytorch = torch_used and any(k in node.name.lower() for k in _TORCH_NAMES)
        has_jax_ann = False
        if not is_class and jaxtyping_used:
            anns = [ast.unparse(a.annotation) for a in node.args.args if a.annotation is not None]
            if node.returns is not None:
                anns.append(ast.unparse(node.returns))
            has_jax_ann = any(any(p in t for p in ("Float[", "Int[", "Bool[", "Real[", "Shaped[")) for t in anns)
        if pytorch or has_jax_ann or (not is_class and any(_matching_probes(node.name))):
            targets[node.name] = (node.lineno, pytorch, has_jax_ann)
    return targets


def run_target_probes(file_path, targets):
    mod = _load_module_isolated(file_path)
    executed, evidences, skipped = [], [], []
    for name, meta in targets.items():
        if len(meta) == 3:
            lineno, pytorch, has_jax_ann = meta
        else:
            lineno, pytorch = meta
            has_jax_ann = False
        obj = getattr(mod, name, None)
        if not callable(obj):
            skipped.append(name)
            continue
        hits = []
        before = len(executed)
        if not isinstance(obj, type):
            for label, probe in _matching_probes(name):
                try:
                    hits.extend(probe(obj, file_path, name))
                except Exception:
                    continue
                executed.append(f"{label}:{name}")
            if has_jax_ann:
                try:
                    hits.extend(probe_jaxtyping_beartype(obj, file_path, name))
                    executed.append(f"jaxtyping_beartype:{name}")
                except Exception:
                    skipped.append(f"jaxtyping:{name}")
        if pytorch:
            try:
                t_hits, names = probe_torch_autograd_and_broadcast(obj, file_path, name)
                hits.extend(t_hits)
                executed.extend(names)
            except Exception:
                skipped.append(f"torch:{name}")
        if len(executed) == before:
            skipped.append(name)
        for hit in hits:
            hit.line_no = lineno
            evidences.append(hit)
    return evidences, executed, skipped


def run_dynamic_probes_on_file(file_path: Path) -> tuple[list[SilentBugEvidence], list[str]]:
    """Direct convenience helper using the same isolated worker path as the MCP server."""
    from pysci_auditor.probes.report import run_silent_bug_audit

    report = run_silent_bug_audit(file_path)
    return [e for e in report.evidences if e.source == "dynamic_probe"], report.dynamic_probes_executed
