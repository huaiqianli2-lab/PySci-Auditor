"""Static AST taint and contract auditor covering 6 scientific silent-bug lineages."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from pysci_auditor.core.state import SilentBugCategory, SilentBugEvidence
from pysci_auditor.probes.fs_utils import discover_source_files

_VERIFY_QUESTIONS = {
    "data_leakage": "Trace upstream data flow: does fit/stat computation actually touch validation, test, or full data? If fit strictly on train and transform on test, mark as false positive.",
    "rng_contamination": "Check whether the entry point sets a unified seed and whether strict reproducibility is required here (or if nondeterminism is intentional).",
    "autograd_breakage": "Verify whether this line executes on the active differentiable training path (rather than logging, metric accumulation, or eval-only code).",
    "broadcast_reduction": "Inspect actual runtime tensor/array shapes (e.g., (B,1) vs (B,)) to confirm whether unintended broadcasting or wrong reduction axis occurs.",
    "numerical_instability": "Check whether real input values can reach 0, negative numbers, tiny denominators, or extreme logits; downgrade if upstream bounds guarantee safety.",
    "sim_geometry_contract": "Verify quaternion ordering across ecosystems (xyzw: SciPy/PyBullet/ROS/Gazebo/Pinocchio/Newton vs wxyz: MuJoCo/Isaac Lab/Genesis/Brax/Drake/transforms3d), unit norm, timestep dt, and radians vs degrees.",
}


def _make_evidence(
    *,
    file_path: Path,
    line_no: int,
    symbol: str,
    category: SilentBugCategory,
    severity: str,
    code_snippet: str,
    suggested_invariant: str,
    details: dict | None = None,
    confidence: str = "needs_llm_verify",
    verify_question: str = "",
) -> SilentBugEvidence:
    raw_id = f"{file_path.name}:{line_no}:{symbol}:{category}"
    fp = hashlib.md5(f"{category}:{symbol}:{code_snippet.strip()}".encode("utf-8")).hexdigest()[:12]
    eid = f"ast_{hashlib.md5(raw_id.encode('utf-8')).hexdigest()[:8]}"
    return SilentBugEvidence(
        evidence_id=eid,
        file_path=str(file_path),
        line_no=line_no,
        symbol=symbol,
        category=category,
        severity=severity,  # type: ignore[arg-type]
        source="static_ast",
        code_snippet=code_snippet.strip()[:240],
        runtime_evidence=details or {},
        suggested_invariant=suggested_invariant,
        fingerprint=fp,
        confidence=confidence,  # type: ignore[arg-type]
        llm_verify_question=verify_question or _VERIFY_QUESTIONS.get(category, ""),
    )


def _get_call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parts: list[str] = [func.attr]
        cur = func.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _line_snippet(lines: list[str], line_no: int) -> str:
    if 1 <= line_no <= len(lines):
        return lines[line_no - 1].strip()
    return ""


def _extract_clip_bounds_kind(expr: ast.AST) -> str | None:
    """Determine whether an assignment RHS applies lower-only or two-sided clip/clamp/maximum."""
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call):
            cname = _get_call_name(sub)
            if cname.endswith((".clip", ".clamp")) or cname in {"np.clip", "torch.clamp"}:
                has_min = len(sub.args) >= 2 or any(kw.arg in {"a_min", "min"} for kw in sub.keywords)
                has_max = len(sub.args) >= 3 or any(kw.arg in {"a_max", "max"} for kw in sub.keywords)
                if has_min and has_max:
                    return "both"
                if has_min:
                    return "lower"
            elif cname in {"np.maximum", "torch.maximum"}:
                return "lower"
    return None


def _is_log_arg_clipped(arg: ast.expr, lower_vars: set[str], both_vars: set[str]) -> bool:
    """Return True if log input was explicitly clipped to a safe range earlier (supports v and 1 - v)."""
    if isinstance(arg, ast.Name):
        return arg.id in lower_vars
    if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Sub):
        if (
            isinstance(arg.left, ast.Constant)
            and arg.left.value in (1, 1.0)
            and isinstance(arg.right, ast.Name)
            and arg.right.id in both_vars
        ):
            return True
    return False


def _is_no_grad_with(node: ast.With) -> bool:
    for item in node.items:
        txt = ast.unparse(item.context_expr) if hasattr(ast, "unparse") else ""
        if "no_grad" in txt or "inference_mode" in txt:
            return True
    return False


def _extract_mode_switch(stmt: ast.stmt) -> str | None:
    """Detect explicit model mode switches: .train()/.train(True) -> 'train', .eval()/.train(False) -> 'eval'."""
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        func = stmt.value.func
        if isinstance(func, ast.Attribute):
            if func.attr == "eval" and not stmt.value.args and not stmt.value.keywords:
                return "eval"
            if func.attr == "train":
                if not stmt.value.args and not stmt.value.keywords:
                    return "train"
                if (
                    len(stmt.value.args) == 1
                    and isinstance(stmt.value.args[0], ast.Constant)
                    and isinstance(stmt.value.args[0].value, bool)
                ):
                    return "train" if stmt.value.args[0].value else "eval"
    return None


def _has_model_inference_call(stmts: list[ast.stmt]) -> bool:
    """Check whether a no_grad/inference_mode block appears to invoke a model forward pass."""
    model_hints = ("model", "net", "encoder", "decoder", "backbone", "classifier", "module", "policy", "actor", "critic")
    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name) and any(h in sub.func.id.lower() for h in model_hints):
                    return True
                if isinstance(sub.func, ast.Attribute):
                    owner = ast.unparse(sub.func.value).lower() if hasattr(ast, "unparse") else ""
                    if any(h in owner for h in model_hints) and sub.func.attr not in {
                        "eval", "train", "parameters", "named_parameters", "state_dict", "zero_grad"
                    }:
                        return True
    return False


def _is_scalar_logging_stmt(stmt: ast.stmt) -> bool:
    """Return True if an .item() call appears in scalar logging, metric accumulation, or container recording."""
    if isinstance(stmt, ast.AugAssign):
        return True
    if isinstance(stmt, ast.Assign):
        if all(isinstance(t, ast.Subscript) for t in stmt.targets):
            return True
        target_names = " ".join(t.id.lower() for t in stmt.targets if isinstance(t, ast.Name))
        if any(
            k in target_names
            for k in ("lossf", "running_", "epoch_", "total_", "sum_", "avg_", "val_", "test_", "metric", "stat", "log")
        ):
            return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        cname = _get_call_name(stmt.value).lower()
        if any(k in cname for k in ("print", "log", "write", "append", "update", "record", "add_scalar")):
            return True
    return False


def _last_backward_or_step_line(stmts: list[ast.stmt]) -> int:
    """Find the last line number containing a .backward() or .step() call inside stmts."""
    last_ln = 0
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                cname = _get_call_name(node)
                if cname.endswith((".backward", ".step")):
                    last_ln = max(last_ln, node.lineno)
    return last_ln


def _collect_target_training_loops(stmts: list[ast.stmt]) -> list[ast.For]:
    """Collect the innermost `for` loops containing `.backward()`, avoiding outer epoch loops swallowing eval blocks."""
    found: list[ast.For] = []
    for stmt in stmts:
        if isinstance(stmt, ast.For):
            inner = _collect_target_training_loops(stmt.body)
            if inner:
                found.extend(inner)
            else:
                has_bw = any(
                    isinstance(n, ast.Call) and _get_call_name(n).endswith(".backward")
                    for sub in stmt.body
                    for n in ast.walk(sub)
                )
                if has_bw:
                    found.append(stmt)
        elif hasattr(stmt, "body") and isinstance(stmt.body, list):  # type: ignore[attr-defined]
            found.extend(_collect_target_training_loops(stmt.body))  # type: ignore[attr-defined]
        if hasattr(stmt, "orelse") and isinstance(stmt.orelse, list):  # type: ignore[attr-defined]
            found.extend(_collect_target_training_loops(stmt.orelse))  # type: ignore[attr-defined]
    return found


_XYZW_IMPORT_ROOTS = {
    "pybullet": "pybullet",
    "geometry_msgs": "ros",
    "tf_transformations": "ros",
    "tf2_ros": "ros",
    "tf2_geometry_msgs": "ros",
    "rclpy": "ros",
    "gazebo_msgs": "gazebo",
    "pinocchio": "pinocchio",
}
_WXYZ_IMPORT_ROOTS = {
    "mujoco": "mujoco",
    "isaaclab": "isaac_lab",
    "isaacsim": "isaac_lab",
    "genesis": "genesis",
    "brax": "brax",
    "pydrake": "drake",
    "transforms3d": "transforms3d",
}
_DT_VAR_NAMES = {"dt", "timestep", "sim_dt", "time_step", "step_dt", "control_dt", "physics_dt"}
_REORDER_MARKERS = (
    "[3, 0, 1, 2]",
    "[1, 2, 3, 0]",
    "scalar_first",
    "wxyz_to_xyzw",
    "xyzw_to_wxyz",
    "convert_quat",
    "quat_xyzw_to_wxyz",
    "quat_wxyz_to_xyzw",
    "quat_from_xyzw",
    "quat_to_xyzw",
)
_COMMON_DEGREE_LITERALS = {30, 45, 60, 90, 120, 135, 150, 180, 270, 360}


def _detect_quat_ecosystems_from_call(cname: str, src_line: str) -> tuple[set[str], set[str]]:
    """Identify quaternion ordering ecosystems from precise API/module markers (avoids substring false matches like np.cross -> ros)."""
    xyzw: set[str] = set()
    wxyz: set[str] = set()
    if any(k in cname for k in ("as_quat", "from_quat", "Rotation.")):
        xyzw.add("scipy")
    if any(
        k in cname
        for k in (
            "getBasePositionAndOrientation",
            "resetBasePositionAndOrientation",
            "getQuaternionFromEuler",
            "getEulerFromQuaternion",
        )
    ):
        xyzw.add("pybullet")
    if any(k in cname for k in ("quaternion_from_euler", "euler_from_quaternion", "quaternion_matrix")):
        xyzw.add("ros")
    if any(k in cname for k in ("pin.SE3", "pin.Quaternion", "pinocchio.Quaternion", "pinocchio.SE3")):
        xyzw.add("pinocchio")
    if any(k in src_line for k in ("quat_xyzw", "root_link_quat")):
        xyzw.add("quat_xyzw")
    if "newton." in cname and "quat" in src_line.lower():
        xyzw.add("newton")

    if any(k in src_line for k in ("mjData", "mj_step", "mju_rotVecQuat", "mj_quat2Mat")) or (
        "qpos" in src_line and any(h in src_line for h in ("mj_", "mujoco", "qpos[3:7]", "qpos[3:"))
    ):
        wxyz.add("mujoco")
    if any(k in src_line for k in ("root_quat_w", "omni.isaac", "isaaclab", "isaacsim")):
        wxyz.add("isaac_lab")
    if "quat_mul" in cname or "quat_rotate" in cname:
        wxyz.add("isaac_lab")
    if "quat_wxyz" in src_line:
        wxyz.add("quat_wxyz")
    if "pydrake" in cname and ("Quaternion" in cname or "RotationMatrix" in cname):
        wxyz.add("drake")
    if "transforms3d.quaternions" in cname or "t3d.quaternions" in cname:
        wxyz.add("transforms3d")
    if "brax" in cname and "quat" in src_line.lower():
        wxyz.add("brax")
    if any(k in cname for k in ("get_quat", "set_quat")) and "gs" in cname:
        wxyz.add("genesis")
    return xyzw, wxyz


class _SilentBugVisitor(ast.NodeVisitor):
    def __init__(self, file_path: Path, source: str) -> None:
        self.file_path = file_path
        self.source = source
        self.lines = source.splitlines()
        self.evidences: list[SilentBugEvidence] = []
        self._scope_stack: list[str] = ["<module>"]
        self._in_no_grad = False
        self._has_seed_call = False
        self._random_call_nodes: list[tuple[ast.Call, str]] = []
        self._xyzw_ecosystems: set[str] = set()
        self._wxyz_ecosystems: set[str] = set()
        self._has_quat_reorder = False
        self._has_quat_norm = False
        self._first_quat_line = 1
        self._lower_clipped_vars: set[str] = set()
        self._both_clipped_vars: set[str] = set()
        self._scalar_item_exempt_nodes: set[int] = set()
        self._readonly_data_exempt_nodes: set[int] = set()

    def _record_quat_ecosystems(self, line_no: int, xyzw: set[str], wxyz: set[str]) -> None:
        if (xyzw or wxyz) and self._first_quat_line == 1:
            self._first_quat_line = line_no
        self._xyzw_ecosystems.update(xyzw)
        self._wxyz_ecosystems.update(wxyz)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            if root in _XYZW_IMPORT_ROOTS:
                self._record_quat_ecosystems(node.lineno, {_XYZW_IMPORT_ROOTS[root]}, set())
            if root in _WXYZ_IMPORT_ROOTS:
                self._record_quat_ecosystems(node.lineno, set(), {_WXYZ_IMPORT_ROOTS[root]})
            if alias.name.startswith("omni.isaac"):
                self._record_quat_ecosystems(node.lineno, set(), {"isaac_lab"})
            if alias.name.startswith("gz.msgs"):
                self._record_quat_ecosystems(node.lineno, {"gazebo"}, set())
            if alias.name.startswith("scipy.spatial.transform"):
                self._record_quat_ecosystems(node.lineno, {"scipy"}, set())
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            root = node.module.split(".", 1)[0]
            if root in _XYZW_IMPORT_ROOTS:
                self._record_quat_ecosystems(node.lineno, {_XYZW_IMPORT_ROOTS[root]}, set())
            if root in _WXYZ_IMPORT_ROOTS:
                self._record_quat_ecosystems(node.lineno, set(), {_WXYZ_IMPORT_ROOTS[root]})
            if node.module.startswith("omni.isaac"):
                self._record_quat_ecosystems(node.lineno, set(), {"isaac_lab"})
            if node.module.startswith("gz.msgs"):
                self._record_quat_ecosystems(node.lineno, {"gazebo"}, set())
            if node.module.startswith("scipy.spatial.transform"):
                self._record_quat_ecosystems(node.lineno, {"scipy"}, set())
        self.generic_visit(node)

    @property
    def current_scope(self) -> str:
        return self._scope_stack[-1]

    def _mark_exempt_stmts(self, stmts: list[ast.stmt]) -> None:
        """Exempt .item() and .data calls in logging, post-backward stats, and read-only eval chains."""
        last_bw_step = _last_backward_or_step_line(stmts)
        for stmt in stmts:
            if isinstance(stmt, ast.For):
                self._mark_exempt_stmts(stmt.body)
                continue
            if isinstance(stmt, ast.While):
                self._mark_exempt_stmts(stmt.body)
                continue
            if isinstance(stmt, ast.With):
                if _is_no_grad_with(stmt):
                    continue
                self._mark_exempt_stmts(stmt.body)
                continue
            if isinstance(stmt, ast.If):
                self._mark_exempt_stmts(stmt.body)
                self._mark_exempt_stmts(stmt.orelse)
                continue

            is_after_bw_step = last_bw_step > 0 and stmt.lineno > last_bw_step
            is_log_stmt = _is_scalar_logging_stmt(stmt)
            if is_after_bw_step or is_log_stmt:
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "item":
                        self._scalar_item_exempt_nodes.add(id(node))
            for node in ast.walk(stmt):
                if isinstance(node, ast.Attribute) and node.attr == "data":
                    if is_after_bw_step or is_log_stmt:
                        self._readonly_data_exempt_nodes.add(id(node))
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {
                    "max", "argmax", "min", "argmin", "cpu", "numpy", "tolist", "item"
                }:
                    cur = node.func.value
                    while isinstance(cur, ast.Attribute):
                        if cur.attr == "data":
                            self._readonly_data_exempt_nodes.add(id(cur))
                        cur = cur.value

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        prev_lower, prev_both = self._lower_clipped_vars, self._both_clipped_vars
        self._lower_clipped_vars, self._both_clipped_vars = set(), set()
        self._scope_stack.append(node.name)
        self._mark_exempt_stmts(node.body)
        self._check_data_leakage_in_block(node.body, node.name)
        self._check_double_softmax_in_block(node.body, node.name)
        self._check_training_loop_in_block(node.body, node.name)
        self._check_no_grad_eval_mode_in_block(node.body, node.name)
        self._check_seed_in_loop(node.body, node.name)
        self._check_jaxtyping_contract(node)
        self.generic_visit(node)
        self._scope_stack.pop()
        self._lower_clipped_vars, self._both_clipped_vars = prev_lower, prev_both

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        prev_lower, prev_both = self._lower_clipped_vars, self._both_clipped_vars
        self._lower_clipped_vars, self._both_clipped_vars = set(), set()
        self._scope_stack.append(node.name)
        self._mark_exempt_stmts(node.body)
        self._check_data_leakage_in_block(node.body, node.name)
        self._check_double_softmax_in_block(node.body, node.name)
        self._check_training_loop_in_block(node.body, node.name)
        self._check_no_grad_eval_mode_in_block(node.body, node.name)
        self.generic_visit(node)
        self._scope_stack.pop()
        self._lower_clipped_vars, self._both_clipped_vars = prev_lower, prev_both

    def visit_Module(self, node: ast.Module) -> None:
        self._mark_exempt_stmts(node.body)
        self._check_data_leakage_in_block(node.body, "<module>")
        self._check_double_softmax_in_block(node.body, "<module>")
        self.generic_visit(node)
        # Lineage 2: unseeded global RNG usage summary
        if self._random_call_nodes and not self._has_seed_call:
            first_node, scope = self._random_call_nodes[0]
            self.evidences.append(
                _make_evidence(
                    file_path=self.file_path,
                    line_no=first_node.lineno,
                    symbol=scope,
                    category="rng_contamination",
                    severity="medium",
                    code_snippet=_line_snippet(self.lines, first_node.lineno),
                    suggested_invariant="Use an isolated local RNG (np.random.default_rng(seed) / torch.Generator().manual_seed(seed)) and verify identical outputs across repeated runs.",
                    details={"random_calls": len(self._random_call_nodes)},
                )
            )
        # Lineage 6: cross-ecosystem quaternion convention mismatch (xyzw vs wxyz)
        if self._xyzw_ecosystems and self._wxyz_ecosystems and not self._has_quat_reorder:
            xyzw_list = sorted(self._xyzw_ecosystems)
            wxyz_list = sorted(self._wxyz_ecosystems)
            self.evidences.append(
                _make_evidence(
                    file_path=self.file_path,
                    line_no=self._first_quat_line,
                    symbol="<module>",
                    category="sim_geometry_contract",
                    severity="high",
                    code_snippet=_line_snippet(self.lines, self._first_quat_line),
                    suggested_invariant=(
                        f"Mixed quaternion ordering ecosystems detected (xyzw: {', '.join(xyzw_list)} vs wxyz: {', '.join(wxyz_list)}) "
                        "without an explicit reorder/scalar_first/convert_quat call; align ordering and verify ||q||=1 and rotation matrices."
                    ),
                    details={
                        "xyzw_ecosystems": xyzw_list,
                        "wxyz_ecosystems": wxyz_list,
                        "explicit_reorder_detected": False,
                    },
                )
            )

    def visit_With(self, node: ast.With) -> None:
        prev = self._in_no_grad
        for item in node.items:
            txt = ast.unparse(item.context_expr) if hasattr(ast, "unparse") else ""
            if "no_grad" in txt or "inference_mode" in txt:
                self._in_no_grad = True
        self.generic_visit(node)
        self._in_no_grad = prev

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        # Lineage 3: in-place mutation risk on training paths (exempts no_grad, string-key dict counters, and scalar accumulators)
        if not self._in_no_grad and any(k in self.current_scope.lower() for k in ("forward", "loss", "train", "step")):
            target_str = ast.unparse(node.target) if hasattr(ast, "unparse") else ""
            is_risky_target = False
            if isinstance(node.target, ast.Subscript):
                sl = node.target.slice
                is_str_dict_key = isinstance(sl, ast.Constant) and isinstance(sl.value, str)
                is_scalar_rhs = (
                    isinstance(node.value, ast.Call)
                    and (
                        _get_call_name(node.value).endswith(".item")
                        or _get_call_name(node.value) in {"len", "int", "float"}
                    )
                )
                if not is_str_dict_key and not is_scalar_rhs:
                    is_risky_target = True
            elif "grad" in target_str or target_str == "x":
                is_risky_target = True
            if is_risky_target:
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=node.lineno,
                        symbol=self.current_scope,
                        category="autograd_breakage",
                        severity="medium",
                        code_snippet=_line_snippet(self.lines, node.lineno),
                        suggested_invariant="Avoid in-place slice/arithmetic mutation on leaf or intermediate tensors inside the autograd graph; verify differentiability with gradcheck.",
                    )
                )
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        src_line = _line_snippet(self.lines, node.lineno)
        clip_kind = _extract_clip_bounds_kind(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if clip_kind == "both":
                    self._lower_clipped_vars.add(target.id)
                    self._both_clipped_vars.add(target.id)
                elif clip_kind == "lower":
                    self._lower_clipped_vars.add(target.id)
                    self._both_clipped_vars.discard(target.id)
                else:
                    self._lower_clipped_vars.discard(target.id)
                    self._both_clipped_vars.discard(target.id)
        if any(k in src_line for k in ("mjData", "mj_step", "mju_rotVecQuat", "mj_quat2Mat")) or (
            "qpos" in src_line and any(h in src_line for h in ("mj_", "mujoco", "qpos[3:7]", "qpos[3:"))
        ):
            self._record_quat_ecosystems(node.lineno, set(), {"mujoco"})
        if any(k in src_line for k in ("root_quat_w", "quat_wxyz")):
            self._record_quat_ecosystems(node.lineno, set(), {"isaac_lab" if "root_quat_w" in src_line else "quat_wxyz"})
        if any(k in src_line for k in ("quat_xyzw", "root_link_quat")):
            self._record_quat_ecosystems(node.lineno, {"quat_xyzw"}, set())
        if any(k in src_line for k in _REORDER_MARKERS):
            self._has_quat_reorder = True
        if "linalg.norm" in src_line or ".norm(" in src_line:
            self._has_quat_norm = True
        # Lineage 6: oversized physics integration timestep check
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in _DT_VAR_NAMES:
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                    if float(node.value.value) > 0.05:
                        self.evidences.append(
                            _make_evidence(
                                file_path=self.file_path,
                                line_no=node.lineno,
                                symbol=self.current_scope,
                                category="sim_geometry_contract",
                                severity="medium",
                                code_snippet=src_line,
                                suggested_invariant="Keep rigid-body/physics integration timestep dt within a stable range (e.g., <= 0.02s) and verify energy/state stability.",
                                details={"dt": float(node.value.value)},
                            )
                        )
        # Lineage 4: implicit broadcast trap on pred - target residuals
        if isinstance(node.value, ast.BinOp) and isinstance(node.value.op, (ast.Sub, ast.Add, ast.Mult)):
            for target in node.targets:
                if isinstance(target, ast.Name) and any(k in target.id.lower() for k in ("loss", "err", "diff", "residual")):
                    left_s = ast.unparse(node.value.left) if hasattr(ast, "unparse") else ""
                    right_s = ast.unparse(node.value.right) if hasattr(ast, "unparse") else ""
                    if ("pred" in left_s and "target" in right_s) or ("y_hat" in left_s and "y" in right_s):
                        if ".view(" not in src_line and ".reshape(" not in src_line and ".squeeze" not in src_line:
                            self.evidences.append(
                                _make_evidence(
                                    file_path=self.file_path,
                                    line_no=node.lineno,
                                    symbol=self.current_scope,
                                    category="broadcast_reduction",
                                    severity="medium",
                                    code_snippet=src_line,
                                    suggested_invariant="Assert matching shapes before subtracting predictions and targets so (B,1) and (B,) never silently broadcast to (B,B).",
                                )
                            )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # Lineage 3b: inspect AST attribute `.data` precisely (avoids substring matches on .dataset / metadata)
        if node.attr == "data" and not self._in_no_grad and id(node) not in self._readonly_data_exempt_nodes:
            src_line = _line_snippet(self.lines, node.lineno)
            if any(k in self.current_scope.lower() for k in ("loss", "train", "step", "forward")) or "loss" in src_line.lower():
                if "print(" not in src_line and "log" not in src_line.lower() and "metrics" not in src_line.lower():
                    self.evidences.append(
                        _make_evidence(
                            file_path=self.file_path,
                            line_no=node.lineno,
                            symbol=self.current_scope,
                            category="autograd_breakage",
                            severity="high",
                            code_snippet=src_line,
                            suggested_invariant="Do not access `.data` on trainable tensors/losses on differentiable paths; it bypasses autograd tracking.",
                        )
                    )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        cname = _get_call_name(node)
        src_line = _line_snippet(self.lines, node.lineno)

        # Lineage 2: seed & global RNG detection
        if any(tok in cname for tok in ("manual_seed", "np.random.seed", "random.seed", "default_rng", "RandomState", "seed_everything")):
            self._has_seed_call = True
        elif any(cname.startswith(p) for p in ("np.random.", "random.", "torch.rand", "torch.randn", "torch.randint")):
            if not any(k in src_line for k in ("rng", "generator=")):
                self._random_call_nodes.append((node, self.current_scope))

        # Lineage 3: unintended autograd detachment on active training paths
        is_detach_call = cname.endswith(".detach")
        is_risky_item_call = cname.endswith(".item") and id(node) not in self._scalar_item_exempt_nodes
        if not self._in_no_grad and (is_detach_call or is_risky_item_call):
            if any(k in self.current_scope.lower() for k in ("loss", "train", "step", "forward")) or "loss" in src_line.lower():
                if "print(" not in src_line and "log" not in src_line.lower() and "metrics" not in src_line.lower():
                    self.evidences.append(
                        _make_evidence(
                            file_path=self.file_path,
                            line_no=node.lineno,
                            symbol=self.current_scope,
                            category="autograd_breakage",
                            severity="high",
                            code_snippet=src_line,
                            suggested_invariant="Avoid calling .detach()/.data/.item() on differentiable loss/forward paths; verify trainable parameter gradients are non-zero after backward().",
                        )
                    )
        if self._in_no_grad and (cname.endswith(".backward") or cname.endswith(".step")):
            self.evidences.append(
                _make_evidence(
                    file_path=self.file_path,
                    line_no=node.lineno,
                    symbol=self.current_scope,
                    category="autograd_breakage",
                    severity="high",
                    code_snippet=src_line,
                    suggested_invariant="Never call backward() or optimizer.step() inside torch.no_grad() or torch.inference_mode().",
                )
            )
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"relu_", "sigmoid_", "tanh_", "add_", "mul_"}:
            if any(k in self.current_scope.lower() for k in ("forward", "train", "step")):
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=node.lineno,
                        symbol=self.current_scope,
                        category="autograd_breakage",
                        severity="medium",
                        code_snippet=src_line,
                        suggested_invariant="Avoid in-place activations/operators inside residual or higher-order differentiable branches.",
                    )
                )

        # Lineage 4: missing reduction axis on softmax/log_softmax
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"mean", "sum", "softmax", "log_softmax"}:
            has_axis_kw = any(kw.arg in {"dim", "axis"} for kw in node.keywords)
            if node.func.attr in {"softmax", "log_softmax"} and not has_axis_kw and len(node.args) == 0:
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=node.lineno,
                        symbol=self.current_scope,
                        category="broadcast_reduction",
                        severity="high",
                        code_snippet=src_line,
                        suggested_invariant="Always pass an explicit reduction axis (e.g., dim=-1) to softmax/log_softmax.",
                    )
                )

        # Lineage 5: unguarded log / exp numerical instability
        if cname in {"np.log", "torch.log", "math.log"}:
            arg_clipped = bool(node.args) and _is_log_arg_clipped(
                node.args[0], self._lower_clipped_vars, self._both_clipped_vars
            )
            if not arg_clipped and not any(safe in src_line for safe in ("clamp", "clip", "eps", "1e-", "+ 1e", "log1p", "maximum")):
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=node.lineno,
                        symbol=self.current_scope,
                        category="numerical_instability",
                        severity="high",
                        code_snippet=src_line,
                        suggested_invariant="Guard log inputs with epsilon or clamp/clip lower bounds to prevent -inf/NaN when probabilities hit zero.",
                    )
                )
        if cname in {"np.exp", "torch.exp"} and "max" not in src_line and "clip" not in src_line and "clamp" not in src_line:
            if "softmax" in self.current_scope.lower() or "logsumexp" in self.current_scope.lower():
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=node.lineno,
                        symbol=self.current_scope,
                        category="numerical_instability",
                        severity="high",
                        code_snippet=src_line,
                        suggested_invariant="Subtract max(x) before calling exp in manual softmax/logsumexp implementations to avoid overflow.",
                    )
                )

        # Lineage 4b: .view() immediately after transpose/permute without .contiguous()
        if isinstance(node.func, ast.Attribute) and node.func.attr == "view":
            val_txt = ast.unparse(node.func.value) if hasattr(ast, "unparse") else ""
            if any(k in val_txt for k in (".transpose(", ".permute(")) and ".contiguous(" not in val_txt:
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=node.lineno,
                        symbol=self.current_scope,
                        category="broadcast_reduction",
                        severity="medium",
                        code_snippet=src_line,
                        suggested_invariant="Call .contiguous() before .view() after transpose/permute, or use .reshape().",
                    )
                )

        # Lineage 2b: multiprocessing DataLoader missing worker_init_fn
        if cname.endswith("DataLoader") and any(
            kw.arg == "num_workers" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int) and kw.value.value > 0
            for kw in node.keywords
        ):
            if not any(kw.arg == "worker_init_fn" for kw in node.keywords):
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=node.lineno,
                        symbol=self.current_scope,
                        category="rng_contamination",
                        severity="medium",
                        code_snippet=src_line,
                        suggested_invariant="Configure worker_init_fn and an explicit Generator on multi-worker DataLoaders (num_workers > 0) for reproducible augmentations.",
                    )
                )

        # Lineage 6: multi-engine robotics/simulation quaternion ordering, timesteps, and degree/radian units
        xyzw_hits, wxyz_hits = _detect_quat_ecosystems_from_call(cname, src_line)
        self._record_quat_ecosystems(node.lineno, xyzw_hits, wxyz_hits)
        if any(k in src_line for k in _REORDER_MARKERS):
            self._has_quat_reorder = True
        if any(kw.arg == "scalar_first" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in node.keywords):
            self._has_quat_reorder = True
        if cname.endswith("setTimeStep") and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, (int, float)):
            if float(node.args[0].value) > 0.05:
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=node.lineno,
                        symbol=self.current_scope,
                        category="sim_geometry_contract",
                        severity="medium",
                        code_snippet=src_line,
                        suggested_invariant="Physics setTimeStep value appears too large (> 0.05s); use a stable step (e.g., <= 0.02s) and verify numerical stability.",
                        details={"dt": float(node.args[0].value)},
                    )
                )
        for kw in node.keywords:
            if kw.arg in _DT_VAR_NAMES and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                if float(kw.value.value) > 0.05:
                    self.evidences.append(
                        _make_evidence(
                            file_path=self.file_path,
                            line_no=node.lineno,
                            symbol=self.current_scope,
                            category="sim_geometry_contract",
                            severity="medium",
                            code_snippet=src_line,
                            suggested_invariant=f"Simulation/control parameter {kw.arg}={kw.value.value} is unusually large; confirm numerical integration stability.",
                            details={"dt": float(kw.value.value), "param": kw.arg},
                        )
                    )
        # Degree literal passed directly to radian-expecting trig functions
        if cname in {"np.sin", "np.cos", "np.tan", "math.sin", "math.cos", "math.tan", "torch.sin", "torch.cos", "torch.tan"}:
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, (int, float)):
                if abs(float(node.args[0].value)) in _COMMON_DEGREE_LITERALS and not any(
                    k in src_line for k in ("deg2rad", "radians")
                ):
                    self.evidences.append(
                        _make_evidence(
                            file_path=self.file_path,
                            line_no=node.lineno,
                            symbol=self.current_scope,
                            category="sim_geometry_contract",
                            severity="medium",
                            code_snippet=src_line,
                            suggested_invariant="Trigonometric functions expect radians; a common degree literal (30/45/60/90/180/...) was passed directly—verify whether deg2rad/math.radians is needed.",
                            details={"angle_literal": float(node.args[0].value)},
                        )
                    )

        self.generic_visit(node)

    def _check_data_leakage_in_block(self, stmts: list[ast.stmt], scope: str) -> None:
        """Lineage 1 (inspired by deepchecks + DataLeakage_Fall2023): pre-split fit/stats, fit on test/val, and target encoding leakage."""
        split_line: int | None = None
        fit_calls: list[tuple[int, str, str]] = []
        stat_calls: list[tuple[int, str, str]] = []
        for stmt in stmts:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    cname = _get_call_name(sub)
                    attr_name = sub.func.attr if isinstance(sub.func, ast.Attribute) else ""
                    sline = _line_snippet(self.lines, sub.lineno)
                    if "train_test_split" in cname or attr_name == "split":
                        if split_line is None:
                            split_line = sub.lineno
                    elif attr_name in {"fit", "fit_transform"}:
                        arg_txt = " ".join(ast.unparse(a) for a in sub.args) if hasattr(ast, "unparse") else ""
                        fit_calls.append((sub.lineno, arg_txt, sline))
                    elif attr_name in {"mean", "std", "min", "max", "quantile", "fillna"}:
                        stat_calls.append((sub.lineno, cname or f".{attr_name}", sline))
                    if attr_name in {"transform", "mean"} and "groupby(" in sline:
                        if any(tok in sline.lower() for tok in ("target", "label", "'y'", '"y"')):
                            self.evidences.append(
                                _make_evidence(
                                    file_path=self.file_path,
                                    line_no=sub.lineno,
                                    symbol=scope,
                                    category="data_leakage",
                                    severity="medium",
                                    code_snippet=sline,
                                    suggested_invariant="Target encoding / label-grouped statistics must be computed strictly inside training folds to prevent target leakage.",
                                    details={"leak_type": "target_encoding_risk"},
                                )
                            )

        for fline, arg_txt, sline in fit_calls:
            if split_line is not None and fline < split_line:
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=fline,
                        symbol=scope,
                        category="data_leakage",
                        severity="high",
                        code_snippet=sline,
                        suggested_invariant="Call train_test_split before fit/fit_transform; fit only on the training split and apply transform() to validation/test splits.",
                        details={"fit_line": fline, "split_line": split_line},
                    )
                )
            elif any(tok in arg_txt.lower() for tok in ("x_test", "test_x", "val_", "full", "all")):
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=fline,
                        symbol=scope,
                        category="data_leakage",
                        severity="high",
                        code_snippet=sline,
                        suggested_invariant="Never call fit/fit_transform on test, validation, or unsplit full datasets.",
                        details={"fit_arg": arg_txt},
                    )
                )

        if split_line is not None:
            for stline, cname, sline in stat_calls:
                if stline < split_line and any(tok in sline for tok in ("df", "X", "data", "features")):
                    self.evidences.append(
                        _make_evidence(
                            file_path=self.file_path,
                            line_no=stline,
                            symbol=scope,
                            category="data_leakage",
                            severity="medium",
                            code_snippet=sline,
                            suggested_invariant="Computing mean/std/min/max/quantile/fillna before train_test_split leaks test distribution statistics into training.",
                            details={"stat_call": cname, "stat_line": stline, "split_line": split_line, "leak_type": "pre_split_stat"},
                        )
                    )

    def _check_double_softmax_in_block(self, stmts: list[ast.stmt], scope: str) -> None:
        """Lineage 5: detect softmax/sigmoid outputs passed into CrossEntropyLoss/BCEWithLogitsLoss."""
        softmax_vars: set[str] = set()
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                val_txt = ast.unparse(stmt.value) if hasattr(ast, "unparse") else ""
                if "softmax" in val_txt.lower():
                    for t in stmt.targets:
                        if isinstance(t, ast.Name):
                            softmax_vars.add(t.id)
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    cname = _get_call_name(sub)
                    if any(k in cname for k in ("CrossEntropyLoss", "cross_entropy", "BCEWithLogitsLoss", "binary_cross_entropy_with_logits")):
                        args_txt = " ".join(ast.unparse(a) for a in sub.args) if hasattr(ast, "unparse") else ""
                        if any(v in args_txt for v in softmax_vars) or "softmax(" in args_txt.lower():
                            self.evidences.append(
                                _make_evidence(
                                    file_path=self.file_path,
                                    line_no=sub.lineno,
                                    symbol=scope,
                                    category="numerical_instability",
                                    severity="high",
                                    code_snippet=_line_snippet(self.lines, sub.lineno),
                                    suggested_invariant="CrossEntropyLoss / BCEWithLogitsLoss expect raw unnormalized logits, not softmax/sigmoid probabilities.",
                                )
                            )

    def _check_training_loop_in_block(self, stmts: list[ast.stmt], scope: str) -> None:
        """Lineage 3 (inspired by TrainCheck): verify zero_grad(), clip_grad_norm_/value_ (both sides), backward(), and step() order."""
        for loop in _collect_target_training_loops(stmts):
            calls: list[tuple[int, str]] = []
            for sub in loop.body:
                for node in ast.walk(sub):
                    if isinstance(node, ast.Call):
                        cname = _get_call_name(node)
                        if cname.endswith((".zero_grad", ".backward", ".step", "clip_grad_norm_", "clip_grad_value_")):
                            calls.append((node.lineno, cname))
            calls.sort(key=lambda x: x[0])
            has_bw = any(c.endswith(".backward") for _, c in calls)
            has_step = any(c.endswith(".step") for _, c in calls)
            zg_lines = [ln for ln, c in calls if c.endswith(".zero_grad")]
            bw_lines = [ln for ln, c in calls if c.endswith(".backward")]
            step_lines = [ln for ln, c in calls if c.endswith(".step")]
            clip_lines = [ln for ln, c in calls if c.endswith(("clip_grad_norm_", "clip_grad_value_"))]
            if has_bw and has_step and not zg_lines:
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=bw_lines[0],
                        symbol=scope,
                        category="autograd_breakage",
                        severity="high",
                        code_snippet=_line_snippet(self.lines, bw_lines[0]),
                        suggested_invariant="Call optimizer.zero_grad() before backward() in each training step to prevent silent gradient accumulation.",
                    )
                )
            elif zg_lines and bw_lines and zg_lines[0] > bw_lines[0]:
                self.evidences.append(
                    _make_evidence(
                        file_path=self.file_path,
                        line_no=zg_lines[0],
                        symbol=scope,
                        category="autograd_breakage",
                        severity="high",
                        code_snippet=_line_snippet(self.lines, zg_lines[0]),
                        suggested_invariant="Calling optimizer.zero_grad() after backward() wipes newly computed gradients; move it before forward/backward().",
                    )
                )
            if clip_lines and bw_lines:
                for cln in clip_lines:
                    if cln < bw_lines[0]:
                        self.evidences.append(
                            _make_evidence(
                                file_path=self.file_path,
                                line_no=cln,
                                symbol=scope,
                                category="autograd_breakage",
                                severity="high",
                                code_snippet=_line_snippet(self.lines, cln),
                                suggested_invariant="Gradient clipping (clip_grad_norm_/clip_grad_value_) placed before backward() clips zero/stale gradients; move it between backward() and step().",
                            )
                        )
            if clip_lines and step_lines:
                for cln in clip_lines:
                    if cln > step_lines[0]:
                        self.evidences.append(
                            _make_evidence(
                                file_path=self.file_path,
                                line_no=cln,
                                symbol=scope,
                                category="autograd_breakage",
                                severity="high",
                                code_snippet=_line_snippet(self.lines, cln),
                                suggested_invariant="Gradient clipping (clip_grad_norm_/clip_grad_value_) placed after optimizer.step() has no effect; move it before step().",
                            )
                        )

    def _check_jaxtyping_contract(self, node: ast.FunctionDef) -> None:
        """Lineage 4 (jaxtyping + beartype): symbolic shape annotations declared without @jaxtyped runtime checking."""
        ann_texts: list[str] = []
        for arg in list(node.args.args) + list(node.args.kwonlyargs):
            if arg.annotation is not None and hasattr(ast, "unparse"):
                ann_texts.append(ast.unparse(arg.annotation))
        if node.returns is not None and hasattr(ast, "unparse"):
            ann_texts.append(ast.unparse(node.returns))
        shape_prefixes = ("Float[", "Int[", "Bool[", "Real[", "UInt[", "Shaped[", "Complex[")
        if not any(any(p in t for p in shape_prefixes) for t in ann_texts):
            return
        dec_texts = [ast.unparse(d) for d in node.decorator_list] if hasattr(ast, "unparse") else []
        if not any("jaxtyped" in d for d in dec_texts):
            self.evidences.append(
                _make_evidence(
                    file_path=self.file_path,
                    line_no=node.lineno,
                    symbol=node.name,
                    category="broadcast_reduction",
                    severity="low",
                    code_snippet=_line_snippet(self.lines, node.lineno),
                    suggested_invariant="This function declares jaxtyping shape annotations without @jaxtyped(typechecker=beartype), so mismatches are not enforced at runtime.",
                    verify_question="Check whether a global jaxtyping import hook is enabled upstream; if not, consider adding @jaxtyped(typechecker=beartype).",
                    details={"jaxtyping_missing_decorator": True},
                )
            )

    def _check_no_grad_eval_mode_in_block(self, stmts: list[ast.stmt], scope: str) -> None:
        """Lineage 3 (inspired by TrainCheck): track latest model.train()/model.eval() mode across control flow."""
        lower_scope = scope.lower()
        is_eval_named = any(k in lower_scope for k in ("eval", "valid", "validate", "test"))

        def _walk_seq(seq: list[ast.stmt], mode: str) -> str:
            cur = mode
            for stmt in seq:
                sw = _extract_mode_switch(stmt)
                if sw is not None:
                    cur = sw
                    continue
                if isinstance(stmt, ast.With):
                    if _is_no_grad_with(stmt):
                        if _has_model_inference_call(stmt.body) and (
                            cur == "train" or (is_eval_named and cur == "unknown")
                        ):
                            self.evidences.append(
                                _make_evidence(
                                    file_path=self.file_path,
                                    line_no=stmt.lineno,
                                    symbol=scope,
                                    category="autograd_breakage",
                                    severity="medium",
                                    code_snippet=_line_snippet(self.lines, stmt.lineno),
                                    suggested_invariant="Call model.eval() before validation/test no_grad inference to disable Dropout and freeze BatchNorm running stats.",
                                    verify_question="Verify whether the model is still in train() mode entering this no_grad block (ignore if intentional MC-Dropout).",
                                    details={"mode_before_no_grad": cur},
                                )
                            )
                        continue
                    cur = _walk_seq(stmt.body, cur)
                elif isinstance(stmt, ast.For):
                    cur = _walk_seq(stmt.body, cur)
                elif isinstance(stmt, ast.While):
                    cur = _walk_seq(stmt.body, cur)
                elif isinstance(stmt, ast.If):
                    m_then = _walk_seq(stmt.body, cur)
                    m_else = _walk_seq(stmt.orelse, cur)
                    cur = m_then if m_then == m_else else ("train" if "train" in (m_then, m_else) else cur)
            return cur

        _walk_seq(stmts, "unknown")

    def _check_seed_in_loop(self, stmts: list[ast.stmt], scope: str) -> None:
        """Lineage 2: detect constant seed resets inside loops causing identical samples every iteration."""
        for stmt in stmts:
            if isinstance(stmt, ast.For):
                for sub in stmt.body:
                    for node in ast.walk(sub):
                        if isinstance(node, ast.Call):
                            cname = _get_call_name(node)
                            if cname in {"np.random.seed", "random.seed", "torch.manual_seed"}:
                                if node.args and isinstance(node.args[0], ast.Constant):
                                    self.evidences.append(
                                        _make_evidence(
                                            file_path=self.file_path,
                                            line_no=node.lineno,
                                            symbol=scope,
                                            category="rng_contamination",
                                            severity="medium",
                                            code_snippet=_line_snippet(self.lines, node.lineno),
                                            suggested_invariant="Avoid resetting a constant random seed inside a loop; each iteration will repeat the exact same pseudorandom sequence.",
                                        )
                                    )


def scan_python_file(file_path: Path) -> list[SilentBugEvidence]:
    """Run 6-lineage scientific silent-bug static AST analysis on a single Python file."""
    source = file_path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError as exc:
        return [
            _make_evidence(
                file_path=file_path,
                line_no=exc.lineno or 1,
                symbol="<syntax>",
                category="numerical_instability",
                severity="high",
                code_snippet=exc.text or "",
                suggested_invariant="Fix the syntax error before running silent-bug static and dynamic audits.",
            )
        ]
    visitor = _SilentBugVisitor(file_path, source)
    visitor.visit(tree)
    deduped: list[SilentBugEvidence] = []
    seen_keys: set[tuple[int, str, str]] = set()
    for ev in visitor.evidences:
        k = (ev.line_no, ev.category, ev.code_snippet)
        if k not in seen_keys:
            seen_keys.add(k)
            deduped.append(ev)
    return deduped


def scan_target_path(target_path: Path) -> list[SilentBugEvidence]:
    """Scan a file or directory (skipping .venv/.git/__pycache__/tests)."""
    files = discover_source_files(target_path, include_tests=False)
    results: list[SilentBugEvidence] = []
    for fpath in files:
        results.extend(scan_python_file(fpath))
    return results
