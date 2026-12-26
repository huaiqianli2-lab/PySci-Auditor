"""Layer 2 benchmark tests: 6 scientific silent-bug static AST lineages and dynamic micro-probes."""

from __future__ import annotations

from pathlib import Path

from pysci_auditor.probes.dynamic_microprobe import (
    probe_batch_permutation_metamorphic,
    probe_numpy_finite_diff_grad,
)
from pysci_auditor.probes.report import run_silent_bug_audit


def test_detect_data_leakage_before_split(tmp_path: Path) -> None:
    src = tmp_path / "leak.py"
    src.write_text(
        """
def run_pipeline(X, y, scaler, train_test_split):
    X_scaled = scaler.fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2)
    return X_tr, X_te
""".lstrip(),
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=False)
    assert not rep.passed
    assert any(e.category == "data_leakage" for e in rep.evidences)


def test_detect_rng_contamination(tmp_path: Path) -> None:
    src = tmp_path / "rng_bad.py"
    src.write_text(
        """
import numpy as np

def sample_noise():
    return np.random.randn(4, 4)
""".lstrip(),
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=False)
    assert not rep.passed
    assert any(e.category == "rng_contamination" for e in rep.evidences)


def test_detect_autograd_breakage_and_zero_grad_order(tmp_path: Path) -> None:
    src = tmp_path / "train_bug.py"
    src.write_text(
        """
import numpy as np

def train_step(model, opt, x):
    for _ in range(2):
        loss = (x.detach() ** 2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()

def bad_grad_fn(x):
    loss = float(np.sum(x ** 2))
    grad = np.zeros_like(x)
    return loss, grad
""".lstrip(),
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=True)
    assert not rep.passed
    cats = [e.category for e in rep.evidences]
    assert "autograd_breakage" in cats
    assert any(e.source == "dynamic_probe" and e.category == "autograd_breakage" for e in rep.evidences)


def test_detect_asymmetric_broadcast_silent_bug(tmp_path: Path) -> None:
    src = tmp_path / "bcast.py"
    src.write_text(
        """
import numpy as np

def mse_loss(pred, target):
    diff = pred - target
    return diff ** 2
""".lstrip(),
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=True)
    assert not rep.passed
    assert any(e.category == "broadcast_reduction" and e.source == "dynamic_probe" for e in rep.evidences)


def test_detect_numerical_instability_and_double_softmax(tmp_path: Path) -> None:
    src = tmp_path / "num_bug.py"
    src.write_text(
        """
import numpy as np

def log_prob_metric(p):
    return np.log(p)

def bad_ce_loss(logits, targets, F):
    probs = F.softmax(logits, dim=-1)
    return F.cross_entropy(probs, targets)
""".lstrip(),
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=True)
    assert not rep.passed
    num_evs = [e for e in rep.evidences if e.category == "numerical_instability"]
    assert len(num_evs) >= 2
    assert any(e.source == "dynamic_probe" for e in num_evs)


def test_detect_mujoco_quaternion_mismatch_and_norm_drift(tmp_path: Path) -> None:
    src = tmp_path / "sim_quat.py"
    src.write_text(
        """
import numpy as np

def sync_pose(rot_obj, mj_data):
    q = rot_obj.as_quat()
    mj_data.qpos[3:7] = q
    return q

def integrate_quat(q):
    return q * 1.5
""".lstrip(),
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=True)
    assert not rep.passed
    sim_evs = [e for e in rep.evidences if e.category == "sim_geometry_contract"]
    assert any(e.source == "static_ast" for e in sim_evs)
    assert any(e.source == "dynamic_probe" for e in sim_evs)


def test_batch_permutation_metamorphic_leakage_probe(tmp_path: Path) -> None:
    import numpy as np

    def leaky_batch_norm(x: np.ndarray) -> np.ndarray:
        return x - np.mean(x[:2], axis=0, keepdims=True)

    evs = probe_batch_permutation_metamorphic(leaky_batch_norm, tmp_path / "m.py", "leaky_batch_norm")
    assert len(evs) == 1
    assert evs[0].category == "data_leakage"


def test_finite_diff_grad_probe_passes_for_correct_grad(tmp_path: Path) -> None:
    import numpy as np

    def good_grad(x: np.ndarray):
        return float(np.sum(x ** 2)), 2.0 * x

    evs = probe_numpy_finite_diff_grad(good_grad, tmp_path / "g.py", "good_grad")
    assert evs == []


def test_static_ast_respects_prior_line_two_sided_clip(tmp_path: Path) -> None:
    src = tmp_path / "clipped_bce.py"
    src.write_text(
        """
import numpy as np

def safe_bce(y, probs):
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
""".lstrip(),
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=False)
    assert rep.passed
    assert not any(e.category == "numerical_instability" for e in rep.evidences)


def test_offline_eval_mode_and_dataloader_and_loop_seed(tmp_path: Path) -> None:
    src = tmp_path / "train_eval.py"
    src.write_text(
        """
import torch
from torch.utils.data import DataLoader

def make_loader(ds):
    return DataLoader(ds, batch_size=8, num_workers=2)

def evaluate_model(model, x):
    with torch.no_grad():
        return model(x)

def bad_loop():
    for _ in range(3):
        torch.manual_seed(42)
""".lstrip(),
        encoding="utf-8",
    )
    rep = run_silent_bug_audit(src, run_dynamic_probe=False)
    assert not rep.passed
    cats = [e.category for e in rep.evidences]
    assert "autograd_breakage" in cats
    assert cats.count("rng_contamination") >= 2


def test_multi_engine_robotics_sim_quat_mismatch_and_units(tmp_path: Path) -> None:
    """Verify cross-ecosystem quaternion mismatch detection (xyzw vs wxyz), setTimeStep, and degree literals."""
    mix1 = tmp_path / "pb_isaac.py"
    mix1.write_text(
        "import pybullet as p\n"
        "import isaaclab\n"
        "def sync(body_id):\n"
        "    _, quat = p.getBasePositionAndOrientation(body_id)\n"
        "    p.setTimeStep(0.1)\n"
        "    return quat\n",
        encoding="utf-8",
    )
    r1 = run_silent_bug_audit(mix1, run_dynamic_probe=False)
    sim1 = [e for e in r1.evidences if e.category == "sim_geometry_contract"]
    assert any(
        "pybullet" in e.runtime_evidence.get("xyzw_ecosystems", [])
        and "isaac_lab" in e.runtime_evidence.get("wxyz_ecosystems", [])
        for e in sim1
    )
    assert any(e.runtime_evidence.get("dt") == 0.1 for e in sim1)

    mix2 = tmp_path / "pin_drake_deg.py"
    mix2.write_text(
        "import numpy as np\n"
        "import pinocchio as pin\n"
        "from pydrake.all import RotationMatrix\n"
        "def f():\n"
        "    return np.sin(90)\n",
        encoding="utf-8",
    )
    r2 = run_silent_bug_audit(mix2, run_dynamic_probe=False)
    sim2 = [e for e in r2.evidences if e.category == "sim_geometry_contract"]
    assert any(
        "pinocchio" in e.runtime_evidence.get("xyzw_ecosystems", [])
        and "drake" in e.runtime_evidence.get("wxyz_ecosystems", [])
        for e in sim2
    )
    assert any(e.runtime_evidence.get("angle_literal") == 90.0 for e in sim2)

    mix3 = tmp_path / "scipy_t3d.py"
    mix3.write_text(
        "from scipy.spatial.transform import Rotation\n"
        "import transforms3d.quaternions as tq\n",
        encoding="utf-8",
    )
    r_m3 = run_silent_bug_audit(mix3, run_dynamic_probe=False)
    assert any(
        "scipy" in e.runtime_evidence.get("xyzw_ecosystems", [])
        and "transforms3d" in e.runtime_evidence.get("wxyz_ecosystems", [])
        for e in r_m3.evidences
        if e.category == "sim_geometry_contract"
    )

    clean = tmp_path / "clean_sim.py"
    clean.write_text(
        "import numpy as np\n"
        "import pybullet as p\n"
        "import mujoco\n"
        "def safe_convert(q_xyzw):\n"
        "    _ = np.cross([1, 0, 0], [0, 1, 0])\n"
        "    _ = np.sin(np.deg2rad(90))\n"
        "    return convert_quat(q_xyzw, to='wxyz')\n",
        encoding="utf-8",
    )
    r3 = run_silent_bug_audit(clean, run_dynamic_probe=False)
    assert not any(e.category == "sim_geometry_contract" for e in r3.evidences)
