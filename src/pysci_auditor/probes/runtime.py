"""Offline self-check for Layer 1 engines (ruff / basedpyright), bwrap sandbox, and optional scientific deps (torch / mujoco)."""

from __future__ import annotations

import importlib
import subprocess
import sys

from pysci_auditor.probes.layer1_general import find_tool_binary
from pysci_auditor.probes.sandbox import probe_bwrap_health


def check_runtime() -> dict:
    result: dict = {"python": sys.version.split()[0], "executable": sys.executable}

    # Layer 1 external static engines
    for tool in ("ruff", "basedpyright"):
        info: dict = {}
        binary = find_tool_binary(tool)
        if not binary:
            result[tool] = {"status": "missing", "error": f"{tool} was not found in the active virtualenv or PATH"}
            continue
        try:
            proc = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10)
            line = (proc.stdout or proc.stderr or "").strip().splitlines()
            info.update(
                status="ok" if proc.returncode == 0 else "failed",
                version=line[0][:100] if line else "",
                path=binary,
            )
        except Exception as exc:
            info.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:200])
        result[tool] = info

    # OS-level bubblewrap sandbox check
    result["bwrap"] = probe_bwrap_health()

    # Optional Layer 2 scientific / simulation dependencies
    for name in ("torch", "mujoco"):
        info = result[name] = {}
        try:
            module = importlib.import_module(name)
            info["version"] = module.__version__
            if name == "torch":
                x = module.tensor(3.0, device="cpu", requires_grad=True)
                x.square().backward()
                info.update(device="cpu", gradient=x.grad.item(), cuda_build=module.version.cuda)
                ok = info["gradient"] == 6.0
            else:
                model = module.MjModel.from_xml_string(
                    '<mujoco><option timestep="0.002"/><worldbody><body pos="0 0 1">'
                    '<freejoint/><geom type="sphere" size="0.1"/></body></worldbody></mujoco>'
                )
                data = module.MjData(model)
                for _ in range(5):
                    module.mj_step(model, data)
                info.update(time=data.time, height=float(data.qpos[2]), steps=5)
                ok = abs(data.time - 0.01) < 1e-10 and 0 < info["height"] < 1
            info["status"] = "ok" if ok else "failed"
        except Exception as exc:
            missing = isinstance(exc, ModuleNotFoundError) and exc.name == name
            info.update(status="missing" if missing else "failed", error=f"{type(exc).__name__}: {exc}"[:250])
    return result
