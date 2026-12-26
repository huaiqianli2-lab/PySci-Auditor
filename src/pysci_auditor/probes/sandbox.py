"""OS-level lightweight sandbox wrapper using Linux `bubblewrap (bwrap)` to isolate dynamic micro-probes.

Security boundary:
- `--unshare-all` (network-isolated via `--unshare-net`, PID-isolated via `--unshare-pid`)
- `--new-session` + `--die-with-parent`
- `--clearenv` + minimal allowlisted environment variables (strips API keys, SSH_AUTH_SOCK, etc.)
- Read-only mounts (`--ro-bind`) for system runtime, Python environment, plugin source, the target `.py` file,
  and sibling `.py` modules explicitly imported by AST (never mounts `.env`, `.txt`, `.pem`, `.db`, or unimported siblings)
- Never mounts `/home`, `~/.ssh`, `/root`, `/media`, or `/mnt` (if venv/uv lives under `/home`, binds only the specific subdirectory)
- Only the ephemeral `work_tmp` directory is writable (to emit `result.json`), then immediately removed
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

_BWRAP_CACHE: dict[str, object] = {}
_SHARED_ROOTS = {Path("/"), Path("/tmp"), Path("/var/tmp"), Path("/root"), Path("/etc")}


def discover_local_python_imports(target_file: Path, *, max_files: int = 32) -> list[Path]:
    """Discover sibling local `.py` modules explicitly imported by target_file via AST (least privilege).
    Returns `.py` files only; never mounts `.env`, `.txt`, `.pem`, `.db`, or unimported sibling files.
    """
    parent = target_file.resolve().parent
    home_dir = Path.home().resolve()
    if parent in _SHARED_ROOTS or parent == home_dir:
        return []
    discovered: list[Path] = []
    seen_files: set[Path] = {target_file.resolve()}
    queue: list[Path] = [target_file.resolve()]

    while queue and len(discovered) < max_files:
        cur = queue.pop(0)
        try:
            tree = ast.parse(cur.read_text(encoding="utf-8", errors="replace"), filename=str(cur))
        except (OSError, SyntaxError):
            continue
        mod_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top:
                        mod_roots.add(top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.level == 0:
                    top = node.module.split(".", 1)[0]
                    if top:
                        mod_roots.add(top)
                else:
                    # Relative imports restricted to target's parent directory
                    base = cur.parent
                    for _ in range(max(0, node.level - 1)):
                        base = base.parent
                    cand = base / Path(*node.module.split("."))
                    for f in (cand.with_suffix(".py"), cand / "__init__.py"):
                        if f.is_file():
                            rf = f.resolve()
                            if parent in rf.parents and rf not in seen_files and len(discovered) < max_files:
                                seen_files.add(rf)
                                discovered.append(rf)
                                queue.append(rf)
        for mod in sorted(mod_roots):
            for cand in (parent / f"{mod}.py", parent / mod / "__init__.py"):
                if not cand.is_file():
                    continue
                rf = cand.resolve()
                if rf in seen_files or parent not in rf.parents:
                    continue
                seen_files.add(rf)
                discovered.append(rf)
                queue.append(rf)
                if len(discovered) >= max_files:
                    break
    return discovered


def find_bwrap_binary() -> str | None:
    """Locate an executable `bwrap` binary in PATH or ~/.local/bin/bwrap."""
    found = shutil.which("bwrap")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "bwrap"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    return None


def _mount_ro_if_exists(cmd: list[str], path_str: str) -> None:
    p = Path(path_str)
    if p.is_symlink():
        target = os.readlink(path_str)
        cmd.extend(["--symlink", target, path_str])
    elif p.exists():
        cmd.extend(["--ro-bind", path_str, path_str])


def _append_ro_dedup(cmd: list[str], seen: set[str], path: Path) -> None:
    real = Path(os.path.realpath(path))
    raw = str(path)
    real_s = str(real)
    # Bind realpath first (if distinct from venv/symlink path), then the raw path
    for item in (real_s, raw):
        if item in seen or not Path(item).exists():
            continue
        if item in {"/", "/home", "/root"}:
            continue
        if Path(item).is_symlink():
            cmd.extend(["--symlink", os.readlink(item), item])
        else:
            cmd.extend(["--ro-bind", item, item])
        seen.add(item)


def probe_bwrap_health() -> dict[str, str]:
    """Verify that `bwrap` is installed and can create a network-isolated read-only namespace."""
    bwrap = find_bwrap_binary()
    if not bwrap:
        return {"status": "missing", "error": "bwrap (bubblewrap) executable not found"}
    try:
        vproc = subprocess.run([bwrap, "--version"], capture_output=True, text=True, timeout=6)
        ver = (vproc.stdout or vproc.stderr or "").strip().splitlines()
        version_str = ver[0][:100] if ver else ""
        test_cmd = [
            bwrap,
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
        ]
        for sys_p in ("/usr", "/lib", "/lib64", "/bin"):
            _mount_ro_if_exists(test_cmd, sys_p)
        test_cmd.extend(["--tmpfs", "/tmp", "/usr/bin/true"])
        tproc = subprocess.run(test_cmd, capture_output=True, text=True, timeout=8)
        if tproc.returncode == 0:
            return {"status": "ok", "version": version_str, "path": bwrap}
        return {
            "status": "failed",
            "version": version_str,
            "path": bwrap,
            "error": (tproc.stderr or f"exit={tproc.returncode}").strip()[:240],
        }
    except Exception as exc:
        return {"status": "failed", "path": bwrap, "error": f"{type(exc).__name__}: {exc}"[:240]}


def is_bwrap_usable() -> bool:
    """Cached check for whether `bwrap` can spawn isolated namespaces on this host."""
    cached = _BWRAP_CACHE.get("usable")
    if isinstance(cached, bool):
        return cached
    info = probe_bwrap_health()
    usable = info.get("status") == "ok"
    _BWRAP_CACHE["usable"] = usable
    return usable


def build_bwrap_command(
    *,
    bwrap_bin: str,
    target_file: Path,
    work_tmp: Path,
    inner_cmd: list[str],
    extra_ro_paths: list[Path] | None = None,
) -> list[str]:
    """Construct a `bwrap` command line for isolated dynamic micro-probe execution."""
    import pysci_auditor

    cmd: list[str] = [
        bwrap_bin,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    seen: set[str] = {"/proc", "/dev", "/tmp"}

    # 1. Minimal read-only OS runtime mounts (Debian/Ubuntu usr-merged compatible)
    for sys_p in (
        "/usr",
        "/lib",
        "/lib64",
        "/lib32",
        "/bin",
        "/sbin",
        "/etc/ld.so.cache",
        "/etc/localtime",
        "/etc/alternatives",
    ):
        p = Path(sys_p)
        if p.exists() or p.is_symlink():
            _mount_ro_if_exists(cmd, sys_p)
            seen.add(sys_p)

    # 2. Read-only Python environment (venv + real base_prefix / uv Python install) and plugin source
    venv_root = Path(sys.prefix)
    _append_ro_dedup(cmd, seen, venv_root)
    base_prefix = Path(sys.base_prefix)
    if base_prefix != venv_root:
        _append_ro_dedup(cmd, seen, base_prefix)
    real_py = Path(os.path.realpath(sys.executable))
    if real_py.exists():
        py_root = real_py.parent.parent if real_py.parent.name == "bin" else real_py.parent
        _append_ro_dedup(cmd, seen, py_root)
    pkg_src = Path(pysci_auditor.__file__).resolve().parents[1]
    _append_ro_dedup(cmd, seen, pkg_src)

    # 3. Read-only bind only the target `.py` file and sibling `.py` modules explicitly imported by AST
    target_real = target_file.resolve()
    _append_ro_dedup(cmd, seen, target_real)
    local_imports = discover_local_python_imports(target_real)
    for local_py in local_imports:
        _append_ro_dedup(cmd, seen, local_py)

    for extra in extra_ro_paths or []:
        _append_ro_dedup(cmd, seen, extra)

    # 4. Only the ephemeral work directory is writable (stores result.json, deleted right after)
    work_str = str(work_tmp.resolve())
    cmd.extend(["--bind", work_str, work_str])
    cmd.extend(["--chdir", work_str])

    # 5. Clear host environment and inject minimal safe variables
    cmd.extend(
        [
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "HOME",
            work_str,
            "--setenv",
            "TMPDIR",
            work_str,
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--setenv",
            "LC_ALL",
            "C.UTF-8",
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "1",
            "--setenv",
            "OMP_NUM_THREADS",
            "1",
            "--setenv",
            "MKL_NUM_THREADS",
            "1",
            "--setenv",
            "CUDA_VISIBLE_DEVICES",
            "",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "PYTHONPATH",
            str(pkg_src),
        ]
    )
    cmd.append("--")
    cmd.extend(inner_cmd)
    return cmd
