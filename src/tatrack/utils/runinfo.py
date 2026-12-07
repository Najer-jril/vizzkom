"""Run metadata: config copy, library versions, git commit hash."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from tatrack.utils.config import Config, save_config_copy

TRACKED_PACKAGES = ("torch", "numpy", "pandas", "pyarrow", "pyyaml", "lxml", "matplotlib", "pytest")


def package_versions(packages: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    """Installed version of each package, None if missing."""
    out: dict[str, str | None] = {}
    for name in packages:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_info(cwd: Path) -> dict[str, Any]:
    """Current commit hash and dirty flag; None values when git is unavailable."""
    def run(*args: str) -> str | None:
        try:
            res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
            return res.stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def device_info() -> dict[str, Any]:
    """Auto-selected device type and, for CUDA, the GPU name."""
    try:
        import torch

        from tatrack.utils.device import get_device
    except ImportError:
        return {"device": "cpu", "gpu_name": None}
    dev = get_device("auto")
    return {"device": dev.type, "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else None}


def collect_run_info(project_root: Path) -> dict[str, Any]:
    """Gather environment metadata for a run."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "argv": sys.argv,
        "packages": package_versions(),
        "git": git_info(project_root),
        **device_info(),
    }


def save_run_info(run_dir: Path, cfg: Config, project_root: Path) -> dict[str, Any]:
    """Write config.yaml and runinfo.json into `run_dir`."""
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config_copy(cfg, run_dir / "config.yaml")
    info = collect_run_info(project_root)
    (run_dir / "runinfo.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def make_run_dir(base: Path, name: str | None = None) -> Path:
    """New folder <base>/<YYYYmmdd-HHMMSS>[_name]."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run = base / (f"{stamp}_{name}" if name else stamp)
    run.mkdir(parents=True, exist_ok=False)
    return run


def read_pins(requirements: Path) -> dict[str, str]:
    """Parse `name==version` lines from a requirements file."""
    pins: dict[str, str] = {}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, ver = line.split("==", 1)
            pins[name.strip().lower()] = ver.strip()
    return pins


def compare_with_pins(requirements: Path) -> list[str]:
    """Return human-readable mismatches between installed versions and pins."""
    installed = package_versions(tuple(read_pins(requirements)))
    issues = []
    for name, pinned in read_pins(requirements).items():
        have = installed.get(name)
        # Ignore local build suffixes such as torch 2.x.y+cu121.
        if have is None or have.split("+", 1)[0] != pinned:
            issues.append(f"{name}: pinned {pinned}, installed {have}")
    return issues


def main() -> None:
    """CLI: print run info, or check installed versions against requirements.txt."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--check-requirements", type=Path, nargs="?", const=Path("requirements.txt"))
    args = parser.parse_args()
    if args.check_requirements:
        issues = compare_with_pins(args.check_requirements)
        print("All pins match." if not issues else "Version mismatches:\n  " + "\n  ".join(issues))
        return
    print(json.dumps(collect_run_info(Path.cwd()), indent=2))


if __name__ == "__main__":
    main()
