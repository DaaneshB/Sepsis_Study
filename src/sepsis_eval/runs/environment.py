"""Record what produced a run: the commit, package versions, and GPU.

Results from code with uncommitted changes are flagged and are never final.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

PACKAGES = (
    "transformers",
    "torch",
    "bitsandbytes",
    "accelerate",
    "scikit-learn",
    "scipy",
    "numpy",
    "pandas",
    "google-cloud-bigquery",
    "matplotlib",
    "fairlearn",
    "langtest",
)


def git_info(path: str | None = None) -> dict:
    """The commit of the code that is running, and whether it has uncommitted changes."""
    if path is None:
        path = str(Path(__file__).resolve().parent)
    try:
        r = subprocess.run(
            ["git", "-C", path, "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        sha = r.stdout.strip() if r.returncode == 0 else ""
        dirty = subprocess.run(
            ["git", "-C", path, "status", "--porcelain"], capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {"git_sha": None, "git_dirty": None}
    return {"git_sha": sha or None, "git_dirty": (bool(dirty) if sha else None)}


def gpu_info() -> dict:
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return {
                "gpu": p.name,
                "gpu_memory_gb": round(p.total_memory / 1e9, 1),
                "cuda": torch.version.cuda,
            }
    except Exception:  # noqa: BLE001 - no torch or no GPU is normal
        pass
    return {"gpu": None, "gpu_memory_gb": None, "cuda": None}


def package_versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def environment() -> dict:
    in_colab = "google.colab" in sys.modules
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "in_colab": in_colab,
        **gpu_info(),
        "packages": package_versions(),
        **git_info(),
    }
