"""Prepare a Colab session: sign in, install the model libraries, and check for a GPU.

The account itself is checked in cohort/bigquery.py, by the first query of a real step. The
Hugging Face token stays in the session's memory. It is never written to a file or a cell.
"""

from __future__ import annotations

import getpass
import importlib.util
import os
import subprocess
import sys

from .runs.environment import environment

MODEL_PACKAGES = ("bitsandbytes", "accelerate")


def in_colab() -> bool:
    return "google.colab" in sys.modules or importlib.util.find_spec("google.colab") is not None


def setup(use_fake_data: bool, need_gpu: bool, log=print) -> dict:
    """Prepare the runtime, print what it is, and return the same facts."""
    if not use_fake_data:
        if not in_colab():
            raise RuntimeError("real (MIMIC) runs happen in Colab only")
        authenticate()
        if need_gpu:
            install_missing()
    env = environment()
    gpu = f"{env['gpu']} ({env['gpu_memory_gb']} GB)" if env["gpu"] else "none"
    log(
        f"Python {env['python']} · GPU: {gpu} · commit {(env['git_sha'] or 'unknown')[:10]}"
        + (" (uncommitted changes)" if env["git_dirty"] else "")
    )
    if not use_fake_data and need_gpu and not env["gpu"]:
        raise RuntimeError("no GPU: Runtime -> Change runtime type -> a GPU (A100 or L4 on Pro)")
    if use_fake_data:
        log("Demo mode: invented notes and a fake model. Nothing touches MIMIC or the GPU.")
    return env


def authenticate() -> None:
    """Open the Google sign-in window."""
    from google.colab import auth

    auth.authenticate_user()


def hf_login() -> None:
    """Ask for the Hugging Face read token. huggingface_hub.login() would save it to disk."""
    os.environ["HF_TOKEN"] = getpass.getpass("Hugging Face read token (not saved): ")


def install_missing(packages=MODEL_PACKAGES) -> None:
    missing = [p for p in packages if importlib.util.find_spec(p) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
