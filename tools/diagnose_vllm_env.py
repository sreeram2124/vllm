#!/usr/bin/env python3
"""Print a lightweight diagnostic report for a vLLM Python environment.

This script uses only the Python standard library unless PyTorch is installed.
Run it with: python tools/diagnose_vllm_env.py
Use --json to emit a machine-readable report.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from typing import Any


def installed_version(distribution: str) -> str | None:
    """Return an installed package version, or None when it is unavailable."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_report() -> dict[str, Any]:
    """Collect Python, package, and (when available) PyTorch/CUDA details."""
    vllm_version = installed_version("vllm")
    torch_version = installed_version("torch")

    report: dict[str, Any] = {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "packages": {
            "vllm": vllm_version,
            "torch": torch_version,
        },
        "torch_runtime": None,
    }

    if torch_version is None:
        report["torch_runtime"] = {
            "status": "PyTorch is not installed in this environment."
        }
        return report

    try:
        import torch  # Imported only when installed, because it may be expensive.

        runtime: dict[str, Any] = {
            "status": "ok",
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
        try:
            device_count = torch.cuda.device_count()
            runtime["cuda_device_count"] = device_count
            if runtime["cuda_available"]:
                runtime["cuda_devices"] = [
                    torch.cuda.get_device_name(index)
                    for index in range(device_count)
                ]
        except Exception as exc:  # Diagnostics should report errors instead of crashing.
            runtime["cuda_query_error"] = f"{type(exc).__name__}: {exc}"
        report["torch_runtime"] = runtime
    except Exception as exc:  # PyTorch can be installed but fail to import.
        report["torch_runtime"] = {
            "status": "import_failed",
            "error": f"{type(exc).__name__}: {exc}",
        }

    return report


def print_human_readable(report: dict[str, Any]) -> None:
    """Print a compact summary suitable for sharing in a bug report."""
    print(f"Python: {report['python']['version']}")
    print(f"Platform: {report['platform']['system']} {report['platform']['release']} ({report['platform']['machine']})")

    for package in ("vllm", "torch"):
        version = report["packages"][package]
        status = f"installed (version {version})" if version else "not installed"
        print(f"{package}: {status}")

    runtime = report["torch_runtime"]
    if runtime["status"] == "ok":
        print(f"PyTorch CUDA build: {runtime['cuda_build'] or 'CPU-only / not reported'}")
        print(f"CUDA available: {'yes' if runtime['cuda_available'] else 'no'}")
        if "cuda_device_count" in runtime:
            print(f"CUDA devices: {runtime['cuda_device_count']}")
            for index, name in enumerate(runtime.get("cuda_devices", [])):
                print(f"  [{index}] {name}")
        if "cuda_query_error" in runtime:
            print(f"CUDA query error: {runtime['cuda_query_error']}")
    else:
        print(f"PyTorch runtime: {runtime['status']}")
        if "error" in runtime:
            print(f"PyTorch import error: {runtime['error']}")
        if "status" in runtime and runtime["status"] != "import_failed":
            print(f"Details: {runtime['status']}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Report Python, vLLM, PyTorch, and CUDA environment details."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the report as JSON instead of a human-readable summary",
    )
    args = parser.parse_args()

    report = collect_report()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_human_readable(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
