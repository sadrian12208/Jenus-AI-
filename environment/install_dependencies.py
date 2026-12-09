"""
Jenus AI - Adaptive Dependency Installer (Phase 2)
Detects hardware (Colab T4/L4/A100 vs Local CPU-only Windows) and installs
only compatible packages, while routing caches away from C: on local Windows.
Diagnoses pip errors instead of blindly retrying random versions.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from environment_check import inspect_environment, print_report  # noqa: E402


# Core packages shared by Colab training and local development
COMMON_PACKAGES = [
    "transformers>=4.46.0,<6.0.0",
    "tokenizers>=0.20.0",
    "datasets>=3.0.0",
    "safetensors>=0.4.5",
    "sentencepiece>=0.2.0",
    "pyyaml>=6.0",
    "tqdm>=4.66.0",
]

# GPU training / fine-tuning packages (Google Colab or CUDA Linux/Windows)
COLAB_GPU_PACKAGES = [
    "accelerate>=1.0.0",
    "peft>=0.13.0",
    "trl>=0.12.0",
    "bitsandbytes>=0.44.0",
    "einops>=0.8.0",
    "evaluate>=0.4.3",
    "rouge-score>=0.1.2",
    "sacrebleu>=2.4.0",
]

# Local chatbot + RAG + evaluation packages (safe for Core i3 CPU-only PC)
LOCAL_APP_PACKAGES = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.32.0",
    "python-multipart>=0.0.12",
    "pydantic>=2.8.0",
    "httpx>=0.27.0",
    "faiss-cpu>=1.8.0",
    "pypdf>=5.0.0",
    "python-docx>=1.1.0",
    "pandas>=2.2.0",
    "sentence-transformers>=3.0.0",
    "jupyter>=1.1.0",
]


DIAGNOSIS_RULES: list[tuple[str, str]] = [
    (
        r"bitsandbytes.*(cuda|libcudart|not compiled|windows|unsupported)",
        "bitsandbytes requires a compatible CUDA GPU runtime (primarily Linux/Colab). "
        "On CPU-only Windows, skip bitsandbytes; on Colab, match CUDA 11.8/12.x with PyTorch or upgrade bitsandbytes>=0.44.0.",
    ),
    (
        r"(flash[-_]attn|nvcc|CUDA_HOME).*(not found|error|failed)",
        "flash-attn requires nvcc + Ampere/Ada/Hopper GPU (sm_80+, e.g. L4/A100). "
        "Colab T4 (Turing, sm_75) does NOT support FlashAttention-2; use PyTorch native SDPA instead.",
    ),
    (
        r"(Could not find a version|No matching distribution found)",
        "No prebuilt wheel matched your Python/OS/CUDA tag. Check Python version compatibility "
        "(Colab Python 3.10-3.12 vs local Python 3.13) and pin a wheel-supported version.",
    ),
    (
        r"(Microsoft Visual C\+\+|gcc|clang|cmake).*(required|error|not found)",
        "A package tried to compile from source because no prebuilt wheel exists for this Python version. "
        "Use a Python 3.11/3.12 venv or install a newer package release with prebuilt wheels.",
    ),
    (
        r"(No space left on device|MemoryError)",
        "Insufficient disk space or RAM during wheel unpacking. Clear temp caches and run with --no-cache-dir.",
    ),
]


def configure_local_caches(project_root: Path) -> dict[str, str]:
    """Redirect HF/PyTorch/pip caches into E:\\jenus Ai\\.cache to protect C: drive."""
    cache_root = project_root / ".cache"
    paths = {
        "PIP_CACHE_DIR": str(cache_root / "pip"),
        "HF_HOME": str(cache_root / "huggingface"),
        "TORCH_HOME": str(cache_root / "torch"),
    }
    for key, val in paths.items():
        Path(val).mkdir(parents=True, exist_ok=True)
        os.environ[key] = val
    return paths


def diagnose_pip_failure(package: str, stderr_text: str) -> str:
    """Analyze pip stderr output and return an actionable compatibility suggestion."""
    for pattern, advice in DIAGNOSIS_RULES:
        if re.search(pattern, stderr_text, re.IGNORECASE | re.DOTALL):
            return f"[{package}] Diagnosis: {advice}"
    tail = "\n".join(stderr_text.strip().splitlines()[-8:])
    return (
        f"[{package}] Installation failed without a known signature. "
        f"Inspect stderr tail and check Python/CUDA compatibility:\n{tail}"
    )


def select_packages(report: dict, mode: str) -> tuple[list[str], list[str]]:
    """Build the ordered package list and note skipped/adapted items."""
    notes: list[str] = []
    packages = list(COMMON_PACKAGES)

    is_colab = report["is_colab"]
    gpus = report["torch"]["devices"] or report["nvidia_smi"].get("gpus", [])
    has_gpu = len(gpus) > 0

    if mode == "auto":
        mode = "colab" if (is_colab or has_gpu) else "local"

    if mode == "colab":
        if has_gpu:
            gpu_name = gpus[0]["name"].upper()
            packages.extend(COLAB_GPU_PACKAGES)
            if "A100" in gpu_name or "L4" in gpu_name:
                notes.append(
                    f"Detected {gpus[0]['name']}: bf16 and SDPA supported (optional flash-attn compatible)."
                )
            elif "T4" in gpu_name:
                notes.append(
                    "Detected Tesla T4 (sm_75): skipping flash-attn (unsupported on Turing); use fp16 + SDPA + 4-bit QLoRA."
                )
            else:
                notes.append(f"Detected GPU {gpus[0]['name']}: using standard GPU training dependencies.")
        else:
            notes.append("Colab mode selected without GPU attached: skipping bitsandbytes/GPU-only packages.")
            packages.extend([p for p in COLAB_GPU_PACKAGES if not p.startswith("bitsandbytes")])
        # Also include lightweight RAG & API deps for notebook testing
        packages.extend(["faiss-cpu>=1.8.0", "pypdf>=5.0.0", "fastapi>=0.115.0", "uvicorn>=0.32.0"])
    elif mode == "local":
        packages.extend(LOCAL_APP_PACKAGES)
        notes.append("Local CPU-only mode: skipped bitsandbytes and heavy GPU training packages.")
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return packages, notes


def pip_install_package(pkg: str, env: dict[str, str], no_cache: bool = False) -> tuple[bool, str]:
    """Install one package via pip and return (success, combined_output)."""
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed"]
    if no_cache:
        cmd.append("--no-cache-dir")
    cmd.append(pkg)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return proc.returncode == 0, output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jenus AI Adaptive Dependency Installer")
    parser.add_argument("--mode", choices=["auto", "colab", "local"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without installing")
    parser.add_argument("--no-cache-dir", action="store_true", help="Disable pip cache")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any package fails")
    args = parser.parse_args(argv)

    report = inspect_environment(PROJECT_ROOT)
    if not report["is_colab"]:
        cache_paths = configure_local_caches(PROJECT_ROOT)
        print("Configured local E: drive caches to protect C: drive:")
        for k, v in cache_paths.items():
            print(f"  {k} = {v}")

    print_report(report)
    packages, notes = select_packages(report, args.mode)

    print("\nAdaptation Notes:")
    for note in notes:
        print(f"  * {note}")

    print(f"\nPlanned Packages ({len(packages)}):")
    for p in packages:
        print(f"  - {p}")

    if args.dry_run:
        print("\n[DRY RUN] No packages were installed.")
        return 0

    env = os.environ.copy()
    failures: list[tuple[str, str]] = []
    for pkg in packages:
        print(f"\nInstalling {pkg} ...")
        ok, output = pip_install_package(pkg, env=env, no_cache=args.no_cache_dir)
        if ok:
            print(f"  OK: {pkg}")
        else:
            diag = diagnose_pip_failure(pkg, output)
            print(f"  FAILED: {diag}")
            failures.append((pkg, diag))

    if failures:
        print(f"\nCompleted with {len(failures)} failure(s). Review diagnostics above:")
        for pkg, diag in failures:
            print(f" - {pkg}: {diag}")
        return 1 if args.strict else 0

    print("\nAll planned packages installed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
