"""
Jenus AI - Hardware, Python, CUDA, and Environment Detection
Works on Google Colab (T4, L4, A100, CPU) and local Windows/Linux/macOS machines
without requiring external third-party packages first.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REQUIRED_PACKAGES = [
    "torch",
    "transformers",
    "tokenizers",
    "datasets",
    "accelerate",
    "peft",
    "trl",
    "bitsandbytes",
    "sentencepiece",
    "safetensors",
    "jupyter",
    "fastapi",
    "uvicorn",
    "faiss",
]


def detect_colab() -> bool:
    """Return True if running inside Google Colab."""
    return "COLAB_RELEASE_TAG" in os.environ or os.path.exists("/content")


def get_system_ram_gb() -> dict[str, float | None]:
    """Detect total and available RAM in GB using OS-native APIs or /proc/meminfo."""
    system = platform.system()
    if system == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return {
                "total_gb": round(mem.ullTotalPhys / (1024 ** 3), 2),
                "available_gb": round(mem.ullAvailPhys / (1024 ** 3), 2),
            }
    elif os.path.exists("/proc/meminfo"):
        info: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    val = parts[1].strip().split()[0]
                    if val.isdigit():
                        info[key] = int(val)
        total_kb = info.get("MemTotal")
        avail_kb = info.get("MemAvailable", info.get("MemFree"))
        return {
            "total_gb": round(total_kb / (1024 ** 2), 2) if total_kb else None,
            "available_gb": round(avail_kb / (1024 ** 2), 2) if avail_kb else None,
        }
    return {"total_gb": None, "available_gb": None}


def get_disk_usage_gb(path: str | Path = ".") -> dict[str, float | str]:
    """Detect disk capacity and free storage for the given path."""
    target = Path(path).resolve()
    usage = shutil.disk_usage(target)
    return {
        "path": str(target),
        "total_gb": round(usage.total / (1024 ** 3), 2),
        "used_gb": round(usage.used / (1024 ** 3), 2),
        "free_gb": round(usage.free / (1024 ** 3), 2),
    }


def get_cpu_info() -> dict[str, Any]:
    """Detect CPU architecture and core counts."""
    cpu_name = platform.processor() or platform.machine()
    if platform.system() == "Linux" and os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    cpu_name = line.split(":", 1)[1].strip()
                    break
    return {
        "name": cpu_name,
        "machine": platform.machine(),
        "logical_cores": os.cpu_count(),
    }


def detect_nvidia_smi() -> dict[str, Any]:
    """Run nvidia-smi if available to inspect driver, CUDA, and GPU VRAM."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {"available": False, "gpus": [], "driver_version": None}

    try:
        query_cmd = [
            nvsmi,
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
        res = subprocess.run(query_cmd, capture_output=True, text=True, timeout=10, check=False)
        if res.returncode != 0 or not res.stdout.strip():
            return {"available": False, "gpus": [], "driver_version": None, "error": res.stderr.strip()}

        gpus = []
        driver = None
        for line in res.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                name, total_mb, free_mb, drv = parts[:4]
                driver = drv
                gpus.append({
                    "name": name,
                    "vram_total_gb": round(float(total_mb) / 1024.0, 2),
                    "vram_free_gb": round(float(free_mb) / 1024.0, 2),
                })
        return {"available": len(gpus) > 0, "gpus": gpus, "driver_version": driver}
    except Exception as exc:
        return {"available": False, "gpus": [], "driver_version": None, "error": str(exc)}


def detect_torch_and_cuda() -> dict[str, Any]:
    """Detect PyTorch version and CUDA runtime details."""
    if importlib.util.find_spec("torch") is None:
        return {
            "installed": False,
            "version": None,
            "cuda_available": False,
            "cuda_version": None,
            "bf16_supported": False,
            "devices": [],
        }

    import torch

    cuda_avail = torch.cuda.is_available()
    devices = []
    if cuda_avail:
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
            devices.append({
                "index": idx,
                "name": props.name,
                "vram_total_gb": round(total_bytes / (1024 ** 3), 2),
                "vram_free_gb": round(free_bytes / (1024 ** 3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
            })
    bf16_ok = bool(cuda_avail and torch.cuda.is_bf16_supported())
    return {
        "installed": True,
        "version": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda,
        "bf16_supported": bf16_ok,
        "devices": devices,
    }


def detect_packages() -> dict[str, dict[str, Any]]:
    """Check installation status and version of core AI libraries."""
    dist_aliases = {
        "faiss": ["faiss-cpu", "faiss-gpu"],
        "jupyter": ["jupyter", "notebook", "jupyterlab", "jupyter-core"],
    }
    results: dict[str, dict[str, Any]] = {}
    for pkg in REQUIRED_PACKAGES:
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            results[pkg] = {"installed": False, "version": None}
            continue
        version = None
        candidates = dist_aliases.get(pkg, [pkg])
        for dist_name in candidates:
            try:
                version = importlib.metadata.version(dist_name)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        if version is None:
            try:
                mod = __import__(pkg)
                version = getattr(mod, "__version__", "installed")
            except Exception as exc:
                version = f"import_error: {exc}"
        results[pkg] = {"installed": True, "version": version}
    return results


def recommend_training_profile(gpu_info: dict[str, Any], torch_info: dict[str, Any]) -> dict[str, Any]:
    """Adapt training recommendations to the detected GPU / CPU hardware."""
    gpus = torch_info.get("devices") or gpu_info.get("gpus") or []
    if not gpus:
        return {
            "profile": "local_cpu_only",
            "mode": "code_dev_rag_and_ui_only",
            "max_recommended_model": "0.5B-1.5B (GGUF/CPU test) or remote Colab inference",
            "precision": "fp32",
            "qlora_supported": False,
            "flash_attn_supported": False,
            "notes": (
                "No NVIDIA GPU detected. Run heavy training/fine-tuning on Google Colab GPU; "
                "keep this machine for code development, dataset preprocessing, RAG, and Chatbot UI."
            ),
        }

    top_gpu = gpus[0]
    name = top_gpu["name"].upper()
    vram = float(top_gpu["vram_total_gb"])
    bf16 = bool(torch_info.get("bf16_supported", False))

    if "A100" in name or vram >= 38:
        return {
            "profile": "colab_a100",
            "gpu": top_gpu["name"],
            "vram_gb": vram,
            "precision": "bf16",
            "qlora_supported": True,
            "lora_recommended": True,
            "max_recommended_model": "7B-14B LoRA / 3B full SFT or continued pretraining",
            "micro_batch_size": 4,
            "gradient_accumulation_steps": 4,
            "gradient_checkpointing": True,
        }
    if "L4" in name or vram >= 20:
        return {
            "profile": "colab_l4",
            "gpu": top_gpu["name"],
            "vram_gb": vram,
            "precision": "bf16" if bf16 else "fp16",
            "qlora_supported": True,
            "lora_recommended": True,
            "max_recommended_model": "7B QLoRA / 1.5B-3B LoRA or continued pretraining",
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 8,
            "gradient_checkpointing": True,
        }
    if vram >= 12:
        return {
            "profile": "colab_t4_or_16gb",
            "gpu": top_gpu["name"],
            "vram_gb": vram,
            "precision": "fp16" if not bf16 else "bf16",
            "qlora_supported": True,
            "lora_recommended": True,
            "max_recommended_model": "1.5B-3B LoRA/QLoRA or 7B 4-bit QLoRA (seq_len<=1024-2048)",
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 16,
            "gradient_checkpointing": True,
            "notes": "T4 does not support native bf16; use fp16 + gradient checkpointing + 4-bit QLoRA.",
        }
    return {
        "profile": "small_gpu",
        "gpu": top_gpu["name"],
        "vram_gb": vram,
        "precision": "fp16",
        "qlora_supported": True,
        "max_recommended_model": "0.5B-1.5B 4-bit QLoRA",
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "gradient_checkpointing": True,
    }


def inspect_environment(project_dir: str | Path = ".") -> dict[str, Any]:
    """Collect full environment telemetry."""
    nvsmi = detect_nvidia_smi()
    torch_info = detect_torch_and_cuda()
    return {
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "platform": platform.platform(),
        },
        "is_colab": detect_colab(),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "in_venv": sys.prefix != sys.base_prefix,
        },
        "cpu": get_cpu_info(),
        "ram": get_system_ram_gb(),
        "disk": get_disk_usage_gb(project_dir),
        "nvidia_smi": nvsmi,
        "torch": torch_info,
        "git_available": shutil.which("git") is not None,
        "packages": detect_packages(),
        "recommended_profile": recommend_training_profile(nvsmi, torch_info),
        "cache_env_vars": {
            "HF_HOME": os.environ.get("HF_HOME"),
            "TORCH_HOME": os.environ.get("TORCH_HOME"),
            "PIP_CACHE_DIR": os.environ.get("PIP_CACHE_DIR"),
        },
    }


def print_report(report: dict[str, Any]) -> None:
    """Pretty-print a readable summary for Colab and terminal logs."""
    print("=" * 64)
    print("Jenus AI — Environment Inspection Report")
    print("=" * 64)
    print(f"Environment   : {'Google Colab' if report['is_colab'] else 'Local Machine'}")
    print(f"OS            : {report['os']['platform']}")
    print(f"Python        : {report['python']['version']} ({report['python']['executable']})")
    print(f"In venv       : {report['python']['in_venv']}")
    print(f"CPU           : {report['cpu']['name']} ({report['cpu']['logical_cores']} logical cores)")
    print(f"RAM           : {report['ram']['available_gb']} GB free / {report['ram']['total_gb']} GB total")
    print(f"Disk          : {report['disk']['free_gb']} GB free / {report['disk']['total_gb']} GB total ({report['disk']['path']})")
    print(f"Git           : {'Available' if report['git_available'] else 'Missing'}")

    torch_info = report["torch"]
    print(f"PyTorch       : {torch_info['version'] if torch_info['installed'] else 'Not installed'}")
    print(f"CUDA (PyTorch): {torch_info['cuda_version']} | Available={torch_info['cuda_available']} | BF16={torch_info['bf16_supported']}")

    gpus = torch_info["devices"] or report["nvidia_smi"].get("gpus", [])
    if gpus:
        for i, gpu in enumerate(gpus):
            print(f"GPU [{i}]       : {gpu['name']} | {gpu['vram_free_gb']} GB free / {gpu['vram_total_gb']} GB total")
    else:
        print("GPU           : None detected (CPU-only)")

    print("\nPackage Status:")
    for pkg, info in report["packages"].items():
        status = info["version"] if info["installed"] else "MISSING"
        print(f"  - {pkg:<15}: {status}")

    print("\nRecommended Training Profile:")
    for k, v in report["recommended_profile"].items():
        print(f"  - {k}: {v}")
    print("=" * 64)


if __name__ == "__main__":
    as_json = "--json" in sys.argv
    report = inspect_environment(Path(__file__).resolve().parent.parent)
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)
