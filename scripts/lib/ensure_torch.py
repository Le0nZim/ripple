#!/usr/bin/env python3
"""Make sure GPU mode gets a PyTorch build that can use this computer's GPU.

Plain "pip install torch" goes wrong for GPU mode in three ways:
  * On Windows, PyPI only has CPU-only PyTorch.
  * An environment that switches from CPU to GPU mode keeps its CPU build,
    because it already satisfies "torch>=2".
  * On Linux, PyPI's PyTorch is built for the newest CUDA and needs a very
    recent NVIDIA driver; with an older driver the GPU stays unusable.
RAFT and LocoTrack then run without the GPU and nothing says why.

Run with the ripple-env Python:
    python scripts/lib/ensure_torch.py --check     # exit 0 if suitable, 2 if not
    python scripts/lib/ensure_torch.py --install   # install a suitable build if needed
"""

import json
import subprocess
import sys

INDEX = "https://download.pytorch.org/whl/{}"

# Oldest NVIDIA driver that runs each CUDA major version (minor-version compatibility).
MIN_DRIVER = {11: 450, 12: 525, 13: 580}


def nvidia_gpus():
    """[(name, compute_capability, driver_major)] from nvidia-smi, or []."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            cc = float(parts[1])
        except ValueError:
            cc = 0.0
        try:
            driver = int(parts[2].split(".")[0])
        except ValueError:
            driver = 0
        gpus.append((parts[0], cc, driver))
    return gpus


def cuda_build_for(gpus):
    """PyTorch wheel tag for these GPUs and driver.

    CUDA 12.6 builds cover Maxwell through Hopper with drivers from 525 on.
    RTX 50-series (compute capability 12.x) needs CUDA 12.8 or newer.
    """
    driver = min(g[2] for g in gpus)
    newest_cc = max(g[1] for g in gpus)
    if driver < MIN_DRIVER[12]:
        return "cu118"
    if newest_cc >= 12.0:
        return "cu130" if driver >= MIN_DRIVER[13] else "cu128"
    return "cu126"


def build_problem(info, gpus):
    """Why the installed PyTorch cannot use these GPUs, or None if it can."""
    if not info:
        return "PyTorch is not installed or does not import"
    cuda = info.get("cuda")
    if not cuda:
        return f"PyTorch {info['version']} is a CPU-only build"
    if not gpus:
        return None
    if info.get("torchvision", "") is None:
        # Reinstall both from the same CUDA index: torchvision from PyPI would be
        # built for a different PyTorch.
        return f"torchvision is missing or does not work with PyTorch {info['version']}"
    try:
        major, minor = (int(x) for x in cuda.split(".")[:2])
    except ValueError:
        return None
    driver = min(g[2] for g in gpus)
    needed = MIN_DRIVER.get(major, MIN_DRIVER[13])
    if driver and driver < needed:
        return (f"PyTorch {info['version']} needs NVIDIA driver {needed}+ "
                f"but this computer has {driver}")
    if max(g[1] for g in gpus) >= 12.0 and (major, minor) < (12, 8):
        return f"PyTorch {info['version']} (CUDA {cuda}) cannot run on RTX 50-series GPUs"
    return None


def torch_info():
    """{'version', 'cuda', 'available', 'torchvision'} for the installed PyTorch, or None."""
    code = ("import json, torch\n"
            "try:\n    import torchvision\n    tv = torchvision.__version__\n"
            "except Exception:\n    tv = None\n"
            "print(json.dumps({'version': torch.__version__, 'cuda': torch.version.cuda, "
            "'available': torch.cuda.is_available(), 'torchvision': tv}))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if result.returncode != 0:
        return None
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def pip(*args):
    return subprocess.run([sys.executable, "-m", "pip", *args]).returncode


def installed(name):
    """Whether a distribution is installed in this Python (broken or not)."""
    from importlib import metadata
    try:
        metadata.distribution(name)
        return True
    except metadata.PackageNotFoundError:
        return False


def main():
    install = "--install" in sys.argv
    if sys.platform == "darwin":
        # PyPI's macOS PyTorch already includes Apple Silicon GPU (MPS) support;
        # the requirements install it and check_modules.py checks that it imports.
        return 0
    gpus = nvidia_gpus()
    info = torch_info()
    problem = build_problem(info, gpus)
    if problem is None:
        if install:
            print(f"  PyTorch {info['version']} (CUDA {info['cuda']}) already suits this GPU")
        return 0
    if not install:
        return 2

    if not gpus:
        print("  ! No NVIDIA GPU found by nvidia-smi; keeping the current PyTorch.")
        return 0
    build = cuda_build_for(gpus)
    print(f"  {problem}.")
    names = [g[0] for g in gpus]
    described = ", ".join(f"{names.count(n)}x {n}" if names.count(n) > 1 else n for n in dict.fromkeys(names))
    print(f"  Installing PyTorch for CUDA ({build}) for {described}...")
    # A CPU build satisfies "torch>=2" (and a broken install still looks
    # installed), so pip would keep it. Remove what is there first.
    present = [name for name in ("torch", "torchvision", "torchaudio") if installed(name)]
    if present:
        pip("uninstall", "-y", "-q", *present)
    if pip("install", "-q", "torch", "torchvision", "--index-url", INDEX.format(build)) != 0:
        print("  ! Could not install PyTorch with CUDA. Check your network and re-run quickstart.")
        return 1

    info = torch_info()
    if not info or not info.get("cuda"):
        print("  ! PyTorch still has no CUDA support after installing it.")
        return 1
    if info.get("available"):
        print(f"  OK: PyTorch {info['version']} can use the GPU (CUDA {info['cuda']})")
    else:
        print(f"  ! PyTorch {info['version']} (CUDA {info['cuda']}) cannot reach the GPU.")
        print("    Update the NVIDIA driver (https://www.nvidia.com/Download/index.aspx),")
        print("    then restart the computer. RIPPLE still works with DIS and TrackPy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
