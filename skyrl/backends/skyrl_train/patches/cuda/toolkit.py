"""Choose the CUDA toolkit that the JIT compilers in a SkyRL process use.

TileLang (fla's GatedDeltaNet backward, megatron-core's DSA kernels, vLLM's mHC kernels), flashinfer's JIT and
torch's extension builder compile CUDA code at run time with ``nvcc``. Each looks for a toolkit in its own order
(``CUDA_HOME``, an ``nvcc`` on ``PATH``, the ``nvidia-cuda-nvcc`` wheel, ``/usr/local/cuda``), so the toolkit they
find depends on how the process was started. A container's ``PATH`` holds the image's toolkit for processes the
platform starts but not for an SSH session, and a Ray cluster started from one hands that ``PATH`` to its workers.

``CUDA_HOME`` is the first place all of them look. ``pin_cuda_home`` sets it once per process to the newest
toolkit under ``/usr/local/cuda-<major>.<minor>`` with the major of the installed CUDA runtime wheels; the SkyRL
images install a compile toolkit there. A ``CUDA_HOME`` or ``CUDA_PATH`` that is already set is the user's choice
and stays. With no such toolkit nothing is set and each tool falls back as before: TileLang to the
``nvidia-cuda-nvcc`` wheel, which ``pyproject.toml`` holds at the runtime wheels' CUDA release.

``skyrl.backends.skyrl_train`` calls ``pin_cuda_home`` on package import: in the driver, which forwards
``CUDA_HOME`` to the Ray actors, in trainer workers, and in the inference engine actors, whose vLLM processes
inherit it.
"""

import importlib.metadata
import os
import re
import subprocess

SYSTEM_TOOLKIT_ROOT = "/usr/local"
_TOOLKIT_DIR = re.compile(r"^cuda-(\d+)\.(\d+)$")
_NVCC_RELEASE = re.compile(r"release (\d+)\.(\d+)")

# megatron-core's TileLang SparseMLA kernel returns wrong values on B200 when CUDA 13.0's nvcc compiles it
# (4 of the 20 cases of tests/backends/skyrl_train/gpu/gpu_ci/patches/megatron/test_sparse_mla_nope.py);
# CUDA 13.3's nvcc compiles all of them correctly.
BLACKWELL_MIN_NVCC_RELEASE = (13, 3)


def _runtime_cuda_major() -> int | None:
    """CUDA major of the installed ``nvidia-cuda-runtime`` wheel, the one torch runs on."""
    try:
        return int(importlib.metadata.version("nvidia-cuda-runtime").split(".")[0])
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return None


def system_toolkits(root: str = SYSTEM_TOOLKIT_ROOT) -> dict[tuple[int, int], str]:
    """Toolkits under ``root`` as ``{(major, minor): path}``: ``cuda-<major>.<minor>`` directories with an nvcc."""
    toolkits = {}
    try:
        names = os.listdir(root)
    except OSError:
        return toolkits
    for name in names:
        match = _TOOLKIT_DIR.match(name)
        path = os.path.join(root, name)
        if match and os.access(os.path.join(path, "bin", "nvcc"), os.X_OK):
            toolkits[(int(match.group(1)), int(match.group(2)))] = path
    return toolkits


def pin_cuda_home(root: str = SYSTEM_TOOLKIT_ROOT) -> str | None:
    """Set ``CUDA_HOME`` to the newest system toolkit of the runtime wheels' CUDA major. Returns the path set."""
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        return None
    major = _runtime_cuda_major()
    if major is None:
        return None
    toolkits = {release: path for release, path in system_toolkits(root).items() if release[0] == major}
    if not toolkits:
        return None
    cuda_home = toolkits[max(toolkits)]
    os.environ["CUDA_HOME"] = cuda_home
    return cuda_home


def nvcc_release(cuda_home: str) -> tuple[int, int] | None:
    """The CUDA release ``<cuda_home>/bin/nvcc`` reports as ``(major, minor)``, or None without a working nvcc."""
    try:
        result = subprocess.run([os.path.join(cuda_home, "bin", "nvcc"), "--version"], capture_output=True, text=True)
    except OSError:
        return None
    match = _NVCC_RELEASE.search(result.stdout)
    return (int(match.group(1)), int(match.group(2))) if match else None


def require_nvcc_release(cuda_home: str, minimum: tuple[int, int], feature: str) -> None:
    """Raise unless the toolkit at ``cuda_home`` has an nvcc of at least the ``minimum`` CUDA release."""
    release = nvcc_release(cuda_home)
    if release is not None and release >= minimum:
        return
    found = f"nvcc {release[0]}.{release[1]}" if release else "no nvcc"
    raise ValueError(
        f"{feature} requires a CUDA {minimum[0]}.{minimum[1]} or newer toolkit, but the kernels would be compiled "
        f"with {cuda_home!r} ({found}). Install a newer toolkit under "
        f"{SYSTEM_TOOLKIT_ROOT}/cuda-<major>.<minor> or point CUDA_HOME at one."
    )
