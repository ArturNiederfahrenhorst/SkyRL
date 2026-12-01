"""CPU test that TileLang compiles a kernel with the CUDA compiler wheels in ``uv.lock``.

TileLang compiles its kernels (fla's GatedDeltaNet backward, megatron-core's DSA kernels, vLLM's mHC kernels) with the
``nvidia-cuda-nvcc`` wheel when no other CUDA toolkit is in ``CUDA_HOME`` or on ``PATH``. ``nvidia-cuda-cccl`` stops
that compile unless the wheel's nvcc and the CUDA runtime headers are the same CUDA release, so ``pyproject.toml``
holds the compiler wheels at torch's CUDA release (``constraint-dependencies``). Compiling needs no GPU.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("tilelang", reason="requires the megatron extra")

# Runs in the CPU megatron job (`-m megatron`); without the marker that job deselects it.
pytestmark = pytest.mark.megatron

# Without a GPU TileLang cannot detect an architecture, so the target names one. sm_90a is the H100.
COMPILE_A_KERNEL = textwrap.dedent(
    """
    import tilelang
    import tilelang.language as T

    @T.prim_func
    def add_one(A: T.Tensor((1024,), "float32"), B: T.Tensor((1024,), "float32")):
        with T.Kernel(T.ceildiv(1024, 128), threads=128) as bx:
            for i in T.Parallel(128):
                B[bx * 128 + i] = A[bx * 128 + i] + 1.0

    tilelang.compile(add_one, target={"kind": "cuda", "arch": "sm_90a"})
    """
)


def test_tilelang_compiles_with_the_cuda_wheels(tmp_path):
    """TileLang resolves its CUDA toolkit at import, so the compile runs in a subprocess that has only the wheels."""
    env = {name: value for name, value in os.environ.items() if name not in ("CUDA_HOME", "CUDA_PATH")}
    # TileLang prefers a CUDA toolkit on PATH over the wheels.
    path_dirs = env.get("PATH", "").split(os.pathsep)
    env["PATH"] = os.pathsep.join(d for d in path_dirs if not os.path.exists(os.path.join(d, "nvcc")))
    # A kernel cached by an earlier run is returned without compiling.
    env["TILELANG_CACHE_DIR"] = str(tmp_path / "tilelang-cache")

    # TileLang parses the kernel from its source file, so the script cannot be passed with `-c`.
    script = tmp_path / "compile_a_kernel.py"
    script.write_text(COMPILE_A_KERNEL)

    result = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)

    assert result.returncode == 0, _compiler_errors(result.stderr)


def _compiler_errors(stderr: str) -> str:
    """The compiler's error lines and the nvcc command. The full output also holds the kernel source and warnings."""
    lines = stderr.splitlines()
    errors = [line for line in lines if "error" in line.lower() and "warning" not in line.lower()]
    command = [line for line in lines if line.startswith("Command: ")]
    return "\n".join(errors[:20] + command[-1:]) or stderr[-3000:]
