"""``require_blackwell_tilelang_dsa_toolkit``: the CUDA toolkit megatron-core's TileLang DSA kernels compile with.

On B200 the TileLang SparseMLA kernel returns wrong values when CUDA 13.0's nvcc compiles it, so the Megatron
worker refuses to build a model that would use those kernels with a toolkit older than CUDA 13.3.
"""

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.megatron

megatron_worker = pytest.importorskip("skyrl.backends.skyrl_train.workers.megatron.megatron_worker")
pytest.importorskip("tilelang", reason="requires the megatron extra")

from skyrl.backends.skyrl_train.patches.cuda import toolkit  # noqa: E402


@pytest.mark.parametrize(
    "backend, indexer_backend, blackwell, nvcc, raises",
    [
        ("tilelang", "", True, (13, 0), True),
        ("cudnn", "tilelang", True, (13, 0), True),  # hybrid: TileLang compiles the indexer top-k
        ("tilelang", "", True, None, True),  # no nvcc in the toolkit TileLang resolved
        ("tilelang", "", True, (13, 3), False),
        ("tilelang", "", True, (13, 5), False),
        ("tilelang", "", False, (13, 0), False),  # Hopper computes correct values with CUDA 13.0
        ("cudnn", "", True, (13, 0), False),  # no TileLang DSA kernel in use
    ],
)
def test_blackwell_tilelang_dsa_needs_cuda_13_3(monkeypatch, backend, indexer_backend, blackwell, nvcc, raises):
    monkeypatch.setattr(megatron_worker, "is_blackwell_or_newer", lambda: blackwell)
    monkeypatch.setattr(toolkit, "nvcc_release", lambda cuda_home: nvcc)
    monkeypatch.setenv("SKYRL_DSA_INDEXER_BACKEND", indexer_backend)
    provider = SimpleNamespace(dsa_kernel_backend=backend)

    if not raises:
        megatron_worker.require_blackwell_tilelang_dsa_toolkit(provider)
        return
    with pytest.raises(ValueError, match=r"dsa_kernel_backend='tilelang'.*requires a CUDA 13\.3 or newer toolkit"):
        megatron_worker.require_blackwell_tilelang_dsa_toolkit(provider)
