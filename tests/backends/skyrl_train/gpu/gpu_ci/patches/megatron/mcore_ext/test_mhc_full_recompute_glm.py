"""GLM-5.3-Flash under megatron-core's full activation recompute: gradients and peak memory.

Builds GLM-5.3-Flash's layers (KDA and DSA attention, TE MoE, ``HyperConnectionTransformerLayer``)
from the 4-layer checkpoint's config with random weights, fewer experts and a small vocabulary, on
one GPU in bf16. One training forward and backward runs without recompute and one with full
recompute (uniform, 1 layer, as the GLM recipes set it): the gradients must match and the peak
memory must drop. ``tests/backends/skyrl_train/patches/megatron/mcore_ext/test_mhc_full_recompute.py``
checks the same on CPU with megatron-core's local modules in fp32, with routing replay and MLP chunking.

Run with:
uv run --isolated --extra dev --extra megatron pytest -s tests/backends/skyrl_train/gpu/gpu_ci/patches/megatron/mcore_ext/test_mhc_full_recompute_glm.py
"""

import os

import pytest
import ray
import torch

pytestmark = pytest.mark.megatron

GLM53_4LAYER = "eatang/GLM-5.3-Flash-4layer"
SEQ_LEN = 8192
VOCAB = 1024


@ray.remote(num_gpus=1)
def _full_recompute_parity():
    import torch.distributed as dist
    from megatron.bridge import AutoBridge
    from megatron.core import parallel_state as mpu
    from megatron.core import tensor_parallel

    import skyrl.backends.skyrl_train.workers.megatron  # noqa: F401  (FA4 import guard)
    import skyrl.backends.skyrl_train.workers.megatron.model_bridges  # noqa: F401

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29519")
    dist.init_process_group(backend="nccl", world_size=1, rank=0)
    torch.cuda.set_device(0)
    mpu.initialize_model_parallel(tensor_model_parallel_size=1, expert_model_parallel_size=1)
    tensor_parallel.model_parallel_cuda_manual_seed(0)

    provider = AutoBridge.from_hf_pretrained(GLM53_4LAYER, trust_remote_code=True).to_megatron_provider(
        load_weights=False
    )
    provider.tensor_model_parallel_size = 1
    provider.expert_model_parallel_size = 1
    provider.sequence_parallel = False
    provider.params_dtype = torch.bfloat16
    provider.bf16 = True
    provider.gradient_accumulation_fusion = False  # gradients in .grad, not DDP's main_grad
    provider.vocab_size = VOCAB
    provider.num_moe_experts = 16
    provider.moe_router_topk = 4
    provider.moe_router_num_groups = None
    provider.moe_router_group_topk = None
    provider.recompute_granularity = None
    provider.finalize()
    model = provider.provide().cuda()
    model.train()
    config = model.config

    torch.manual_seed(0)
    input_ids = torch.randint(0, VOCAB, (1, SEQ_LEN), device="cuda")
    position_ids = torch.arange(SEQ_LEN, device="cuda")[None]
    grad_logits = torch.randn(1, SEQ_LEN, VOCAB, device="cuda", dtype=torch.bfloat16)

    def run(full_recompute):
        # TransformerBlock reads these at forward time, so one model serves both runs.
        config.recompute_granularity = "full" if full_recompute else None
        config.recompute_method = "uniform" if full_recompute else None
        config.recompute_num_layers = 1 if full_recompute else None
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        logits = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
        logits.backward(grad_logits)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
        return logits.detach().float(), grads, peak

    out_ref, grads_ref, peak_ref = run(full_recompute=False)
    out_rec, grads_rec, peak_rec = run(full_recompute=True)

    worst = max(
        ((grads_rec[n] - g).norm() / g.norm().clamp_min(1e-12)).item() for n, g in grads_ref.items() if n in grads_rec
    )
    dist.destroy_process_group()
    return {
        "missing_grads": sorted(set(grads_ref) ^ set(grads_rec)),
        "num_grads": len(grads_ref),
        "out_max_abs_diff": (out_rec - out_ref).abs().max().item(),
        "out_mean_abs": out_ref.abs().mean().item(),
        "worst_grad_rel_diff": worst,
        "peak_gib_no_recompute": peak_ref / 2**30,
        "peak_gib_full_recompute": peak_rec / 2**30,
    }


def test_glm_full_recompute_matches_and_saves_memory(ray_init_fixture):
    stats = ray.get(_full_recompute_parity.remote())
    print(f"GLM-5.3-Flash full recompute vs none ({SEQ_LEN} tokens): {stats}")
    assert not stats["missing_grads"] and stats["num_grads"] > 0, stats
    assert stats["out_max_abs_diff"] <= 0.05 * stats["out_mean_abs"] + 1e-2, stats
    # bf16 with non-deterministic MoE and attention backward kernels.
    assert stats["worst_grad_rel_diff"] < 2e-2, stats
    assert stats["peak_gib_full_recompute"] < stats["peak_gib_no_recompute"], stats
