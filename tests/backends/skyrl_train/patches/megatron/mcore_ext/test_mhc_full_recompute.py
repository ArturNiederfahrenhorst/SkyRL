"""Full activation recompute over ``HyperConnectionTransformerLayer`` (GLM-5.3-Flash's mHC layer).

With ``recompute_granularity="full"``, megatron-core's ``TransformerBlock`` checkpoints each layer's
n-stream input (``[s, b, n * hidden]``), runs the layer without autograd and reruns it in backward
(``megatron.core.recompute.checkpointed_forward``). These tests run a block of three such layers (a
dense MLP layer, then two MoE layers, with megatron-core's local attention, MLP and MoE modules) with
and without full recompute: the output and every gradient must match, and the forward must keep
little more than the layer inputs. The MoE layers also run with MLP chunking and routing replay, as
the GLM-5.3-Flash recipes do. Also covers which mHC models the Megatron worker keeps on full
recompute.

CPU, one gloo rank, fp32.
"""

import types

import pytest
import torch

pytest.importorskip("megatron.core", reason="requires the megatron extra")

# Runs in the CPU megatron job (`-m megatron`); without the marker that job deselects it.
pytestmark = pytest.mark.megatron

S, B, H, N_STREAMS, EXPERTS, TOPK = 16, 2, 32, 4, 4, 2
MOE_LAYERS = [0, 1, 1]


def _build_block(recompute: bool, mlp_chunks: int):
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
    from megatron.core.models.backends import LocalSpecProvider
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_block import (
        TransformerBlock,
        TransformerBlockSubmodules,
    )
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules

    from skyrl.backends.skyrl_train.patches.megatron.mcore_ext.mhc_transformer_layer import (
        HyperConnectionTransformerLayer,
    )

    recompute_kwargs = (
        dict(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1) if recompute else {}
    )
    config = TransformerConfig(
        num_layers=len(MOE_LAYERS),
        hidden_size=H,
        num_attention_heads=4,
        ffn_hidden_size=2 * H,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        add_bias_linear=False,
        gated_linear_unit=True,
        bias_dropout_fusion=False,
        use_cpu_initialization=True,
        params_dtype=torch.float32,
        # GLM-5.3-Flash's mHC settings (glm5_next/provider.py).
        enable_mhc_connections=True,
        mhc_num_residual_streams=N_STREAMS,
        mhc_sinkhorn_iterations=20,
        mhc_init_gating_factor=0.01,
        mhc_norm_eps_inside_sqrt=True,
        num_moe_experts=EXPERTS,
        moe_ffn_hidden_size=H // 2,
        moe_router_topk=TOPK,
        moe_layer_freq=MOE_LAYERS,
        moe_token_dispatcher_type="allgather",
        moe_router_load_balancing_type="none",
        moe_grouped_gemm=False,
        moe_enable_routing_replay=True,
        mlp_chunks_for_training=mlp_chunks,
        **recompute_kwargs,
    )
    norm = LocalSpecProvider().layer_norm(rms_norm=True)
    layer_specs = []
    for is_moe in MOE_LAYERS:
        local = get_gpt_layer_local_submodules(num_experts=EXPERTS if is_moe else None, normalization="RMSNorm")
        layer_specs.append(
            ModuleSpec(
                module=HyperConnectionTransformerLayer,
                submodules=TransformerLayerSubmodules(
                    input_layernorm=norm,
                    self_attention=local.self_attention,
                    self_attn_bda=get_bias_dropout_add,
                    pre_mlp_layernorm=norm,
                    mlp=local.mlp,
                    mlp_bda=get_bias_dropout_add,
                ),
            )
        )
    return TransformerBlock(config, TransformerBlockSubmodules(layer_specs=layer_specs, layer_norm=norm))


def _randomize_mhc(block):
    """Move the mHC parameters off their near-identity init, so the stream mixing is not trivial."""
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in block.named_parameters():
            if "hyper_connection" in name:
                p.copy_(torch.randn(p.shape, generator=gen) * (0.5 if "alpha" in name else 0.1))


def _run(block, x, grad_out, routes):
    """One training forward and backward as the Megatron worker runs it: replay the routes forward, then
    switch replay to backward for the recompute. Returns the output, the gradients, how often each layer
    ran, and the bytes of non-parameter tensors the forward saved for backward."""
    from megatron.core.transformer.moe.router_replay import RouterReplay

    from skyrl.backends.skyrl_train.utils.replay_utils import (
        clear_router_replay,
        install_replay_forward,
        setup_per_microbatch_replay_backward,
    )

    calls = [0] * len(block.layers)
    for i, layer in enumerate(block.layers):
        layer.register_forward_hook(lambda *_, i=i: calls.__setitem__(i, calls[i] + 1))
    param_ptrs = {p.untyped_storage().data_ptr() for p in block.parameters()}
    saved = {}

    def pack(t):
        storage = t.untyped_storage()
        if storage.data_ptr() not in param_ptrs:
            saved[storage.data_ptr()] = storage.nbytes()
        return t

    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)[None, None]
    inp = x.clone().requires_grad_(True)
    block.train()
    if routes is not None:
        install_replay_forward(routes)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = block(inp, attention_mask=mask)
    if routes is not None:
        setup_per_microbatch_replay_backward()
    out.backward(grad_out)
    if routes is not None:
        clear_router_replay()
    RouterReplay.clear_global_router_replay_instances()
    grads = {n: p.grad for n, p in block.named_parameters()} | {"input": inp.grad}
    return out.detach(), grads, calls, sum(saved.values())


def _full_recompute_worker(rank, init_file, mlp_chunks, replay):
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel import random as tp_random

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=1)
    try:
        parallel_state.initialize_model_parallel()
        # CPU stand-ins for the CUDA device and RNG state that the layers and the checkpoint read.
        torch.cuda.current_device = lambda: "cpu"
        tp_random._get_cuda_rng_state = lambda *args, **kwargs: torch.empty(0)
        tp_random._set_cuda_rng_state = lambda *args, **kwargs: None
        for name in ("model-parallel-rng", "expert-parallel-rng"):
            tp_random.get_cuda_rng_tracker().states_[name] = torch.empty(0)

        torch.manual_seed(0)
        x = torch.randn(S, B, H)
        grad_out = torch.randn(S, B, H)
        # Random distinct experts per token: the router would pick others, so a recompute that routes
        # anew instead of replaying changes the gradients.
        num_moe = sum(MOE_LAYERS)
        routes = torch.rand(num_moe, S * B, EXPERTS).argsort(dim=-1)[..., :TOPK] if replay else None

        torch.manual_seed(0)
        ref = _build_block(recompute=False, mlp_chunks=mlp_chunks)
        _randomize_mhc(ref)
        state = ref.state_dict()
        out_ref, grads_ref, calls_ref, saved_ref = _run(ref, x, grad_out, routes)

        rec = _build_block(recompute=True, mlp_chunks=mlp_chunks)
        rec.load_state_dict(state)
        out_rec, grads_rec, calls_rec, saved_rec = _run(rec, x, grad_out, routes)

        # Every layer ran once in the reference and twice (forward, recompute) under full recompute.
        assert calls_ref == [1] * len(MOE_LAYERS), calls_ref
        assert calls_rec == [2] * len(MOE_LAYERS), calls_rec
        torch.testing.assert_close(out_rec, out_ref, rtol=1e-5, atol=1e-6)
        assert grads_rec.keys() == grads_ref.keys()
        for name, grad in grads_ref.items():
            assert grad is not None and grads_rec[name] is not None, name
            torch.testing.assert_close(grads_rec[name], grad, rtol=1e-5, atol=1e-6, msg=lambda m: f"{name}: {m}")
        # Full recompute keeps each layer's n-stream input (fp32 here) and little else.
        layer_inputs = len(MOE_LAYERS) * S * B * N_STREAMS * H * 4
        assert saved_rec < 2 * layer_inputs < saved_ref, (saved_rec, layer_inputs, saved_ref)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize("mlp_chunks, replay", [(1, False), (3, True)], ids=["plain", "chunked_mlp_with_replay"])
def test_full_recompute_matches_no_recompute(tmp_path, mlp_chunks, replay):
    import torch.multiprocessing as mp

    # A process of its own: megatron's parallel state and the CPU stand-ins above are global.
    mp.spawn(_full_recompute_worker, args=(str(tmp_path / "init"), mlp_chunks, replay), nprocs=1)


def _glm_provider():
    from skyrl.backends.skyrl_train.patches.megatron.glm5_next.provider import (
        Glm5NextModelProvider,
    )

    return Glm5NextModelProvider.__new__(Glm5NextModelProvider)


UNCHANGED = ("full", ["core_attn", "mhc"], "uniform", 1)


@pytest.mark.parametrize(
    "make_provider, mhc, granularity, expected",
    [
        (_glm_provider, True, "full", UNCHANGED),  # GLM-5.3-Flash keeps full recompute
        # Other mHC models (DeepSeek-V4 / V4.1) get selective recompute of the other modules.
        (types.SimpleNamespace, True, "full", ("selective", ["core_attn"], None, None)),
        (types.SimpleNamespace, False, "full", UNCHANGED),
        (types.SimpleNamespace, True, "selective", ("selective",) + UNCHANGED[1:]),
    ],
)
def test_worker_keeps_full_recompute_for_glm_only(make_provider, mhc, granularity, expected):
    from skyrl.backends.skyrl_train.workers.megatron.megatron_worker import (
        downgrade_full_recompute_for_mhc,
    )

    provider = make_provider()
    provider.enable_mhc_connections = mhc
    provider.recompute_granularity = granularity
    provider.recompute_modules = ["core_attn", "mhc"]
    provider.recompute_method = "uniform"
    provider.recompute_num_layers = 1

    downgrade_full_recompute_for_mhc(provider)

    assert (
        provider.recompute_granularity,
        provider.recompute_modules,
        provider.recompute_method,
        provider.recompute_num_layers,
    ) == expected
