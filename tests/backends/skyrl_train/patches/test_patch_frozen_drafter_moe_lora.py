"""A MoE layer without a LoRA context (an MTP drafter's) runs the base MoE; a LoRA-wrapped layer keeps vLLM's path."""

import sys
import types

import pytest

from skyrl.backends.skyrl_train.patches.vllm import patch_frozen_drafter_moe_lora as patch


class _FakeKernel:
    """Stand-in for vLLM 0.33's _TrtLlmLoRAExpertsBase: same apply signature, records which path ran."""

    def __init__(self, lora_context):
        self._lora_context = lora_context
        self.calls = []

    def invoke_routed_moe(self, **kwargs):
        self.calls.append(("base", kwargs))

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
              expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta,
              apply_router_weight_on_input):
        assert self._lora_context is not None, "LoRA context must be set"
        self.calls.append(("lora", None))


@pytest.fixture
def patched(monkeypatch):
    module = types.ModuleType("vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe")
    module._TrtLlmLoRAExpertsBase = _FakeKernel
    for name in ["vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.fused_moe",
                 "vllm.model_executor.layers.fused_moe.experts"]:
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    sys.modules["vllm.model_executor.layers.fused_moe.experts"].trtllm_lora_moe = module
    original = _FakeKernel.apply
    monkeypatch.setattr(patch, "_PATCHED", False)
    patch.apply_frozen_drafter_moe_lora_patch()
    yield
    _FakeKernel.apply = original


ARGS = dict(output="out", hidden_states="h", w1="w1", w2="w2", topk_weights="tw", topk_ids="ti", activation="silu",
            global_num_experts=288, expert_map=None, a1q_scale=None, a2_scale=None, workspace13=None, workspace2=None,
            expert_tokens_meta=None, apply_router_weight_on_input=False)


@pytest.mark.parametrize("context, path", [(None, "base"), (object(), "lora")])
def test_a_layer_without_a_lora_context_runs_the_base_moe(patched, context, path) -> None:
    kernel = _FakeKernel(context)
    kernel.apply(**ARGS)
    assert [c[0] for c in kernel.calls] == [path]
    if path == "base":
        sent = kernel.calls[0][1]
        assert sent["gemm1_lora_delta"] is None and sent["topk_ids_and_weights"] == ("ti", "tw")
        assert sent["output"] == "out" and sent["hidden_states"] == "h" and sent["global_num_experts"] == 288
