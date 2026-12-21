"""Runtime patch: let an MTP drafter's MoE layer run on a LoRA-enabled vLLM engine.

With ``enable_lora``, vLLM 0.33 serves every fused-MoE layer with the TRT-LLM LoRA MoE experts kernel, the MTP
drafter's included (GLM-5.3-Flash's MTP layer has its own MoE block). The drafter is never wrapped for LoRA, so its
kernel never gets a LoRA context, and ``_TrtLlmLoRAExpertsBase.apply`` asserts ``LoRA context must be set`` in the
drafter's first dummy run: MTP speculative decoding next to a LoRA adapter cannot start (GLM-5.3-Flash on vLLM 0.33.0,
2026-12-18).

This patch sends a layer without a LoRA context down the kernel's own base-model fast path, the one it already takes
when no token in the batch selects an adapter: the base weights with no LoRA delta. For a frozen drafter
(``generator.inference_engine.frozen_drafter``) that is exactly its math. Every MoE layer of the LoRA-wrapped target
model has a context, so its path is unchanged.

TODO: remove once vLLM serves a LoRA-less MoE layer on a LoRA-enabled engine.
"""

import functools
import inspect
import logging

logger = logging.getLogger(__name__)

_PATCHED = False


def apply_frozen_drafter_moe_lora_patch() -> None:
    """Patch ``_TrtLlmLoRAExpertsBase.apply`` to run the base MoE when the layer has no LoRA context."""
    global _PATCHED
    if _PATCHED:
        return
    try:
        from vllm.model_executor.layers.fused_moe.experts import trtllm_lora_moe
    except ImportError:
        return
    base = getattr(trtllm_lora_moe, "_TrtLlmLoRAExpertsBase", None)
    if base is None or not hasattr(base, "invoke_routed_moe"):
        logger.warning("frozen-drafter MoE-LoRA patch: vLLM's TRT-LLM LoRA MoE kernel changed; not patched")
        return
    original = base.apply
    signature = inspect.signature(original)

    @functools.wraps(original)
    def apply(self, *args, **kwargs):
        if getattr(self, "_lora_context", None) is not None:
            return original(self, *args, **kwargs)
        call = signature.bind(self, *args, **kwargs).arguments
        self.invoke_routed_moe(
            hidden_states=call["hidden_states"],
            w1=call["w1"],
            w2=call["w2"],
            topk_ids_and_weights=(call["topk_ids"], call["topk_weights"]),
            gemm1_lora_delta=None,
            global_num_experts=call["global_num_experts"],
            a1q_scale=call["a1q_scale"],
            output=call["output"],
        )

    base.apply = apply
    _PATCHED = True
