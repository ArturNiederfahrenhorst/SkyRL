"""Fully sharded LoRA (``fully_sharded_loras=true``) for merged column-parallel layers with 3+ slices.

vLLM wraps a ``MergedColumnParallelLinear`` with three or more output slices (GLM-5.3-Flash's KDA
``in_proj_qkvbfg_a``: q, k, v, b, f_a, g_a) in ``MergedColumnParallelLinearVariableSliceWithLoRA``,
whose ``can_replace_layer`` is gated by ``_not_fully_sharded_can_replace``. The only fully sharded
merged class, ``MergedColumnParallelLinearWithShardedLoRA``, accepts exactly two packed modules. With
``fully_sharded_loras=true`` no class in ``vllm.lora.utils._all_lora_classes`` accepts the layer,
``from_layer`` returns it unwrapped, and ``LoRAModelManager._create_lora_modules`` raises::

    ValueError: LoRA target module language_model.model.layers.0.self_attn.in_proj_qkvbfg_a
    (_Glm5NextMergedColumnParallelLinear) matched the deployment configuration but could not be
    wrapped by any LoRA layer implementation.

This module adds the missing S-LoRA variant, ``MergedColumnParallelLinearVariableSliceWithShardedLoRA``,
the same way vLLM derives every other ``*WithShardedLoRA`` class from its unsharded parent: LoRA-A is
sliced along the rank dim (``slice_lora_a``), and ``apply`` runs vLLM's ``_mcp_apply`` (shrink with the
local rank slice, all-gather the rank dim, expand into the local output slices). Slices that the base
layer replicates across TP ranks (``replicated_shard_ids``, KDA's f_a/g_a) keep their whole LoRA-B
through the inherited ``output_ids``; their rank vector is complete after the all-gather, so every rank
adds the same full delta, as the base layer computes the same full output.

Applied from ``new_inference_worker_wrap`` so it lands in every worker before the LoRA manager wraps the
model. vLLM 0.33 and vLLM main (2026-12-08) both lack the class.

TODO: remove once vLLM ships a fully sharded variable-slice merged-column LoRA layer.
"""

import logging

logger = logging.getLogger(__name__)

_PATCHED = False

_CLASS_NAME = "MergedColumnParallelLinearVariableSliceWithShardedLoRA"


def _build_sharded_variable_slice_class() -> type:
    import torch
    from vllm.lora.layers.column_parallel_linear import (
        MergedColumnParallelLinearVariableSliceWithLoRA,
        _mcp_apply,
    )
    from vllm.lora.layers.utils import _fully_sharded_can_replace

    class MergedColumnParallelLinearVariableSliceWithShardedLoRA(MergedColumnParallelLinearVariableSliceWithLoRA):
        """Differs from MergedColumnParallelLinearVariableSliceWithLoRA by slicing the LoRA A's also.

        Based on S-LoRA, slicing happens along the rank dim.
        """

        def slice_lora_a(self, lora_a: list[torch.Tensor | None]) -> list[torch.Tensor | None]:
            shard_size = self.lora_a_stacked[0].shape[2]
            start_idx = self.tp_rank * shard_size
            return [
                lora_a_i[start_idx : start_idx + shard_size, :] if lora_a_i is not None else None for lora_a_i in lora_a
            ]

        def apply(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            # At TP 1 there is nothing to shard; the unsharded path keeps a subclass's custom forward.
            if self.tp_size == 1:
                return super().apply(x, bias)
            return _mcp_apply(x, bias, self)

        @classmethod
        @_fully_sharded_can_replace
        def can_replace_layer(
            cls,
            source_layer,
            lora_config,
            packed_modules_list: list,
            model_config=None,
            decorate: bool = True,
        ) -> bool:
            # specifying kwargs so they can be easily accessed in decorator
            return super().can_replace_layer(
                source_layer=source_layer,
                lora_config=lora_config,
                packed_modules_list=packed_modules_list,
                model_config=model_config,
                decorate=False,
            )

    return MergedColumnParallelLinearVariableSliceWithShardedLoRA


def apply_variable_slice_sharded_lora_patch() -> None:
    """Register the fully sharded variable-slice LoRA class with vLLM, once per process."""
    global _PATCHED
    if _PATCHED:
        return
    try:
        import vllm.lora.utils as lora_utils
    except (ModuleNotFoundError, ImportError) as e:
        logger.info(f"Skipping fully sharded variable-slice LoRA patch: {e}")
        return
    if any(cls.__name__ == _CLASS_NAME for cls in lora_utils._all_lora_classes):
        _PATCHED = True
        return
    # `from_layer` reads the module global on every call, so rebinding it reaches every caller.
    lora_utils._all_lora_classes = (*lora_utils._all_lora_classes, _build_sharded_variable_slice_class())
    _PATCHED = True
    logger.info(f"Registered vLLM {_CLASS_NAME}: fully_sharded_loras now wraps merged layers with 3+ slices")
