"""Batch Megatron-Bridge's LoRA merge over the weights of one export task.

With ``merge_lora=true`` every HF export (weight sync, merged checkpoint) merges each LoRA
adapter into its base weight. Megatron-Bridge's ``MegatronPeftBridge._merge_lora_adapter_weights``
merges the HF weights of one conversion task one at a time through
``_merge_single_adapter_weight``: move ``A`` and ``B`` to the base's device as fp32, upcast the
whole base to fp32, add ``alpha / dim * (B @ A)``, cast back. A routed-expert task holds one
tensor per EP rank (two, gate and up, for a fused ``linear_fc1``), so a model with per-expert
adapters runs one such merge per expert matrix: GLM-5.3-Flash (288 experts, 42 MoE layers)
runs ~36k of them per sync, each a handful of kernels and fp32 allocations the size of the
weight.

This patch keeps upstream's choice of each weight's adapter slice (expert index, EP gather,
fused gate/up and QKV splits, canonical adapters) and changes only how the merges are
computed. While ``_merge_lora_adapter_weights`` runs, ``_merge_single_adapter_weight`` records
its operands and returns a placeholder; when it returns, :func:`batched_lora_merge` computes
the recorded merges together and the placeholders are replaced:

- A merge whose ``B`` is all zeros returns the base weight itself. That is every merge of a
  freshly initialised adapter (the first sync of a run) and of experts no token has been routed
  to yet.
- The other merges are grouped by shape, dtype, device and scale, and each group is computed
  as one ``bmm`` per chunk of at most ``_MAX_CHUNK_DELTA_BYTES`` of fp32 delta.

The arithmetic is upstream's, per element: ``B @ A`` in fp32, times ``alpha / dim``, plus the
base upcast to fp32, cast to the base dtype. The delta is computed in place in the chunk's
fp32 buffer and the base is added into it, so no fp32 copy of the base is made. Only the GEMM
kernel differs (``bmm`` instead of ``mm``); a zero-``B`` skip differs from upstream only in the
sign of zero (upstream turns a ``-0.0`` base element into ``+0.0``).

Merges this does not batch (anything but a 2-D base of shape ``(B.shape[0], A.shape[1])``, or
a call outside ``_merge_lora_adapter_weights``, e.g. the grouped-export path) run upstream's
``_merge_single_adapter_weight`` unchanged.
"""

from __future__ import annotations

import inspect
import threading
from collections import defaultdict
from typing import Dict, List, NamedTuple, Optional, Sequence

import torch
from loguru import logger

# Upper bound on one bmm's fp32 output. Upstream's merge of one GLM-5.3-Flash expert matrix
# (2048 x 4096) holds up to four 32 MiB fp32 temporaries at once, so a chunk of four such
# matrices keeps the merge's transient memory where upstream's was.
_MAX_CHUNK_DELTA_BYTES = 128 * 1024 * 1024

_MERGE_SINGLE_PARAMS = ["self", "base_weight", "alpha", "dim", "linear_in_weight", "linear_out_weight"]


class LoRAMergeOperands(NamedTuple):
    """One ``base + scale * (linear_out @ linear_in)`` merge."""

    base: torch.Tensor
    linear_in: torch.Tensor
    linear_out: torch.Tensor
    scale: float


def is_batchable(base: torch.Tensor, linear_in: torch.Tensor, linear_out: torch.Tensor) -> bool:
    """Whether a merge has the plain 2-D shapes :func:`batched_lora_merge` handles."""
    return (
        base.ndim == 2
        and linear_in.ndim == 2
        and linear_out.ndim == 2
        and base.is_floating_point()
        and linear_out.shape[1] == linear_in.shape[0]
        and tuple(base.shape) == (linear_out.shape[0], linear_in.shape[1])
    )


@torch.no_grad()
def batched_lora_merge(merges: Sequence[LoRAMergeOperands]) -> List[torch.Tensor]:
    """Return ``base + scale * (linear_out @ linear_in)`` for each merge, in input order.

    Matches Megatron-Bridge's ``_merge_single_adapter_weight`` element for element: the
    product and the sum are computed in fp32 and the result is cast to the base dtype. A merge
    whose ``linear_out`` is all zeros returns its base tensor unchanged (not a copy). Every
    merge must satisfy :func:`is_batchable`. Merged tensors are new tensors; bases are never
    written to.
    """
    out: List[Optional[torch.Tensor]] = [None] * len(merges)
    groups: Dict[tuple, List[int]] = defaultdict(list)
    for i, m in enumerate(merges):
        key = (
            tuple(m.base.shape),
            m.base.dtype,
            m.base.device,
            m.linear_in.shape[0],
            m.linear_in.dtype,
            m.linear_in.device,
            m.linear_out.dtype,
            m.linear_out.device,
            m.scale,
        )
        groups[key].append(i)

    for key, idxs in groups.items():
        shape, device, scale = key[0], key[2], key[-1]
        linear_out_all = torch.stack([merges[i].linear_out for i in idxs])
        nonzero = linear_out_all.reshape(len(idxs), -1).ne(0).any(dim=1).tolist()
        live = []
        for i, is_nonzero in zip(idxs, nonzero):
            if is_nonzero:
                live.append(i)
            else:
                out[i] = merges[i].base
        if not live:
            continue

        chunk = max(1, _MAX_CHUNK_DELTA_BYTES // max(1, shape[0] * shape[1] * 4))
        for start in range(0, len(live), chunk):
            sel = live[start : start + chunk]
            linear_out = torch.stack([merges[i].linear_out for i in sel]).to(device=device, dtype=torch.float32)
            linear_in = torch.stack([merges[i].linear_in for i in sel]).to(device=device, dtype=torch.float32)
            delta = torch.bmm(linear_out, linear_in)
            delta.mul_(scale)
            for j, i in enumerate(sel):
                base = merges[i].base
                out[i] = delta[j].add_(base).to(base.dtype)
            del delta, linear_out, linear_in
    return out  # type: ignore[return-value]


class _PendingMerge:
    """Placeholder ``_merge_single_adapter_weight`` returns while merges are deferred."""

    __slots__ = ("index",)

    def __init__(self, index: int) -> None:
        self.index = index

    def __repr__(self) -> str:
        return f"_PendingMerge({self.index})"


class _PendingMerges:
    def __init__(self) -> None:
        self.merges: List[LoRAMergeOperands] = []

    def add(self, merge: LoRAMergeOperands) -> _PendingMerge:
        self.merges.append(merge)
        return _PendingMerge(len(self.merges) - 1)

    def resolve(self, converted_weights_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if not self.merges:
            return converted_weights_dict
        merged = batched_lora_merge(self.merges)
        resolved = set()
        for name, value in converted_weights_dict.items():
            if isinstance(value, _PendingMerge):
                converted_weights_dict[name] = merged[value.index]
                resolved.add(value.index)
        if len(resolved) != len(self.merges):
            raise RuntimeError(
                "Megatron-Bridge's _merge_lora_adapter_weights did not store every "
                "_merge_single_adapter_weight result in the returned dict; the SkyRL batched LoRA merge "
                "patch (patch_batched_lora_merge.py) does not support this Megatron-Bridge version."
            )
        return converted_weights_dict


_state = threading.local()


def apply_batched_lora_merge_patch(cls: Optional[type] = None) -> None:
    """Defer ``_merge_single_adapter_weight`` inside ``_merge_lora_adapter_weights`` and batch it.

    ``cls`` defaults to Megatron-Bridge's ``MegatronPeftBridge``; tests pass a subclass.
    """
    if cls is None:
        from megatron.bridge.models.conversion.peft_bridge import MegatronPeftBridge

        cls = MegatronPeftBridge
    if cls.__dict__.get("_skyrl_batched_lora_merge_patch", False):
        return

    original_merge_lora = cls._merge_lora_adapter_weights
    original_merge_single = cls._merge_single_adapter_weight
    if list(inspect.signature(original_merge_single).parameters) != _MERGE_SINGLE_PARAMS:
        raise RuntimeError(
            "The SkyRL batched LoRA merge patch does not recognize "
            "MegatronPeftBridge._merge_single_adapter_weight's signature; update "
            "patch_batched_lora_merge.py for this Megatron-Bridge version."
        )
    if "_merge_single_adapter_weight(" not in inspect.getsource(original_merge_lora):
        logger.warning(
            "MegatronPeftBridge._merge_lora_adapter_weights no longer merges through "
            "_merge_single_adapter_weight; skipping the SkyRL batched LoRA merge patch. If Megatron-Bridge "
            "now batches the merge, delete patch_batched_lora_merge.py (see patches/megatron/README.md)."
        )
        return

    def _merge_single_adapter_weight(self, base_weight, alpha, dim, linear_in_weight, linear_out_weight):
        pending = getattr(_state, "pending", None)
        if pending is None or not is_batchable(base_weight, linear_in_weight, linear_out_weight):
            return original_merge_single(self, base_weight, alpha, dim, linear_in_weight, linear_out_weight)
        # Same scale expression as LoRAMerge.merge.
        return pending.add(LoRAMergeOperands(base_weight, linear_in_weight, linear_out_weight, alpha / dim))

    def _merge_lora_adapter_weights(self, megatron_model, converted_weights_dict, adapter_weights):
        outer = getattr(_state, "pending", None)
        pending = _state.pending = _PendingMerges()
        try:
            result = original_merge_lora(self, megatron_model, converted_weights_dict, adapter_weights)
        finally:
            _state.pending = outer
        return pending.resolve(result)

    cls._merge_single_adapter_weight = _merge_single_adapter_weight
    cls._merge_lora_adapter_weights = _merge_lora_adapter_weights
    cls._skyrl_batched_lora_merge_originals = (original_merge_lora, original_merge_single)
    cls._skyrl_batched_lora_merge_patch = True
