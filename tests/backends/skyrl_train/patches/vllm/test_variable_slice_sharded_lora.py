"""CPU tests for ``patch_variable_slice_sharded_lora``.

Base layers are built without ``__init__`` (which needs a TP group), then wrapped by vLLM's own
``from_layer``. The sharded forward runs vLLM's ``_mcp_apply`` against a reference punica wrapper and
an all-gather that concatenates every simulated rank's shrink output.
"""

import types

import pytest
import torch

TP = 4
RANK = 16
HIDDEN = 12
# GLM-5.3-Flash's in_proj_qkvbfg_a packing: q, k, v, b, then f_a and g_a, replicated across TP ranks.
KDA_PACKED = ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"]
KDA_REPLICATED = (4, 5)


@pytest.mark.vllm
class TestVariableSliceShardedLoRA:
    @pytest.fixture(autouse=True)
    def patched(self, monkeypatch):
        pytest.importorskip("vllm")
        import vllm.lora.utils as lora_utils
        from vllm.lora.layers.column_parallel_linear import (
            MergedColumnParallelLinearWithLoRA,
        )

        from skyrl.backends.skyrl_train.patches.vllm import (
            patch_glm5next_lora_packing,
            patch_variable_slice_sharded_lora,
        )

        # Restored by monkeypatch after the test, together with what the patches install.
        monkeypatch.setattr(lora_utils, "_all_lora_classes", lora_utils._all_lora_classes)
        monkeypatch.setattr(MergedColumnParallelLinearWithLoRA, "__init__", MergedColumnParallelLinearWithLoRA.__init__)
        monkeypatch.setattr(patch_variable_slice_sharded_lora, "_PATCHED", False)
        # Production applies both: the GLM patch makes LoRA-B honor replicated_shard_ids.
        patch_glm5next_lora_packing._patch_replicated_shard_ids()
        self.lora_utils = lora_utils
        self.patch = patch_variable_slice_sharded_lora
        self.monkeypatch = monkeypatch

    def _lora_config(self, fully_sharded):
        from vllm.config.lora import LoRAConfig

        return LoRAConfig(max_lora_rank=RANK, max_loras=1, fully_sharded_loras=fully_sharded, lora_dtype=torch.float32)

    def _base_layer(self, kind, tp_rank=0, tp_size=TP):
        """A ``MergedColumnParallelLinear`` (sub)class instance with the attributes LoRA wrapping reads."""
        from vllm.model_executor.layers.linear import MergedColumnParallelLinear
        from vllm.models.glm5next.common.kda import _Glm5NextMergedColumnParallelLinear

        if kind == "kda":
            cls, replicated = _Glm5NextMergedColumnParallelLinear, KDA_REPLICATED
            # The real __init__ multiplies replicated entries by tp_size before MergedColumnParallelLinear sees them.
            output_sizes = [4 * tp_size] * 3 + [tp_size] + [8 * tp_size] * 2
        else:
            cls, replicated = MergedColumnParallelLinear, ()
            output_sizes = [4 * tp_size] * 2
        layer = cls.__new__(cls)
        torch.nn.Module.__init__(layer)
        layer.input_size = HIDDEN
        layer.tp_rank, layer.tp_size = tp_rank, tp_size
        layer.output_sizes = output_sizes
        layer.output_size_per_partition = sum(output_sizes) // tp_size
        layer.replicated_shard_ids = set(replicated)
        layer.weight = torch.nn.Parameter(torch.randn(layer.output_size_per_partition, HIDDEN))
        layer.bias, layer.skip_bias_add, layer.return_bias, layer.gather_output = None, False, False, False
        layer.quant_method = types.SimpleNamespace(apply=lambda base, x, bias=None: x @ base.weight.T)
        return layer

    def _wrap(self, layer, packed, fully_sharded):
        return self.lora_utils.from_layer(layer, 1, self._lora_config(fully_sharded), packed)

    def test_unpatched_vllm_cannot_wrap_kda_projection_fully_sharded(self):
        """The bug this patch fixes; once this fails, the pinned vLLM wraps the layer itself."""
        layer = self._base_layer("kda")
        assert self._wrap(layer, KDA_PACKED, fully_sharded=True) is layer

    @pytest.mark.parametrize(
        "kind,packed,fully_sharded,expected",
        [
            ("kda", KDA_PACKED, True, "MergedColumnParallelLinearVariableSliceWithShardedLoRA"),
            ("kda", KDA_PACKED, False, "MergedColumnParallelLinearVariableSliceWithLoRA"),
            ("gate_up", ["gate_proj", "up_proj"], True, "MergedColumnParallelLinearWithShardedLoRA"),
            ("gate_up", ["gate_proj", "up_proj"], False, "MergedColumnParallelLinearWithLoRA"),
        ],
    )
    def test_from_layer_picks(self, kind, packed, fully_sharded, expected):
        self.patch.apply_variable_slice_sharded_lora_patch()
        assert type(self._wrap(self._base_layer(kind), packed, fully_sharded)).__name__ == expected

    def test_apply_patch_is_idempotent(self):
        self.patch.apply_variable_slice_sharded_lora_patch()
        classes = self.lora_utils._all_lora_classes
        self.monkeypatch.setattr(self.patch, "_PATCHED", False)
        self.patch.apply_variable_slice_sharded_lora_patch()
        assert self.lora_utils._all_lora_classes == classes

    def test_sharded_forward_matches_dense_adapter(self):
        """Every rank adds x @ A.T @ B.T to its own output slices; f_a/g_a get the whole replicated delta."""
        import vllm.lora.layers.column_parallel_linear as cpl

        self.patch.apply_variable_slice_sharded_lora_patch()
        torch.manual_seed(0)
        layers = [self._wrap(self._base_layer("kda", tp_rank=r), KDA_PACKED, True) for r in range(TP)]
        # The adapter as stored: each sharded slice's LoRA-B covers all ranks, replicated ones one copy.
        full_sizes = [size // TP if i in KDA_REPLICATED else size for i, size in enumerate(layers[0].output_sizes)]
        lora_a = [torch.randn(RANK, HIDDEN) for _ in KDA_PACKED]
        lora_b = [torch.randn(size, RANK) for size in full_sizes]
        for layer in layers:
            layer.set_lora(0, lora_a, lora_b)

        def shrink(layer, x):
            return torch.stack([x @ a[0, 0].T for a in layer.lora_a_stacked])

        class ReferencePunica:
            def add_shrink(self, y, x, lora_a_stacked, scale):
                y += scale * torch.stack([x @ a[0, 0].T for a in lora_a_stacked])
                return y

            def add_expand(self, y, x, lora_b_stacked, output_slices, offset_start, add_input):
                offset = offset_start
                for x_i, b, size in zip(x, lora_b_stacked, output_slices):
                    y[:, offset : offset + size] += x_i @ b[0, 0].T
                    offset += size
                return y

        x = torch.randn(5, HIDDEN)
        for rank, layer in enumerate(layers):
            layer.punica_wrapper = ReferencePunica()
            gathered = [None] * TP

            def all_gather(buffers, dim=-1, rank=rank):
                assert torch.allclose(buffers, shrink(layers[rank], x))
                parts = [buffers if r == rank else shrink(layers[r], x) for r in range(TP)]
                gathered[rank] = torch.cat(parts, dim=dim)
                return gathered[rank]

            self.monkeypatch.setattr(cpl, "tensor_model_parallel_all_gather", all_gather)
            out = layer.apply(x)

            expected = []
            for i, (a, b) in enumerate(zip(lora_a, lora_b)):
                rows = (
                    slice(None)
                    if i in KDA_REPLICATED
                    else slice(rank * b.shape[0] // TP, (rank + 1) * b.shape[0] // TP)
                )
                expected.append(x @ a.T @ b[rows].T)
            assert gathered[rank] is not None, "the fully sharded path must all-gather the rank dim"
            torch.testing.assert_close(out, x @ layer.base_layer.weight.T + torch.cat(expected, dim=-1))
