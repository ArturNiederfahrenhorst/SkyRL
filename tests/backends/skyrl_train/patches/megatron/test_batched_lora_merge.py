"""CPU tests for ``patch_batched_lora_merge``: the batched merge equals Megatron-Bridge's per-weight merge.

Tolerance: the batched merge runs upstream's arithmetic per element (fp32 product, fp32 sum,
cast to the base dtype) and only swaps ``mm`` for ``bmm``. A different GEMM kernel may sum the
``rank`` products in another order, which moves the fp32 delta by a few fp32 ulps and can flip
the final bf16 rounding of an element by one step. So results must agree to one rounding step
of the base dtype and be bitwise identical on all but a vanishing fraction of elements (on the
CPUs we ran, they are bitwise identical).
"""

import types

import pytest
import torch

from skyrl.backends.skyrl_train.patches.megatron import (
    patch_batched_lora_merge as patch,
)
from skyrl.backends.skyrl_train.patches.megatron.patch_batched_lora_merge import (
    LoRAMergeOperands,
    apply_batched_lora_merge_patch,
    batched_lora_merge,
)

# Runs in the CPU megatron job (`-m megatron`); without the marker that job deselects it.
pytestmark = pytest.mark.megatron

HIDDEN, FFN, RANK = 64, 32, 4


def _upstream_merge(base, alpha, dim, linear_in, linear_out):
    """Megatron-Bridge's ``_merge_single_adapter_weight`` with ``LoRAMerge.merge`` at TP size 1."""
    linear_out = linear_out.to(device=base.device, dtype=torch.float32)
    linear_in = linear_in.to(device=base.device, dtype=torch.float32)
    lora_weight = (alpha / dim) * (linear_out @ linear_in)
    return (base.float() + lora_weight).to(base.dtype)


def _assert_matches_upstream(merged, reference):
    assert merged.dtype == reference.dtype and merged.shape == reference.shape
    one_step = torch.finfo(reference.dtype).eps
    torch.testing.assert_close(merged.float(), reference.float(), rtol=one_step, atol=1e-6)
    assert (merged != reference).float().mean().item() < 1e-3


def _rand(*shape, dtype=torch.bfloat16, scale=1.0):
    return (torch.randn(*shape) * scale).to(dtype)


def _merges(num, out_features, in_features, *, shared=False, dtype=torch.bfloat16, adapter_dtype=None, alpha=16):
    adapter_dtype = adapter_dtype or dtype
    shared_a = _rand(RANK, in_features, dtype=adapter_dtype)
    shared_b = _rand(out_features, RANK, dtype=adapter_dtype, scale=0.1)
    merges = []
    for _ in range(num):
        a = shared_a if shared else _rand(RANK, in_features, dtype=adapter_dtype)
        b = shared_b if shared else _rand(out_features, RANK, dtype=adapter_dtype, scale=0.1)
        merges.append(LoRAMergeOperands(_rand(out_features, in_features, dtype=dtype), a, b, alpha / RANK))
    return merges


@pytest.mark.parametrize("shared", [False, True], ids=["per_expert", "shared_adapter"])
@pytest.mark.parametrize(
    "dtype,adapter_dtype",
    [(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32), (torch.float32, torch.float32)],
)
def test_batched_merge_matches_upstream(shared, dtype, adapter_dtype):
    # One routed-expert task's weights: gate, up (FFN x HIDDEN) and down (HIDDEN x FFN) of 6 experts,
    # plus a merge with another scale (canonical adapters carry their own alpha / dim).
    merges = (
        _merges(12, FFN, HIDDEN, shared=shared, dtype=dtype, adapter_dtype=adapter_dtype)
        + _merges(6, HIDDEN, FFN, shared=shared, dtype=dtype, adapter_dtype=adapter_dtype)
        + _merges(2, FFN, HIDDEN, dtype=dtype, adapter_dtype=adapter_dtype, alpha=8)
    )
    merged = batched_lora_merge(merges)
    for m, out in zip(merges, merged):
        _assert_matches_upstream(out, _upstream_merge(m.base, m.scale * RANK, RANK, m.linear_in, m.linear_out))


def test_batched_merge_chunks(monkeypatch):
    merges = _merges(7, FFN, HIDDEN)
    reference = batched_lora_merge(merges)
    # Two experts' fp32 delta per bmm: chunks of 2, 2, 2, 1.
    monkeypatch.setattr(patch, "_MAX_CHUNK_DELTA_BYTES", 2 * FFN * HIDDEN * 4)
    for out, ref in zip(batched_lora_merge(merges), reference):
        assert torch.equal(out, ref)


def test_zero_b_returns_the_base():
    merges = _merges(6, FFN, HIDDEN)
    for i in (0, 3, 4):
        merges[i] = merges[i]._replace(linear_out=torch.zeros_like(merges[i].linear_out))
    merged = batched_lora_merge(merges)
    for i, (m, out) in enumerate(zip(merges, merged)):
        assert (out is m.base) == (i in (0, 3, 4))
        assert torch.equal(out, _upstream_merge(m.base, m.scale * RANK, RANK, m.linear_in, m.linear_out))

    all_zero = [m._replace(linear_out=torch.zeros_like(m.linear_out)) for m in merges]
    assert all(out is m.base for m, out in zip(all_zero, batched_lora_merge(all_zero)))


def test_bases_are_not_written():
    merges = _merges(4, FFN, HIDDEN)
    copies = [m.base.clone() for m in merges]
    batched_lora_merge(merges)
    assert all(torch.equal(m.base, c) for m, c in zip(merges, copies))


# --- The patch on a bridge -------------------------------------------------------------------


class _LoopBridge:
    """The shape of Megatron-Bridge's merge loop: one ``_merge_single_adapter_weight`` per HF weight."""

    def _merge_lora_adapter_weights(self, megatron_model, converted_weights_dict, adapter_weights):
        for hf_name, base in list(converted_weights_dict.items()):
            a, b, alpha, dim = adapter_weights[hf_name]
            converted_weights_dict[hf_name] = self._merge_single_adapter_weight(base, alpha, dim, a, b)
        return converted_weights_dict

    def _merge_single_adapter_weight(self, base_weight, alpha, dim, linear_in_weight, linear_out_weight):
        return _upstream_merge(base_weight, alpha, dim, linear_in_weight, linear_out_weight)


def test_patch_defers_and_batches(monkeypatch):
    class Bridge(_LoopBridge):
        pass

    apply_batched_lora_merge_patch(Bridge)
    batch_sizes = []
    batched = patch.batched_lora_merge
    monkeypatch.setattr(patch, "batched_lora_merge", lambda merges: batch_sizes.append(len(merges)) or batched(merges))

    weights = {f"experts.{i}.down_proj.weight": _rand(HIDDEN, FFN) for i in range(4)}
    adapters = {name: (_rand(RANK, FFN), _rand(HIDDEN, RANK), 16, RANK) for name in weights}
    # A 3-D base is not batched: upstream's merge runs on it directly.
    weights["experts.gate_up_proj"] = _rand(2, FFN, HIDDEN)
    adapters["experts.gate_up_proj"] = (_rand(RANK, HIDDEN), _rand(FFN, RANK), 16, RANK)

    out = Bridge()._merge_lora_adapter_weights(None, dict(weights), adapters)
    assert batch_sizes == [4]
    assert out.keys() == weights.keys()
    for name, base in weights.items():
        a, b, alpha, dim = adapters[name]
        _assert_matches_upstream(out[name], _upstream_merge(base, alpha, dim, a, b))

    # Outside _merge_lora_adapter_weights the merge is upstream's.
    a, b, alpha, dim = adapters["experts.0.down_proj.weight"]
    direct = Bridge()._merge_single_adapter_weight(weights["experts.0.down_proj.weight"], alpha, dim, a, b)
    assert isinstance(direct, torch.Tensor)
    assert batch_sizes == [4]


def test_patch_raises_when_a_result_is_not_stored():
    class Bridge(_LoopBridge):
        def _merge_lora_adapter_weights(self, megatron_model, converted_weights_dict, adapter_weights):
            for hf_name, base in list(converted_weights_dict.items()):
                a, b, alpha, dim = adapter_weights[hf_name]
                self._merge_single_adapter_weight(base, alpha, dim, a, b)
            return converted_weights_dict

    apply_batched_lora_merge_patch(Bridge)
    weights = {"w": _rand(FFN, HIDDEN)}
    with pytest.raises(RuntimeError, match="did not store every"):
        Bridge()._merge_lora_adapter_weights(None, weights, {"w": (_rand(RANK, HIDDEN), _rand(FFN, RANK), 16, RANK)})


def test_patch_rejects_an_unknown_signature():
    class Bridge(_LoopBridge):
        def _merge_single_adapter_weight(self, base_weight, alpha, dim, linear_in_weight, linear_out_weight, scale):
            raise AssertionError

    with pytest.raises(RuntimeError, match="signature"):
        apply_batched_lora_merge_patch(Bridge)


# --- Megatron-Bridge's own merge loop (needs the megatron extra) ----------------------------

NUM_EXPERTS, EP = 8, 2
LOCAL_EXPERTS = NUM_EXPERTS // EP


@pytest.fixture
def bridges(monkeypatch):
    """(upstream, patched) instances of Megatron-Bridge's ``MegatronPeftBridge``, EP=2, TP=2, no process groups."""
    peft_bridge = pytest.importorskip("megatron.bridge.models.conversion.peft_bridge")
    base_cls = peft_bridge.MegatronPeftBridge
    originals = base_cls.__dict__.get("_skyrl_batched_lora_merge_originals")

    class Upstream(base_cls):
        if originals is not None:  # MegatronPeftBridge is already patched in this process.
            _merge_lora_adapter_weights, _merge_single_adapter_weight = originals

    class Patched(Upstream):
        pass

    apply_batched_lora_merge_patch(Patched)
    assert Patched.__dict__["_skyrl_batched_lora_merge_patch"]
    monkeypatch.setattr(peft_bridge.parallel_state, "get_expert_model_parallel_world_size", lambda: EP)
    monkeypatch.setattr(peft_bridge.parallel_state, "get_tensor_model_parallel_world_size", lambda: 2)
    gathered = {}

    def gather(self, weight):
        return gathered[id(weight)]

    monkeypatch.setattr(Upstream, "_gather_expert_adapter_weight", gather)
    return peft_bridge, Upstream(), Patched(), gathered


def _adapter(peft_bridge, prefix, linear_in, linear_out, alpha=16, adapter_key=None):
    return peft_bridge.AdapterWeight(
        global_base_prefix=prefix,
        adapter_key=adapter_key,
        alpha=alpha,
        dim=linear_in.shape[-2],
        linear_in_weight=types.SimpleNamespace(weight=linear_in),
        linear_out_weight=types.SimpleNamespace(weight=linear_out),
    )


def _run_both(upstream, patched, converted, adapters):
    model = [types.SimpleNamespace(config=types.SimpleNamespace(num_moe_experts=NUM_EXPERTS))]
    expected = upstream._merge_lora_adapter_weights(model, dict(converted), adapters)
    merged = patched._merge_lora_adapter_weights(model, dict(converted), adapters)
    assert merged.keys() == expected.keys()
    for name in expected:
        assert not isinstance(merged[name], patch._PendingMerge)
        _assert_matches_upstream(merged[name], expected[name])
    return merged


def _ep_gathered(gathered, local, per_rank):
    """Register the EP all-gather result of ``local`` (this rank's tensor) as ``per_rank``."""
    gathered[id(local)] = per_rank
    return local


def _expert_names(projections, local_idx=1):
    experts = [local_idx + k * LOCAL_EXPERTS for k in range(EP)]
    return [f"model.layers.0.mlp.experts.{e}.{p}.weight" for e in experts for p in projections]


@pytest.mark.parametrize(
    "shared,zero_b",
    [(False, "none"), (False, "some"), (False, "all"), (True, "none"), (True, "all")],
    ids=["per_expert", "per_expert-some_zero_b", "per_expert-zero_b", "shared_adapter", "shared_adapter-zero_b"],
)
@pytest.mark.parametrize("fc", ["linear_fc1", "linear_fc2"])
def test_bridge_grouped_experts(bridges, fc, shared, zero_b):
    peft_bridge, upstream, patched, gathered = bridges
    projections = ["gate_proj", "up_proj"] if fc == "linear_fc1" else ["down_proj"]
    out_f, in_f = (2 * FFN, HIDDEN) if fc == "linear_fc1" else (HIDDEN, FFN)
    lead = () if shared else (LOCAL_EXPERTS,)
    per_rank_in = [_rand(*lead, RANK, in_f) for _ in range(EP)]
    per_rank_out = [_rand(*lead, out_f, RANK, scale=0.1) for _ in range(EP)]
    if shared:  # one adapter, replicated on every EP rank
        per_rank_in, per_rank_out = [per_rank_in[0]] * EP, [per_rank_out[0]] * EP
    if zero_b == "all":
        per_rank_out = [torch.zeros_like(t) for t in per_rank_out]
    elif zero_b == "some":  # global expert 5 (local expert 1 on EP rank 1) has not been routed to yet
        per_rank_out[1] = per_rank_out[1].clone()
        per_rank_out[1][1] = 0
    linear_in = _ep_gathered(gathered, per_rank_in[0], per_rank_in)
    linear_out = _ep_gathered(gathered, per_rank_out[0], per_rank_out)
    adapter = _adapter(peft_bridge, f"decoder.layers.0.mlp.experts.{fc}", linear_in, linear_out)
    converted = {name: _rand(out_f // len(projections), in_f) for name in _expert_names(projections)}

    merged = _run_both(upstream, patched, converted, [adapter])
    zero_experts = {"none": set(), "some": {5}, "all": set(range(NUM_EXPERTS))}[zero_b]
    for name in converted:
        assert (merged[name] is converted[name]) == (patched._infer_hf_expert_idx(name) in zero_experts)


def test_bridge_local_experts(bridges):
    peft_bridge, upstream, patched, _ = bridges
    adapter = _adapter(
        peft_bridge,
        "decoder.layers.0.mlp.experts.local_experts.1.linear_fc1",
        _rand(RANK, HIDDEN),
        _rand(2 * FFN, RANK, scale=0.1),
    )
    converted = {name: _rand(FFN, HIDDEN) for name in _expert_names(["gate_proj", "up_proj"])}
    _run_both(upstream, patched, converted, [adapter])


def test_bridge_dense_fused_fc1_tp_split(bridges):
    # TP=2: linear_out rows are [gate_0 | up_0 | gate_1 | up_1], split per TP shard.
    peft_bridge, upstream, patched, _ = bridges
    adapter = _adapter(peft_bridge, "decoder.layers.0.mlp.linear_fc1", _rand(RANK, HIDDEN), _rand(2 * FFN, RANK))
    converted = {f"model.layers.0.mlp.{p}.weight": _rand(FFN, HIDDEN) for p in ("gate_proj", "up_proj")}
    _run_both(upstream, patched, converted, [adapter])


def test_bridge_canonical_adapters(bridges):
    peft_bridge, upstream, patched, _ = bridges
    prefix = "decoder.layers.0.self_attention.linear_qkv"
    shapes = {"q_proj": (HIDDEN, HIDDEN), "k_proj": (FFN, HIDDEN), "v_proj": (FFN, HIDDEN)}
    adapters = [
        _adapter(
            peft_bridge, prefix, _rand(RANK, HIDDEN), _rand(out_f, RANK), alpha=alpha, adapter_key=f"adapter_{p[0]}"
        )
        for (p, (out_f, _)), alpha in zip(shapes.items(), (16, 8, 32))
    ]
    converted = {f"model.layers.0.self_attn.{p}.weight": _rand(*s) for p, s in shapes.items()}
    _run_both(upstream, patched, converted, adapters)
