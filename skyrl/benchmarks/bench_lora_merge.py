"""
Benchmark: Megatron-Bridge's per-weight LoRA merge vs SkyRL's batched merge.

Times the merges of one routed-expert export task, the unit ``_merge_lora_adapter_weights``
receives: with expert parallelism the task holds one tensor per EP rank, so ``--ep`` experts,
each with gate and up halves for ``linear_fc1`` and one ``down_proj`` for ``linear_fc2``.
Defaults are GLM-5.3-Flash's: hidden 4096, moe_intermediate 2048, LoRA rank 8 per expert
(rank 64 with ``normalize_moe_lora`` over top-8), EP 16, 288 experts, 42 MoE layers.

- ``upstream``: ``_merge_single_adapter_weight`` + ``LoRAMerge.merge`` at TP size 1, once per weight.
- ``batched``: ``patch_batched_lora_merge.batched_lora_merge`` over the task's weights.
- ``batched, B=0``: the same with a freshly initialised adapter (the first sync of a run).

Usage:
    uv run --isolated --extra megatron python skyrl/benchmarks/bench_lora_merge.py --device cuda
    # macOS (no megatron extra): CPU only
    uv run --isolated --extra skyrl-train --with torch python skyrl/benchmarks/bench_lora_merge.py
"""

import argparse
import time

import torch

from skyrl.backends.skyrl_train.patches.megatron.patch_batched_lora_merge import (
    LoRAMergeOperands,
    batched_lora_merge,
)


def upstream_merge(base, alpha, dim, linear_in, linear_out):
    """Megatron-Bridge's ``_merge_single_adapter_weight`` with ``LoRAMerge.merge`` at TP size 1."""
    linear_out = linear_out.to(device=base.device, dtype=torch.float32)
    linear_in = linear_in.to(device=base.device, dtype=torch.float32)
    lora_weight = (alpha / dim) * (linear_out @ linear_in)
    return (base.float() + lora_weight).to(base.dtype)


def make_task(fc, args, device, zero_b=False):
    """The merges of one ``linear_fc1`` (gate + up) or ``linear_fc2`` (down) task."""
    gen = torch.Generator(device="cpu").manual_seed(0)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(device=device, dtype=torch.bfloat16)

    merges = []
    for _ in range(args.ep):
        if fc == "linear_fc1":
            linear_in = rand(args.rank, args.hidden)
            linear_out = rand(2 * args.ffn, args.rank, scale=0.01)
            halves = linear_out.chunk(2, dim=0)  # gate, up share linear_in
            shapes = [((args.ffn, args.hidden), half) for half in halves]
        else:
            linear_in = rand(args.rank, args.ffn)
            shapes = [((args.hidden, args.ffn), rand(args.hidden, args.rank, scale=0.01))]
        for shape, out in shapes:
            out = torch.zeros_like(out) if zero_b else out
            merges.append(LoRAMergeOperands(rand(*shape, scale=0.02), linear_in, out, args.alpha / args.rank))
    return merges


def timed(fn, device, reps):
    fn()  # warmup
    times = []
    for _ in range(reps):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        out = fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)
        del out
    return min(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--ffn", type=int, default=2048, help="moe_intermediate_size")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--ep", type=int, default=16, help="expert-parallel size: experts per task")
    parser.add_argument("--experts", type=int, default=288)
    parser.add_argument("--layers", type=int, default=42, help="MoE layers")
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    device = torch.device(args.device)
    tasks_per_sync = args.layers * (args.experts // args.ep)  # per projection (fc1 and fc2 each)
    torch.set_grad_enabled(False)

    print(
        f"device={device} hidden={args.hidden} ffn={args.ffn} rank={args.rank} ep={args.ep} "
        f"threads={torch.get_num_threads()}; {tasks_per_sync} tasks per projection per sync"
    )
    print(
        f"{'task':<11} {'merges':>6} {'upstream ms':>12} {'batched ms':>11} {'speedup':>8} {'B=0 ms':>8} {'diff elems':>11}"
    )
    total = {"upstream": 0.0, "batched": 0.0, "zero": 0.0}
    for fc in ("linear_fc1", "linear_fc2"):
        merges = make_task(fc, args, device)
        zero = make_task(fc, args, device, zero_b=True)
        t_up = timed(
            lambda: [upstream_merge(m.base, args.alpha, args.rank, m.linear_in, m.linear_out) for m in merges],
            device,
            args.reps,
        )
        t_new = timed(lambda: batched_lora_merge(merges), device, args.reps)
        t_zero = timed(lambda: batched_lora_merge(zero), device, args.reps)
        ref = [upstream_merge(m.base, args.alpha, args.rank, m.linear_in, m.linear_out) for m in merges]
        diff = sum(int((a != b).sum()) for a, b in zip(batched_lora_merge(merges), ref))
        print(
            f"{fc:<11} {len(merges):>6} {t_up * 1e3:>12.1f} {t_new * 1e3:>11.1f} {t_up / t_new:>7.2f}x "
            f"{t_zero * 1e3:>8.2f} {diff:>11}"
        )
        total["upstream"] += t_up * tasks_per_sync
        total["batched"] += t_new * tasks_per_sync
        total["zero"] += t_zero * tasks_per_sync
    print(
        f"extrapolated merge time per sync (one rank): upstream {total['upstream']:.1f} s, "
        f"batched {total['batched']:.1f} s, batched with B=0 {total['zero']:.2f} s"
    )


if __name__ == "__main__":
    main()
