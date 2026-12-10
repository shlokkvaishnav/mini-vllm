"""
KV-cache memory utilization: paged blocks against contiguous pre-allocation.

CPU only, no model, no GPU. It drives the real `BlockManager` with a seeded
synthetic workload and counts token slots. This measures the bookkeeping
design (internal fragmentation). It does NOT measure speed or real GPU memory.

Workload: sequence lengths (prompt + output tokens) are drawn from a lognormal
distribution, clipped to [8, max_model_len]. The distribution is an assumption
of this script, not a measurement of real traffic. Change --sigma to see how the
result depends on it.

Contiguous baseline: each sequence reserves `max_model_len` slots up front
(the naive scheme that paging replaces). This is computed analytically.

Usage:
    python benchmarks/kv_memory_utilization.py --num-seqs 256 --block-size 16
"""
from __future__ import annotations

import argparse
import random

from mini_vllm.engine.sequence import SamplingParams, Sequence
from mini_vllm.kv_cache.block_manager import BlockManager


def run(num_seqs: int, block_size: int, max_model_len: int, median: int, sigma: float, seed: int) -> dict:
    rng = random.Random(seed)
    lengths = [
        max(8, min(max_model_len, int(rng.lognormvariate(mu=__import__("math").log(median), sigma=sigma))))
        for _ in range(num_seqs)
    ]
    needed_blocks = sum(-(-n // block_size) for n in lengths)
    bm = BlockManager(num_blocks=needed_blocks + 1, block_size=block_size)

    seqs = []
    for n in lengths:
        # Allocate the prompt, then grow one token at a time with append_slot,
        # the same call the engine makes at each decode step.
        prompt = max(1, n // 2)
        s = Sequence(list(range(prompt)), SamplingParams(max_tokens=n - prompt))
        assert bm.can_allocate(s)
        bm.allocate(s)
        for t in range(n - prompt):
            s.output_token_ids.append(t)
            bm.append_slot(s)
        seqs.append(s)

    used_slots = sum(lengths)
    blocks_in_use = bm.num_blocks - bm.num_free_blocks
    paged_slots = blocks_in_use * block_size
    contiguous_slots = num_seqs * max_model_len
    for s in seqs:
        bm.free(s)
    assert bm.num_free_blocks == bm.num_blocks, "blocks leaked"
    return {
        "num_seqs": num_seqs,
        "mean_len": used_slots / num_seqs,
        "used_slots": used_slots,
        "paged_slots": paged_slots,
        "paged_utilization": used_slots / paged_slots,
        "contiguous_slots": contiguous_slots,
        "contiguous_utilization": used_slots / contiguous_slots,
        "memory_ratio_contiguous_over_paged": contiguous_slots / paged_slots,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--num-seqs", type=int, default=256)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--median", type=int, default=200)
    p.add_argument("--sigma", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    r = run(a.num_seqs, a.block_size, a.max_model_len, a.median, a.sigma, a.seed)
    print("| metric | value |\n|---|---|")
    for k, v in r.items():
        print(f"| {k} | {v:.4g} |" if isinstance(v, float) else f"| {k} | {v} |")


if __name__ == "__main__":
    main()
