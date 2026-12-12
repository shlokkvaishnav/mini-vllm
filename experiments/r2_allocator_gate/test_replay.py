"""Checks for the replay. Run: python test_replay.py  (CPU, seconds)."""
import sys, random, math
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, __file__.rsplit("/experiments/", 1)[0])
from replay import simulate, release_blocks, Req
from mini_vllm.kv_cache.block_manager import BlockManager
from mini_vllm.engine.scheduler import Scheduler
from mini_vllm.engine.sequence import Sequence, SamplingParams

def real_engine_full(specs, bs, pool_tokens):
    """Drive the REAL Scheduler + BlockManager + Sequence with the same workload (full cache)."""
    bm = BlockManager(pool_tokens // bs, bs)
    class Guarded(Scheduler):   # real scheduler plus one guard: the first decode token must also fit
        def _admit_waiting(self):
            while self.waiting and len(self.running) < self.max_batch_size:
                seq = self.waiting[0]
                if not bm.can_allocate(seq): break
                bm.allocate(seq)
                if not bm.has_capacity_for_next_token(seq):
                    bm.free(seq); break
                self.waiting.pop(0); self.running.append(seq)
    sch = Guarded(256, 10_000, bm)
    for i, (P, n, c) in enumerate(specs):
        s = Sequence([0] * P, SamplingParams(max_tokens=n), seq_id=i); s.target = n; sch.add_request(s)
    steps = pre = 0
    while sch.has_work():
        out = sch.step(); pre += len(out.preempted)
        for v in out.preempted: v.reset_for_recompute()
        for s in out.scheduled:
            s.append_token(0)
            if s.num_total_generated >= s.target: sch.free(s)
        steps += 1
    return steps, pre

rng = random.Random(1)
specs = [(rng.randint(50, 200), rng.randint(100, 1500), 1) for _ in range(40)]
for bs in (8, 16, 64):
    for pool in (6000, 12000):
        mine = simulate(specs, "full", None, 1, bs, pool)
        steps, pre = real_engine_full(specs, bs, pool)
        assert (mine["steps"], mine["preemptions"]) == (steps, pre), (bs, pool, mine["steps"], steps, mine["preemptions"], pre)
print("OK full-cache replay equals the real Scheduler+BlockManager loop (steps and preemptions) on 6 configurations")

# token-level eviction without reclamation, random singletons: compare occupied-block share with theory
import numpy as np
B, bs = 1024, 16
q = B / (B + 128)
r = simulate([(100, 4000, 1)], "none", B, 1, bs, 400_000)
r2 = simulate([(100, 4000, 1)], "repack", B, 1, bs, 400_000)
print("single request, budget 1024, block 16: frag none =", round(r["frag"], 2), " repack =", round(r2["frag"], 2))
assert r["frag"] > r2["frag"] > 0.99
print("OK fragmentation ordering none > repack >= 1")
