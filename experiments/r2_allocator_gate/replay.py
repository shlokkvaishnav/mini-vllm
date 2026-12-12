"""R2 feasibility gate: does physical capacity depend on the allocator configuration?

CPU-only bookkeeping replay. Uses Mini-vLLM's real BlockManager (allocate, free,
can_allocate, has_capacity_for_next_token) and the scheduler rules of
mini_vllm/engine/scheduler.py (LIFO preemption, FCFS head-of-line admission).
No model runs. No GPU. The engine source is not modified.

What is measured : allocator behaviour for given request lengths and an ASSUMED token-liveness model.
What is NOT      : model quality, attention speed, compaction cost in time, open-loop behaviour.
Every output is labelled S (simulated). See README.md.
"""
import sys, json, random, math
import numpy as np
sys.path.insert(0, __file__.rsplit("/experiments/", 1)[0])
from mini_vllm.kv_cache.block_manager import BlockManager

BUF, WIN = 128, 8      # R-KV buffer and protected recent window (from the R-KV run summaries)

def release_blocks(bm, seq, ids):
    """Return some of seq's blocks to the pool. BlockManager has no such method (it only frees a whole
    sequence), so this helper touches its private free list. This gap is itself a finding."""
    for b in ids:
        blk = bm._id_to_block[b]
        blk.ref_count = 0
        bm._free_blocks.append(blk)
    drop = set(ids)
    seq.block_table[:] = [b for b in seq.block_table if b not in drop]

class Req:
    """Sequence-like object. `length` = slots the allocator must cover (what BlockManager reads)."""
    def __init__(self, rid, P, n, correct, mode, budget, m, bs, rng):
        self.rid, self.P, self.n, self.correct = rid, P, n, correct
        self.mode, self.budget, self.m, self.bs, self.rng = mode, budget, m, bs, rng
        self.g = 0                  # generated tokens so far (kept across preemption)
        self.block_table = []
        self.tail_written = 0       # slots written in the last block (holes included)
        self.live = 0               # live (non-evicted) tokens
        self.live_blk = None        # block id of each live token (mode "none" only)
        self.pending = P            # tokens to place on (re)admission
        self.wasted = 0
    @property
    def length(self):
        if not self.block_table:
            return self.pending
        return (len(self.block_table) - 1) * self.bs + self.tail_written

    # ---- called right after BlockManager.allocate(): lay out the tokens just prefetched
    def on_alloc(self):
        # fresh contiguous placement of min(pending, cap) live tokens
        n = self.pending
        if self.mode != "full":
            n = min(n, self.budget + BUF - 1) if n >= self.budget + BUF else n
        k = len(self.block_table)
        self.live = n
        self.tail_written = n - (k - 1) * self.bs if k else 0
        if self.mode == "none":
            self.live_blk = np.empty(self.budget + BUF + WIN + 2, dtype=np.int64)
            for i in range(n):
                self.live_blk[i] = self.block_table[i // self.bs]
        self.pending = 0

    def on_preempt(self, mode, budget):
        self.pending = self.P + self.g
        if mode != "full":
            self.pending = min(self.pending, budget + BUF - 1) if self.pending >= budget + BUF else self.pending

    def add_token(self, bm):
        """One decoded token. Scheduler already reserved a block if the tail was full."""
        if self.tail_written == self.bs:        # reserved block is the new tail
            self.tail_written = 0
        self.tail_written += 1
        self.live += 1
        self.g += 1
        if self.mode == "none":
            self.live_blk[self.live - 1] = self.block_table[-1]
        if self.mode != "full" and self.live >= self.budget + BUF:
            self.compact(bm)

    def compact(self, bm):
        bs, B = self.bs, self.budget
        if self.mode == "none":                 # token-level eviction, no reclamation
            old = self.live_blk[: self.live]
            n_evict = self.live - B
            region = self.live - WIN            # last WIN tokens are protected
            m = max(1, self.m)
            nseg = region // m
            take = min(nseg, math.ceil(n_evict / m))
            segs = self.rng.sample(range(nseg), take)
            mask = np.ones(self.live, dtype=bool)
            left = n_evict
            for s in segs:
                a = s * m; b = min(a + m, a + left)
                mask[a:b] = False; left -= (b - a)
                if left <= 0: break
            if left > 0:                        # remainder from the oldest live tokens
                idx = np.nonzero(mask[:region])[0][:left]; mask[idx] = False
            new = old[mask]
            self.live_blk[: len(new)] = new
            self.live = len(new)
            keep = set(np.unique(new).tolist())
            free = [b for b in self.block_table if b not in keep]
            release_blocks(bm, self, free)
        elif self.mode == "repack":             # token-level eviction + compaction into fewer blocks
            self.live = B
            k = math.ceil(self.live / bs)
            extra = self.block_table[k:]
            release_blocks(bm, self, extra)
            self.tail_written = self.live - (k - 1) * bs
            self.copied = getattr(self, "copied", 0) + self.live
        elif self.mode == "block":              # eviction granularity = whole blocks
            k_drop = math.ceil((self.live - B) / bs)
            k_drop = min(k_drop, len(self.block_table) - 1)
            drop = self.block_table[:k_drop]    # which blocks does not matter for occupancy
            release_blocks(bm, self, drop)
            self.live -= k_drop * bs

def simulate(reqs_spec, mode, budget, m, bs, pool_tokens, max_batch=256, seed=0, req_factory=None):
    rng = random.Random(seed)
    nb = pool_tokens // bs
    bm = BlockManager(nb, bs)
    if req_factory is None:
        waiting = [Req(i, P, n, c, mode, budget, m, bs, rng) for i, (P, n, c) in enumerate(reqs_spec)]
    else:                                   # G1: requests whose block demand comes from a measured trace
        waiting = [req_factory(i, spec, bs) for i, spec in enumerate(reqs_spec)]
    running, done = [], []
    step = pre = recomputed = 0
    conc_sum = conc_steps = 0
    sat_correct = 0
    alloc_slots = live_sum = 0
    peak_blocks = 0
    while waiting or running:
        # 1. preemption: LIFO, same rule as Scheduler._preempt_if_needed
        i = len(running) - 1
        while i >= 0:
            r = running[i]
            if not bm.has_capacity_for_next_token(r):
                running.pop(i); bm.free(r)
                r.on_preempt(mode, budget)
                recomputed += r.P + r.g
                waiting.insert(0, r); pre += 1
            i -= 1
        # 2. admission: FCFS, head-of-line blocking, same as Scheduler._admit_waiting
        while waiting and len(running) < max_batch:
            r = waiting[0]
            if not bm.can_allocate(r): break
            pend = r.pending
            bm.allocate(r); r.on_alloc()
            if not bm.has_capacity_for_next_token(r):   # first decode token needs a block too
                bm.free(r); r.pending = pend; break
            waiting.pop(0); running.append(r)
        if not running:
            raise RuntimeError("deadlock: a request does not fit in an empty pool")
        # 3. every running request decodes one token
        if waiting:
            conc_sum += len(running); conc_steps += 1
        sat = bool(waiting)
        for r in list(running):
            r.add_token(bm)
            alloc_slots += len(r.block_table) * bs; live_sum += r.live
            if r.g >= r.n:
                running.remove(r); bm.free(r); done.append(r)
                if sat: sat_correct += r.correct
        peak_blocks = max(peak_blocks, nb - bm.num_free_blocks)
        step += 1
    correct = sum(r.correct for r in done)
    return dict(mode=mode, budget=budget, m=m, bs=bs, steps=step, preemptions=pre, recomputed=recomputed,
                mean_conc_saturated=(conc_sum / conc_steps) if conc_steps else float(len(done)),
                frag=alloc_slots / max(live_sum, 1), peak_blocks=peak_blocks, nb=nb,
                correct=int(correct), correct_per_kstep=1000 * correct / step,
                sat_steps=conc_steps, correct_per_kstep_sat=(1000 * sat_correct / conc_steps) if conc_steps else None)
