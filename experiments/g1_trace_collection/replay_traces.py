"""G1: block demand of a request from a MEASURED retention trace, under several allocation assumptions,
and the glue that feeds it to Mini-vLLM's real BlockManager through the R2 replay loop.

Evidence labels. M = measured (the trace and the model outputs come from a real run).
S = simulated (the allocator replay; no real engine allocated these blocks). A = assumed.
Allocation assumptions (A) for a trace that has one kept-set per (layer, KV head):
  shared : one block table for the sequence, as in vLLM. A slot can be freed only when NO layer and NO head
           still needs that position. Live set = union of all kept sets.
  head   : one block table per (layer, head), as in KV-Compress. Demand = mean over (layer, head) of blocks.
Reclamation (A):
  mask   : eviction only masks tokens. No block is returned until the request ends.
  empty  : a block is returned when every slot in it is dead. Slots are not reused.
  repack : live tokens are copied together, so blocks = ceil(live / block size).
"""
import os, sys, glob, json, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "r2_allocator_gate"))
from replay import release_blocks

RECLAIM = ("mask", "empty", "repack")


def load_traces(trace_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(trace_dir, "req*.npz"))):
        z = np.load(f)
        idx = int(os.path.basename(f)[3:6])
        kp = z["kept"].astype(np.int64)
        live = (kp >= 0).sum(-1).mean(axis=(1, 2)) if kp.ndim == 4 and kp.shape[0] else np.zeros(0)     # live tokens per head at each event (left-padding slots excluded)
        out[idx] = dict(P=int(z["prompt_len"]), n=int(z["n_gen"]), stopped=bool(z["stopped"]), pad=int(z["pad_len"]), live=live,
                        totals=z["event_total_len"].astype(np.int64), kept=z["kept"].astype(np.int64),
                        budget=int(z["budget"]), method=str(z["method"]))
    return out


def _seg_counts(pos, T, jmax, B, reclaim):
    """Blocks held for j = 0..jmax new tokens after an event. pos = sorted unique live positions (< T)."""
    j = np.arange(jmax + 1)
    K = len(pos)
    if reclaim == "repack":
        return -(-(K + j) // B)
    blocks = np.unique(pos // B)
    nb = len(blocks)
    a0 = T
    new = (a0 + j - 1) // B - a0 // B + 1
    overlap = 1 if (a0 // B) in set(blocks.tolist()) else 0
    return np.where(j == 0, nb, nb + new - overlap)


def demand(P, n, totals, kept_sets, B, reclaim):
    """D[g] = blocks held after g generated tokens, g = 0..n. kept_sets[e] = list of sorted position arrays
    (one array for 'shared', many for 'head'); the result is the mean over that list, rounded up."""
    g = np.arange(n + 1)
    if reclaim == "mask":
        return -(-(P + g) // B)
    ev = [(int(T) - P, int(T), ks) for T, ks in zip(totals, kept_sets) if 0 < int(T) - P <= n]
    acc = np.zeros(n + 1, dtype=np.float64)
    first = ev[0][0] if ev else n + 1
    pre = -(-(P + g[: min(first, n + 1)]) // B)
    acc[: len(pre)] = pre
    for i, (ge, T, ks) in enumerate(ev):
        end = ev[i + 1][0] if i + 1 < len(ev) else n + 1
        jmax = end - 1 - ge
        if jmax < 0:
            continue
        acc[ge:end] = np.mean([_seg_counts(p, T, jmax, B, reclaim) for p in ks], axis=0)
    return np.ceil(acc - 1e-9).astype(np.int64)


def kept_views(tr, view):
    """shared -> one union array per event. head -> one array per (layer, head) per event."""
    sets = []
    for e in range(len(tr["totals"])):
        k = tr["kept"][e]                                   # (L, H, K); -1 marks a left-padding slot
        if view == "shared":
            u = np.unique(k[k >= 0]); sets.append([u])
        else:
            sets.append([np.unique(x[x >= 0]) for x in k.reshape(-1, k.shape[-1])])
    return sets


def logical_len(P, n, totals, budget, live=None):
    """Per-head live tokens after g generated tokens (what a per-head policy 'holds' logically)."""
    g = np.arange(n + 1); L = P + g
    first = [int(T) - P for T in totals if 0 < int(T) - P <= n]
    if first and live is not None: live = live[:len(first)] if len(live) >= len(first) else live
    if first:
        f = first[0]
        L = np.where(g < f, P + g, 0)
        ge = np.array(first)
        for i, e in enumerate(first):
            end = first[i + 1] if i + 1 < len(first) else n + 1
            k = (live[i] if live is not None else budget)
            L[e:end] = k + np.arange(end - e)
    return L


class TraceReq:
    """Request for the R2 replay loop (replay.simulate, req_factory=...). Block demand = measured series D."""
    def __init__(self, rid, spec, bs):
        self.rid, self.P, self.n, self.correct, self.D, self.Lg = rid, *spec
        self.bs, self.g, self.block_table, self.tail_written = bs, 0, [], 0
        self.live, self.pending = 0, (int(self.D[0]) - 1) * bs + 1
    @property
    def length(self):
        return self.pending if not self.block_table else (len(self.block_table) - 1) * self.bs + self.tail_written
    def _tail(self):
        nxt = int(self.D[min(self.g + 1, self.n)])
        self.tail_written = self.bs if nxt > len(self.block_table) else 1
    def on_alloc(self):
        self.live = int(self.Lg[self.g]); self.pending = 0; self._tail()
    def on_preempt(self, mode, budget):
        self.pending = (int(self.D[self.g]) - 1) * self.bs + 1
    def add_token(self, bm):
        self.g += 1; self.live = int(self.Lg[self.g]); tgt = int(self.D[self.g])
        if tgt < len(self.block_table):
            release_blocks(bm, self, self.block_table[tgt:])
        self._tail()


def factory(rid, spec, bs):
    return TraceReq(rid, spec, bs)
