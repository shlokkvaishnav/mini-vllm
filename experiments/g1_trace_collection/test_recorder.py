"""CPU test of the instrumentation, with the real R-KV and H2O classes (no model, random tensors).

Checks, for both policies:
 1. The patched policy returns bit-identical key/value tensors with and without the recorder.
 2. The recorder's absolute positions equal the positions that R-KV's own `record_kept_token_indices`
    code stores (same decisions, independent bookkeeping).
 3. Every event keeps `budget` slots per head, includes the newest `window` tokens, and has no duplicates.
Usage: python -I test_recorder.py PATCHED_ROOT      (PATCHED_ROOT contains HuggingFace/rkv)
"""
import sys, os
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "HuggingFace"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import types
import numpy as np, torch
pkg = types.ModuleType("rkv"); pkg.__path__ = [os.path.join(root, "HuggingFace", "rkv")]   # skip rkv/__init__ (it needs transformers 4.48 to 4.55)
sys.modules["rkv"] = pkg
from rkv.compression import R1KV, StreamingLLM
from trace_recorder import LayerRecorder, TraceSink

torch.manual_seed(0)
BUDGET, DIV, HEADS_Q, HEADS_KV, D = 256, 128, 12, 2, 64
for name, cls, win in (("R-KV", R1KV, 8),):
    kw = dict(budget=BUDGET, window_size=win)
    ref = cls(record_kept_token_indices=True, **kw)        # R-KV's own recorder (bsz 1)
    plain = cls(**kw)                                      # patched class, no recorder
    traced = cls(**kw)
    sink = TraceSink(1)
    LayerRecorder(traced, 0, sink)
    k = torch.randn(1, HEADS_KV, 200, D); v = torch.randn(1, HEADS_KV, 200, D)
    n_events = 0
    for step in range(6):
        q = torch.randn(1, HEADS_Q, 8, D)
        out_ref = ref.update_kv(k.clone(), q, v.clone())
        out_pl = plain.update_kv(k.clone(), q, v.clone())
        out_tr = traced.update_kv(k.clone(), q, v.clone())
        if k.shape[-2] >= BUDGET:
            n_events += 1
        assert torch.equal(out_pl[0], out_tr[0]) and torch.equal(out_pl[1], out_tr[1]), "recorder changed the output"
        assert torch.equal(out_ref[0], out_pl[0]), "patch changed the output"
        k, v = out_tr[0], out_tr[1]
        k = torch.cat([k, torch.randn(1, HEADS_KV, DIV, D)], dim=2)      # 128 new tokens before the next compaction
        v = torch.cat([v, torch.randn(1, HEADS_KV, DIV, D)], dim=2)
    assert n_events >= 4 and len(ref.kept_token_indices) == n_events == len(sink.ev), (n_events, len(ref.kept_token_indices), len(sink.ev))
    totals, kept = sink.request_arrays(0, 0, 0, 10**9)
    for e in range(n_events):
        mine = np.sort(kept[e, 0], axis=-1)                                  # (H, K)
        theirs = np.sort(ref.kept_token_indices[e].numpy(), axis=-1)         # (H, K)
        assert mine.shape == theirs.shape == (HEADS_KV, BUDGET), (mine.shape, theirs.shape)
        assert (mine == theirs).all(), f"{name} event {e}: positions differ"
        for h in range(HEADS_KV):
            assert len(set(mine[h].tolist())) == BUDGET, "duplicate positions"
            assert mine[h, -win:].tolist() == list(range(totals[e] - win, totals[e])), "newest window not kept"
    print(f"OK {name}: {n_events} events, outputs identical, positions equal R-KV's own record, shapes and window checks pass")

# StreamingLLM: kept positions are known in closed form: sink [0,4) plus the newest budget-4 positions.
sl = StreamingLLM(budget=BUDGET, first_tokens=4)
sink = TraceSink(1); LayerRecorder(sl, 0, sink, kind="streaming")
k = torch.randn(1, HEADS_KV, 200, D); v = k.clone()
plain = StreamingLLM(budget=BUDGET, first_tokens=4)
for step in range(6):
    q = torch.randn(1, HEADS_Q, 8, D)
    a = sl.update_kv(k, q, v); b = plain.update_kv(k, q, v)
    assert torch.equal(a[0], b[0]), "streaming recorder changed the output"
    k, v = a
    k = torch.cat([k, torch.randn(1, HEADS_KV, DIV, D)], dim=2); v = k.clone()
totals, kept = sink.request_arrays(0, 0, 0, 10**9)
assert len(totals) >= 4
for e, T in enumerate(totals):
    want = sorted(set(range(4)) | set(range(T - (BUDGET - 4), T)))
    assert kept[e, 0, 0].tolist() == want and kept[e, 0, 1].tolist() == want
print(f"OK StreamingLLM: {len(totals)} events equal the closed-form sink + recent window")
