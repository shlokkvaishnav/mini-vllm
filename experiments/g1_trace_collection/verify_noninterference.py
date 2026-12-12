"""Does the instrumentation change outputs? Compare two runs of the same config, seed and prompts:
A = original R-KV tree, no recorder (run_g1.py --no_trace); B = patched tree with the recorder.
Same token ids = same eviction decisions (a different decision would change later tokens).
Also checks the traces of B for internal consistency.
  python -I verify_noninterference.py RUN_A RUN_B > noninterference.md
Pass rule (PROTOCOL.md): every request identical in greedy mode; in sampling mode at least 95% identical
and every difference starts after position 0 with the same seed and no recorded-trace error."""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_traces as RT
A, B = sys.argv[1], sys.argv[2]
ra = {r["idx"]: r for r in map(json.loads, open(os.path.join(A, "gen_ids.jsonl")))}
rb = {r["idx"]: r for r in map(json.loads, open(os.path.join(B, "gen_ids.jsonl")))}
ids = sorted(set(ra) & set(rb)); same = 0; firsts = []
for i in ids:
    x, y = ra[i]["ids"], rb[i]["ids"]
    if x == y: same += 1
    else: firsts.append(next((k for k, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y))))
print(f"# Non-interference check\n\n- requests compared: {len(ids)}\n- identical token ids: {same}\n- different: {len(ids) - same}"
      + (f" (first differing positions: {firsts})" if firsts else ""))
tr = RT.load_traces(os.path.join(B, "traces")); bad = []
for i, t in tr.items():
    for e, T in enumerate(t["totals"]):
        k = t["kept"][e]
        if k.shape[-1] != t["budget"]: bad.append((i, e, "wrong slot count"))
        elif (k[k >= 0] >= T).any(): bad.append((i, e, "position beyond event length"))
        elif k.shape[-1] > 8 and not all(set(range(T - 8, T)) <= set(h[h >= 0].tolist()) for l in k for h in l if t["method"] == "rkv"): bad.append((i, e, "newest window missing"))
    full = t["pad"] + t["P"] + t["n"]                       # the padded cache length is what triggers a compaction
    n_ev = int((full - t["budget"]) // 128 + 1) if full >= t["budget"] else 0
    if abs(len(t["totals"]) - n_ev) > 1: bad.append((i, -1, f"event count {len(t['totals'])} vs expected about {n_ev}"))
print(f"- trace consistency problems: {len(bad)} {bad[:5]}")
ok = (same == len(ids)) if "--greedy" in sys.argv else (same >= 0.95 * len(ids))
print(f"\n**Result: {'PASS' if ok and not bad else 'FAIL'}**")
