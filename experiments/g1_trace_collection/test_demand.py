"""Checks replay_traces.demand() against a brute-force count of live positions, step by step,
on traces made from the real R-KV / StreamingLLM classes (make_synthetic_traces.py). CPU, seconds.
Usage: python -I test_demand.py SYNTH_DIR"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
import replay_traces as RT
d = sys.argv[1]
checked = 0
for name in ("rkv", "streamingllm"):
    tr = RT.load_traces(os.path.join(d, name, "traces"))
    for i, t in list(tr.items())[:12]:
        P, n = t["P"], t["n"]
        for view in ("shared", "head"):
            sets = RT.kept_views(t, view)
            for B in (8, 16, 64):
                for rec in ("empty", "repack"):
                    D = RT.demand(P, n, t["totals"], sets, B, rec)
                    ev = {int(T) - P: [set(p.tolist()) for p in ks] for T, ks in zip(t["totals"], sets) if 0 < int(T) - P <= n}
                    live = [set(range(P))]
                    for g in range(n + 1):
                        if g > 0:
                            live = [s | {P + g - 1} for s in live]
                        if g in ev:
                            live = [set(s) for s in ev[g]]
                        if rec == "empty":
                            want = int(np.ceil(np.mean([len({x // B for x in s}) for s in live]) - 1e-9))
                        else:
                            want = int(np.ceil(np.mean([-(-len(s) // B) for s in live]) - 1e-9))
                        assert D[g] == want, (name, i, view, B, rec, g, int(D[g]), want)
                    checked += 1
print(f"OK demand() equals the brute-force count on {checked} (request, view, block size, reclamation) cases")
