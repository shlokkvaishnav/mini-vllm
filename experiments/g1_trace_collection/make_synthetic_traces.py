"""PIPELINE TEST ONLY. Builds fake runs with random tensors through the REAL R-KV / StreamingLLM classes,
so that run_g1's file formats and analyze_g1.py can be tested on CPU. The numbers mean nothing.
Usage: python -I make_synthetic_traces.py PATCHED_ROOT OUT_DIR
"""
import sys, os, json, types
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(root, "HuggingFace")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
pkg = types.ModuleType("rkv"); pkg.__path__ = [os.path.join(root, "HuggingFace", "rkv")]; sys.modules["rkv"] = pkg
from rkv.compression import R1KV, StreamingLLM
from trace_recorder import LayerRecorder, TraceSink
torch.manual_seed(1); rg = np.random.default_rng(1)
NL, HQ, HK, D, BUD = 3, 12, 2, 32, 256
for name, method in (("full", "fullkv"), ("rkv", "rkv"), ("streamingllm", "streamingllm")):
    os.makedirs(os.path.join(out, name, "traces"), exist_ok=True)
    outs, gens = [], []
    for i in range(24):
        P = int(rg.integers(60, 140)); n = int(rg.integers(150, 900)); stopped = bool(rg.random() > 0.2)
        ans = "7" if rg.random() < 0.6 else "8"
        outs.append(dict(output="so \\boxed{%s}" % ans if stopped else "thinking...", answer="7"))
        gens.append(dict(idx=i, prompt_len=P, n_gen=n, stopped=stopped, ids=[]))
        if method == "fullkv": continue
        sink = TraceSink(NL)
        pol = [R1KV(budget=BUD, window_size=8) if method == "rkv" else StreamingLLM(budget=BUD, first_tokens=4) for _ in range(NL)]
        rec = [LayerRecorder(p, l, sink, "topk" if method == "rkv" else "streaming") for l, p in enumerate(pol)]
        L = P; k = [torch.randn(1, HK, L, D) for _ in range(NL)]
        step = 0
        while step < n:
            add = min(128, n - step)
            for l in range(NL):
                k[l] = torch.cat([k[l], torch.randn(1, HK, add, D)], dim=2) if step else k[l]
            step += add
            if step - 0 >= 128 or True:
                for l in range(NL):
                    q = torch.randn(1, HQ, 8, D)
                    if k[l].shape[-2] >= BUD:
                        k[l], _ = pol[l].update_kv(k[l], q, k[l])
        totals, kept = sink.request_arrays(0, 0, P, n)
        TraceSink.save(os.path.join(out, name, "traces", f"req{i:03d}.npz"), totals, kept,
                       dict(prompt_len=P, n_gen=n, stopped=stopped, pad_len=0, budget=BUD, method=method))
    with open(os.path.join(out, name, "outputs.jsonl"), "w") as f:
        for o in outs: f.write(json.dumps(o) + "\n")
    with open(os.path.join(out, name, "gen_ids.jsonl"), "w") as f:
        for g in gens: f.write(json.dumps(g) + "\n")
    json.dump(dict(wall_s=100.0, requests_done=24), open(os.path.join(out, name, "run_summary.json"), "w"))
print("synthetic runs written to", out)
