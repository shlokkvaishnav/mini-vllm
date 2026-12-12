"""G1 driver: runs R-KV's own HuggingFace/run_math.py pipeline and records retention traces.

It imports run_math (patched or original tree), builds the model exactly as run_math's __main__ does,
wraps `model.generate` to save per-request traces, and stops cleanly when the wall-clock budget is used up.
Run on the authorized GPU machine only. See PROTOCOL.md.

  python run_g1.py --code WORKDIR/rkv_patched/HuggingFace --data WORKDIR/data100/math.jsonl --out OUTDIR \
      --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --method rkv --kv_budget 1024 --seed 42 \
      --deadline_s 3000 [--max_prompts 10] [--no_trace]
"""
import argparse, json, os, sys, time, types
here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True, help="the HuggingFace/ folder of the patched (or original) R-KV tree")
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--method", required=True, choices=["fullkv", "rkv", "streamingllm"])
ap.add_argument("--kv_budget", type=int, default=1024)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--max_length", type=int, default=8192)
ap.add_argument("--eval_batch_size", type=int, default=25)
ap.add_argument("--attn", default="sdpa")
ap.add_argument("--greedy", action="store_true", help="non-interference check: greedy decoding")
ap.add_argument("--max_prompts", type=int, default=100)
ap.add_argument("--skip_prompts", type=int, default=0, help="start at this prompt (continues a pilot that already ran prompts 0..skip-1)")
ap.add_argument("--deadline_s", type=float, default=1e9, help="stop after the current batch when this many seconds have passed")
ap.add_argument("--stop_epoch", type=float, default=0.0, help="Unix time: generation stops for the whole batch at this time (safety net for the 4 h cap); the run summary records the generated length reached")
ap.add_argument("--no_trace", action="store_true", help="do not install the recorder (used with the original tree)")
a = ap.parse_args()
sys.path.insert(0, a.code); sys.path.insert(0, here)
os.makedirs(os.path.join(a.out, "traces"), exist_ok=True)
t0 = time.time()

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import run_math as rm
from trace_recorder import LayerRecorder, TraceSink
from transformers import StoppingCriteria, StoppingCriteriaList

rm.set_seed(a.seed)
cfg = {"method": a.method, "method_config": {"budget": a.kv_budget, "window_size": 8, "mix_lambda": 0.1, "retain_ratio": 0.2,
       "retain_direction": "last", "first_tokens": 4}, "compression": None, "update_kv": True}
tok = AutoTokenizer.from_pretrained(a.model, use_fast=True, padding_side="left")
if tok.pad_token is None:
    tok.pad_token, tok.pad_token_id = tok.eos_token, tok.eos_token_id
if a.method != "fullkv":
    rm.replace_qwen2(cfg)                                  # both models are Qwen2-based
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                             device_map="auto", use_cache=True, attn_implementation=a.attn).eval()
model.config.update({"divide_method": "step_length", "divide_length": 128, "compression_content": "all"})
if a.method != "fullkv":
    model.newline_token_ids = [tok.encode(s)[-1] for s in ("\n", ".\n", ")\n", "\n\n", ".\n\n", ")\n\n")]
    model.after_think_token_ids = [tok.encode("</think>")[-1]]
rm.tokenizer, rm.model = tok, model

sink, recs = TraceSink(len(model.model.layers)), []
if a.method != "fullkv" and not a.no_trace:
    kind = "streaming" if a.method == "streamingllm" else "topk"
    recs = [LayerRecorder(l.self_attn.kv_cluster, i, sink, kind) for i, l in enumerate(model.model.layers)]

class WallClock(StoppingCriteria):
    """Stops the whole batch at a wall-clock time. Requests still running are then recorded as not stopped (cap-hit);
    analyze_g1.py re-scores every config at the shortest generated length reached by any config."""
    def __init__(self, plen):
        self.plen = plen
    def __call__(self, input_ids, scores, **kw):
        hit = time.time() > a.stop_epoch
        if hit and "time_stopped_gen_len" not in state:
            state["time_stopped_gen_len"] = int(input_ids.shape[1] - self.plen)
        return torch.full((input_ids.shape[0],), hit, dtype=torch.bool, device=input_ids.device)

state = {"batch_start": a.skip_prompts, "done": 0, "stopped_early": False, "last_batch_s": 0.0}
orig_generate = model.generate
def generate(*args, **kw):
    if state["stopped_early"] or (state["last_batch_s"] and time.time() - t0 + 1.1 * state["last_batch_s"] > a.deadline_s):
        state["stopped_early"] = True               # the next batch would not finish inside the cap
        raise KeyboardInterrupt("deadline would be exceeded; the previous batch is already written")
    tb = time.time()
    for r in recs: r.reset(0)
    sink.clear()
    ids, am = kw["input_ids"], kw["attention_mask"]
    if a.stop_epoch:
        kw["stopping_criteria"] = StoppingCriteriaList([WallClock(ids.shape[1])])
    out = orig_generate(*args, **kw)
    plen = ids.shape[1]
    for b in range(ids.shape[0]):
        pad = int(plen - am[b].sum().item()); P = int(am[b].sum().item())
        gen = out[b][plen:]
        n_gen = int((gen != tok.pad_token_id).sum().item())
        stop = bool((gen == tok.eos_token_id).any().item())
        if recs:
            totals, kept = sink.request_arrays(b, pad, P, n_gen)
            TraceSink.save(os.path.join(a.out, "traces", f"req{state['batch_start'] + b:03d}.npz"), totals, kept,
                           dict(prompt_len=P, n_gen=n_gen, stopped=stop, pad_len=pad, budget=a.kv_budget, method=a.method))
        with open(os.path.join(a.out, "gen_ids.jsonl"), "a") as f:           # token ids for the non-interference check
            f.write(json.dumps(dict(idx=state["batch_start"] + b, prompt_len=P, n_gen=n_gen, stopped=stop,
                                    ids=[int(t) for t in gen[:n_gen].tolist()])) + "\n")
    state["batch_start"] += ids.shape[0]; state["done"] += ids.shape[0]; state["last_batch_s"] = time.time() - tb
    if time.time() - t0 > a.deadline_s:
        state["stopped_early"] = True               # the next call stops; run_math writes this batch first
    return out
model.generate = generate

args = types.SimpleNamespace(dataset_path=a.data, dataset_name="math", save_path=os.path.join(a.out, "outputs.jsonl"),
                             eval_batch_size=a.eval_batch_size, max_length=a.max_length, do_sample=not a.greedy,
                             temperature=0.6, top_p=0.95, num_return_sequences=1, use_chat_template=True)
# keep prompts skip_prompts .. max_prompts-1
if a.max_prompts < 100 or a.skip_prompts > 0:
    sub = os.path.join(a.out, "math", "math.jsonl"); os.makedirs(os.path.dirname(sub), exist_ok=True)
    with open(a.data) as fi, open(sub, "w") as fo:
        for i, line in enumerate(fi):
            if a.skip_prompts <= i < a.max_prompts: fo.write(line)
    args.dataset_path = sub
try:
    rm.main(args)
except KeyboardInterrupt:
    pass
wall = time.time() - t0
json.dump(dict(vars(a), time_stopped_gen_len=state.get("time_stopped_gen_len"), wall_s=wall, requests_done=state["done"], stopped_early=state["stopped_early"],
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
               peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2) if torch.cuda.is_available() else None,
               torch=torch.__version__), open(os.path.join(a.out, "run_summary.json"), "w"), indent=1)
print(f"done {state['done']} requests in {wall:.0f} s")
