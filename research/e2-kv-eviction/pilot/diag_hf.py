"""Separate diagnostic study D1 (not part of the screening or pilot). Standard HF generate(), model's own generation_config
(T=0.6, top_p=0.95), bf16 MPS. Predefined prompts: q265 (the only full-cache run that emitted EOS), q113, q246 (non-terminating at 2048 in our loop).
Purpose: separate right-censoring at a cap from genuine looping, and check our loop against HF generate. Raw outputs never overwritten.
Usage: diag_hf.py QID CAP SEED"""
import sys, os, json, time, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
qid, cap, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
M = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
tok = AutoTokenizer.from_pretrained(M); model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).to("mps").eval()   # default (sdpa) attention
Q = {x["q"]: x for x in json.load(open("/Users/shlokkvaishnav/Documents/Projects/scaffold-equivalence-audit/data/widened_audit/cell_B/questions.json"))}
q = Q[qid]
ids = tok.apply_chat_template([{"role": "user", "content": q["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."}], add_generation_prompt=True, return_tensors="pt")
if not isinstance(ids, torch.Tensor): ids = ids["input_ids"]
ids = ids.to("mps"); torch.manual_seed(seed); t0 = time.time()
out = model.generate(ids, max_new_tokens=cap, do_sample=True, temperature=0.6, top_p=0.95, return_dict_in_generate=True, output_scores=True)
g = out.sequences[0, ids.shape[1]:].tolist()
# unrounded EOS probability under the sampling distribution's pre-top-p softmax (temperature 0.6)
pe = [float(torch.softmax(s[0].float() / 0.6, -1)[tok.eos_token_id]) for s in out.scores]
fn = f"diag/hf_q{qid}_cap{cap}_seed{seed}_{time.strftime('%Y%m%dT%H%M%S')}.json"
d = dict(qid=qid, cap=cap, seed=seed, n_gen=len(g), eos=bool(g and g[-1] == tok.eos_token_id), gen=g, text=tok.decode(g), p_eos=pe, secs=time.time() - t0, gold=q["gold"], level=q["level"])
json.dump(d, open(fn, "w")); os.chmod(fn, 0o444)
print(fn, "n_gen", len(g), "eos", d["eos"], "max p_eos %.3e" % max(pe), "tok/s %.1f" % (len(g) / d["secs"]), flush=True)
