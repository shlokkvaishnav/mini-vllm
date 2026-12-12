"""Run the R2 allocator grid on request lengths from the released R-KV records (7B, MATH, 100 prompts).
Usage: nice -n 19 python -I run_gate.py G0_PER_REQUEST_CSV OUT_JSON [--quick]
CPU only, single thread. Each simulation is a closed batch: all 100 requests queued at step 0."""
import sys, os, csv, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import simulate

csv_path, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(csv_path)))
import random
def spec(cfg, model="7b", ds="math"):
    base = [(int(r["P"]), int(r["n"]), int(r["correct"])) for r in rows
            if r["model"] == model and r["ds"] == ds and r["cfg"] == cfg]
    out = base * REPS
    random.Random(7).shuffle(out)   # same order for every config
    return out
POOLS = {"7b": [32_000, 64_000], "1p5b": [64_000]}   # KV pool in tokens, identical for every block size
BS = [8, 16, 64, 256]
REPS = 4                            # the 100 prompts are repeated 4 times in a seeded shuffle, so the queue stays non-empty
M = [1, 32]                         # length of evicted runs (assumption); 1 = random singletons
BUDGET = {"rkv512": 512, "rkv1024": 1024, "rkv2048": 2048}
res = []
t0 = time.time()
for model in ("7b", "1p5b"):
  for POOL in POOLS[model]:
    for bs in BS:
        def add(r, cfg):
            r["cfg"], r["model"], r["pool_tokens"] = cfg, model, POOL; res.append(r)
        add(simulate(spec("fullkv", model), "full", None, 1, bs, POOL), "fullkv")
        for cfg, B in BUDGET.items():
            for mode in ("repack", "block"):
                add(simulate(spec(cfg, model), mode, B, 1, bs, POOL), cfg)
            for m in M:
                add(simulate(spec(cfg, model), "none", B, m, bs, POOL), cfg)
    print(f"{model} pool={POOL} done, {time.time()-t0:.0f}s elapsed", flush=True)
json.dump(res, open(out, "w"), indent=1)
