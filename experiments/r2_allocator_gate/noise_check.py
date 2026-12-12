"""Seed noise check for the replay: vary the order of requests and the liveness sampling seed."""
import sys, os, csv, random, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import simulate
rows = list(csv.DictReader(open(sys.argv[1])))
def spec(cfg, order_seed):
    b = [(int(r["P"]), int(r["n"]), int(r["correct"])) for r in rows if r["model"] == "7b" and r["ds"] == "math" and r["cfg"] == cfg] * 4
    random.Random(order_seed).shuffle(b); return b
print("| config | block size | liveness | metric | mean | sd | min | max | n |\n|---|---|---|---|---|---|---|---|---|")
for cfg, B, mode, m, bs in [("rkv1024", 1024, "none", 1, 16), ("rkv1024", 1024, "none", 32, 64), ("rkv1024", 1024, "repack", 1, 64), (("fullkv"), None, "full", 1, 16)]:
    g, c = [], []
    for s in range(6):
        r = simulate(spec(cfg, 100 + s), mode, B, m, bs, 32000, seed=s)
        g.append(r["correct_per_kstep_sat"]); c.append(r["mean_conc_saturated"])
    for name, v in (("correct per kstep (sat.)", g), ("mean concurrency", c)):
        print(f"| {cfg} | {bs} | {mode} run={m} | {name} | {st.mean(v):.2f} | {st.pstdev(v):.2f} | {min(v):.2f} | {max(v):.2f} | {len(v)} |")
