"""Q2 feasibility pilot. Stages: screen (full-cache reference runs) | pilot (full reference reuse + score + random x3).
Resumable: each run is written to runs/<stage>_<qid>_<arm>.json. Greedy decoding, bf16, MPS. Masking simulates eviction only.
Usage: python pilot_run.py screen N_CANDIDATES | python pilot_run.py pilot FRACTION
"""
import sys, os, json, time, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from kvmask import Rig
HERE = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(HERE, "runs"); os.makedirs(RUNS, exist_ok=True)
Q = json.load(open("/Users/shlokkvaishnav/Documents/Projects/scaffold-equivalence-audit/data/widened_audit/cell_B/questions.json"))
stage = sys.argv[1]
rig = Rig(dtype=torch.bfloat16)
MAXNEW = 3072

def save(name, d):
    """never overwrite: unique name, read-only after writing, appended to runs_index.jsonl"""
    fn = os.path.join(RUNS, name + ".json")
    if os.path.exists(fn): raise FileExistsError(fn)
    json.dump(d, open(fn, "w")); os.chmod(fn, 0o444)
    with open(os.path.join(HERE, "runs_index.jsonl"), "a") as f:
        f.write(json.dumps(dict(file=name + ".json", qid=d["qid"], arm=d["arm"], seed=d["seed"], noise_seed=d.get("noise_seed"), budget=d["budget"], n_gen=d["n_gen"], eos=d["eos"], dtype="bf16", t=time.strftime("%Y-%m-%dT%H:%M:%S"))) + "\n")

def run_one(q, arm, budget=None, seed=0, max_new=MAXNEW, noise_seed=None):
    noise_seed = q["q"] if noise_seed is None else noise_seed
    ids = rig.encode(q["question"])
    t0 = time.time()
    r = rig.generate(ids, policy={"full": "full", "score": "score", "random": "random"}[arm], budget=budget, seed=seed, max_new=max_new, temperature=0.6, top_p=0.95, noise_seed=noise_seed)
    gen = r["gen"]; text = rig.tok.decode(gen)
    rec = np.array(r["rec"], dtype=float)  # tok, p_eos, p_tok, entropy, n_visible
    return dict(qid=q["q"], arm=arm, budget=budget, seed=seed, P=r["P"], n_gen=len(gen), eos=bool(gen and gen[-1] == rig.eos),
                gen=gen, text=text, p_eos=rec[:, 1].round(5).tolist(), p_tok=rec[:, 2].round(4).tolist(), ent=rec[:, 3].round(3).tolist(),
                n_vis=rec[:, 4].astype(int).tolist(), evicted=r["evicted"], secs=time.time() - t0, noise_seed=noise_seed, gold=q["gold"], level=q["level"], subject=q["subject"])

if stage == "screen":
    n = int(sys.argv[2]); rnd = random.Random(11)
    cand = [x for x in Q if x["level"] in (2, 3)]; rnd.shuffle(cand)
    for q in cand[:n]:
        fn = os.path.join(RUNS, f"screen_{q['q']}_full.json")
        if os.path.exists(fn): continue
        d = run_one(q, "full", max_new=2048); save(f"screen_{q['q']}_full", d)
        print(f"q{q['q']} L{q['level']} n_gen={d['n_gen']} eos={d['eos']} {d['n_gen']/d['secs']:.1f} tok/s", flush=True)
elif stage == "screen2":
    # Criteria v2 (declared before any eviction run): MATH-500 levels 1-2, sampling T=0.6 top-p 0.95, cap 2048.
    # Include iff full-cache runs with TWO noise seeds both emit EOS within 1536 tokens and the first run has >= 500 generated tokens.
    # Every decision is appended to screening_log.jsonl. Criteria are not changed after this point.
    n = int(sys.argv[2]); rnd = random.Random(11)
    cand = [x for x in Q if x["level"] in (1, 2)]; rnd.shuffle(cand)
    LOG = os.path.join(HERE, "screening_log.jsonl")
    done = {json.loads(l)["qid"] for l in open(LOG)} if os.path.exists(LOG) else set()
    def log(**k):
        with open(LOG, "a") as f: f.write(json.dumps(dict(criteria="v2", t=time.strftime("%Y-%m-%dT%H:%M:%S"), **k)) + "\n")
    for q in cand[:n]:
        if q["q"] in done: continue
        stamp = time.strftime("%Y%m%dT%H%M%S")
        a = run_one(q, "full", max_new=2048, noise_seed=1000 + q["q"]); fa = f"screenA_{q['q']}_full_{stamp}"; save(fa, a)
        ok_a = a["eos"] and a["n_gen"] <= 1536
        if not ok_a: log(qid=q["q"], level=q["level"], decision="exclude", reason="seedA no EOS within 1536" if not a["eos"] or a["n_gen"] > 1536 else "", n_gen_A=a["n_gen"], eos_A=a["eos"], runA=fa + ".json"); print("EXCL", q["q"], a["n_gen"], a["eos"], flush=True); continue
        if a["n_gen"] < 500: log(qid=q["q"], level=q["level"], decision="exclude", reason="too short (<500 tokens) for meaningful eviction", n_gen_A=a["n_gen"], eos_A=True, runA=fa + ".json"); print("EXCL short", q["q"], a["n_gen"], flush=True); continue
        b = run_one(q, "full", max_new=2048, noise_seed=2000 + q["q"]); fb = f"screenB_{q['q']}_full_{stamp}"; save(fb, b)
        ok_b = b["eos"] and b["n_gen"] <= 1536
        log(qid=q["q"], level=q["level"], decision="include" if ok_b else "exclude", reason="" if ok_b else "seedB no EOS within 1536 (termination depends on seed)", n_gen_A=a["n_gen"], n_gen_B=b["n_gen"], eos_A=True, eos_B=b["eos"], runA=fa + ".json", runB=fb + ".json")
        print("INCL" if ok_b else "EXCL seed-dependent", q["q"], a["n_gen"], b["n_gen"], b["eos"], flush=True)
elif stage == "pilot":
    frac = float(sys.argv[2]); sel = json.load(open(os.path.join(HERE, "pilot_set.json")))
    for item in sel:
        q = next(x for x in Q if x["q"] == item["qid"])
        ref = json.load(open(os.path.join(RUNS, f"screen_{q['q']}_full.json")))
        budget = int(round(frac * (ref["P"] + ref["n_gen"])))
        cap = min(MAXNEW, 2 * ref["n_gen"] + 256)
        for arm, seed in [("score", 0), ("random", 1), ("random", 2), ("random", 3)]:
            fn = f"pilot_{q['q']}_{arm}{seed}_b{budget}"
            if os.path.exists(os.path.join(RUNS, fn + ".json")): continue
            d = run_one(q, arm, budget=budget, seed=seed, max_new=cap); d["ref_n_gen"] = ref["n_gen"]; d["frac"] = frac; save(fn, d)
            print(f"q{q['q']} {arm}{seed} B={budget} n_gen={d['n_gen']} (ref {ref['n_gen']}) eos={d['eos']} {d['n_gen']/d['secs']:.1f} tok/s", flush=True)
