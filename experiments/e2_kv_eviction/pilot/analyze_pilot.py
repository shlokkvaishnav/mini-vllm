"""Analyze Q2 pilot runs. Per-run record plus per-prompt paired summary. Descriptive only (n=20 prompts is feasibility, not inference).
Definitions fixed in Q2_KV_LOOP_DESIGN.md: loop = periodic suffix (period p <= 512) of length >= max(48, 3p) tokens that persists to the end.
"""
import sys, os, json, glob, importlib.util, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gk", "/Users/shlokkvaishnav/Documents/Projects/scaffold-equivalence-audit/apparatus/plugins/widened_audit/generate_kaggle.py")
gk = importlib.util.module_from_spec(spec); spec.loader.exec_module(gk)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
BOX_IDS = {i for t, i in tok.get_vocab().items() if "boxed" in t}

def loop_info(g):
    g = np.asarray(g); n = len(g); best = None
    for p in range(1, min(512, n // 2) + 1):
        eq = g[p:] == g[:-p]                     # eq[i]: g[i+p]==g[i]
        run = 0
        for v in eq[::-1]:
            if v: run += 1
            else: break
        total = run + p
        if total >= max(48, 3 * p) and (best is None or total > best[1]): best = (p, total)
    return None if best is None else dict(period=best[0], run=best[1], onset=n - best[1])

def summarize(d):
    g = d["gen"]; text = d["text"]
    lp = loop_info(g)
    box_idx = [i for i, t in enumerate(g) if t in BOX_IDS]
    first_box = box_idx[0] if box_idx else None
    last = gk.extract_math(text); ok_last = (gk.strip_string(last) == d["gold"]) if last is not None else False
    pe = np.array(d["p_eos"])
    post = pe[first_box + 1: first_box + 51].mean() if first_box is not None and first_box + 1 < len(pe) else None
    cls = "terminated" if d["eos"] else ("loop" if lp else ("completed_unstopped" if ok_last and first_box is not None else "unfinished_or_rambling"))
    evp = sum(1 for v in d["evicted"].values() for p in v if p < d["P"])
    ev = sum(len(v) for v in d["evicted"].values())
    return dict(qid=d["qid"], arm=d["arm"] + str(d["seed"]) if d["arm"] == "random" else d["arm"], budget=d["budget"], n_gen=d["n_gen"], eos=d["eos"], cls=cls,
                correct_last=bool(ok_last), has_box=first_box is not None, first_box=first_box, p_eos_after_box=post,
                loop_period=lp["period"] if lp else None, loop_onset=lp["onset"] if lp else None, evicted=ev, evicted_prompt=evp,
                mean_ent=float(np.mean(d["ent"])), ent_last200=float(np.mean(d["ent"][-200:])), tok_per_s=d["n_gen"] / d["secs"])

if __name__ == "__main__":
    ref = {}
    for fn in glob.glob(os.path.join(HERE, "runs", "screen_*_full.json")):
        d = json.load(open(fn)); ref[d["qid"]] = summarize(d)
    rows = []
    for fn in sorted(glob.glob(os.path.join(HERE, "runs", "pilot_*.json"))):
        d = json.load(open(fn)); s = summarize(d); s["ref_n_gen"] = ref[d["qid"]]["n_gen"]; s["ref_correct"] = ref[d["qid"]]["correct_last"]; rows.append(s)
    json.dump(dict(reference=list(ref.values()), runs=rows), open(os.path.join(HERE, "pilot_summary.json"), "w"), indent=1)
    arms = collections.defaultdict(list)
    for r in rows: arms[r["arm"][:6]].append(r)
    print("ref runs:", len(ref), "terminated:", sum(r["eos"] for r in ref.values()))
    for a, v in arms.items():
        n = len(v); tf = sum(not r["eos"] for r in v)
        print(f"{a:7s} runs={n:3d} no-EOS={tf:3d} ({tf/n:.2f})  classes={dict(collections.Counter(r['cls'] for r in v))}  correct(last boxed)={np.mean([r['correct_last'] for r in v]):.2f}  "
              f"median n_gen={np.median([r['n_gen'] for r in v]):.0f}  prompt tokens evicted (mean)={np.mean([r['evicted_prompt'] for r in v]):.1f}")
    print("\nper prompt: ref_len | score: eos,n_gen,cls | random1-3: eos flags")
    byq = collections.defaultdict(dict)
    for r in rows: byq[r["qid"]][r["arm"]] = r
    for q, arms_ in sorted(byq.items()):
        s = arms_.get("score"); rr = [arms_.get(f"random{k}") for k in (1, 2, 3)]
        print(f"q{q}: ref {ref[q]['n_gen']:5d} | score eos={s['eos'] if s else None} n={s['n_gen'] if s else None} {s['cls'] if s else ''} | random eos={[x['eos'] if x else None for x in rr]}")
