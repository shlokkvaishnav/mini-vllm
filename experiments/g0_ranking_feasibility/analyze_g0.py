"""G0: do policy rankings by accuracy differ from rankings by correctness-aware efficiency?

Input : released per-request records of the R-KV repository (see PROVENANCE.md).
Output: per-request table, summary tables, bootstrap results (results/).
Cost  : seconds of one CPU thread. Run with: nice -n 19 python analyze_g0.py DATA_DIR OUT_DIR

Everything computed here is an OFFLINE PROXY. No quantity is a measured serving throughput.
"""
import json, glob, os, re, sys, itertools, random, math
import numpy as np

DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
BUFFER = 128          # R-KV buffer, from the run summaries (harvest.json)
N_BOOT = 2000
rng = np.random.default_rng(20261212)

# ---------- grader (frozen before looking at any ranking) ----------
def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    d, k = 0, j
    while k < len(s):
        if s[k] == "{": d += 1
        elif s[k] == "}":
            d -= 1
            if d == 0:
                return s[j + 1:k]
        k += 1
    return None

def norm(x):
    x = x.strip()
    x = re.sub(r"\\text\{([^}]*)\}", r"\1", x)
    for a, b in [("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""),
                 ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\ ", ""), ("^\\circ", ""), ("^{\\circ}", ""),
                 ("\\%", ""), ("%", ""), ("\\$", ""), ("$", ""), (" ", "")]:
        x = x.replace(a, b)
    return x.rstrip(".")

def num(x):
    try:
        return float(x.replace(",", ""))
    except Exception:
        return None

def correct(output, ref, gsm):
    cand = last_boxed(output)
    if cand is None:
        return False
    if gsm:
        ref = ref.split("####")[-1]
    c, r = norm(cand), norm(ref)
    if c == r:
        return True
    rn = num(r)
    if rn is not None:
        cn = num(c)
        if cn is None:
            m = re.findall(r"-?\d[\d,]*\.?\d*", c)
            cn = num(m[-1]) if m else None
        return cn is not None and abs(cn - rn) < 1e-6
    return False

# ---------- load ----------
CFG = ["fullkv", "rkv512", "rkv1024", "rkv2048", "snapkv1024"]
BUDGET = {"fullkv": None, "rkv512": 512, "rkv1024": 1024, "rkv2048": 2048, "snapkv1024": 1024}
cells = {}
for f in sorted(glob.glob(f"{DATA}/records/acc_*.jsonl")):
    m = re.match(r"acc_(1p5b|7b)_(gsm8k|math|aime24)_(\w+)\.jsonl", os.path.basename(f))
    model, ds, cfg = m.groups()
    rows = [json.loads(l) for l in open(f)]
    rows.sort(key=lambda r: r["idx"])
    cells.setdefault((model, ds), {})[cfg] = rows
harvest = json.load(open(f"{DATA}/harvest.json"))["runs"]

MAXNEW = {"gsm8k": 8192, "math": 16384, "aime24": 32768}

def kv_steps(P, n, budget, cap_tokens=None):
    """KV-token-steps held by one request: sum over decode steps of live tokens.
    live(t) = min(P + t, budget + BUFFER) for an evicting policy, P + t for full cache.
    Assumes compaction keeps exactly `budget` tokens when the cache reaches budget+BUFFER."""
    if cap_tokens is not None:
        n = min(n, cap_tokens)
    lim = None if budget is None else budget + BUFFER
    if lim is None or P + n <= lim:
        return n * P + n * (n + 1) / 2
    t0 = max(lim - P, 0)           # steps before the limit is reached
    return t0 * P + t0 * (t0 + 1) / 2 + (n - t0) * lim

per_req, summ = [], []
for (model, ds), cs in sorted(cells.items()):
    full = cs["fullkv"]
    for cfg, rows in cs.items():
        assert [r["idx"] for r in rows] == [r["idx"] for r in full]
        assert [r["answer"] for r in rows] == [r["answer"] for r in full], "problem mismatch"
        for r, fr in zip(rows, full):
            ok = correct(r["output"], r["answer"], ds == "gsm8k")
            stop = r["finish_reason"] == "stop"
            per_req.append(dict(model=model, ds=ds, cfg=cfg, idx=r["idx"], correct=int(ok and stop),
                                stop=int(stop), n=r["output_tokens"], P=r["prefill_tokens"],
                                ncomp=r["num_compactions"], same_as_full=int(r["output"] == fr["output"])))

import csv
with open(f"{OUT}/per_request.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(per_req[0])); w.writeheader(); w.writerows(per_req)

def arr(model, ds, cfg, key):
    return np.array([r[key] for r in per_req if r["model"] == model and r["ds"] == ds and r["cfg"] == cfg])

def metrics(model, ds, cfg, idx=None, cap=None):
    c, s, n, P = (arr(model, ds, cfg, k) for k in ("correct", "stop", "n", "P"))
    if idx is not None:
        c, s, n, P = c[idx], s[idx], n[idx], P[idx]
    if cap is not None:   # re-score under a shorter cap: any run longer than cap is truncated
        trunc = n > cap
        c = np.where(trunc, 0, c); s = np.where(trunc, 0, s); n = np.minimum(n, cap)
    kv = np.array([kv_steps(p, int(x), BUDGET[cfg]) for p, x in zip(P, n)])
    nf = arr(model, ds, "fullkv", "n")
    nf = nf[idx] if idx is not None else nf
    if cap is not None:
        nf = np.minimum(nf, cap)
    kv_naive = np.array([kv_steps(p, int(x), BUDGET[cfg]) for p, x in zip(P, nf)])   # policy budget, but no length change
    return dict(trunc_kv=(kv * (s == 0)).sum() / kv.sum(),
                E_kv_naive=1e6 * c.sum() / kv_naive.sum(),
                acc=c.mean(), trunc=1 - s.mean(), mean_len=n.mean(),
                E_tok=1000 * c.sum() / n.sum(),            # correct per 1k generated tokens
                E_kv=1e6 * c.sum() / kv.sum(),             # correct per million KV-token-steps
                waste=1 - (kv * c).sum() / kv.sum())       # share of KV-token-steps spent on non-correct requests

KEYS = ["acc", "E_tok", "E_kv", "E_kv_naive"]   # higher is better
def rank(vals):  # higher better -> rank 1 best
    order = np.argsort(-np.array(vals), kind="stable")
    r = np.empty(len(vals)); r[order] = np.arange(1, len(vals) + 1); return r

def tau(a, b):
    n = len(a); c = d = 0
    for i, j in itertools.combinations(range(n), 2):
        s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
        c += s > 0; d += s < 0
    return (c - d) / (n * (n - 1) / 2)

lines = []
def P(*a):
    lines.append(" ".join(str(x) for x in a))

P("# G0 results (generated by analyze_g0.py)\n")
# grader validation
P("## Grader check against the accuracies reported in harvest.json\n")
P("| cell | config | mine (%) | reported (%) |\n|---|---|---|---|")
bad = 0
for (model, ds), cs in sorted(cells.items()):
    for cfg in cs:
        mine = 100 * arr(model, ds, cfg, "correct").mean()
        rep = harvest[f"acc_{model}_{ds}_{cfg}"]["summary"]["acc"]
        if abs(mine - rep) > 0.5: bad += 1
        P(f"| {model} {ds} | {cfg} | {mine:.1f} | {rep:.1f} |")
P(f"\nConfigs differing by more than 0.5 point: {bad} of {sum(len(c) for c in cells.values())}.\n")

# how many prompts the policy changed
P("## Prompts where the policy changed the output (same seed, so identical until the first compaction)\n")
P("| cell | config | prompts with compaction | output differs from full cache | n |\n|---|---|---|---|---|")
for (model, ds), cs in sorted(cells.items()):
    for cfg in CFG:
        if cfg in cs and cfg != "fullkv":
            nc = arr(model, ds, cfg, "ncomp") > 0; sm = arr(model, ds, cfg, "same_as_full") == 0
            P(f"| {model} {ds} | {cfg} | {nc.sum()} | {sm.sum()} | {len(nc)} |")

P("\n## Per-config metrics (point estimates)\n")
P("acc = correct and stopped. trunc = share that hit the cap. E_tok = correct answers per 1k generated tokens. E_kv = correct answers per million KV-token-steps (capacity proxy, see PROVENANCE.md). waste = share of KV-token-steps spent on requests that are not correct.\n")
P("| cell | config | acc | trunc | mean len | E_tok | E_kv | E_kv if lengths were unchanged | waste | KV share in truncated runs |\n|---|---|---|---|---|---|---|---|---|---|")
tab = {}
for (model, ds), cs in sorted(cells.items()):
    for cfg in CFG:
        if cfg in cs:
            m = metrics(model, ds, cfg); tab[(model, ds, cfg)] = m
            P(f"| {model} {ds} | {cfg} | {m['acc']:.3f} | {m['trunc']:.2f} | {m['mean_len']:.0f} | {m['E_tok']:.3f} | {m['E_kv']:.3f} | {m['E_kv_naive']:.3f} | {m['waste']:.2f} | {m['trunc_kv']:.2f} |")

# rankings and rank agreement, with prompt-clustered bootstrap
P("\n## Rankings by metric and Kendall tau (prompt bootstrap, 2000 resamples)\n")
P("Rank 1 = best. tau(acc,E_kv) = 1 means the two rankings agree on every pair. Bootstrap resamples prompts, the same prompts for every config (paired).\n")
P("| cell | configs | rank by acc | rank by E_tok | rank by E_kv | rank by E_kv if lengths unchanged | tau(acc,E_kv) [95% CI] | tau(acc,E_tok) [95% CI] | tau(E_kv, E_kv unchanged-length) [95% CI] |\n|---|---|---|---|---|---|---|---|---|")
pair_rows = []
for (model, ds), cs in sorted(cells.items()):
    cfgs = [c for c in CFG if c in cs]
    if ds == "gsm8k":
        pass
    n = len(cs["fullkv"])
    base = {k: [tab[(model, ds, c)][k] for c in cfgs] for k in KEYS}
    t_kv, t_tok, t_nv = [], [], []
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        mm = {c: metrics(model, ds, c, idx) for c in cfgs}
        boots.append(mm)
        a = [mm[c]["acc"] for c in cfgs]; e = [mm[c]["E_kv"] for c in cfgs]; t = [mm[c]["E_tok"] for c in cfgs]
        nv = [mm[c]["E_kv_naive"] for c in cfgs]
        t_kv.append(tau(a, e)); t_tok.append(tau(a, t)); t_nv.append(tau(e, nv))
    ci = lambda x: f"[{np.percentile(x,2.5):.2f}, {np.percentile(x,97.5):.2f}]"
    ra, rt, rk, rn = (rank(base[k]) for k in KEYS)
    fmt = lambda r: " ".join(f"{c}:{int(v)}" for c, v in zip(cfgs, r))
    P(f"| {model} {ds} | {len(cfgs)} | {fmt(ra)} | {fmt(rt)} | {fmt(rk)} | {fmt(rn)} | {tau(base['acc'], base['E_kv']):.2f} {ci(t_kv)} | {tau(base['acc'], base['E_tok']):.2f} {ci(t_tok)} | {tau(base['E_kv'], base['E_kv_naive']):.2f} {ci(t_nv)} |")
    # pairwise
    for a_, b_ in itertools.combinations(cfgs, 2):
        da = np.array([bm[a_]["acc"] - bm[b_]["acc"] for bm in boots])
        de = np.array([bm[a_]["E_kv"] - bm[b_]["E_kv"] for bm in boots])
        pa = tab[(model, ds, a_)]["acc"] - tab[(model, ds, b_)]["acc"]
        pe = tab[(model, ds, a_)]["E_kv"] - tab[(model, ds, b_)]["E_kv"]
        sig = lambda x: (np.percentile(x, 2.5) > 0) or (np.percentile(x, 97.5) < 0)
        if pa == 0 and pe == 0: kind = "tie"
        elif np.sign(pa) == np.sign(pe) or pa == 0: kind = "agree"
        else: kind = "discordant"
        if kind == "discordant" and sig(da) and sig(de): kind = "reversal (both CIs exclude 0)"
        elif kind == "discordant": kind = "discordant, unresolved"
        pair_rows.append((model, ds, a_, b_, pa, pe, da, de, kind))

P("\n## Pairwise: does the sign of the accuracy difference match the sign of the E_kv difference?\n")
P("| cell | A vs B | d acc [CI] | d E_kv [CI] | result |\n|---|---|---|---|---|")
cnt = {}
for model, ds, a_, b_, pa, pe, da, de, kind in pair_rows:
    if ds == "gsm8k": continue
    ci2 = lambda x: f"[{np.percentile(x,2.5):+.3f}, {np.percentile(x,97.5):+.3f}]"
    P(f"| {model} {ds} | {a_} vs {b_} | {pa:+.3f} {ci2(da)} | {pe:+.3f} {ci2(de)} | {kind} |")
    cnt[kind] = cnt.get(kind, 0) + 1
P(f"\nPair counts (gsm8k excluded, see below): {cnt}\n")
P("GSM8K: the policy changed almost no outputs (cache never filled), so every pair ties. Not informative.\n")

# cap sensitivity
P("## Cap sensitivity (re-scoring the same generations under a shorter cap)\n")
P("A run that exceeded the shorter cap counts as truncated. Valid because the cap only stops generation; it cannot change earlier tokens. Ranking by accuracy and by E_kv per cap.\n")
P("| cell | cap | rank by acc | rank by E_kv | acc values | E_kv values |\n|---|---|---|---|---|---|")
for (model, ds), cs in sorted(cells.items()):
    if ds == "gsm8k": continue
    cfgs = [c for c in CFG if c in cs]
    caps = [c for c in (2048, 4096, 8192, 16384, 32768) if c <= MAXNEW[ds]]
    for cap in caps:
        mm = {c: metrics(model, ds, c, None, cap) for c in cfgs}
        ra = rank([mm[c]["acc"] for c in cfgs]); rk = rank([mm[c]["E_kv"] for c in cfgs])
        P(f"| {model} {ds} | {cap} | {' '.join(f'{c}:{int(v)}' for c,v in zip(cfgs,ra))} | {' '.join(f'{c}:{int(v)}' for c,v in zip(cfgs,rk))} | {' '.join(f'{mm[c]['acc']:.2f}' for c in cfgs)} | {' '.join(f'{mm[c]['E_kv']:.2f}' for c in cfgs)} |")

# measured single-stream wall time (not serving)
P("\n## Measured generation wall time in these runs (FlashInfer paged-KV engine of the R-KV repository, page size 1; not a serving measurement)\n")
P("| cell | config | gen_wall_s | output tok/s | correct per 100 s |\n|---|---|---|---|---|")
for (model, ds), cs in sorted(cells.items()):
    for cfg in CFG:
        if cfg in cs and ds != "gsm8k":
            s = harvest[f"acc_{model}_{ds}_{cfg}"]["summary"]
            nc = arr(model, ds, cfg, "correct").sum()
            P(f"| {model} {ds} | {cfg} | {s['gen_wall_s']:.0f} | {s['output_tok_s']:.0f} | {100*nc/s['gen_wall_s']:.2f} |")


# ---------- extra: paired tests on truncation, and rank stability across caps ----------
from math import comb
def mcnemar(a, b):
    n01 = int(((a == 1) & (b == 0)).sum()); n10 = int(((a == 0) & (b == 1)).sum()); n = n01 + n10
    if n == 0: return n01, n10, 1.0
    k = min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n01, n10, p

P("\n## Paired comparison of truncation (cap hit) between configs on the same prompts\n")
P("n10 = prompts truncated under A only, n01 = truncated under B only. Exact McNemar p (two-sided), uncorrected, descriptive only.\n")
P("| cell | A vs B | trunc A | trunc B | n10 | n01 | p |\n|---|---|---|---|---|---|---|")
for (model, ds), cs in sorted(cells.items()):
    if ds == "gsm8k": continue
    for a_, b_ in [("rkv1024", "snapkv1024"), ("rkv512", "rkv2048"), ("fullkv", "rkv512"), ("fullkv", "rkv1024"), ("fullkv", "rkv2048")]:
        if a_ in cs and b_ in cs:
            ta = 1 - arr(model, ds, a_, "stop"); tb = 1 - arr(model, ds, b_, "stop")
            n01, n10, p = mcnemar(tb, ta)   # careful: function counts (a=1,b=0) as first
            n_a_only = int(((ta == 1) & (tb == 0)).sum()); n_b_only = int(((ta == 0) & (tb == 1)).sum())
            P(f"| {model} {ds} | {a_} vs {b_} | {ta.mean():.2f} | {tb.mean():.2f} | {n_a_only} | {n_b_only} | {mcnemar(ta, tb)[2]:.3f} |")

P("\n## Is the accuracy ranking stable across caps? (tau between ranking at a short cap and at the longest cap, prompt bootstrap)\n")
P("| cell | short cap | tau [95% CI] |\n|---|---|---|")
for (model, ds), cs in sorted(cells.items()):
    if ds == "gsm8k": continue
    cfgs = [c for c in CFG if c in cs]; n = len(cs["fullkv"]); top = MAXNEW[ds]
    for cap in (2048, 4096, 8192):
        ts = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            a = [metrics(model, ds, c, idx, cap)["acc"] for c in cfgs]; b = [metrics(model, ds, c, idx, top)["acc"] for c in cfgs]
            ts.append(tau(a, b))
        a0 = [metrics(model, ds, c, None, cap)["acc"] for c in cfgs]; b0 = [metrics(model, ds, c, None, top)["acc"] for c in cfgs]
        P(f"| {model} {ds} | {cap} | {tau(a0, b0):.2f} [{np.percentile(ts,2.5):.2f}, {np.percentile(ts,97.5):.2f}] |")

open(f"{OUT}/G0_results.md", "w").write("\n".join(lines) + "\n")
print("done", len(per_req), "requests")
