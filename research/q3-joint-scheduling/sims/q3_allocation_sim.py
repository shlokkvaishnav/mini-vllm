"""Q3 exploratory: allocation of a shared sample budget across questions using stored answer pools
(500 MATH-500 questions x 24 Qwen2.5-7B answers). Value = plurality-vote accuracy. CPU only.
Compares: uniform, 1-step greedy on marginal gain (valid only for concave gains), exact DP (oracle knows G_q),
and observable-signal sequential stopping (margin rule). Answers with no extraction count as distinct junk answers.
"""
import json, collections, random, sys
import numpy as np
D = "/Users/shlokkvaishnav/Documents/Projects/scaffold-equivalence-audit/data/widened_audit/cell_B/"
gold = {x["q"]: x["gold"] for x in json.load(open(D + "questions.json"))}
pool = collections.defaultdict(list)
for l in open(D + "pool_0.jsonl"):
    r = json.loads(l); pool[r["q"]].append(r["answer"])
Q = sorted(pool); NMAX = 12; rng = random.Random(7)
def plurality_correct(ans, g):
    c = collections.Counter(a if a is not None else object() for a in ans)
    top = max(c.values()); tops = [a for a, v in c.items() if v == top]
    return 1.0 if (rng.choice(tops) == g) else 0.0
# G[q][n] for n=0..NMAX ; G[q][0]=0
G = np.zeros((len(Q), NMAX + 1))
for i, q in enumerate(Q):
    from_ = pool[q]
    for n in range(1, NMAX + 1):
        G[i, n] = np.mean([plurality_correct(rng.sample(from_, n), gold[q]) for _ in range(300)])
G2 = np.zeros_like(G)  # independent MC draws, used only to EVALUATE allocations chosen on G (removes winner's-curse bias)
for i, q in enumerate(Q):
    for n in range(1, NMAX + 1):
        G2[i, n] = np.mean([plurality_correct(rng.sample(pool[q], n), gold[q]) for _ in range(300)])
conc = sum(np.all(np.diff(G[i], 2) <= 1e-9) for i in range(len(Q)))
print("questions with concave G_q(n) on 0..12 (MC noise included):", conc, "of", len(Q))
# aggregate non-concavity: mean marginal gain by step
print("mean marginal gain n->n+1 (all questions):", np.round(np.diff(G.mean(0)), 4))
def dp(B):
    """exact max sum G_q(n_q) s.t. sum n_q <= B (choice made on G). Returns (in-sample value, held-out value on G2)."""
    best = np.full(B + 1, -1e9); best[0] = 0.0; best = np.maximum.accumulate(np.where(np.arange(B+1)>=0, np.maximum(best, 0), 0)) * 0
    choice = np.zeros((len(Q), B + 1), np.int8)
    for i in range(len(Q)):
        new = np.full(B + 1, -1e9); arg = np.zeros(B + 1, np.int8)
        for n in range(NMAX + 1):
            cand = np.full(B + 1, -1e9); cand[n:] = best[:B + 1 - n] + G[i, n]
            better = cand > new; new = np.where(better, cand, new); arg = np.where(better, n, arg)
        best = new; choice[i] = arg
    b = B; held = 0.0
    for i in range(len(Q) - 1, -1, -1):
        n = int(choice[i, b]); held += G2[i, n]; b -= n
    return best[B] / len(Q), held / len(Q)
def greedy1(B):
    n = np.zeros(len(Q), int); 
    for _ in range(B):
        gain = np.where(n < NMAX, G[np.arange(len(Q)), np.minimum(n + 1, NMAX)] - G[np.arange(len(Q)), n], -1)
        j = int(np.argmax(gain)); n[j] += 1
    return G2[np.arange(len(Q)), n].mean()
def uniform(b): return G2[:, b].mean()
def margin_stop(b_avg, margin, nmax=NMAX, reps=20):
    accs = []; used = []
    for _ in range(reps):
        a = 0; u = 0
        for i, q in enumerate(Q):
            seq = rng.sample(pool[q], nmax); c = collections.Counter(); n = 0
            while n < nmax:
                x = seq[n]; c[x if x is not None else ("none", n)] += 1; n += 1
                v = sorted(c.values(), reverse=True)
                if n >= 2 and (v[0] - (v[1] if len(v) > 1 else 0)) >= margin: break
            top = max(c.values()); tops = [k for k, w in c.items() if w == top]
            a += (rng.choice(tops) == gold[q]); u += n
        accs.append(a / len(Q)); used.append(u / len(Q))
    return np.mean(accs), np.mean(used)
print("\nbudget(avg samples/question)  uniform  greedy1  DP-oracle(in-sample, held-out)  [all but DP in-sample are held-out]")
for b in [2, 3, 4, 6]:
    B = b * len(Q)
    d=dp(B); print(f"{b:>3}                      {uniform(b):.4f}  {greedy1(B):.4f}  {d[0]:.4f}, {d[1]:.4f}")
print("\nobservable margin-stop (cap 12): margin -> (accuracy, avg samples)  | DP-oracle and uniform at the same avg samples")
for m in [2, 3, 4]:
    acc, used = margin_stop(None, m)
    B = int(round(used * len(Q)))
    uni = np.interp(used, range(1, NMAX + 1), [G2[:, n].mean() for n in range(1, NMAX + 1)])
    print(f"margin {m}: acc {acc:.4f} avg {used:.2f} | uniform {uni:.4f} | DP-oracle held-out {dp(B)[1]:.4f}")
