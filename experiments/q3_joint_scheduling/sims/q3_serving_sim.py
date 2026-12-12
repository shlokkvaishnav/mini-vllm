"""Q3 minimal discrete-event model: reasoning requests (several sampled trajectories each) share one continuous-batching engine.
ILLUSTRATIVE ONLY: step-time model tau(b) = A + C*b and the capacity/deadline numbers are ASSUMED, not measured. Trajectory lengths
and correctness come from the stored pools (500 questions x 24 Qwen2.5-7B samples, 1024-token cap). Value = plurality-vote correctness
at the request deadline (no completed sample = wrong).
Mechanisms toggled independently so interactions can be read off:
  stop  : cancel a request's remaining trajectories once the vote margin >= M  (reasoning-layer rule)
  prio  : engine slots go to trajectories of requests with fewer launched trajectories first (breadth first); else FIFO by arrival
  ddl   : cancel/skip all trajectories of a request after its deadline (serving-layer deadline awareness)
"""
import json, collections, random, itertools, sys
import numpy as np
D0 = "/Users/shlokkvaishnav/Documents/Projects/scaffold-equivalence-audit/data/widened_audit/cell_B/"
gold = {x["q"]: x["gold"] for x in json.load(open(D0 + "questions.json"))}
pool = collections.defaultdict(list)
for l in open(D0 + "pool_0.jsonl"):
    r = json.loads(l); pool[r["q"]].append((r["out_tokens"], r["answer"]))
QS = sorted(pool)
A, C, CMAX, DEADLINE, N, M = 0.020, 0.0010, 32, 60.0, 4, 2

def simulate(rate, stop, prio, ddl, seed, nreq=400):
    rnd = random.Random(seed)
    t = 0.0; arr = []
    for i in range(nreq):
        t += rnd.expovariate(rate); q = rnd.choice(QS); s = rnd.sample(pool[q], len(pool[q]))[:N]
        arr.append(dict(id=i, t=t, q=q, samples=s, launched=0, done=[], live=set(), cancelled=False, answered=False))
    ai = 0; now = 0.0; pending = []; active = []  # active: [req, sample_idx, remaining]
    tokens_used = 0; reqs = {r["id"]: r for r in arr}
    def margin_ok(r):
        c = collections.Counter(a if a is not None else ("none", k) for k, a in enumerate(r["done"]))
        v = sorted(c.values(), reverse=True)
        return len(r["done"]) >= 2 and (v[0] - (v[1] if len(v) > 1 else 0)) >= M
    while True:
        while ai < len(arr) and arr[ai]["t"] <= now:
            r = arr[ai]; ai += 1
            for j in range(N): pending.append((r, j))
        if ddl:
            pending = [(r, j) for r, j in pending if now < r["t"] + DEADLINE]
            active = [a for a in active if now < a[0]["t"] + DEADLINE]
        pending = [(r, j) for r, j in pending if not r["cancelled"]]
        active = [a for a in active if not a[0]["cancelled"]]
        free = CMAX - len(active)
        if free > 0 and pending:
            order = sorted(pending, key=lambda x: (x[0]["launched"], x[0]["t"])) if prio else sorted(pending, key=lambda x: (x[0]["t"], x[1]))
            take = order[:free]; tk = set(id(x) for x in take)
            pending = [x for x in pending if id(x) not in tk]
            for r, j in take:
                r["launched"] += 1; active.append([r, j, r["samples"][j][0]])
        if not active:
            if ai >= len(arr) and not pending: break
            now = arr[ai]["t"] if ai < len(arr) else now + 1.0
            continue
        dt = A + C * len(active); now += dt; tokens_used += len(active)
        nxt = []
        for a in active:
            a[2] -= 1
            if a[2] <= 0:
                r = a[0]
                if now <= r["t"] + DEADLINE or not ddl:
                    r["done"].append((r["samples"][a[1]][1], now))
                    r["live"].discard(a[1])
                    if stop and margin_ok2(r): r["cancelled"] = True
            else: nxt.append(a)
        active = nxt
    # accounting (denominator = ALL arriving requests unless stated)
    cat = collections.Counter(); corr = 0
    for r in arr:
        got = [a for a, tt in r["done"] if tt <= r["t"] + DEADLINE]
        if not got:
            # why no answer: nothing launched / launched but unfinished at deadline
            cat["no_answer:never_started" if r["launched"] == 0 else "no_answer:started_unfinished"] += 1; continue
        c = collections.Counter(a if a is not None else ("none", k) for k, a in enumerate(got)); top = max(c.values())
        tops = [k for k, v in c.items() if v == top]; ok = (rnd.choice(tops) == gold[r["q"]]); corr += ok
        cat["answered_correct" if ok else "answered_incorrect"] += 1
    return dict(acc_all=corr / nreq, acc_answered=corr / max(1, nreq - sum(v for k, v in cat.items() if k.startswith("no_answer"))),
                tok=tokens_used / nreq, **{k: v / nreq for k, v in cat.items()})

def margin_ok2(r):
    answers = [a for a, _ in r["done"]]
    c = collections.Counter(a if a is not None else ("none", k) for k, a in enumerate(answers))
    v = sorted(c.values(), reverse=True)
    return len(answers) >= 2 and (v[0] - (v[1] if len(v) > 1 else 0)) >= M

def run_table(subset=None, label="all 500 questions"):
    global QS
    full = sorted(pool); QS = subset if subset is not None else full
    print(f"\n#### workload: {label} ({len(QS)} questions); assumed tau(b)={A}+{C}*b, CMAX={CMAX}, deadline={DEADLINE}s, N={N}, M={M}")
    print("rate | stop prio ddl | acc_all acc_answered | answered_correct answered_incorrect no_answer:never_started no_answer:started_unfinished | tok/req")
    for rate in [0.10, 0.30, 0.45]:
        for stop, prio, ddl in itertools.product([0, 1], repeat=3):
            res = [simulate(rate, stop, prio, ddl, sd) for sd in range(4)]
            g = lambda k: np.mean([r.get(k, 0.0) for r in res])
            print(f"{rate:4.2f} | {stop} {prio} {ddl} | {g('acc_all'):.3f} {g('acc_answered'):.3f} | {g('answered_correct'):.3f} {g('answered_incorrect'):.3f} {g('no_answer:never_started'):.3f} {g('no_answer:started_unfinished'):.3f} | {g('tok'):.0f}", flush=True)

if __name__ == "__main__":
    run_table()
    lv = {x["q"]: x["level"] for x in json.load(open(D0 + "questions.json"))}
    run_table([q for q in sorted(pool) if lv[q] >= 4], "PRE-SPECIFIED by MATH level >= 4 (not by outcome)")
