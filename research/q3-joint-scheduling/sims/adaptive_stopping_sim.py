import json, random, collections, statistics as st
D='/Users/shlokkvaishnav/Documents/Projects/scaffold-equivalence-audit/data/widened_audit/cell_B/'
gold={q['q']:q['gold'] for q in json.load(open(D+'questions.json'))}
pool=collections.defaultdict(list)
for l in open(D+'pool_0.jsonl'):
    d=json.loads(l); pool[d['q']].append((d['answer'],d['out_tokens']))
qs=sorted(pool); assert all(len(pool[q])==24 for q in qs)
def vote(ans):
    c=collections.Counter(a for a in ans if a not in (None,''))
    return c.most_common(1)[0][0] if c else None
R=300; rng=random.Random(0)
perms={q:[rng.sample(range(24),24) for _ in range(R)] for q in qs}
def fixed(N):
    acc=tok=0
    for q in qs:
        for p in perms[q]:
            s=[pool[q][i] for i in p[:N]]
            acc+= vote([a for a,_ in s])==gold[q]; tok+=sum(t for _,t in s)
    n=len(qs)*R; return acc/n, tok/n
def adaptive(d,minn=2,maxn=24):
    acc=tok=ns=0
    for q in qs:
        for p in perms[q]:
            ans=[];t=0
            for k,i in enumerate(p[:maxn],1):
                a,o=pool[q][i]; ans.append(a); t+=o
                c=collections.Counter(x for x in ans if x not in (None,'')).most_common(2)
                lead=(c[0][1]-(c[1][1] if len(c)>1 else 0)) if c else 0
                if k>=minn and lead>=d: break
            acc+= vote(ans)==gold[q]; tok+=t; ns+=k
    n=len(qs)*R; return acc/n, tok/n, ns/n
print("single-sample acc, tokens", fixed(1))
print("fixed N: N acc tokens")
for N in (1,2,3,4,6,8,12,16,24):
    a,t=fixed(N); print(N, round(a,4), round(t,1))
print("adaptive lead>=d: d acc tokens mean_samples")
for d in (2,3,4,5,6):
    a,t,n=adaptive(d); print(d, round(a,4), round(t,1), round(n,2))
