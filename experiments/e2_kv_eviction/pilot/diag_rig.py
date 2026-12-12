"""Diagnostic D2: is our decode loop (Rig) equivalent to standard HF? (a) teacher-force an HF-generated trace through Rig and compare per-token log-probs with a single parallel HF forward pass; (b) sample with Rig on prompts where HF generate terminated, several noise seeds.
Raw outputs go to diag/ with unique names, read-only."""
import sys, os, json, glob, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kvmask import Rig
rig = Rig(dtype=torch.bfloat16)
Q = {x["q"]: x for x in json.load(open("/Users/shlokkvaishnav/Documents/Projects/scaffold-equivalence-audit/data/widened_audit/cell_B/questions.json"))}
def save(name, d):
    fn = f"diag/{name}_{time.strftime('%Y%m%dT%H%M%S')}.json"; json.dump(d, open(fn, "w")); os.chmod(fn, 0o444); return fn
for qid in (246, 121):
    ref = json.load(open(sorted(glob.glob(f"diag/hf_q{qid}_cap4096_*.json"))[-1])); g = ref["gen"]
    ids = rig.encode(Q[qid]["question"])
    # (a)
    r = rig.generate(ids, policy="full", forced=g, max_new=len(g), stop_on_eos=False)
    lp_rig = np.log(np.array([x[2] for x in r["rec"]]).clip(1e-12))
    full = torch.cat([ids, torch.tensor([g], device=ids.device)], 1)
    with torch.no_grad(): lg = rig.model(full).logits[0, ids.shape[1] - 1:-1].float()
    lp_hf = torch.log_softmax(lg, -1).gather(1, torch.tensor(g, device=lg.device)[:, None])[:, 0].cpu().numpy()
    d = np.abs(lp_rig - lp_hf); arg_ok = None
    print(f"(a) q{qid} teacher-forced {len(g)} tokens: mean|dlogp| {d.mean():.4f} p95 {np.percentile(d,95):.3f} max {d.max():.2f}; mean logp rig {lp_rig.mean():.4f} hf-forward {lp_hf.mean():.4f}; p_eos at final token rig {r['rec'][-1][1]:.3f}", flush=True)
    save(f"rigcheck_q{qid}", dict(lp_rig=lp_rig.tolist(), lp_hf=lp_hf.tolist()))
    # (b)
    for ns in (1, 2):
        t0 = time.time(); r = rig.generate(ids, policy="full", max_new=1800, temperature=0.6, top_p=0.95, noise_seed=500 + ns)
        n = len(r["gen"]); eos = r["gen"][-1] == rig.eos; ent = np.mean([x[3] for x in r["rec"]])
        print(f"(b) q{qid} rig sampling noise_seed {500+ns}: n_gen {n} eos {eos} mean entropy {ent:.3f} ({n/(time.time()-t0):.1f} tok/s); HF generate on same prompt: n_gen {ref['n_gen']} eos {ref['eos']} mean -logp(sampled) hf {-np.mean(lp_hf):.3f} vs rig {-np.mean([np.log(max(x[2],1e-12)) for x in r['rec']]):.3f}", flush=True)
        save(f"rigsample_q{qid}_ns{500+ns}", dict(gen=r["gen"], text=rig.tok.decode(r["gen"]), p_eos=[x[1] for x in r["rec"]], ent=[x[3] for x in r["rec"]], eos=bool(eos)))
