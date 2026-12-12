"""Sanity checks for the masking apparatus. Run before any pilot result. Prints PASS/FAIL with numbers."""
import sys, time, copy, json, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from kvmask import Rig, SINK, RECENT
dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[sys.argv[1] if len(sys.argv) > 1 else "fp16"]
rig = Rig(dtype=dtype)
print("dtype", dtype, "| model loaded; mps mem GB:", round(torch.mps.current_allocated_memory() / 1e9, 2))
q = "What is the sum of the first 10 positive even integers?"
ids = rig.encode(q); print("prompt tokens", ids.shape[1])

def plain_run(n):
    """reference: no attention_mask, no position_ids, HF default path"""
    with torch.no_grad():
        out = rig.model(input_ids=ids, use_cache=True); cache = out.past_key_values; lg = out.logits[0, -1].float(); toks = []; L = []
        for _ in range(n):
            nxt = int(torch.argmax(lg)); toks.append(nxt); L.append(lg.cpu())
            out = rig.model(input_ids=torch.tensor([[nxt]], device=rig.dev), past_key_values=cache, use_cache=True)
            cache = out.past_key_values; lg = out.logits[0, -1].float()
    return toks, torch.stack(L)

# ---- speed and memory
t0 = time.time(); toks, L0 = plain_run(100); dt = time.time() - t0
print(f"[speed] plain 100 tokens (eager, no mask) {dt:.1f}s = {100/dt:.1f} tok/s; mps mem GB {torch.mps.current_allocated_memory()/1e9:.2f}")
print("[T0 nan check] NaN logits in plain run:", int(torch.isnan(L0).any()), "| decoded:", rig.tok.decode(toks[:25]))
toks2, L1 = plain_run(100)
noise = (L0 - L1).abs().max().item()
print(f"[T0 determinism] plain run repeated: tokens identical={toks==toks2}, max|logit diff|={noise:.2e}")

# ---- T1 all-visible mask == unmodified
for pol in ["full"]:
    t0 = time.time(); r = rig.generate(ids, policy="full", max_new=100, stop_on_eos=False); dt = time.time() - t0
    same = r["gen"][:100] == toks
    print(f"[T1 all-visible mask] tokens identical to plain={same}; {100/dt:.1f} tok/s (custom loop)")
    # logits comparison: rerun with forced tokens and capture last logits is covered by token equality + T3 below

# ---- schedule from random policy, used for T2/T3/T4
rr = rig.generate(ids, policy="random", budget=ids.shape[1] + 20, seed=1, max_new=120, stop_on_eos=False)
nev = sum(len(v) for v in rr["evicted"].values()); print(f"[T2 setup] random policy at budget {ids.shape[1]+20}: evicted {nev} entries over 120 steps; first evictions {list(rr['evicted'].items())[:3]}")
sched = {int(k): v for k, v in rr["evicted"].items()}

# T2: masked vs physically deleted cache, same schedule, per-step logits
def run_masked(sched, forced, n):
    L = []
    P = ids.shape[1]
    with torch.no_grad():
        out = rig.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True); cache = out.past_key_values; lg = out.logits[0, -1].float()
        vis = np.ones(P, bool)
        for t in range(n):
            L.append(lg.cpu()); nxt = forced[t]
            vis = np.append(vis, True)
            lg, cache, _ = rig.step(nxt, P + t, torch.tensor(vis, device=rig.dev), cache, False)
            for p in sched.get(t, []): vis[p] = False
    return torch.stack(L)

def run_physical(sched, forced, n):
    L = []; P = ids.shape[1]
    with torch.no_grad():
        out = rig.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True); cache = out.past_key_values; lg = out.logits[0, -1].float()
        keep = list(range(P))   # absolute positions currently in the cache
        for t in range(n):
            L.append(lg.cpu()); nxt = forced[t]
            keep.append(P + t)
            o = rig.model(input_ids=torch.tensor([[nxt]], device=rig.dev), position_ids=torch.tensor([[P + t]], device=rig.dev),
                          attention_mask=torch.ones(1, len(keep), dtype=torch.long, device=rig.dev), past_key_values=cache, use_cache=True)
            lg = o.logits[0, -1].float(); cache = o.past_key_values
            ev = set(sched.get(t, []))
            if ev:
                idx = torch.tensor([i for i, p in enumerate(keep) if p not in ev], device=rig.dev)
                for layer in cache.layers:
                    layer.keys = layer.keys.index_select(2, idx); layer.values = layer.values.index_select(2, idx)
                keep = [p for p in keep if p not in ev]
    return torch.stack(L)

forced = rr["gen"][:120]
Lm = run_masked(sched, forced, 120); Lp = run_physical(sched, forced, 120)
d = (Lm - Lp).abs().max(1).values
print(f"[T2 mask vs physical removal] 120 steps with {nev} evictions: max|logit diff| overall={d.max():.3e} (noise floor {noise:.1e}); argmax agree={(Lm.argmax(1)==Lp.argmax(1)).float().mean():.3f}")
# control: masked vs full-cache logits should differ
Lf = run_masked({}, forced, 120); d2 = (Lm - Lf).abs().max(1).values
print(f"[T2 control] masked vs all-visible: max diff={d2.max():.3e} (should exceed the T2 diff)")

# T3: attention weight on masked positions is zero; after restore it is nonzero
with torch.no_grad():
    P = ids.shape[1]
    out = rig.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True); cache = out.past_key_values
    vis = np.ones(P, bool); vis = np.append(vis, True); vis[5:15] = False
    o = rig.model(input_ids=torch.tensor([[forced[0]]], device=rig.dev), position_ids=torch.tensor([[P]], device=rig.dev),
                  attention_mask=torch.tensor(vis, device=rig.dev).long()[None], past_key_values=copy.deepcopy(cache), use_cache=True, output_attentions=True)
    att = torch.stack([x[0, :, -1, :].float() for x in o.attentions])  # layers, heads, T
    print(f"[T3 exclusion] max attention weight on masked positions = {att[:, :, 5:15].max():.3e}; mean attention on visible = {att[:, :, ~torch.tensor(vis)==False].mean():.3e}")
    vis2 = vis.copy(); vis2[5:15] = True
    o2 = rig.model(input_ids=torch.tensor([[forced[0]]], device=rig.dev), position_ids=torch.tensor([[P]], device=rig.dev),
                   attention_mask=torch.tensor(vis2, device=rig.dev).long()[None], past_key_values=copy.deepcopy(cache), use_cache=True, output_attentions=True)
    att2 = torch.stack([x[0, :, -1, :].float() for x in o2.attentions])
    o3 = rig.model(input_ids=torch.tensor([[forced[0]]], device=rig.dev), past_key_values=copy.deepcopy(cache), use_cache=True)
    print(f"[T3 restore] after unmasking, attention on restored positions: max={att2[:, :, 5:15].max():.3e} (>0 expected); logits vs no-mask path max diff={(o2.logits-o3.logits).abs().max():.2e}")

# T4: paired fork / replay: teacher-forced replay of prefix with the same schedule reproduces the original continuation
sp = 60
r_full = rig.generate(ids, policy="random", budget=ids.shape[1] + 20, seed=1, max_new=120, stop_on_eos=False)
r_rep = rig.generate(ids, policy="random", budget=ids.shape[1] + 20, seed=1, max_new=120, stop_on_eos=False, forced=r_full["gen"][:sp])
print(f"[T4 fork] identical seeds/prefix: tokens identical={r_full['gen']==r_rep['gen']}; eviction schedules identical={r_full['evicted']==r_rep['evicted']}")
# T4b: fork with a restoration event diverges only at/after the restore step
restore = {sp: list(next(iter(r_full['evicted'].values())))}
r_res = rig.generate(ids, policy="random", budget=ids.shape[1] + 20, seed=1, max_new=120, stop_on_eos=False, restore=restore)
fd = next((i for i, (a, b) in enumerate(zip(r_full["gen"], r_res["gen"])) if a != b), None)
print(f"[T4b restore fork] restore at step {sp}: first differing token index = {fd} (must be >= {sp+1} or None)")
print("mps mem GB at end:", round(torch.mps.current_allocated_memory() / 1e9, 2), "driver:", round(torch.mps.driver_allocated_memory() / 1e9, 2))
