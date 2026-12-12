"""KV-eviction-by-masking apparatus (private pilot). Eviction = attention mask over a full cache; positions never change.
Simulates removal of accessible KV information. Does NOT release memory and says nothing about serving efficiency.
Policies: 'full', 'score' (H2O-style accumulated attention, global across layers/heads), 'random' (same eligibility, same budget).
Always protected: first SINK tokens and last RECENT tokens. Budget counts visible tokens (prompt included).
"""
import os, time, copy, json
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
SINK, RECENT = 4, 32

class Rig:
    def __init__(self, dtype=torch.float16, device="mps", attn="eager"):
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, attn_implementation=attn).to(device).eval()
        self.dev = device; self.dtype = dtype
        self.eos = self.tok.eos_token_id
    def encode(self, question):
        msgs = [{"role": "user", "content": question + "\nPlease reason step by step, and put your final answer within \\boxed{}."}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if not isinstance(ids, torch.Tensor): ids = ids["input_ids"]
        return ids.to(self.dev)

    @torch.no_grad()
    def step(self, tok_id, pos, vis, cache, want_attn):
        """one decode step. vis: bool tensor over all positions incl. the new one."""
        out = self.model(input_ids=torch.tensor([[tok_id]], device=self.dev), position_ids=torch.tensor([[pos]], device=self.dev),
                         attention_mask=vis.to(torch.long)[None], past_key_values=cache, use_cache=True, output_attentions=want_attn)
        a = None
        if want_attn:  # mean over layers and heads of the new token's attention row
            a = torch.stack([x[0, :, -1, :].float().mean(0) for x in out.attentions]).mean(0).cpu().numpy()
        return out.logits[0, -1].float(), out.past_key_values, a

    @torch.no_grad()
    def generate(self, input_ids, policy="full", budget=None, seed=0, max_new=2048, restore=None, record_every=1,
                 forced=None, schedule=None, stop_on_eos=True, temperature=0.0, top_p=0.95, noise_seed=0):
        """restore: dict {step: list of positions to unmask}. forced: list of token ids to teacher-force (for fork checks).
        schedule: dict {step: list of positions to evict} (replays a recorded eviction schedule, overrides policy)."""
        rng = np.random.default_rng(seed)
        U = np.random.default_rng(10_000 + noise_seed).random(max_new)  # common random numbers: same uniform per step index in every arm
        P = input_ids.shape[1]
        out = self.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=True, output_attentions=(policy == "score"))
        cache = out.past_key_values; logits = out.logits[0, -1].float()
        score = np.zeros(P)
        if policy == "score":  # prompt-phase score: attention received by the last prompt row (cheap, documented)
            a = torch.stack([x[0, :, -1, :].float().mean(0) for x in out.attentions]).mean(0).cpu().numpy(); score = a.copy()
        vis = torch.ones(P, dtype=torch.bool, device=self.dev); visn = np.ones(P, bool)
        gen, rec = [], []
        evicted_log = {}
        for t in range(max_new):
            probs = torch.softmax(logits, -1)
            if forced is not None and t < len(forced): nxt = int(forced[t])
            elif temperature <= 0: nxt = int(torch.argmax(logits))
            else:
                pt = torch.softmax(logits / temperature, -1); sp, si = torch.sort(pt, descending=True); cs = torch.cumsum(sp, 0)
                keep = (cs - sp) < top_p; sp = sp * keep; sp = sp / sp.sum(); cs = torch.cumsum(sp, 0).cpu().numpy()
                nxt = int(si[int(min(np.searchsorted(cs, U[t]), len(cs) - 1))])
            ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
            rec.append((nxt, float(probs[self.eos]), float(probs[nxt]), ent, int(visn.sum())))
            gen.append(nxt)
            if stop_on_eos and nxt == self.eos: break
            pos = P + t
            visn = np.append(visn, True); score = np.append(score, 0.0)
            vis = torch.cat([vis, torch.ones(1, dtype=torch.bool, device=self.dev)])
            logits, cache, a = self.step(nxt, pos, vis, cache, policy == "score")
            if a is not None: score += a
            # restore events (applied for the NEXT step)
            if restore and t in restore:
                for p in restore[t]: visn[p] = True
                vis = torch.tensor(visn, device=self.dev)
            # eviction decisions for next step
            ev = []
            if schedule is not None:
                ev = schedule.get(t, [])
            elif policy in ("score", "random") and visn.sum() > budget:
                n_over = int(visn.sum() - budget); T = len(visn)
                elig = np.where(visn & (np.arange(T) >= SINK) & (np.arange(T) < T - RECENT))[0]
                if len(elig) > 0:
                    k = min(n_over, len(elig))
                    ev = list(elig[np.argsort(score[elig])[:k]]) if policy == "score" else list(rng.choice(elig, k, replace=False))
            if ev:
                for p in ev: visn[p] = False
                vis = torch.tensor(visn, device=self.dev); evicted_log[t] = [int(p) for p in ev]
        return dict(gen=gen, rec=rec, P=P, evicted=evicted_log, visible_final=visn, cache=cache, logits=logits)
