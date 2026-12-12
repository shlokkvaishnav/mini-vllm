"""G1 trace recorder. Reads the indices that R-KV and H2O already compute. Changes no decision.

Needs the one-line hook of rkv_trace.patch (`self._g1_last = (indices, kv_cache_len)` after the top-k).
For every compaction of every layer it maps the kept cache slots back to absolute token positions,
for every request in the batch and every KV head. Absolute position 0 = first slot of the padded batch row.
"""
import numpy as np
import torch


class LayerRecorder:
    """Wraps `kv_cluster.update_kv` of one layer. Call `reset(bsz)` before every `generate()`."""

    def __init__(self, kv_cluster, layer_idx, sink, kind="topk"):
        """kind "topk": R-KV (reads the patch hook). kind "streaming": StreamingLLM (sink + recent window; no hook needed)."""
        self.c, self.layer, self.sink, self.kind = kv_cluster, layer_idx, sink, kind
        self.orig = kv_cluster.update_kv
        kv_cluster.update_kv = self.update_kv
        self.reset(0)

    def reset(self, bsz):
        self.slot_abs = None          # (bsz, heads, budget): absolute position of each cache slot, in cache order
        self.total = 0                # tokens seen by this layer (kept or evicted)
        self.c._g1_last = None

    def _pre(self, L, bsz, heads, device):
        if self.slot_abs is None:
            self.total = L
            return torch.arange(L, device=device).expand(bsz, heads, L)
        n_new = L - self.slot_abs.shape[-1]
        new = torch.arange(self.total, self.total + n_new, device=device).expand(bsz, heads, n_new)
        self.total += n_new
        return torch.cat([self.slot_abs, new], dim=-1)

    def update_kv(self, key_states, query_states, value_states):
        out = self.orig(key_states, query_states, value_states)
        if self.kind == "streaming":
            L = key_states.shape[-2]
            if L >= self.c.budget:
                bsz, heads = key_states.shape[0], key_states.shape[1]
                pre = self._pre(L, bsz, heads, key_states.device)
                first, local = self.c.first_tokens, self.c.budget - self.c.first_tokens
                self._store(torch.cat([pre[..., :first], pre[..., -local:]], dim=-1))
            return out
        last = getattr(self.c, "_g1_last", None)
        if last is not None:
            self.c._g1_last = None
            idx, L = last                                   # idx: (bsz, heads, budget - window), slots of the pre-compaction cache
            bsz, heads, _ = idx.shape
            pre = self._pre(L, bsz, heads, idx.device)
            kept = torch.cat([pre.gather(2, idx), pre[..., -self.c.window_size:]], dim=-1)   # same order as the new cache
            self._store(kept)
        return out

    def _store(self, kept):
        self.slot_abs = kept
        self.sink.add(self.layer, self.total, kept.to("cpu", torch.int32).numpy())


class TraceSink:
    """Collects (event total length, layer, kept positions) for a whole batch. Writes one npz per request."""

    def __init__(self, n_layers):
        self.n_layers = n_layers
        self.ev = {}                  # total -> {layer: array (bsz, heads, K)}

    def add(self, layer, total, kept):
        self.ev.setdefault(total, {})[layer] = kept

    def clear(self):
        self.ev = {}

    def request_arrays(self, b, pad_len, prompt_len, n_gen):
        """Arrays for batch row b. Positions are re-based so the first real prompt token is 0.
        Events after the request ended are dropped. Returns (event_total_len, kept[E, L, H, K] uint16)."""
        totals, blocks = [], []
        for total in sorted(self.ev):
            layers = self.ev[total]
            if len(layers) != self.n_layers:
                continue
            if total - pad_len > prompt_len + n_gen + 1:
                continue                                       # request already finished (its row was padding)
            k = np.stack([layers[l][b] for l in range(self.n_layers)])        # (L, H, K)
            k = np.sort(k - pad_len, axis=-1)                                 # pad slots become negative
            totals.append(total - pad_len)
            blocks.append(k)
        if not totals:
            return np.zeros(0, np.int32), np.zeros((0, self.n_layers, 0, 0), np.int32)
        return np.array(totals, np.int32), np.stack(blocks).astype(np.int32)

    @staticmethod
    def save(path, totals, kept, meta):
        pad_dropped = kept.copy()
        pad_dropped[pad_dropped < 0] = -1                                       # keep the marker for left padding slots
        np.savez_compressed(path, event_total_len=totals, kept=pad_dropped.astype(np.int16), **meta)
