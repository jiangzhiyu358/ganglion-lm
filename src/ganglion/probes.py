"""In-sequence long-range memory probes (capability track).

AR (associative recall): m key-value pairs embedded in filler, then a key is re-shown;
target = its value at the final position. Measures cross-distance retrieval at 2k/8k/16k.
Keys/values use reserved high token ids (outside corpus-usage region is not guaranteed with
char vocab; we instead use ids sampled from the tail of vocab and treat any collision as
noise -- acceptable at v0 since we only track *relative* differences across arms).
"""

import numpy as np
import torch


def make_ar_batch(rng, vocab, seq_len, n_pairs, batch=8, lo=3):
    """One sample: [filler..., k1 v1, k2 v2, ..., filler..., kq] -> predict vq at last pos."""
    usable = vocab - lo - 1
    ids = rng.integers(lo, lo + usable, size=(batch, 2 * n_pairs))      # (k,v) pairs; query reuses first key
    x = np.zeros((batch, seq_len), dtype=np.int64)
    y = np.full((batch, seq_len), -100, dtype=np.int64)
    filler = rng.integers(lo, lo + usable, size=(batch, seq_len - 2 * n_pairs - 1))
    for b in range(batch):
        pairs = np.concatenate([ids[b, 0::2][:, None], ids[b, 1::2][:, None]], axis=1).reshape(-1)
        pos = seq_len - 2 * n_pairs - 1
        x[b, :pos] = filler[b]
        x[b, pos : pos + 2 * n_pairs] = pairs
        x[b, -1] = ids[b, 0]              # query = first key
        y[b, -1] = ids[b, 1]              # its value
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def probe_ar_acc(model, vocab, seq_len, n_pairs, trials=8, batch=8, device="cuda", dtype=torch.bfloat16):
    model.eval()
    rng = np.random.default_rng(1234)
    hits = tot = 0
    for _ in range(trials):
        x, y = make_ar_batch(rng, vocab, seq_len, n_pairs, batch=batch)
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=dtype):
            logits, _ = model(x)
        pred = logits[:, -1].argmax(-1)
        hits += (pred == y[:, -1]).sum().item()
        tot += batch
    return hits / tot


def make_pattern_batch(rng, vocab, seq_len, period, batch=8, lo=3):
    """Periodic continuation: a repeating random pattern; last token must be predicted.
    Pure local-structure probe (conv should ace it; attention at small scale less so)."""
    usable = vocab - lo - 1
    x = np.zeros((batch, seq_len), dtype=np.int64)
    y = np.full((batch, seq_len), -100, dtype=np.int64)
    for b in range(batch):
        pat = rng.integers(lo, lo + usable, size=period)
        cont = np.resize(pat, seq_len)      # continuation of the periodic pattern
        x[b, : seq_len - 1] = cont[: seq_len - 1]
        y[b, -1] = cont[seq_len - 1]
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def probe_pattern_acc(model, vocab, seq_len=256, period=5, trials=8, batch=8, device="cuda", dtype=torch.bfloat16):
    model.eval()
    rng = np.random.default_rng(4321)
    hits = tot = 0
    for _ in range(trials):
        x, y = make_pattern_batch(rng, vocab, seq_len, period, batch=batch)
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=dtype):
            logits, _ = model(x)
        pred = logits[:, -1].argmax(-1)
        hits += (pred == y[:, -1]).sum().item()
        tot += batch
    return hits / tot


def make_overwrite_batch(rng, vocab, seq_len, n_keys, batch=8, lo=3):
    """State-update probe (multi-query): n_keys bound to old values in segment 1, the
    SAME keys re-bound to new values in segment 2; the final n_keys positions replay
    every key -> each query position is supervised with its LATEST value (dense signal).
    Attention can match-then-prefer-recency; constant-state SSMs smear the two bindings;
    delta-rule overwrite is built for this. stale = predicting the OLD value (failed
    update rather than failed retrieval)."""
    usable = vocab - lo - 1
    keys = rng.integers(lo, lo + usable, size=(batch, n_keys))
    v_old = rng.integers(lo, lo + usable, size=(batch, n_keys))
    v_new = rng.integers(lo, lo + usable, size=(batch, n_keys))
    x = np.zeros((batch, seq_len), dtype=np.int64)
    y = np.full((batch, seq_len), -100, dtype=np.int64)
    stale = np.zeros((batch, n_keys), dtype=np.int64)
    span = (seq_len - n_keys) // 2
    for b in range(batch):
        x[b] = rng.integers(lo, lo + usable, size=(seq_len,))
        s1, s2 = 8, span + n_keys + 8            # two re-binding blocks, gap between
        for off in range(n_keys):
            x[b, s1 + 2 * off], x[b, s1 + 2 * off + 1] = keys[b, off], v_old[b, off]
            x[b, s2 + 2 * off], x[b, s2 + 2 * off + 1] = keys[b, off], v_new[b, off]
        tail = seq_len - n_keys
        x[b, tail:] = keys[b]
        y[b, tail:] = v_new[b]
        stale[b] = v_old[b]
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(stale)


@torch.no_grad()
def probe_overwrite_acc(model, vocab, seq_len=1024, n_keys=16, trials=8, batch=8,
                        device="cuda", dtype=torch.bfloat16):
    """Returns (fresh_acc, stale_frac)."""
    model.eval()
    rng = np.random.default_rng(99)
    fresh = stale = tot = 0
    for _ in range(trials):
        x, y, old = make_overwrite_batch(rng, vocab, seq_len, n_keys, batch=batch)
        x, y, old = x.to(device), y.to(device), old.to(device)
        with torch.autocast("cuda", dtype=dtype):
            logits, _ = model(x)
        tail = seq_len - n_keys
        pred = logits[:, tail:].argmax(-1)   # same-index targets, like make_ar_batch
        fresh += (pred == y[:, tail:]).sum().item()
        stale += (pred == old).sum().item()
        tot += batch * n_keys
    return fresh / tot, stale / tot
