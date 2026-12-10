"""Tokenizer + corpus binarization + batch sampling.

v0 uses a char-level tokenizer (build from corpus, cap vocab <= 60k). This is a legitimate
choice for Chinese LMs and keeps the pipeline dependency-free; swap to HF BPE later is a
config change (all arms must share one tokenizer).
Bins: uint16 npy memmap + meta json.
"""

import json
import os

import numpy as np

PAD, UNK, BOS = 0, 1, 2


class CharTokenizer:
    def __init__(self, itos=None, max_vocab=60000, min_freq=1):
        self.itos = itos or {PAD: "<pad>", UNK: "<unk>", BOS: "<bos>"}
        self.stoi = {c: i for i, c in self.itos.items()}
        self.max_vocab = max_vocab
        self.min_freq = min_freq

    @classmethod
    def build(cls, text_path, max_vocab=60000, min_freq=1):
        freq = {}
        with open(text_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                for c in line:
                    freq[c] = freq.get(c, 0) + 1
        chars = [c for c, n in sorted(freq.items(), key=lambda kv: -kv[1]) if n >= min_freq][: max_vocab - 3]
        itos = {PAD: "<pad>", UNK: "<unk>", BOS: "<bos>"}
        for i, c in enumerate(chars):
            itos[i + 3] = c
        return cls(itos, max_vocab, min_freq)

    def encode(self, text):
        return [self.stoi.get(c, UNK) for c in text]

    def save(self, path):
        json.dump({"itos": {str(k): v for k, v in self.itos.items()}}, open(path, "w", encoding="utf-8"), ensure_ascii=False)

    @staticmethod
    def load(path):
        d = json.load(open(path, "r", encoding="utf-8"))
        return cls({int(k): v for k, v in d["itos"].items()})

    @property
    def vocab_size(self):
        return max(self.itos) + 1


def binarize(corpus_txt, out_prefix, tokenizer_path=None):
    tok = CharTokenizer.load(tokenizer_path) if tokenizer_path else CharTokenizer.build(corpus_txt)
    tok.save(out_prefix + ".tok.json")
    arr = []
    cap = 60000
    with open(corpus_txt, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ids = tok.encode(line.rstrip("\n"))
            ids.append(2)  # BOS as doc boundary marker
            arr.extend(ids)
    data = np.asarray(arr, dtype=np.uint16)
    data = data[data < cap]
    np.save(out_prefix + ".bin.npy", data)
    meta = {"n_tokens": int(data.size), "vocab": int(tok.vocab_size)}
    json.dump(meta, open(out_prefix + ".meta.json", "w"))
    return meta


def binarize_fast(corpus_txt, out_prefix, max_vocab=8192, min_freq=3):
    """Char tokenizer via C-level str.translate trick (map chars into PUA block, read utf-16).
    Unmapped chars are dropped by code-unit range filtering; id 0 = newline (doc boundary)."""
    from collections import Counter

    with open(corpus_txt, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    cnt = Counter(text)
    base = 0xE000
    # reserve: never map a source char that itself falls inside the used PUA id window
    picked, cp = [], 0
    for c, n in cnt.most_common():
        if c == "\n" or n < min_freq:
            continue
        if base + len(picked) + 1 <= ord(c) <= base + max_vocab:
            continue
        picked.append(c)
        cp += 1
        if cp >= max_vocab - 1:
            break
    chars = "\n" + "".join(picked)
    trans = str.maketrans({c: chr(base + i) for i, c in enumerate(chars)})
    mapped = text.translate(trans)
    del text, cnt
    raw = mapped.encode("utf-16-le")[2:]
    units = np.frombuffer(raw, dtype=np.uint16).astype(np.int32)
    ids = units - base
    arr = ids[(ids >= 0) & (ids < len(chars))].astype(np.uint16)
    vocab = len(chars)
    assert arr.max() < vocab
    np.save(out_prefix + ".bin.npy", arr)
    itos = {i: c for i, c in enumerate(chars)}
    json.dump({"itos": {str(k): v for k, v in itos.items()}}, open(out_prefix + ".tok.json", "w", encoding="utf-8"), ensure_ascii=False)
    meta = {"n_tokens": int(arr.size), "vocab": int(vocab), "method": "binarize_fast"}
    json.dump(meta, open(out_prefix + ".meta.json", "w"))
    return meta


def make_split(bin_prefix, val_frac=0.01, seed=0):
    """Split saved bins into train/val index ranges (val at the tail)."""
    data = np.load(bin_prefix + ".bin.npy", mmap_mode="r")
    n = len(data)
    cut = n - max(int(n * val_frac), 2)
    return data[:cut], data[cut:]


class Batcher:
    def __init__(self, data, seq_len, batch_size, seed=0):
        self.data = data
        self.L = seq_len
        self.B = batch_size
        self.rng = np.random.default_rng(seed)

    def next(self):
        n = len(self.data) - self.L - 1
        idx = self.rng.integers(0, n, size=self.B)
        x = np.stack([self.data[i : i + self.L] for i in idx]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + self.L] for i in idx]).astype(np.int64)
        # docs 19.5-2: chunk-label join needs this micro-batch's corpus offsets
        self.last_starts = idx.tolist()
        return x, y
