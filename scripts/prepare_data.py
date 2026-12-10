import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ganglion.data import binarize  # noqa: E402
from ganglion.data import binarize_fast  # noqa: E402

SYN_SENTENCES = [
    "系统架构由神经节专家与路由层组成。",
    "长序列记忆依赖于状态空间模型的持续状态。",
    "注意力头负责全局关联与精细推理。",
    "门控融合策略决定了算子之间的贡献分配。",
    "滑动窗口卷积捕捉局部模式与格式特征。",
    "路由决策以数据块为单位进行。",
    "残差连接保证恒等映射的训练稳定性。",
    "梯度竞争通过分支归一化来缓解。",
    "混合专家结构在稀疏激活下扩大容量。",
    "探针任务用于测量跨距离的信息召回。",
]


def synth_corpus(path, n_lines=200000, seed=7):
    rng = random.Random(seed)
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(n_lines):
            k = rng.randint(4, 24)
            f.write("".join(rng.choice(SYN_SENTENCES) for _ in range(k)) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.txt")
    ap.add_argument("--out", default="data/smoke.train")
    ap.add_argument("--synth", action="store_true", help="generate synthetic corpus if missing")
    ap.add_argument("--synth-lines", type=int, default=200000)
    ap.add_argument("--fast", action="store_true", help="C-level char tokenizer (recommended for zh corpus)")
    ap.add_argument("--max-vocab", type=int, default=8192)
    ap.add_argument("--min-freq", type=int, default=3)
    args = ap.parse_args()
    root = os.path.join(os.path.dirname(__file__), "..")
    os.chdir(root)
    if not os.path.exists(args.corpus):
        if args.synth:
            print("corpus not found; generating synthetic smoke corpus")
            synth_corpus(args.corpus, args.synth_lines)
        else:
            raise SystemExit(f"missing {args.corpus}; pass --synth for smoke or place a real corpus")
    if args.fast:
        meta = binarize_fast(args.corpus, args.out, max_vocab=args.max_vocab, min_freq=args.min_freq)
    else:
        meta = binarize(args.corpus, args.out)
    print(json.dumps(meta))
