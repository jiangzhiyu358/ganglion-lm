"""WEU emission gate on real pretrained models (route 3: quality evidence).

Arms: dense baseline vs fired FFN with a magnitude-proxy gate (per-token top-k
intermediate blocks, score = |activation|_block * ||W_down column block||).
The proxy gate is an upper bound argument: a trained WEU gate should do at
least as well since it learns importance instead of estimating it.

Usage: python scripts/eval_weu_real.py <model_dir> <corpus_txt> [tokens_M] [rho ...]
"""
import io
import math
import sys
import time

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
CTX = 2048
BLOCK = 64


def load_corpus_tok(path, tokenizer, n_tokens):
    # read enough raw text, then tokenize a contiguous slice
    raw = []
    total_chars = 0
    need_chars = int(n_tokens * 4.5)  # rough chars-per-token upper bound
    with io.open(path, encoding='utf-8', errors='replace') as f:
        for chunk in iter(lambda: f.read(1 << 20), ''):
            raw.append(chunk)
            total_chars += len(chunk)
            if total_chars >= need_chars:
                break
    text = ''.join(raw)[:need_chars]
    ids = tokenizer(text, return_tensors='pt').input_ids[0]
    return ids[:n_tokens].to(DEV)


def patch_ffn(model, rho, gate='mag'):
    """Monkey-patch every MLP with a fired version. gate='mag' scores blocks by
    |h| x ||W_down col block||; gate='random' keeps a random subset at the same
    emission rate (control isolating untrained-removal damage)."""
    stats = []
    nblocks_keep = None
    for li, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        inter = mlp.down_proj.in_features
        nb = inter // BLOCK
        keep = max(1, int(round(rho * nb)))
        nblocks_keep = keep
        with torch.no_grad():
            w = mlp.down_proj.weight.float()  # [hidden, inter]
            wscore = w.reshape(w.shape[0], nb, BLOCK).norm(dim=2).mean(dim=0)  # [nb]
        st = {'kept': 0, 'total': 0}
        stats.append(st)

        def make_fwd(mlp, wscore, keep, st, gate, li, inter):
            act = mlp.act_fn
            gatep, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
            gen = torch.Generator(device='cpu').manual_seed(1000 + li)

            def fwd(x):
                h = act(gatep(x)) * up(x)  # [..., inter]
                shape = h.shape
                hf = h.reshape(-1, shape[-1]).float()
                ascore = hf.reshape(hf.shape[0], -1, BLOCK).abs().sum(dim=2)  # [tok, nb]
                if gate == 'random':
                    score = torch.rand(ascore.shape, generator=gen).to(ascore.device)
                else:
                    score = ascore * wscore.to(ascore.device)
                idx = score.topk(keep, dim=-1).indices  # [tok, keep]
                mask = torch.zeros_like(ascore, dtype=torch.bool)
                mask.scatter_(1, idx, True)
                st['kept'] += int(mask.sum())
                st['total'] += int(mask.numel())
                mval = mask.to(hf.dtype)
                # chunked down: per-block slice, no (T, inter) fp32 product
                out = None
                wd = down.weight  # [hidden, inter]
                bs = max(BLOCK, (inter // 8 // BLOCK) * BLOCK)
                for b0 in range(0, inter, bs):
                    k0, k1 = b0 // BLOCK, (b0 + bs) // BLOCK
                    seg = hf[:, b0:b0 + bs] * mval[:, k0:k1].repeat_interleave(BLOCK, dim=1)
                    part = seg.to(h.dtype) @ wd[:, b0:b0 + bs].t()
                    out = part if out is None else out + part
                if down.bias is not None:
                    out = out + down.bias
                return out.reshape(shape[:-1] + (wd.shape[0],))
            return fwd

        mlp.forward = make_fwd(mlp, wscore, keep, st, gate, li, inter)
    return stats, nblocks_keep


def restore_ffn(model):
    # simplest: reload handled by caller; here re-patch is destructive, so we
    # run dense arm first on a fresh model each time instead.
    pass


def eval_ppl(model, ids, tag):
    model.eval()
    nll = 0.0
    ntok = 0
    t0 = time.time()
    ce = torch.nn.CrossEntropyLoss(reduction='sum')
    with torch.no_grad():
        for s in range(0, ids.shape[0] - 1, CTX):
            e = min(s + CTX, ids.shape[0])
            x = ids[None, s:e]
            hidden = model.model(input_ids=x).last_hidden_state
            n = e - s - 1
            for c0 in range(0, n, 512):
                c1 = min(c0 + 512, n)
                lg = model.lm_head(hidden[0, c0:c1 + 1])
                logits = lg.float()[:-1].reshape(-1, lg.shape[-1])
                nll += float(ce(logits, x[0, c0 + 1:c1 + 1]))
                del lg, logits
            del hidden
            ntok += n
            if e >= ids.shape[0]:
                break
    dt = time.time() - t0
    ppl = math.exp(nll / ntok)
    print(f'[{tag}] ppl={ppl:.3f} nll/tok={nll/ntok:.4f} tokens={ntok} '
          f'time={dt:.1f}s tok/s={ntok/dt:.0f}', flush=True)
    return ppl


def main():
    model_dir = sys.argv[1]
    corpus = sys.argv[2]
    tok_m = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    rhos = [float(a) for a in sys.argv[4:]] or [0.5, 0.35]
    n_tokens = int(tok_m * 1e6)

    print('model', model_dir, 'corpus', corpus, 'tokens', n_tokens, 'rhos', rhos)
    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = load_corpus_tok(corpus, tok, n_tokens)
    print('tokenized', ids.shape[0])

    results = {}
    # dense arm
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float16).to(DEV)
    results['dense'] = eval_ppl(model, ids, 'dense')
    del model
    torch.cuda.empty_cache()

    for rho in rhos:
        for gate in ('mag', 'random'):
            model = AutoModelForCausalLM.from_pretrained(
                model_dir, torch_dtype=torch.float16).to(DEV)
            stats, nb_keep = patch_ffn(model, rho, gate=gate)
            tag = f'fire rho={rho} b{BLOCK} ' + gate
            p = eval_ppl(model, ids, tag)
            fired = sum(s['kept'] for s in stats) / max(1, sum(s['total'] for s in stats))
            print(f'  fired_frac={fired:.4f} keep={nb_keep} blocks', flush=True)
            results[f'fire{rho}_{gate}'] = (p, fired)
            del model
            torch.cuda.empty_cache()

    d = results['dense']
    print('\n== summary ==')
    for k, v in results.items():
        if k == 'dense':
            print(f'{k}: ppl {v:.3f}')
        else:
            p, f = v
            print(f'{k}: ppl {p:.3f} (x{p/d:.3f} dense, +{math.log(p/d):.4f} nats) fired {f:.3f}')


if __name__ == '__main__':
    main()
