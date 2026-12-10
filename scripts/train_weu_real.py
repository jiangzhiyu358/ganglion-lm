"""Route 1: train the WEU emission gate + LoRA on a real pretrained model.

Frozen base. Trainable per layer: block gate bias b[nb] + LoRA on
gate/up/down. Gate score = |h|_block * ||W_down blk|| + b; forward uses a
soft top-rho mask (sigmoid around the per-token rho-quantile, temperature
annealed) so b actually gets gradients; inference is hard top-k. Arms:
  --gate 0  -> dense continuation (LoRA only)
  --gate 1  -> fire continuation (LoRA + trainable emission gate)

Usage: python scripts/train_weu_real.py <model_dir> <corpus> <rho> <steps>
       <lr> <gate01> <seed> <out_dir>
"""
import io
import json
import math
import os
import sys
import time
import ctypes

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = 'cuda'
BLOCK = 64
CTX = 1024
ACCUM = 8
TAU0, TAU1 = 0.25, 0.02


class LoRA(nn.Module):
    def __init__(self, lin, r=8, scale=2.0):
        super().__init__()
        self.out_f, self.in_f = lin.weight.shape
        self.a = nn.Linear(self.in_f, r, bias=False).to(DEV).float()
        self.b = nn.Linear(r, self.out_f, bias=False).to(DEV).float()
        nn.init.normal_(self.a.weight, std=0.02)
        nn.init.zeros_(self.b.weight)
        self.scale = scale / r

    def forward(self, xh):
        x = xh.float()
        return (self.b(self.a(x)) * self.scale).to(xh.dtype)


import torch.nn as nn


def patch_layers(model, rho, use_gate):
    gs = []
    loras = []
    stats = {'kept': 0, 'total': 0}
    for li, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        inter = mlp.down_proj.in_features
        nb = inter // BLOCK
        with torch.no_grad():
            w = mlp.down_proj.weight.float()
            wscore = w.reshape(w.shape[0], nb, BLOCK).norm(dim=2).mean(dim=0)
        mlp.ws = wscore.to(DEV)
        mlp.b = nn.Parameter(torch.zeros(nb, device=DEV)) if use_gate else None
        mlp.rho = rho
        mlp.use_gate = use_gate
        mlp.hard = False
        mlp.tau = TAU0
        mlp.st = stats
        lg = {n: LoRA(getattr(mlp, n + '_proj')) for n in ('gate', 'up', 'down')}
        for n, l in lg.items():
            orig = getattr(mlp, n + '_proj')
            l.to(DEV)
            setattr(mlp, '_lora_' + n, l)
        loras.append(lg)
        if use_gate:
            gs.append(mlp.b)

        act = mlp.act_fn

        def make_fwd(mlp, lg):
            gatep, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj

            def fwd(x):
                g = gatep(x) + lg['gate'](x)
                u = up(x) + lg['up'](x)
                h = act(g) * u
                shape = h.shape
                if mlp.use_gate:
                    hf = h.reshape(-1, shape[-1]).float()
                    ascore = hf.reshape(hf.shape[0], -1, BLOCK).abs().sum(dim=2)
                    score = ascore * mlp.ws + mlp.b
                    nb = score.shape[1]
                    keep = max(1, int(round(mlp.rho * nb)))
                    if mlp.hard:
                        thr = score.topk(keep, dim=-1).values[:, -1:]
                        mask = (score >= thr).float()
                    else:
                        thr = score.quantile(1 - mlp.rho, dim=1, keepdim=True)
                        mask = torch.sigmoid((score - thr) / mlp.tau)
                    mlp.st['kept'] += int(mask.sum().detach())
                    mlp.st['total'] += int(mask.numel())
                    mval = mask.repeat_interleave(BLOCK, dim=1)
                    hf = hf * mval
                    h = hf.to(h.dtype).reshape(shape)
                return down(h) + lg['down'](h)
            return fwd

        mlp.forward = make_fwd(mlp, lg)
    return gs, loras, stats


def load_data(path, tok, n_tokens):
    raw = []
    total = 0
    need = int(n_tokens * 4.5)
    with io.open(path, encoding='utf-8', errors='replace') as f:
        for chunk in iter(lambda: f.read(1 << 20), ''):
            raw.append(chunk)
            total += len(chunk)
            if total >= need:
                break
    ids = tok(''.join(raw)[:need], return_tensors='pt').input_ids[0]
    return ids


def eval_ppl(model, ids, tag, hard=None):
    model.eval()
    nll, ntok = 0.0, 0
    with torch.no_grad():
        for s in range(0, ids.shape[0] - 1, CTX):
            e = min(s + CTX, ids.shape[0])
            x = ids[None, s:e].to(DEV)
            out = model(x, labels=x)
            n = e - s - 1
            nll += float(out.loss) * n
            ntok += n
            if e >= ids.shape[0]:
                break
    ppl = math.exp(nll / ntok)
    print(f'[{tag}] ppl={ppl:.4f}', flush=True)
    return ppl


def main():
    model_dir, corpus, rho, steps, lr, use_gate, seed, out_dir = sys.argv[1:9]
    rho = float(rho); steps = int(steps); lr = float(lr)
    use_gate = int(use_gate); seed = int(seed)
    torch.manual_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    print('train', model_dir, 'rho', rho, 'steps', steps, 'lr', lr,
          'gate', use_gate, 'seed', seed, flush=True)

    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = load_data(corpus, tok, 1.6e6)
    tr = ids[:1_200_000]
    ev = ids[1_200_000:1_500_000]
    print('data', tr.shape[0], 'train /', ev.shape[0], 'eval', flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float16).to(DEV)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()  # grads must flow with frozen base
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    gs, loras, stats = patch_layers(model, rho, use_gate)
    params = gs + [q for d in loras for v in d.values() for q in v.parameters()]
    ntrain = sum(p.numel() for p in params)
    print('trainable params', ntrain / 1e6, 'M', flush=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    # pre-train eval of the untrained fired gate (sanity anchor)
    if use_gate:
        for m in model.model.layers:
            m.mlp.hard = True
        eval_ppl(model, ev[:100_000], 'pre train fire-hard')
        for m in model.model.layers:
            m.mlp.hard = False
    # pre-eval also fills stats; zero it so step-0 soft-fired is clean
    stats['kept'] = 0; stats['total'] = 0
    # keep the laptop awake (Windows only; cloud instances never sleep)
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    # resume from checkpoint if one exists (10h instance cap on ModelScope)
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    start_it, ptr = 0, 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=DEV)
        if use_gate and ck['gate'] is not None:
            for g, v in zip(gs, ck['gate']):
                g.data.copy_(v.to(DEV))
        for d, dd in zip(loras, ck['lora']):
            for n, v in d.items():
                v.a.weight.data.copy_(dd[n]['a'].to(DEV))
                v.b.weight.data.copy_(dd[n]['b'].to(DEV))
        opt.load_state_dict(ck['opt'])
        start_it, ptr = ck['it'], ck['ptr']
        print('resumed from step', start_it, 'ptr', ptr, flush=True)
    met_path = os.path.join(out_dir, 'metrics.jsonl')

    t0 = time.time()
    last = t0
    for it in range(start_it, steps):
        opt.zero_grad()
        tau = TAU0 * (TAU1 / TAU0) ** min(1.0, it / max(1, steps * 0.7))
        for m in model.model.layers:
            m.mlp.tau = tau
        tot = 0.0
        for _ in range(ACCUM):
            s0 = (ptr * CTX) % max(1, tr.shape[0] - CTX - 1)
            ptr += 1
            x = tr[s0:s0 + CTX + 1].to(DEV)[None]
            out = model(x, labels=x)
            (out.loss / ACCUM).backward()
            tot += out.loss.detach().item() / ACCUM
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if it % 5 == 0 or it == steps - 1:
            fr = stats['kept'] / max(1, stats['total']) if use_gate else 1.0
            el = time.time() - t0
            recent = (time.time() - last) / max(1, it - it0) if 'it0' in dir() else 0
            print(f'step {it} loss {tot:.4f} soft-fired {fr:.4f} '
                  f'{el/60:.1f} min ({el/max(1,it+1):.1f}s/it)', flush=True)
            with io.open(met_path, 'a', encoding='utf-8') as fm:
                fm.write(json.dumps({'it': it, 'loss': round(tot, 4),
                                     'soft_fired': round(fr, 4),
                                     'tau': round(tau, 4)}) + '\n')
            stats['kept'] = 0; stats['total'] = 0
            last = time.time()
        if (it + 1) % 50 == 0 or it == steps - 1:
            torch.save({'it': it + 1, 'ptr': ptr, 'opt': opt.state_dict(),
                        'gate': [g.detach().cpu() for g in gs] if use_gate else None,
                        'lora': [{n: {'a': v.a.weight.cpu(), 'b': v.b.weight.cpu()}
                                  for n, v in d.items()} for d in loras]},
                       ckpt_path)

    torch.save({'gate': [g.detach().cpu() for g in gs] if use_gate else None,
                'lora': [{n: {'a': v.a.weight.cpu(), 'b': v.b.weight.cpu()}
                          for n, v in d.items()} for d in loras]},
               os.path.join(out_dir, 'adapter.pt'))

    if use_gate:
        for m in model.model.layers:
            m.mlp.hard = True
    p = eval_ppl(model, ev, 'post train ' + ('fire-hard' if use_gate else 'dense-lora'))
    with io.open(os.path.join(out_dir, 'result.json'), 'w') as f:
        json.dump({'rho': rho, 'steps': steps, 'lr': lr, 'gate': use_gate,
                   'seed': seed, 'ppl': p}, f)
    print('DONE', out_dir, 'ppl', p, flush=True)


if __name__ == '__main__':
    main()
