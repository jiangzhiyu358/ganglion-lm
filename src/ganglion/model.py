"""GanglionLM: config-driven assembly of the hierarchy + the two comparison baselines.

variant:
  ganglion : chunk-routed ganglion experts (the design under test)
  dense    : standard transformer
  headmix  : Falcon-H1/Hymba-style intra-layer concat mixing, no routing
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ganglion import Ganglion
from .layer import DenseLayer, GanglionLayer, HeadMixLayer, SwiGLU
from .utils import RMSNorm, count_parameters, per_module_params


@dataclass
class ModelConfig:
    variant: str = "ganglion"
    vocab: int = 8192
    dim: int = 384
    layers: int = 6
    chunk: int = 64
    head_dim: int = 64
    heads: int = 6
    kv_heads: int = 2
    ffn_mult: int = 4
    ffn_kind: str = "swiglu"   # "swiglu" | "pk" (product-key memory FFN)
    pk: dict = field(default_factory=dict)  # PkSwiGLU kwargs (docs sec 15)
    fusion: str = "gated"
    router_temperature: float = 1.0
    router_mode: str = "top1"   # "top1" | "dense" (all-expert softmax-weighted, docs 19.4 arm 4)
    # recipes: name -> list of [mixer, kwargs]
    recipes: Dict[str, list] = field(default_factory=dict)
    # experts: list of recipe names, one per specialized expert
    experts: List[str] = field(default_factory=list)
    # per-expert pipeline: list of recipe names (ganglion order); defaults to [name, name]
    expert_pipelines: Optional[List[List[str]]] = None
    shared: Optional[str] = None          # shared-expert recipe name or None
    shared_pipeline: Optional[List[str]] = None
    gate_biases: Dict[str, list] = field(default_factory=dict)  # recipe -> per-ganglion sigmoid bias

    @staticmethod
    def from_dict(d):
        cfg = ModelConfig(**{k: v for k, v in d.items() if k in ModelConfig.__dataclass_fields__})
        return cfg


def _ganglion_spec(cfg: ModelConfig, recipe: str):
    return cfg.recipes[recipe]


def _pipeline(cfg: ModelConfig, name: str, depth_default=2):
    return [name] * depth_default


class GanglionLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.dim)
        self.blocks = nn.ModuleList()
        for _ in range(cfg.layers):
            if cfg.variant == "dense":
                self.blocks.append(DenseLayer(cfg.dim, {"head_dim": cfg.head_dim, "heads": cfg.heads, "kv_heads": cfg.kv_heads}, cfg.ffn_mult, ffn=cfg.ffn_kind, pk_kwargs=cfg.pk))
            elif cfg.variant == "headmix":
                spec = _ganglion_spec(cfg, cfg.experts[0] if cfg.experts else next(iter(cfg.recipes)))
                self.blocks.append(HeadMixLayer(cfg.dim, spec, cfg.ffn_mult, fusion=cfg.fusion, ffn=cfg.ffn_kind, pk_kwargs=cfg.pk))
            elif cfg.variant == "ganglion":
                pipelines = cfg.expert_pipelines or [_pipeline(cfg, r) for r in cfg.experts]
                gb = {i: [cfg.gate_biases.get(r) for r in p] for i, p in enumerate(pipelines)}
                if cfg.shared is not None:
                    sp = cfg.shared_pipeline or _pipeline(cfg, cfg.shared, depth_default=1)
                    gb["shared"] = [cfg.gate_biases.get(r) for r in sp]
                    shared_spec = [_ganglion_spec(cfg, r) for r in sp]
                else:
                    sp, shared_spec = None, None
                self.blocks.append(
                    GanglionLayer(
                        dim=cfg.dim,
                        chunk=cfg.chunk,
                        expert_specs=[[_ganglion_spec(cfg, r) for r in p] for p in pipelines],
                        shared_spec=shared_spec,
                        fusion=cfg.fusion,
                        gate_biases=gb,
                        router_temperature=cfg.router_temperature,
                        router_mode=cfg.router_mode,
                        ffn_mult=cfg.ffn_mult,
                        ffn=cfg.ffn_kind,
                        pk_kwargs=cfg.pk,
                    )
                )
            else:
                raise ValueError(cfg.variant)
        self.final_norm = RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab, bias=False)
        self.head.weight = self.embed.weight  # tied
        self._init_weights()

    def _init_weights(self):
        # nanoGPT-style init: default N(0,1) embedding + tied head explodes logits
        std, layer_decay = 0.02, 0.02 / math.sqrt(2 * self.cfg.layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                # scaled output projections
                if m is self.head or m.out_features == self.cfg.dim:
                    if m is not self.head:
                        nn.init.normal_(m.weight, std=layer_decay)
            elif isinstance(m, nn.Conv1d):
                nn.init.normal_(m.weight, std=std)
        nn.init.normal_(self.embed.weight, std=std)

    def forward(self, tokens, targets=None):
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.final_norm(x)).float()
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1), ignore_index=-100)
        auxes = [blk.last.get("router_aux_value") for blk in self.blocks if hasattr(blk, "last")]
        auxes = [a for a in auxes if torch.is_tensor(a)]
        self.aux_loss = torch.stack(auxes).mean() if auxes else None
        return logits, loss

    # ---- observability ----
    def metrics(self):
        out = {"blocks": []}
        for blk in self.blocks:
            m = {}
            if hasattr(blk, "router"):
                m["router"] = blk.router.last
            if hasattr(blk, "shared") and blk.shared is not None:
                m["shared_gates"] = [g.last for g in blk.shared.ganglions]
            if hasattr(blk, "experts"):
                m["expert_gates"] = [[g.last for g in e.ganglions] for e in blk.experts]
            if hasattr(blk, "mixer"):
                m["mixer"] = blk.mixer.last
            out["blocks"].append(m)
        return out

    def param_report(self):
        return {"counts": count_parameters(self), "by_module": per_module_params(self)}

    def mixer_backends(self):
        backends = set()
        for blk in self.blocks:
            gs = []
            if hasattr(blk, "mixer"):
                gs = [blk.mixer]
            if hasattr(blk, "experts"):
                for e in blk.experts:
                    gs.extend(e.ganglions)
                if blk.shared is not None:
                    gs.extend(blk.shared.ganglions)
            for g in gs:
                for kind, backend in g.mixer_backends():
                    backends.add((kind, backend or "-"))
        return sorted(backends)


def build_model(cfg_dict):
    cfg = ModelConfig.from_dict(cfg_dict)
    return GanglionLM(cfg)

