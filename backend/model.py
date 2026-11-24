"""
DoomGPT – die mini·llm-Architektur, aber für Bilder statt Text.

Statt Bytes liest der Transformer eine Folge von "Seh-Tokens":
  [CLS] [ZUSTAND] [Patch 1] [Patch 2] … [Patch 48]

* Das Spielbild (64×48, RGB + Bewegungskanal) wird in 8×8-Kacheln zerlegt,
  jede Kachel wird – wie ein Wort – in einen Vektor eingebettet.
* Der ZUSTAND-Token enthält Gesundheit, Rüstung, Munition und die letzte Aktion.
* Das CLS-Token sammelt per Attention alles Wichtige ein; daraus berechnen zwei
  Köpfe die Aktions-Wahrscheinlichkeiten (Policy) und eine Erwartung, wie gut
  die Lage ist (Value).
* Im Gegensatz zum Text-Modell gibt es keine kausale Maske: jedes Token darf
  jedes andere sehen.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from doomenv import OBS_W, OBS_H, ACTIONS

MAX_MODEL_BYTES = 5_000_000


@dataclass
class DoomConfig:
    patch: int = 8
    channels: int = 4
    state_dim: int = 4 + len(ACTIONS)
    n_actions: int = len(ACTIONS)
    n_layer: int = 3
    n_head: int = 4
    n_embd: int = 128

    @property
    def grid(self):
        return OBS_H // self.patch, OBS_W // self.patch  # (6, 8)

    @property
    def n_patches(self):
        h, w = self.grid
        return h * w

    def to_dict(self):
        return asdict(self)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)

    def forward(self, x, want_attn=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        hs = C // self.h
        q, k, v = (t.view(B, T, self.h, hs).transpose(1, 2) for t in (q, k, v))
        if want_attn:
            att = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(hs), dim=-1)
            y = att @ v
        else:
            att = None
            y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(B, T, C)), att


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.GELU(),
                                 nn.Linear(4 * cfg.n_embd, cfg.n_embd))

    def forward(self, x, want_attn=False):
        a, att = self.attn(self.ln1(x), want_attn)
        x = x + a
        return x + self.mlp(self.ln2(x)), att


class DoomGPT(nn.Module):
    def __init__(self, cfg: DoomConfig):
        super().__init__()
        self.cfg = cfg
        pdim = cfg.patch * cfg.patch * cfg.channels
        self.patch_emb = nn.Linear(pdim, cfg.n_embd)
        self.state_emb = nn.Linear(cfg.state_dim, cfg.n_embd)
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.n_embd))
        self.pos = nn.Parameter(torch.randn(1, cfg.n_patches + 2, cfg.n_embd) * 0.02)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.policy = nn.Linear(cfg.n_embd, cfg.n_actions)
        self.value = nn.Linear(cfg.n_embd, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.policy.weight, std=0.01)  # anfangs ~gleichverteilte Aktionen

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def patchify(self, obs):
        """obs: B×H×W×C → B×N×(p·p·C)"""
        B, H, W, C = obs.shape
        p = self.cfg.patch
        x = obs.reshape(B, H // p, p, W // p, p, C).permute(0, 1, 3, 2, 4, 5)
        return x.reshape(B, (H // p) * (W // p), p * p * C)

    def forward(self, obs, state, trace=False):
        B = obs.shape[0]
        x = torch.cat([self.cls.expand(B, -1, -1),
                       self.state_emb(state).unsqueeze(1),
                       self.patch_emb(self.patchify(obs))], dim=1) + self.pos
        atts = []
        for blk in self.blocks:
            x, att = blk(x, want_attn=trace)
            if trace:
                atts.append(att)
        h = self.ln_f(x[:, 0])
        logits, value = self.policy(h), self.value(h).squeeze(-1)
        tr = None
        if trace:
            # Attention des CLS-Tokens (=Entscheider) auf alle Tokens, pro Layer und Head
            tr = {"cls_attn": [a[0, :, 0, :] for a in atts],
                  "patch_norm": x[0, 2:].norm(dim=-1)}
        return logits, value, tr


def estimate_bytes(cfg: DoomConfig) -> int:
    with torch.device("meta"):
        m = DoomGPT(cfg)
    return m.num_params() * 4
