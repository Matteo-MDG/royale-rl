"""Policy/value network for ClashEnv observations (PyTorch).

  grid (10x32x18) -> small CNN
  units (64 x [embedding + UNIT_F features]) -> per-unit MLP -> mean+max pool
  hand (5 card ids), opp (8 card ids seen from the opponent) -> embeddings
  scalars
  -> trunk -> policy logits (N_ACTIONS, masked) and a value.

Deliberately small so it trains on CPU; swap in something bigger once things work.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .env import GRID_C, MAX_UNITS, N_ACTIONS, N_SCALARS, UNIT_F

OBS_KEYS = ("grid", "units", "unit_ids", "hand", "opp", "scalars")


class ClashNet(nn.Module):
    def __init__(self, n_unit_types: int, n_cards: int, width: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(GRID_C, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * 8 * 5, width), nn.ReLU())
        self.unit_emb = nn.Embedding(n_unit_types + 1, 16, padding_idx=0)
        self.unit_mlp = nn.Sequential(nn.Linear(16 + UNIT_F, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.card_emb = nn.Embedding(n_cards + 1, 16, padding_idx=0)
        self.trunk = nn.Sequential(nn.Linear(width + 128 + 13 * 16 + N_SCALARS, 512), nn.ReLU(),
                                   nn.Linear(512, width), nn.ReLU())
        self.pi = nn.Linear(width, N_ACTIONS)
        self.v = nn.Linear(width, 1)
        nn.init.zeros_(self.pi.weight)          # start near-uniform over legal actions ...
        nn.init.zeros_(self.pi.bias)
        with torch.no_grad():                   # ... except "wait for an event", which starts at
            self.pi.bias[0] = 9.0               # ~85% (e^9 / (e^9 + ~1400 legal moves)); otherwise a
                                                # fresh policy plays a card at every chance

    def forward(self, obs: dict):
        g = self.cnn(obs["grid"])
        e = torch.cat([self.unit_emb(obs["unit_ids"]), obs["units"]], -1)
        u = self.unit_mlp(e)
        present = (obs["unit_ids"] > 0).unsqueeze(-1).float()
        n = present.sum(1).clamp(min=1)
        u_mean = (u * present).sum(1) / n
        u_max = (u * present - (1 - present) * 1e4).max(1).values.clamp(min=0)
        h = self.card_emb(torch.cat([obs["hand"], obs["opp"]], 1)).flatten(1)
        x = self.trunk(torch.cat([g, u_mean, u_max, h, obs["scalars"]], -1))
        return self.pi(x), self.v(x).squeeze(-1)


def masked_dist(logits: torch.Tensor, mask: torch.Tensor):
    return torch.distributions.Categorical(logits=logits.masked_fill(~mask, -1e9))


def to_torch(obs_list: list[dict] | dict, device="cpu") -> dict:
    """Batch a list of observations (or one) into tensors."""
    if isinstance(obs_list, dict):
        obs_list = [obs_list]
    out = {}
    for k in OBS_KEYS:
        arr = np.stack([o[k] for o in obs_list])
        out[k] = torch.as_tensor(arr, device=device)
        if out[k].dtype == torch.float16:
            out[k] = out[k].float()
    return out


class TorchAgent:
    """Wrap a ClashNet as an agent(obs, mask, info) for evaluation / as an opponent."""

    def __init__(self, net: ClashNet, greedy: bool = False):
        self.net, self.greedy = net, greedy

    @torch.no_grad()
    def __call__(self, obs, mask, info):
        logits, _ = self.net(to_torch(obs))
        m = torch.as_tensor(mask).unsqueeze(0)
        if self.greedy:
            return int(logits.masked_fill(~m, -1e9).argmax())
        return int(masked_dist(logits, m).sample())
