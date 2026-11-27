"""Policy/value network for ClashEnv observations (PyTorch).

  grid (10x32x18) -> small CNN
  units (64 x [embedding + UNIT_F features]) -> per-unit MLP -> mean+max pool
  hand (5 card ids), own cycle (3), opp (8 card ids seen from the opponent) -> embeddings
  scalars
  -> trunk -> value, and a factorised policy:
       type:  each wait / ability / play hand slot 0..3
       tile:  for each hand slot, a map over the 32x18 board (per-cell features from the first
              conv layer plus the trunk, scored against a query made from that slot's card)
       delay: for each hand slot, when the play goes out (now or in 1, 2, 3 or 5 ticks)

The heads are composed into the flat action space of the env (N_ACTIONS logits):
  logit(play slot s on tile c in d ticks) = type[s] + log_softmax over the legal tiles of s
  (tile[s])[c] + log_softmax(delay[s])[d]
so a softmax over the legal flat actions is exactly P(type) * P(tile | slot) * P(delay | slot). Sampling,
log-probabilities, entropy and masking then work on the flat logits as before; the mask has
to be passed to forward() so the tile distribution is normalised over the legal tiles.

Deliberately small so it trains on CPU; swap in something bigger once things work.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .env import CELLS, GRID_C, H, N_ACTIONS, N_DELAYS, N_SCALARS, N_SLOTS, PLAY_BASE, UNIT_F, WAIT, W

OBS_KEYS = ("grid", "units", "unit_ids", "hand", "cycle", "opp", "scalars")
N_OTHER = PLAY_BASE                       # the waits, the ability
N_TYPES = N_OTHER + N_SLOTS
CELL_F = 32


class ClashNet(nn.Module):
    def __init__(self, n_unit_types: int, n_cards: int, width: int = 256):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(GRID_C, 32, 3, padding=1), nn.ReLU())
        self.cnn = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * 8 * 5, width), nn.ReLU())
        self.unit_emb = nn.Embedding(n_unit_types + 1, 16, padding_idx=0)
        self.unit_mlp = nn.Sequential(nn.Linear(16 + UNIT_F, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.card_emb = nn.Embedding(n_cards + 1, 16, padding_idx=0)
        self.trunk = nn.Sequential(nn.Linear(width + 128 + 16 * 16 + N_SCALARS, 512), nn.ReLU(),
                                   nn.Linear(512, width), nn.ReLU())
        self.v = nn.Linear(width, 1)
        # type head
        self.pi_type = nn.Linear(width, N_TYPES)
        nn.init.zeros_(self.pi_type.weight)
        with torch.no_grad():
            # a fresh policy mostly takes the usual 10-tick wait (~85%), plays a card about one
            # decision in ten and picks one of the other waits about one in fifty
            self.pi_type.bias.zero_()
            self.pi_type.bias[:N_OTHER] = -2.0
            self.pi_type.bias[WAIT] = 3.5
        # tile head
        self.cell_ctx = nn.Linear(width, 32)
        self.cell = nn.Sequential(nn.Conv2d(32 + 32, 64, 1), nn.ReLU(), nn.Conv2d(64, CELL_F, 1))
        self.query = nn.Linear(width + 16, CELL_F)
        nn.init.zeros_(self.query.weight)       # tiles start uniform over the legal ones
        nn.init.zeros_(self.query.bias)
        # delay head: a fresh policy plays now about two times in three
        self.delay = nn.Linear(width + 16, N_DELAYS)
        nn.init.zeros_(self.delay.weight)
        with torch.no_grad():
            self.delay.bias.zero_()
            self.delay.bias[0] = 3.0
        self.pi = self.pi_type                  # (kept for code that reads the head)

    def forward(self, obs: dict, mask: torch.Tensor | None = None):
        """-> (flat logits [B, N_ACTIONS], value [B]). mask: [B, N_ACTIONS] bool legal actions."""
        f1 = self.conv1(obs["grid"])
        g = self.cnn(f1)
        e = torch.cat([self.unit_emb(obs["unit_ids"]), obs["units"]], -1)
        u = self.unit_mlp(e)
        present = (obs["unit_ids"] > 0).unsqueeze(-1).float()
        n = present.sum(1).clamp(min=1)
        u_mean = (u * present).sum(1) / n
        u_max = (u * present - (1 - present) * 1e4).max(1).values.clamp(min=0)
        h = self.card_emb(torch.cat([obs["hand"], obs["cycle"], obs["opp"]], 1))     # 5 + 3 + 8 cards
        x = self.trunk(torch.cat([g, u_mean, u_max, h.flatten(1), obs["scalars"]], -1))
        B = x.shape[0]

        t = self.pi_type(x)                                                   # [B, N_TYPES]
        ctx = self.cell_ctx(x)[:, :, None, None].expand(-1, -1, H, W)
        cells = self.cell(torch.cat([f1, ctx], 1)).flatten(2)                 # [B, CELL_F, CELLS]
        slot_in = torch.cat([x[:, None].expand(-1, N_SLOTS, -1), h[:, :N_SLOTS]], -1)        # [B, 4, width + 16]
        q = self.query(slot_in)                                               # [B, 4, CELL_F]
        tile = torch.einsum("bsf,bfc->bsc", q, cells) / CELL_F ** 0.5         # [B, 4, CELLS]
        if mask is not None:
            # a tile is legal for every delay alike: read the legal tiles at delay 0
            tm = mask[:, PLAY_BASE:].reshape(B, N_SLOTS, CELLS, N_DELAYS)[..., 0].to(tile.device)
            tile = tile.masked_fill(~tm, -1e9)
        tile = Fn.log_softmax(tile, -1)
        delay = Fn.log_softmax(self.delay(slot_in), -1)                       # [B, 4, N_DELAYS]
        play = (t[:, N_OTHER:, None, None] + tile[:, :, :, None] + delay[:, :, None, :])
        logits = torch.cat([t[:, :N_OTHER], play.reshape(B, N_SLOTS * CELLS * N_DELAYS)], 1)
        return logits, self.v(x).squeeze(-1)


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
        m = torch.as_tensor(mask).unsqueeze(0)
        logits, _ = self.net(to_torch(obs), m)
        if self.greedy:
            return int(logits.masked_fill(~m, -1e9).argmax())
        return int(masked_dist(logits, m).sample())
