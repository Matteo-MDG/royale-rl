"""SymNet: a policy / value network that is left-right symmetrical inside (2026-12-22, the new run from
human games). Same inputs and same answer as rl.model.ClashNet: forward(obs, mask) -> (flat logits
[B, N_ACTIONS], value [B]).

Every feature is a pair: what it is seen in the decision's own view and in that view flipped left-right.
A layer makes half a from (a, b) and half b from (b, a) with the SAME weights, so flipping the battle only
swaps the halves, all the way through: a mirrored battle gets exactly the mirrored move chances and the same
win estimate. No reading direction, nothing to turn. A layer of total width 2d has half the weights of
a plain layer of that width, and takes half its multiplications (Pair).

  tokens  the decision (scalars, tower troops, own deck, the older plays), the 16 cards read (hand, next,
          cycle, the opponent's seen), the units, the shots in flight, the newest 32 plays
  blocks  each token looks at every other one (one attention for both halves), then its own layers
  tiles   the units, shots and plays put on the tile they are on, a few 3x3 layers over the board; each
          hand card scores every tile with a query from its own token
The hand's slots are interchangeable: the same hand in another order gives each card the same chances.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .env import (ABILITY, ABILITY2, CELLS, CL_F, CLV_F, FX_F, N_ACTIONS, N_SCALARS, N_SLOTS, N_STATES, N_TAG_BITS, OPP_KINDS,
                  PLAY_BASE, PLAY_F, RECENT_PLAYS, SAVE_BASE, SAVES, SHOT_F, UNIT_F, UNIT_STATE, US_F, H, W)
from .mirror import PLAY_WHERE, PLAY_X, SHOT_X, UNIT_X, _cells, mirror_obs, slot_corner
from .model import SLOT_COST, SLOT_READY, card_corners, far_below, stat_tables

SIZES = {                                   # name: (width of both halves together, layers, heads, board channels a half)
    "tiny": (64, 1, 2, 8),                  # (tests)
    "half": (160, 4, 5, 24),                # (half, the same and twice the weights of run3's network, 2.24 M)
    "same": (224, 5, 7, 32),
    "double": (320, 5, 8, 48),
}
ID_F = 32                                   # numbers a card's / unit's code has
FREQ = 5                                    # a place is also read as waves this many times finer
UNIT_OWN, READY = 4, UNIT_STATE.index("ability_ready")     # (columns of "units" / "unit_state")
PLACES = (0, 0, 0, 0, 1, 2, 2, 2) + (3,) * 4 + (4,) * 4      # hand slots | next | cycle | opponent's last 4 | its others
CYCLE_AT = {5: 0, 6: 1, 7: 2, **{8 + k: k for k in range(4)}}     # (a place in an order: cycle, last four plays)


class Pair(nn.Module):
    """A layer on pairs [B, 2, ..., d_in] -> [B, 2, ..., d_out]: each half from itself and the other half,
    a' = P a + Q b, b' = P b + Q a. Worked out on their sum and difference (S = (P + Q) / 2, D = (P - Q) / 2):
    a' = S (a + b) + D (a - b), b' = S (a + b) - D (a - b) - half the multiplications, and swapping the
    halves swaps the answers to the last digit."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        r = 0.5 * d_in ** -0.5                  # (as a plain layer of 2 d_in inputs starts)
        self.weight = nn.Parameter(torch.empty(2, d_in, d_out).uniform_(-r, r))
        self.bias = nn.Parameter(torch.zeros(d_out))

    def two(self, e, o):
        """The sum's and the difference's part, e and o [..., d_in]."""
        return Fn.linear(e, self.weight[0].t(), self.bias), Fn.linear(o, self.weight[1].t())

    def forward(self, x):
        e, o = self.two(x[:, 0] + x[:, 1], x[:, 0] - x[:, 1])
        return torch.stack([e + o, e - o], 1)


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads, self.n1, self.n2 = heads, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = Pair(d, 3 * d), Pair(d, d)
        self.up, self.down = Pair(d, 4 * d), Pair(4 * d, d)

    def forward(self, x, there):
        """x [B, 2, N, d], there [B, N] bool."""
        B, _, N, d = x.shape
        t = self.qkv(self.n1(x)).view(B, 2, N, 3, self.heads, d // self.heads)
        # (one attention for the pair: both halves' numbers side by side, so swapping them changes no score)
        q, k, v = t.permute(3, 0, 4, 2, 1, 5).flatten(4)                      # each [B, heads, N, 2 d/heads]
        a = Fn.scaled_dot_product_attention(q, k, v, attn_mask=there[:, None, None, :])
        a = a.view(B, self.heads, N, 2, d // self.heads).permute(0, 3, 2, 1, 4).reshape(B, 2, N, d)
        x = x + self.proj(a)
        return x + self.down(Fn.gelu(self.up(self.n2(x))))


class Board(nn.Module):
    """Residual layers over the board [B, 2, C, H, W], each half in its own view: a 3x3 layer on each half (the
    same weights), then each tile's two halves together (Pair: the other half's board turned round)."""

    def __init__(self, c: int, steps=(1, 2, 4, 1)):
        super().__init__()
        self.near = nn.ModuleList(nn.Conv2d(c, 2 * c, 3, padding=k, dilation=k) for k in steps)
        self.mix = nn.ModuleList(Pair(2 * c, c) for _ in steps)

    def forward(self, m):
        B, _, C, h, w = m.shape
        for near, mix in zip(self.near, self.mix):
            x = Fn.gelu(near(Fn.gelu(m.flatten(0, 1)))).view(B, 2, 2 * C, h, w)
            a, b = x[:, 0].movedim(1, -1), x[:, 1].flip(-1).movedim(1, -1)
            e, o = mix.two(a + b, a - b)
            m = m + torch.stack([(e + o).movedim(-1, 1), (e - o).movedim(-1, 1).flip(-1)], 1)
        return m


def waves(xy):
    """[..., 2] places as shares of the board -> [..., 4 FREQ]."""
    f = xy[..., None] * (math.pi * 2.0 ** torch.arange(FREQ, device=xy.device, dtype=xy.dtype))
    return torch.cat([f.sin(), f.cos()], -1).flatten(-2)


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


class SymNet(nn.Module):
    def __init__(self, n_unit_types: int, n_cards: int, size="same"):
        super().__init__()
        wide, layers, heads, c = SIZES[size] if isinstance(size, str) else size
        d = wide // 2
        assert d % heads == 0
        self.size, self.d, self.c = size, d, c
        for k, v in stat_tables(n_unit_types, n_cards).items():
            self.register_buffer("stats_" + k, v, persistent=False)      # (read from rl/card_stats.json each time)
        cols, own = self.stats_unit.shape[1], self.stats_card_own.shape[1]
        self.unit_emb = nn.Embedding(n_unit_types + 1, ID_F, padding_idx=0)
        self.card_emb = nn.Embedding(n_cards + 1, ID_F, padding_idx=0)
        nn.init.normal_(self.unit_emb.weight, std=0.3)
        nn.init.normal_(self.card_emb.weight, std=0.3)
        self.unit_num, self.card_num = mlp(cols, 96, ID_F), mlp(own + 2 * cols, 96, ID_F)
        self.state = nn.Embedding(N_STATES, 8)
        self.dec = mlp(N_SCALARS - 2 * N_SLOTS + 3 * ID_F, 2 * d, d)
        self.card = mlp(ID_F + CL_F + CLV_F + 2, 2 * d, d)
        self.place = nn.Embedding(5, d)
        self.order = nn.Embedding(5, d)
        self.unit = mlp(ID_F + UNIT_F + FX_F + N_TAG_BITS + 8 + US_F + 4 * FREQ, 2 * d, d)
        self.shot = mlp(ID_F + SHOT_F + 4 * FREQ, d, d)
        self.play = mlp(ID_F + PLAY_F + 4 * FREQ, 2 * d, d)
        self.old = Pair(2 * d, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        with torch.no_grad():                   # (each block starts small, so a deep stack starts near its inputs)
            for b in self.blocks:
                b.proj.weight.mul_((2 * layers) ** -0.5)
                b.down.weight.mul_((2 * layers) ** -0.5)
        # the board
        self.put = Pair(d, 3 * c)               # (a unit's, a shot's, a play's own part of it)
        self.spot = nn.Parameter(torch.randn(c, H, W) * 0.02)
        self.ctx = Pair(d, c)
        self.board = Board(c)
        self.ask = nn.Sequential(Pair(d, d), nn.GELU(), Pair(d, c))
        self.card_tile = nn.Embedding(n_cards + 1, CELLS)
        nn.init.zeros_(self.card_tile.weight)
        # the answers (from the sum of both halves: the same whichever way round)
        self.kind = mlp(d, d, ABILITY2 + len(SAVES) - N_SLOTS)           # waits, ability | bank, save for the ability
        self.button = mlp(d, d, 1)                                       # with two buttons ready: which (a unit's own score)
        self.slot = mlp(d, d, 2)                                         # play it, save up for it
        self.v = mlp(d + len(OPP_KINDS) + ID_F, d, 1)
        self.real_emb = nn.Embedding(n_cards + 1, ID_F, padding_idx=0)   # (the opponent's real cards: the win estimate only)
        with torch.no_grad():
            for m in (self.kind[-1], self.slot[-1], self.v[-1]):
                m.weight.mul_(0.1)
                m.bias.zero_()
            self.button[-1].weight.zero_()      # (as likely one as the other, until taught)
            self.button[-1].bias.zero_()
        self.register_buffer("shift", torch.arange(N_TAG_BITS), persistent=False)
        self.register_buffer("place_of", torch.tensor([0] * 4 + [1] + [2] * 3 + [3] * 4 + [4] * 4), persistent=False)
        self.register_buffer("order_of", torch.tensor([0] * 5 + [1, 2, 3] + [1, 2, 3, 4] + [0] * 4), persistent=False)
        self.register_buffer("score_cols", torch.tensor([i for i in range(N_SCALARS) if not SLOT_COST <= i < SLOT_READY + N_SLOTS]),
                             persistent=False)
        corner, self.mirror_card = card_corners(n_cards)
        self.register_buffer("card_corner", corner, persistent=False)

    # --- what each thing on the board and in the hand is
    def _codes(self):
        u = self.unit_emb.weight + self.unit_num(self.stats_unit) * self.stats_unit_real
        c = self.card_emb.weight + self.card_num(torch.cat([self.stats_card_own, self.stats_card_a, self.stats_card_b], 1)) * self.stats_card_real
        return (lambda i: Fn.embedding(i, u, padding_idx=0)), (lambda i: Fn.embedding(i, c, padding_idx=0))

    def _tokens(self, o: dict, m: dict):
        """-> x [B, 2, N, d], there [B, N], where [B, 2, N] each token's tile in its half's view (-1: none), kind [N]
        (0 a unit, 1 a shot, 2 a play). The decision is token 0, the 16 cards 1-16."""
        unit, card = self._codes()
        both = lambda k: torch.stack([o[k], m[k]], 1).float()                 # noqa: E731
        B = o["scalars"].shape[0]
        pair = lambda t: t[:, None].expand(-1, 2, *t.shape[1:])               # noqa: E731 (the same in both views)
        sc = both("scalars")[..., self.score_cols]
        tk = unit(o["tower_kind"])                                            # [B, 2, ID_F] (own, the opponent's)
        dec = self.dec(torch.cat([sc, pair(torch.cat([tk.flatten(1), card(o["deck"]).sum(1) / 2.8], -1))], -1))
        ids = torch.cat([o["hand"], o["cycle"], o["opp"]], 1)
        s = o["scalars"].float()
        extra = s.new_zeros(B, 16, 2)
        extra[:, :N_SLOTS, 0], extra[:, :N_SLOTS, 1] = s[:, SLOT_COST:SLOT_COST + N_SLOTS], s[:, SLOT_READY:SLOT_READY + N_SLOTS]
        cards = self.card(torch.cat([card(ids), o["card_live"].float(), o["card_level"].float(), extra], -1))
        cards = pair(cards + self.place(self.place_of) + self.order(self.order_of))
        # units
        uf, uid = both("units"), o["unit_ids"]
        tags = ((o["unit_bits"][..., :1] >> self.shift) & 1).float()
        st = self.state(o["unit_bits"][..., 1].clamp(0, N_STATES - 1))
        same = torch.cat([unit(uid), o["unit_fx"].float().asinh(), tags, st, o["unit_state"].float()], -1)
        units = self.unit(torch.cat([pair(same), uf.asinh(), waves(uf[..., UNIT_X:UNIT_X + 2])], -1))
        # shots
        sf = both("shots")
        shots = self.shot(torch.cat([pair(unit(o["shot_ids"])), sf.asinh(), waves(sf[..., SHOT_X:SHOT_X + 2])], -1))
        # plays
        pf = both("plays")
        plays = self.play(torch.cat([pair(card(o["play_ids"])), pf, waves(pf[..., PLAY_X:PLAY_X + 2])], -1))
        on, mine = o["plays"][..., 0] > 0, o["plays"][..., 1] > 0
        old = []
        for who in (mine, ~mine):               # (the older plays: their average, a side at a time, into the decision)
            p = (on & who)[:, None, RECENT_PLAYS:, None].to(plays.dtype)
            old.append((plays[:, :, RECENT_PLAYS:] * p).sum(2) / p.sum(2).clamp(min=1))
        dec = dec + self.old(torch.cat(old, -1))
        x = torch.cat([dec[:, :, None], cards, units, shots, plays[:, :, :RECENT_PLAYS]], 2)
        there = torch.cat([torch.ones_like(ids[:, :1], dtype=torch.bool), ids > 0, uid > 0, o["shots"][..., 0] > 0, on[:, :RECENT_PLAYS]], 1)
        xy = torch.cat([uf[..., UNIT_X:UNIT_X + 2], sf[..., SHOT_X:SHOT_X + 2], pf[:, :, :RECENT_PLAYS, PLAY_X:PLAY_X + 2]], 2)
        col = (xy[..., 0] * W + 1e-4).floor().clamp(0, W - 1).long()
        row = (xy[..., 1] * H + 1e-4).floor().clamp(0, H - 1).long()
        placed = torch.cat([there[:, 17:17 + uid.shape[1] + sf.shape[2]], on[:, :RECENT_PLAYS] & (o["plays"][:, :RECENT_PLAYS, PLAY_WHERE] > 0)], 1)
        kind = torch.cat([torch.zeros(uid.shape[1], dtype=torch.long), torch.ones(sf.shape[2], dtype=torch.long),
                          torch.full((RECENT_PLAYS,), 2)]).to(x.device)
        return x, there, row * W + col, placed, kind

    def _which(self, units, o, mask):
        """units [B, 2, U, d], the units' tokens -> [B, 2]: the log-share of a press each button gets. The buttons are the
        own units whose ability the game takes now, by unit id (Encoder.ability_buttons: ABILITY the lower one); one ready:
        (0, -inf as far as the mask goes). Each scored from its own unit, so their order changes nothing."""
        B = units.shape[0]
        out = torch.zeros(B, 2, device=units.device)
        two = mask[:, ABILITY2].nonzero().squeeze(1) if mask is not None else out.new_zeros(0, dtype=torch.long)
        if not two.numel():
            # (nothing to choose, but the layer stays part of the learning step)
            return out + 0.0 * self.button[-1].bias if torch.is_grad_enabled() else out
        with torch.autocast(units.device.type, enabled=False):
            s = self.button((units[two, 0] + units[two, 1]).float()).squeeze(-1)              # [T, U]
            ids = o["unit_ids"][two]
            can = (ids > 0) & (o["units"][two][..., UNIT_OWN] > 0.5) & (o["unit_state"][two][..., READY] > 0.5)
            far = ids.new_full((), 1 << 30)
            lo = torch.where(can, ids, far).amin(1, keepdim=True)
            hi = torch.where(can & (ids > lo), ids, far).amin(1, keepdim=True)
            pick = torch.stack([can & (ids == lo), can & (ids == hi)], 1).float()             # [T, 2, U]
            n = pick.sum(2)
            v = (pick * s[:, None]).sum(2) / n.clamp(min=1)          # (two of one champion out: their average)
            v = torch.where((n > 0).all(1, keepdim=True), v, torch.zeros_like(v))     # (one not among the units shown: no say)
            return out.index_copy(0, two, Fn.log_softmax(v, 1))

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # (taught before the second button: both start as likely)
        if "button.0.weight" not in state_dict:
            state_dict = {**state_dict, **{k: v for k, v in self.state_dict().items() if k.startswith("button.")}}
        return super().load_state_dict(state_dict, strict, assign)

    def forward(self, obs: dict, mask: torch.Tensor | None = None):
        o, B = obs, obs["scalars"].shape[0]
        x, there, tile, placed, kind = self._tokens(o, mirror_obs({**o, "grid": o["scalars"][:, None, None, :1]}))      # (the board picture isn't read)
        N = x.shape[2]
        keep = None
        if self.trim and torch.is_grad_enabled() or self.trim == "always":
            # (the empty rows left out: each decision's tokens moved to the front, cut to the fullest's)
            K = int(there.sum(1).max())
            if K < N:
                keep = torch.argsort((~there).to(torch.uint8), dim=1, stable=True)[:, :K]     # [B, K]
                x = x.gather(2, keep[:, None, :, None].expand(-1, 2, -1, self.d))
                there_k = there.gather(1, keep)
        for b in self.blocks:
            x = b(x, there if keep is None else there_k)
        x = self.norm(x)
        if keep is not None:                    # (back in their own rows; the empty ones 0)
            x = x.new_zeros(B, 2, N, self.d).scatter(2, keep[:, None, :, None].expand(-1, 2, -1, self.d), x * there_k[:, None, :, None])
        dec, hand, rest = x[:, :, 0], x[:, :, 1:1 + N_SLOTS], x[:, :, 17:]
        press = self._which(rest[:, :, :o["unit_ids"].shape[1]], o, mask)
        # the board: everything with a place put on its tile. While learning, only for the decisions that can
        # place a card now (the others' tile scores are all ruled out: no chance changed, nothing learned)
        c, rows, B0, dec0, hand0 = self.c, None, B, dec, hand
        if self.trim is True and mask is not None and torch.is_grad_enabled():
            rows = mask[:, PLAY_BASE:].any(1).nonzero().squeeze(1)
            if not rows.numel():
                rows = rows.new_zeros(1)
            if len(rows) == B:
                rows = None
            else:
                B, rest, placed, tile, dec, hand = len(rows), rest[rows], placed[rows], tile[rows], dec[rows], hand[rows]
        p = self.put(rest).view(B, 2, N - 17, 3, c)
        p = p.gather(3, kind.view(1, 1, -1, 1, 1).expand(B, 2, -1, 1, c)).squeeze(3) * placed[:, None, :, None]
        g = p.new_zeros(B, 2, CELLS, c).scatter_add(2, tile[..., None].expand(-1, -1, -1, c), p)
        g = g.transpose(2, 3).reshape(B, 2, c, H, W) + self.spot + self.ctx(dec)[..., None, None]
        g = self.board(g)
        q = self.ask(hand)                                                    # [B, 2, 4, c]
        with torch.autocast(x.device.type, enabled=False):
            both = lambda t: t[:, 0].float() + t[:, 1].float()                # noqa: E731
            s = torch.einsum("bvsc,bvcyx->bvsyx", q.float(), g.float()) / c ** 0.5
            oh, oc = (o["hand"], o["cycle"]) if rows is None else (o["hand"][rows], o["cycle"][rows])
            s = s + self.card_tile(oh[:, :N_SLOTS]).float().view(B, 1, N_SLOTS, H, W)
            corner = slot_corner(oh, oc, self.card_corner, self.mirror_card)
            back = _cells(s[:, 1], corner)      # (the flipped view's scores, turned round; a corner card's column 0 has none there)
            t0 = s[:, 0]
            only = corner[:, :, None, None] & (torch.arange(W, device=t0.device) == 0)
            t = (t0 + torch.where(only, t0, back)).flatten(2)                 # [B, 4, CELLS]
            if rows is not None:
                t, B = t.new_zeros(B0, N_SLOTS, CELLS).index_copy(0, rows, t), B0
            if mask is not None:
                t = t.masked_fill(~mask[:, PLAY_BASE:].reshape(B, N_SLOTS, CELLS), -1e9)
            t = Fn.log_softmax(t, -1)
            z, hz = both(dec0), both(hand0)
            k, sl = self.kind(z), self.slot(hz)
            # (the press as one choice, shared out over the buttons ready: one ready, it is all of it)
            logits = torch.cat([k[:, :ABILITY], k[:, ABILITY:ABILITY2] + press, sl[..., 1], k[:, ABILITY2:], (sl[..., 0:1] + t).flatten(1)], 1)
            if mask is not None:
                logits = logits.masked_fill(~mask, -1e9)
            opp = o.get("opp_kind")
            opp = z.new_zeros(B, len(OPP_KINDS)) if opp is None else opp.float()
            real = o.get("opp_real")
            real = z.new_zeros(B, ID_F) if real is None else self.real_emb(real).sum(1) / 2.8
            v = self.v(torch.cat([z, opp, real], -1)).squeeze(-1)
        return logits, v

    trim = True                                 # (leave the empty rows out while learning; "always": when playing too)


assert ABILITY2 == ABILITY + 1 == SAVE_BASE - 1 and PLAY_BASE == SAVE_BASE + len(SAVES) and N_ACTIONS == PLAY_BASE + N_SLOTS * CELLS
assert SAVES[:N_SLOTS] == tuple(f"slot{s}" for s in range(N_SLOTS)) and far_below
