"""Policy/value network for ClashEnv observations (PyTorch).

  grid (10x32x18) -> small CNN
  units (64 x [embedding + UNIT_F features]) -> per-unit MLP -> units look at each other
       (UnitAttn: one attention layer) -> mean+max pool
  hand (5 card ids), own cycle (3), opp (8 card ids seen from the opponent) -> embeddings
  scalars
  plays (96 x [card embedding + PLAY_F features]: the last plays of both sides) -> PlayHist (the
       newest 32) and PlayLong (the older ones, 33-96), each added to the trunk's output
  unit_fx / unit_bits (64 x the effects on each unit: buffs, shield, game tags, state) -> UnitFx,
       added to each unit's features before the units look at each other
  unit_state (64 x each unit's timers: next repeat, timed effect, quest bar, waiting, ability,
       card cooldowns / charges / uses / build-up, named variables)
       -> UnitState, added the same way
  the game's own numbers for every card and unit (rl/card_stats.json: hp, damage, range, speed,
       what it can hit, damage to towers and buildings, what its hits / landing / death do, ...)
       -> CardStat / UnitStat, added to each card's and each unit's embedding
  (with --core) the decision's vector, every unit, every card and the newest 32 plays as one list ->
       Core (attention layers where each looks at every other), added to the decision's vector and
       to each unit's
  -> trunk -> value, and a factorised policy:
       type:  each wait / ability / save-up / play hand slot 0..3
       tile:  for each hand slot, a map over the 32x18 board (per-cell features from the first
              conv layer, the trunk, the tile's own learned position features and the units
              standing on and around it (UnitTiles), scored against a query made from that
              slot's card). One picker per kind of card - troops, buildings, spells (the card
              data's own kind) - each with its own per-cell features and query, plus each
              card's own learned preference for each tile (card_tile)

The heads are composed into the flat action space of the env (N_ACTIONS logits):
  logit(play slot s on tile c) = type[s] + log_softmax over the legal tiles of s (tile[s])[c]
so a softmax over the legal flat actions is exactly P(type) * P(tile | slot). Sampling,
log-probabilities, entropy and masking then work on the flat logits as before; the mask has
to be passed to forward() so the tile distribution is normalised over the legal tiles.

Deliberately small so it trains on CPU; swap in something bigger once things work.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import torch.utils.checkpoint

from .env import (ABILITY2, CELLS, FX_F, FX_RESERVED, US_F, GRID_C, H, N_ACTIONS, N_SCALARS, N_SLOTS, N_STATES, N_TAG_BITS, OBS_KEYS,  # noqa: F401
                  OPP_KINDS, PLAY_BASE, PLAY_F, PLAY_F_OLD, RECENT_PLAYS, SAVE_ABILITY, SAVE_BASE, SAVES, UNIT_F, WAIT, W, SHOT_F,
                  CL_F, CLV_F)

# this network's own moves are the game's without ABILITY2 (the second ability button, 2026-12-23): it was made and
# taught before it. Its answer has that move as never chosen, so it plays exactly as it did
N_OTHER = PLAY_BASE - 1                   # the waits, the ability, the save-ups
OWN_SAVE, OWN_SAVE_ABILITY = SAVE_BASE - 1, SAVE_ABILITY - 1
N_TYPES = N_OTHER + N_SLOTS
CELL_F = 64                               # per-tile numbers each card scores tiles by (32 until run3 ~11650)
TILE_SCALE = 32 ** 0.5                    # the scores' scale from the 32 days, kept so the widening changes no play
KINDS = ("troop", "building", "spell")    # one tile picker each (by the card data's "kind")
# layers added to a trained network switched off (their output starts at zero, so it plays as
# before): a network saved before one loads with this network's own starting one, and training
# boosts its learning rate for a while (train_selfplay layer_boost). In the order they came
ADDED_LAYERS = ("unit_attn", "unit_tiles", "card_tile", "play_hist", "unit_fx", "unit_state", "card_stat", "unit_stat",
                "shots", "card_live", "tower_kind", "own_deck", "card_level", "play_long", "core", "opp_real", "core3")
STATS_FILE = Path(__file__).resolve().parent / "card_stats.json"      # (tools/make_card_stats.py)
POS_F = 8                                 # learned features per tile: where on the board it is


def far_below(dtype) -> float:
    """The number added to a score to rule it out: -1e9, or in half precision (the learning step
    with --half) -3e4, since -1e9 doesn't fit in 16 bits - it becomes minus infinity, and a row
    with everything ruled out then gives NaN."""
    return -3e4 if dtype == torch.float16 else -1e9


def filled(there: torch.Tensor, rows: bool = False):
    """The rows of a list that hold something, for working without the empty ones (the learning
    step, ClashNet.row_trim): there [B, N] bool -> (flat [M]: where each of the M is in the list
    laid end to end, B x N; pos [M]: where it goes in the packed list, each decision's own in a
    row from 0 and the list cut to the fullest, R x K laid end to end; count [R]: how many each
    decision has; K; which [R]: the decisions kept). rows: only the decisions that have any are
    kept (decision 0 when none has, so every layer still takes part in the pass); else all B, and
    which is None. Finding them waits for the GPU's queued work, so it is done before a pass
    queues any."""
    B, N = there.shape
    flat = there.reshape(-1).nonzero().squeeze(1)
    count = there.sum(1)
    K = max(1, int(count.max())) if N else 1
    b = torch.div(flat, max(N, 1), rounding_mode="floor")
    rank = (there.long().cumsum(1) - 1).reshape(-1).index_select(0, flat)
    which = None
    if rows:
        which = (count > 0).nonzero().squeeze(1)
        if not which.numel():
            which = which.new_zeros(1)
        place = torch.zeros(B, dtype=torch.long, device=there.device).index_copy(
            0, which, torch.arange(which.numel(), device=there.device))
        b, count = place.index_select(0, b), count.index_select(0, which)
    return flat, b * K + rank, count, K, which


class TilePos(nn.Module):
    """Each tile's own learned features (POS_F x 32 x 18), for the tile head. Without them the
    head saw only the units within about a tile and a summary that is the same for every tile, so
    on empty ground every tile looked alike: it couldn't learn "two rows before the river" (run3
    aimed X-Bows in range ~15% of the time, ~13% by chance). Start at zero: no change until
    training finds a use for them."""

    def __init__(self):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(POS_F, H, W))


class UnitAttn(nn.Module):
    """One attention layer over the unit list: each unit (and spell) looks at every other one
    before they are pooled, so the network can relate them ("a Night Witch behind this Golem", "my
    Valkyrie next to their Skeleton Army"); without it each unit was described alone and only an
    average and a maximum of all of them got through. Residual, with the output layer starting at
    zero: until training finds a use for it the network plays exactly as before (run3 stage 3,
    update ~7470: added to a trained network without starting over)."""

    HEADS = 4

    def __init__(self, d: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, u: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """u [B, N, d] unit features, present [B, N] bool (the list's empty slots look at nothing
        and nothing looks at them) -> [B, N, d]."""
        B, N, d = u.shape
        h = self.HEADS
        q, k, v = self.qkv(self.norm(u)).view(B, N, 3, h, d // h).permute(2, 0, 3, 1, 4)    # each [B, h, N, d/h]
        # (an added -1e9, not a True/False mask: a list with no units at all must not give NaN)
        bias = (~present).to(q.dtype)[:, None, None, :] * far_below(q.dtype)
        a = Fn.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(B, N, d)
        return u + self.out(a)


UNIT_TILE_F = 16                          # features of a unit put on its tile


class UnitTiles(nn.Module):
    """Each unit's features (after the attention) put on the tile it stands on, for the tile head:
    which unit is where, what it targets, where it is in its attack. Until this the head saw, per
    tile, only HP sums (the grid: own / enemy x ground / air / building / tower) and a summary of
    the whole unit list that is the same for every tile - it knew "a Golem is walking at my left
    tower" but not on which tile, and a Golem's tile looked like a P.E.K.K.A's (run3 ~9900: hiding
    the grid moved 66% of its move odds, hiding the unit list 12%; P.E.K.K.As placed on an attacker
    16%). Units sharing a tile add up; two 3x3 layers let a tile see the units up to two tiles
    away. The last layer starts at zero: until training finds a use for it the network plays
    exactly as before (added to a trained network at update ~10000, like UnitAttn)."""

    def __init__(self, d: int = 64):
        super().__init__()
        self.proj = nn.Linear(d, UNIT_TILE_F)
        self.net = nn.Sequential(nn.Conv2d(UNIT_TILE_F, 32, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(32, CELL_F, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def board(self, u: torch.Tensor, present: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """u [B, N, d] unit features, present [B, N] bool, xy [B, N, 2] each unit's place as shares
        of the board (x, y in the player's own view: the observation's first two unit features)
        -> [B, UNIT_TILE_F, H, W]: each unit's projected features on its tile, summed per tile."""
        B = u.shape[0]
        p = self.proj(u) * present.unsqueeze(-1).to(u.dtype)
        col = (xy[..., 0].float() * W + 1e-4).floor().clamp(0, W - 1).long()
        row = (xy[..., 1].float() * H + 1e-4).floor().clamp(0, H - 1).long()
        idx = (row * W + col).unsqueeze(-1).expand(-1, -1, p.shape[-1])
        g = p.new_zeros(B, H * W, p.shape[-1]).scatter_add(1, idx, p)
        return g.transpose(1, 2).reshape(B, -1, H, W)

    def forward(self, u: torch.Tensor, present: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """-> [B, CELL_F, H, W], added to the tile head's per-tile features."""
        return self.net(self.board(u, present, xy))


class PlayHist(nn.Module):
    """The play history (obs "plays" / "play_ids": the last plays of both sides, newest first -
    which card, whose, where, how long ago) summed up and added to the trunk's output, which the
    value and both policy heads read. Until this the network saw of the past only which cards had
    been played (its own last three, the opponent's cards in order), not where or when: it could
    not learn "they answer my Hog Rider with a Cannon in the middle" or "they just spent 7 elixir
    on the left". Each play is described by its card's embedding and its numbers, the plays look
    at each other (one attention layer: a play and its answer), and they are pooled three ways:
    their average, their maximum, and the ones the situation now asks for (a query made from the
    trunk's output). The last layer starts at zero: until training finds a use for it the network
    plays exactly as before (added to a trained network, run3 stage 5, like UnitAttn)."""

    def __init__(self, width: int, d: int = 64):
        super().__init__()
        self.d = d
        self.inp = nn.Sequential(nn.Linear(16 + PLAY_F, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.attn = UnitAttn(d)
        nn.init.xavier_uniform_(self.attn.out.weight)       # (only this module's last layer starts at zero)
        self.query = nn.Linear(width, d)
        self.out = nn.Linear(3 * d, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, cards: torch.Tensor, plays: torch.Tensor, at=None) -> torch.Tensor:
        """x [B, width] the trunk's output, cards [B, N, 16] each play's card embedding, plays
        [B, N, PLAY_F] (its first number: 1 for a play, 0 for an empty row) -> [B, width].

        at (the learning step, ClashNet.row_trim): the empty rows left out - filled(plays[..., 0]
        > 0, True), and cards is then [M, 16], only the plays there are, in its order. The same
        numbers come out (to rounding): an empty row is looked at by nothing and read by nothing,
        and a decision with no play at all gets the last layer's constant, which is all the full
        pass gives it."""
        if at is not None:
            return self._trimmed(x, cards, plays, at)
        present = plays[..., 0] > 0                                          # [B, N]
        h = self.attn(self.inp(torch.cat([cards, plays.to(cards.dtype)], -1)), present)
        return self.out(self._pooled(x, h, present))

    def _pooled(self, x: torch.Tensor, h: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """The plays h [B, N, d] (present [B, N]) pooled three ways -> [B, 3 d]."""
        p = present.unsqueeze(-1).to(x.dtype)
        any_play = (p.sum(1) > 0).to(x.dtype)                                # [B, 1]
        mean = (h * p).sum(1) / p.sum(1).clamp(min=1)
        top = (h * p - (1 - p) * 1e4).max(1).values * any_play
        # (an added -1e9, as in UnitAttn: no plays at all must not give NaN)
        score = (torch.einsum("bd,bnd->bn", self.query(x), h) / self.d ** 0.5
                 + (~present).to(h.dtype) * far_below(h.dtype))
        picked = torch.einsum("bn,bnd->bd", torch.softmax(score, -1) * p.squeeze(-1), h)
        return torch.cat([mean, top, picked], -1)

    def _trimmed(self, x, cards, plays, at):
        """forward without the empty rows: each play worked on alone as one flat list of the M
        there are, then only the decisions that have any, each one's plays in a row from 0, the
        list cut to the fullest."""
        flat, pos, count, K, which = at
        f = self.inp(torch.cat([cards, plays.reshape(-1, plays.shape[-1]).index_select(0, flat).to(cards.dtype)], -1))
        h = f.new_zeros(which.numel() * K, self.d).index_copy(0, pos, f).view(-1, K, self.d)
        here = torch.arange(K, device=x.device)[None] < count[:, None]
        out = self.out(self._pooled(x.index_select(0, which), self.attn(h, here), here))
        # (a decision with no play: nothing pooled, so the last layer's constant alone)
        return self.out.bias.to(out.dtype).repeat(x.shape[0], 1).index_copy(0, which, out)


class CoreBlock(nn.Module):
    """One layer of the attention core: every item looks at every other one (attention), then each
    is worked on alone (two plain layers); both added to what came in."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def forward(self, t: torch.Tensor, bias: torch.Tensor, keep: int | None = None) -> torch.Tensor:
        """keep: only the first `keep` items are worked out (they still look at every item) - the
        last layer's case, where nothing reads the others afterwards. -> [B, keep or N, d]."""
        B, N, d = t.shape
        h = self.heads
        q, k, v = self.qkv(self.n1(t)).view(B, N, 3, h, d // h).permute(2, 0, 3, 1, 4)      # each [B, h, N, d/h]
        if keep is not None and keep < N:
            q, t = q[:, :, :keep], t[:, :keep]
        t = t + self.proj(Fn.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(B, -1, d))
        return t + self.ff(self.n2(t))

    def quiet(self) -> "CoreBlock":
        """Both added parts' last layers at zero: the layer passes its input through unchanged
        (a layer added to a trained core: ClashNet.core3) until training moves them."""
        for lin in (self.proj, self.ff[2]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        return self


class Core(nn.Module):
    """An attention core: the decision itself, every unit, every card (its hand, its next cards, the
    opponent's cards seen) and the newest plays as one list, where each item looks at every other
    one through LAYERS attention layers. Until this, units only looked at units (UnitAttn, one
    layer), plays only at plays (PlayHist), and cards at nothing: what related a card in hand to a
    unit on the board or to the opponent's last play had to pass through the trunk's one summary
    vector. (The two other Clash Royale AIs compared on 2026-12-05, RoyaleFish and HastyCR, are
    built around such a core, 6 layers each; this one is small because the GPU's time is what
    paces training - see the speed numbers where it was added.)

    What comes out is added to the decision's vector (which the value and both policy heads read)
    and to each unit's vector (which the tile head puts on the unit's tile). Both output layers
    start at zero: until training finds a use for it the network plays exactly as before (added
    to a trained network, like UnitAttn)."""

    D, LAYERS, HEADS = 128, 2, 4
    PLACES = 16                             # the cards: 5 hand + 3 cycle + 8 of the opponent's

    def __init__(self, width: int, d_unit: int = 64, d_card: int = 16):
        super().__init__()
        d = self.D
        self.x_in = nn.Linear(width, d)
        self.u_in = nn.Linear(d_unit, d)
        self.c_in = nn.Linear(d_card, d)
        self.p_in = nn.Linear(d_card + PLAY_F, d)
        self.place = nn.Parameter(torch.zeros(self.PLACES, d))       # which place a card is in (slot 1, next, ...)
        self.kind = nn.Parameter(torch.zeros(4, d))                  # decision / unit / card / play
        nn.init.normal_(self.place, std=0.02)
        nn.init.normal_(self.kind, std=0.02)
        self.blocks = nn.ModuleList(CoreBlock(d, self.HEADS) for _ in range(self.LAYERS))
        self.x_norm, self.u_norm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.x_out = nn.Linear(d, width)
        self.u_out = nn.Linear(d, d_unit)
        for lin in (self.x_out, self.u_out):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    GROUPS = 3                              # trimmed: the decisions go through in this many groups, by how many items they hold

    def forward(self, x, u, is_unit, h, card_ids, pc, plays, trim: bool = False, slot_on=None, extra=None):
        """x [B, width] the decision's vector, u [B, N, 64] the units (is_unit [B, N]), h [B, 16, 16]
        the cards (card_ids [B, 16]: 0 = an empty place), pc [B, P, 16] / plays [B, P, PLAY_F] the
        newest plays (None: no history in the observation) -> (what to add to x, what to add to u).
        slot_on (SlotScore.on, when the network has one): set, the 4 hand slots share one place
        (their places' average), so which slot a card is in tells the core nothing.

        trim (the learning step): the empty rows are left out. The list has 1 + 64 + 16 + 32 = 113
        places but a decision fills ~46 of them (2026-12-07: 12 units, 13 cards, 20 plays on
        average), and an empty row is looked at by nothing and read by nothing, so each decision's
        own items are moved to the front and the decisions go through in GROUPS groups of like
        size, each cut to its fullest list. The same numbers come out (to rounding) for less than
        half the work; the sizes follow the data, so playing (the move server's recorded
        fixed-size passes) keeps every row.

        extra: a CoreBlock run after the core's own LAYERS (ClashNet.core3, added 2026-12-13 to the
        trained 2-layer core as its own layer, so it gets the new-layer boost)."""
        k = self.kind.to(x.dtype)
        place = self.place.to(x.dtype)
        if slot_on is not None:
            slots = torch.where(slot_on > 0.5, place[:N_SLOTS].mean(0, keepdim=True).expand(N_SLOTS, -1), place[:N_SLOTS])
            place = torch.cat([slots, place[N_SLOTS:]], 0)
        toks = [self.x_in(x)[:, None] + k[0], self.u_in(u) + k[1], self.c_in(h) + place + k[2]]
        there = [is_unit.new_ones(x.shape[0], 1), is_unit, card_ids > 0]
        if plays is not None:
            toks.append(self.p_in(torch.cat([pc, plays.to(pc.dtype)], -1)) + k[3])
            there.append(plays[..., 0] > 0)
        t, there = torch.cat(toks, 1), torch.cat(there, 1)
        n = u.shape[1]
        if trim:
            return self._trimmed(t, there, is_unit, extra)
        dx, du = self._layers(t, there, 1 + n, extra)
        return dx, du * is_unit.unsqueeze(-1).to(du.dtype)

    def _layers(self, t, there, keep: int, extra=None):
        """The list t [B, N, d] (there [B, N]: the rows that hold something) through the layers ->
        (the decision's output [B, width], the output of the rows 1..keep-1 [B, keep-1, 64]: the
        units). The last layer works out only those first `keep` rows: nothing reads the others."""
        # (an added far-below number, as in UnitAttn; the decision's own item is always there, so no
        # row is ever all ruled out)
        bias = (~there).to(t.dtype)[:, None, None, :] * far_below(t.dtype)
        blocks = list(self.blocks) + ([extra] if extra is not None else [])
        for blk in blocks[:-1]:
            t = blk(t, bias)
        t = blocks[-1](t, bias, keep)
        return self.x_out(self.x_norm(t[:, 0])), self.u_out(self.u_norm(t[:, 1:keep]))

    def _trimmed(self, t, there, is_unit, extra=None):
        """forward's trim: -> the same (dx, du) with the empty rows left out of the work."""
        B, n = is_unit.shape
        count = there.sum(1)                                                 # [B] items each decision holds
        # each decision's own items first, in their order (so its units stay right behind the decision's item)
        front = torch.argsort(there.to(torch.uint8), dim=1, descending=True, stable=True)
        n_units = is_unit.sum(1)
        by_size = torch.argsort(count)
        dxs, dus = [], []
        for idx in torch.tensor_split(by_size, min(self.GROUPS, B)):
            K, ku = int(count[idx].max()), int(n_units[idx].max())
            tg = t[idx].gather(1, front[idx, :K, None].expand(-1, -1, t.shape[-1]))
            here = torch.arange(K, device=t.device)[None] < count[idx, None]
            dx, du = self._layers(tg, here, 1 + ku, extra)
            dxs.append(dx)
            dus.append(Fn.pad(du, (0, 0, 0, n - ku)))
        back = torch.argsort(by_size)
        dx, du = torch.cat(dxs)[back], torch.cat(dus)[back]                  # du [B, n, 64]: a decision's units in a row from 0
        # each unit's output back in the unit's own row (they are packed from row 0 as rl.env fills
        # them, but nothing here counts on it)
        rank = (is_unit.long().cumsum(1) - 1).clamp(min=0)
        return dx, du.gather(1, rank[..., None].expand(-1, -1, du.shape[-1])) * is_unit.unsqueeze(-1).to(du.dtype)


class UnitFx(nn.Module):
    """The effects on each unit (obs "unit_fx": what its buffs do, its shield, a spell area's time
    left; "unit_bits": its game tags and its state number) added to the unit's features before
    the units look at each other, so everything downstream gets them: the attention, the pooled
    summary and the units on tiles. Until this the network could not tell a frozen troop from a
    moving one, an invisible Royal Ghost from a visible one, or a Dark Prince with its shield
    from one without. It reads the unit's embedding too (a shield means something else on a Guard
    than on a Dark Prince). The last layer starts at zero: until training finds a use for it the
    network plays exactly as before (added to a trained network, run3 stage 5, like UnitAttn)."""

    STATE_F = 8

    def __init__(self, d: int = 64):
        super().__init__()
        self.state = nn.Embedding(N_STATES, self.STATE_F)
        self.net = nn.Sequential(nn.Linear(16 + FX_F + N_TAG_BITS + self.STATE_F, 64), nn.ReLU(), nn.Linear(64, d))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # the last inputs (rl.env FX_RESERVED: all 0 when the layer went in, filled in one by one
        # since): their weights start at 0 and stay there while the input is 0, so one filled in
        # later starts as no change
        with torch.no_grad():
            self.net[0].weight[:, 16 + FX_F - FX_RESERVED:16 + FX_F] = 0.0

    def forward(self, emb: torch.Tensor, fx: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
        """emb [B, N, 16] each unit's embedding, fx [B, N, FX_F], bits [B, N, 2] int64 (the tag
        word, the state) -> [B, N, d], added to the units' features."""
        shift = torch.arange(N_TAG_BITS, device=bits.device)
        tags = ((bits[..., :1] >> shift) & 1).to(emb.dtype)                  # [B, N, N_TAG_BITS]
        st = self.state(bits[..., 1].clamp(0, N_STATES - 1))
        return self.net(torch.cat([emb, fx.to(emb.dtype), tags, st], -1))


class UnitState(nn.Module):
    """Each unit's timers from the game's own actions (obs "unit_state", rl.env UNIT_STATE: its next
    repeat, its timed effect, its quest bar, waiting to switch on, its ability's cooldown and
    charges), added to the unit's features like UnitFx, with the unit's embedding (a repeat means
    fire spirits on a Furnace, a pulse on an evolution). Small: these come from champions,
    evolutions, heroes and tower troops, and a king waking up. The last layer starts at zero, so a
    trained network loads it switched off and plays exactly as before (run3 stage 5)."""

    def __init__(self, d: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16 + US_F, 32), nn.ReLU(), nn.Linear(32, d))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, emb: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        """emb [B, N, 16], st [B, N, US_F] -> [B, N, d], added to the units' features."""
        return self.net(torch.cat([emb, st.to(emb.dtype)], -1))


class Shots(nn.Module):
    """Shots in flight that land where they were aimed (obs "shots" / "shot_ids": a Mortar's shell,
    a Bowler's rock, a Magic Archer's arrow...), summed up and added to the trunk's output like the
    play history. Until this the network saw none of them: a shell already on its way to a tile
    looked the same as no shell. Each shot is its unit code (embedding and numbers: its damage,
    radius, speed) and where it is, how it moves, where and when it lands; they are pooled as
    their average and their maximum. The last layer starts at zero, so a trained network loads it
    switched off and plays exactly as before (run3 stage 5)."""

    def __init__(self, width: int, d: int = 32):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(16 + SHOT_F, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.out = nn.Linear(2 * d, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, emb: torch.Tensor, shots: torch.Tensor) -> torch.Tensor:
        """emb [B, N, 16] each shot's unit code, shots [B, N, SHOT_F] (its first number: 1 for a
        shot, 0 for an empty row) -> [B, width]."""
        p = (shots[..., :1] > 0).to(emb.dtype)                               # [B, N, 1]
        h = self.inp(torch.cat([emb, shots.to(emb.dtype)], -1))
        any_shot = (p.sum(1) > 0).to(emb.dtype)                              # [B, 1]
        mean = (h * p).sum(1) / p.sum(1).clamp(min=1)
        top = (h * p - (1 - p) * 1e4).max(1).values * any_shot
        return self.out(torch.cat([mean, top], -1))


class CardLive(nn.Module):
    """Each read card's evolution cycle (obs "card_live": its evolution on, evolved on its next
    play, how far through the cycle, plays to go), turned into 16 numbers added to the card's code,
    so the choice, the tile pickers and the win prediction all get it. No constant terms: a card
    without an evolution (all 0) gets exactly nothing, and while no deck has evolutions the layer
    neither changes play nor learns. The last layer starts at zero (run3 stage 5)."""

    def __init__(self, d: int = 16):
        super().__init__()
        self.inp = nn.Linear(CL_F, 32, bias=False)
        self.out = nn.Linear(32, d, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, live: torch.Tensor) -> torch.Tensor:
        """live [B, N, CL_F] -> [B, N, d], added to the cards' codes."""
        return self.out(torch.relu(self.inp(live)))


class CardLevel(nn.Module):
    """Each read card's level above / below the average of the cards known in the battle (obs
    "card_level"), turned into 16 numbers added to the card's code, like the evolution cycles. No
    constant terms: with every card at one level (tournament standard) it is all 0 and gives exactly
    nothing, neither changing play nor learning until games have mixed levels. The last layer
    starts at zero (run3 stage 5)."""

    def __init__(self, d: int = 16):
        super().__init__()
        self.inp = nn.Linear(CLV_F, 16, bias=False)
        self.out = nn.Linear(16, d, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, lv: torch.Tensor) -> torch.Tensor:
        """lv [B, N, CLV_F] -> [B, N, d], added to the cards' codes."""
        return self.out(torch.relu(self.inp(lv)))


class OwnDeck(nn.Module):
    """Its own deck's 8 cards (obs "deck", sorted: no order), each card's code (embedding plus the
    game's numbers) through a small layer, averaged and max-pooled, added to the summary the choice,
    the tile pickers and the win prediction are made from - so it knows from the first tick the three
    cards it hasn't seen in hand yet. The last layer starts at zero (run3 stage 5)."""

    def __init__(self, width: int, d: int = 32):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(16, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.out = nn.Linear(2 * d, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, codes: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """codes [B, 8, 16], ids [B, 8] -> [B, width]."""
        p = (ids > 0).to(codes.dtype).unsqueeze(-1)
        h = self.inp(codes)
        mean = (h * p).sum(1) / p.sum(1).clamp(min=1)
        top = (h * p - (1 - p) * 1e4).max(1).values * (p.sum(1) > 0).to(codes.dtype)
        return self.out(torch.cat([mean, top], -1))


class OppReal(nn.Module):
    """The opponent's real cards for the win prediction only (obs "opp_real": its 4 hand cards, its
    next card and the three after that; user 2026-12-10). Each card's own learned code (not the
    policy's card codes, so this lesson moves nothing the moves are picked from), kept in its place
    (hand, next, cycle mean different things), through a small layer to a number added to the win
    prediction. The last layer starts at zero: a network from before it predicts as it did."""

    def __init__(self, n_cards: int, d: int = 16, hidden: int = 64):
        super().__init__()
        self.emb = nn.Embedding(n_cards + 1, d, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(8 * d, hidden), nn.ReLU())
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cards: torch.Tensor) -> torch.Tensor:
        """cards [B, 8] ids -> [B] added to the value."""
        return self.out(self.net(self.emb(cards.long()).flatten(1))).squeeze(-1)


class TowerKind(nn.Module):
    """Each side's tower troop when it isn't the Tower Princess (obs "tower_kind": the unit id of
    its own princess towers and of the opponent's, 0 for the Tower Princess): each one's code (its
    learned embedding plus its numbers from the game's data, as for a unit on the board) goes
    through a small layer of its own - its own tower troop and the opponent's mean different
    things - and their sum is added to the summary the choice, the tile pickers and the win
    prediction are made from. So it knows them from the first tick and after the towers have
    fallen, not only through the towers standing on the board. A Tower Princess gives exactly
    nothing: while every deck plays her the layer neither changes play nor learns. The last
    layer starts at zero (run3 stage 5)."""

    def __init__(self, width: int, d: int = 32):
        super().__init__()
        self.own = nn.Sequential(nn.Linear(16, d), nn.ReLU())
        self.opp = nn.Sequential(nn.Linear(16, d), nn.ReLU())
        self.out = nn.Linear(2 * d, width, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, emb: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
        """emb [B, 2, 16] (own, opponent's), kind [B, 2] ids -> [B, width]."""
        on = (kind > 0).to(emb.dtype).unsqueeze(-1)
        return self.out(torch.cat([self.own(emb[:, 0]) * on[:, 0], self.opp(emb[:, 1]) * on[:, 1]], -1))


class UnitStat(nn.Module):
    """The game's own numbers for each unit, spell in flight and spell area (rl/card_stats.json
    "units": hp, damage, time between hits, range, speed, what it can hit, damage to crown towers
    and buildings, what a hit does to its targets, charges, dashes, what it brings out, what its
    landing and its death do, ...), turned into 16 numbers added to the unit's embedding - so
    everything that reads a unit gets them. Until this a unit was a learned code alone: what a
    Musketeer's range is, or that a Miner does a fifth of its damage to a tower, had to be worked
    out from wins, card by card, and a unit new to it started blank. The same columns mean the
    same thing for every unit, so what it learns about "range 6" carries over (user 2026-12-03).
    One pass over the whole table (not over each unit on the board). The last layer starts at
    zero: until training finds a use for it the network plays exactly as before."""

    def __init__(self, n_cols: int, d: int = 16):
        super().__init__()
        self.inp = nn.Linear(n_cols, 64)
        self.mid = nn.Linear(64, 64)
        self.out = nn.Linear(64, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, table: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        """table [N, n_cols] one row a unit id, real [N, 1] (0 for the padding id) -> [N, d]."""
        return self.out(torch.relu(self.mid(torch.relu(self.inp(table))))) * real


class CardStat(nn.Module):
    """The same for each card (rl/card_stats.json "cards"): its own numbers (cost, how many it
    brings, where it may go, its radius ...), the numbers of what it makes (a troop, a building, a
    spell in flight or a spell area: UnitStat's columns) and of a second kind it makes (Goblin
    Gang's Spear Goblins). Added to the card's embedding wherever a card is read: its hand and
    next card, its cycle, the opponent's cards seen and the play history. Each part has its own
    first layer, so columns added to the data later (at the end) start as no change. The last
    layer starts at zero."""

    def __init__(self, n_own: int, n_cols: int, d: int = 16):
        super().__init__()
        self.own = nn.Linear(n_own, 64)
        self.a = nn.Linear(n_cols, 64, bias=False)
        self.b = nn.Linear(n_cols, 64, bias=False)
        self.mid = nn.Linear(64, 64)
        self.out = nn.Linear(64, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, own: torch.Tensor, a: torch.Tensor, b: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        """own [N, n_own], a / b [N, n_cols] one row a card id, real [N, 1] -> [N, d]."""
        return self.out(torch.relu(self.mid(torch.relu(self.own(own) + self.a(a) + self.b(b))))) * real


def stat_tables(n_unit_types: int, n_cards: int) -> dict:
    """The stat tables by id (rl.env.Vocab's): {"unit": [n_unit_types + 1, F], "card_own":
    [n_cards + 1, O], "card_a" / "card_b": [n_cards + 1, F], "unit_real" / "card_real": [N, 1]
    (0 for the padding id)}, float32. A name the data doesn't have: zeros. No data file, or a
    card list that doesn't match: all zeros (with the file's columns, or 1)."""
    cols, own_cols, units, cards = ["-"], ["-"], {}, {}
    try:
        raw = json.loads(STATS_FILE.read_text(encoding="utf-8"))
        cols, units, cards = list(raw["cols"]), raw["units"], raw["cards"]
        own_cols = [c for c in raw["card_cols"] if not c.startswith(("a_", "b_"))]
    except (OSError, ValueError, KeyError):
        pass
    at = {c: i for i, c in enumerate(cols)}
    own_at = {c: i for i, c in enumerate(own_cols)}
    out = {"unit": torch.zeros(n_unit_types + 1, len(cols)), "card_own": torch.zeros(n_cards + 1, len(own_cols)),
           "card_a": torch.zeros(n_cards + 1, len(cols)), "card_b": torch.zeros(n_cards + 1, len(cols)),
           "unit_real": torch.ones(n_unit_types + 1, 1), "card_real": torch.ones(n_cards + 1, 1)}
    out["unit_real"][0] = 0.0
    out["card_real"][0] = 0.0
    try:
        from .cards import CardTable
        from .env import Vocab
        vocab = Vocab(CardTable())
        for name, row in units.items():
            i = vocab.unit(name)
            if 0 < i <= n_unit_types:
                for c, v in row.items():
                    if c in at:
                        out["unit"][i, at[c]] = float(v)
        if len(vocab.cards) in (n_cards, n_cards + 1):
            for name, i in vocab.card_id.items():
                if not 0 < i <= n_cards:
                    continue
                for c, v in (cards.get(name) or {}).items():
                    if c in own_at:
                        out["card_own"][i, own_at[c]] = float(v)
                    elif c[:2] in ("a_", "b_") and c[2:] in at:
                        out["card_" + c[0]][i, at[c[2:]]] = float(v)
    except Exception:                           # noqa: BLE001 (no card data: zeros)
        pass
    return out


SLOT_COST, SLOT_READY = 13, 17                # where each hand slot's cost and ready flag are in the scalars (rl.env)


class SlotScore(nn.Module):
    """One shared scorer for the 4 hand slots (2026-12-10). In the game a slot's place means nothing
    (a played card's slot gets the next card), but the network read the hand in slot order: the
    trunk had its own weights for each slot's card, cost and ready flag, and the move-kind head its
    own output for "play slot s" and "save up for slot s". So what it learned about a card in slot 1
    did not carry over to the same card in slot 3, and the same hand in another order changed the
    top choice in 59% of reorderings (snap 23000).

    With `on` set: the trunk takes the sum of one shared layer over the 4 slots (each slot's card,
    cost and ready flag) in place of the slot-by-slot weights, the core puts every hand slot at one
    shared place, and each slot's play and save-up scores come from one shared scorer of (the
    decision's vector, that slot's card, cost and ready flag). The same hand in any order then gives
    the same chances for each card (to rounding).

    `on` is a saved number, not a setting: a network saved before this loads with it off and plays
    exactly as before (the old weights in use, this layer's outputs not), so the move server can
    hold old and new networks alike (the frozen opponent, older snapshots). Switched on by
    tools/slot_distill.py, which starts it from the old weights and teaches it the old network's
    choices averaged over every slot order."""

    IN = 16 + 2                                 # a slot's card vector, its cost and its ready flag

    def __init__(self, width: int, trunk_width: int = 512, hid: int = 128):
        super().__init__()
        self.hand = nn.Linear(self.IN, trunk_width, bias=False)     # into the trunk's first layer, summed over slots
        self.base = nn.Linear(width, 2)                             # [play, save up], from the decision alone
        self.score = nn.Sequential(nn.Linear(width + self.IN, hid), nn.ReLU(), nn.Linear(hid, 2))
        nn.init.zeros_(self.score[2].weight)
        nn.init.zeros_(self.score[2].bias)
        nn.init.zeros_(self.base.weight)
        with torch.no_grad():
            self.base.bias.copy_(torch.tensor([0.0, -3.0]))        # (as a fresh type head: saving tried now and then)
        self.register_buffer("on", torch.ones(()))

    @staticmethod
    def slot_in(h: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        """Each hand slot's numbers [B, 4, IN] from the cards' vectors h [B, 16, 16] and the scalars."""
        return torch.cat([h[:, :N_SLOTS], sc[:, SLOT_COST:SLOT_COST + N_SLOTS, None].to(h.dtype),
                          sc[:, SLOT_READY:SLOT_READY + N_SLOTS, None].to(h.dtype)], -1)

    def scores(self, x: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """-> [B, 4, 2]: each slot's (play, save up) score from x [B, width] and slot_in f."""
        return self.base(x)[:, None] + self.score(torch.cat([x[:, None].expand(-1, N_SLOTS, -1), f.to(x.dtype)], -1))

    @torch.no_grad()
    def start_from(self, net: "ClashNet"):
        """Switched on, started from `net`'s old slot-by-slot weights: the trunk's layer as their
        average over the 4 slots, the play and save-up scores as the type head's average over its 4
        slot outputs (so at first every slot gets the same score from the decision: which card to
        play is what tools/slot_distill.py teaches it)."""
        w = net.trunk[0].weight
        width = net.trunk[2].out_features
        c0 = width + 128                        # (after the board and the units' mean and max)
        s0 = c0 + 16 * 16                       # (the scalars, after the 16 cards)
        per = [torch.cat([w[:, c0 + 16 * s:c0 + 16 * (s + 1)], w[:, s0 + SLOT_COST + s, None],
                          w[:, s0 + SLOT_READY + s, None]], 1) for s in range(N_SLOTS)]
        self.hand.weight.copy_(sum(per) / N_SLOTS)
        pw, pb = net.pi_type.weight, net.pi_type.bias
        self.base.weight.copy_(torch.stack([pw[N_OTHER:].mean(0), pw[OWN_SAVE:OWN_SAVE + N_SLOTS].mean(0)]))
        self.base.bias.copy_(torch.stack([pb[N_OTHER:].mean(), pb[OWN_SAVE:OWN_SAVE + N_SLOTS].mean()]))
        nn.init.zeros_(self.score[2].weight)
        nn.init.zeros_(self.score[2].bias)
        self.on.fill_(1.0)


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
        # the win prediction also gets which kind of opponent this is (obs "opp_kind"): against the
        # heuristic a loss is likely, against itself it's a coin flip, and without knowing which
        # its guess is an average of both. Only this head reads it; the policy never does
        self.v = nn.Linear(width + len(OPP_KINDS), 1)
        # type head
        self.pi_type = nn.Linear(width, N_TYPES)
        nn.init.zeros_(self.pi_type.weight)
        with torch.no_grad():
            # a fresh policy mostly takes the usual 10-tick wait (~85%), plays a card about one
            # decision in ten and picks one of the other waits about one in fifty
            self.pi_type.bias.zero_()
            self.pi_type.bias[:N_OTHER] = -2.0
            self.pi_type.bias[WAIT] = 3.5
            self.pi_type.bias[OWN_SAVE:OWN_SAVE + len(SAVES)] = -3.0     # saving up: tried now and then
        # tile head
        self.cell_ctx = nn.Linear(width, 32)
        # one picker per kind of card (KINDS): its own per-cell features and query. Until run3 ~11650
        # one picker served every card, so a strong lesson for one kind moved the others too (the
        # spell-aim floor, ~6230: Golems at the back 44% -> 6%). The kinds were copies of it then
        self.cells = nn.ModuleList(nn.Sequential(nn.Conv2d(32 + 32 + POS_F, 64, 1), nn.ReLU(), nn.Conv2d(64, CELL_F, 1))
                                   for _ in KINDS)
        self.queries = nn.ModuleList(nn.Linear(width + 16, CELL_F) for _ in KINDS)
        for q in self.queries:
            nn.init.zeros_(q.weight)            # tiles start uniform over the legal ones
            nn.init.zeros_(q.bias)
        self.pi = self.pi_type                  # (kept for code that reads the head)
        # registered last, so the parameters before it keep their order (a saved optimizer's
        # state lines up; see upgrade_state_dict)
        self.tile_pos = TilePos()
        self.unit_attn = UnitAttn(64)           # (registered last too, after tile_pos)
        self.unit_tiles = UnitTiles(64)         # (and after unit_attn)
        # each card's own learned preference for each tile (in its player's own view), added to its
        # tile scores: room of its own that no other card's lessons move. Starts at zero
        self.card_tile = nn.Embedding(n_cards + 1, CELLS)
        nn.init.zeros_(self.card_tile.weight)
        self.play_hist = PlayHist(width)        # (after card_tile)
        self.unit_fx = UnitFx(64)               # (after play_hist)
        self.unit_state = UnitState(64)         # (after unit_fx)
        # the game's numbers for each card and unit (the tables are read from rl/card_stats.json
        # each time: they are not saved with the network, so a regenerated file is what it sees)
        for k, v in stat_tables(n_unit_types, n_cards).items():
            self.register_buffer("stats_" + k, v, persistent=False)
        self.card_stat = CardStat(self.stats_card_own.shape[1], self.stats_unit.shape[1])   # (after unit_state)
        self.unit_stat = UnitStat(self.stats_unit.shape[1])     # (after card_stat)
        self.shots = Shots(width)               # (after unit_stat)
        self.card_live = CardLive()             # (after shots)
        self.tower_kind = TowerKind(width)      # (after card_live)
        self.own_deck = OwnDeck(width)          # (after tower_kind)
        self.card_level = CardLevel()           # (after own_deck)
        # the older plays (33-96; play_hist reads the newest 32): a PlayHist of its own,
        # started from play_hist's trained layers when added to a trained network (load_state_dict)
        self.play_long = PlayHist(width)        # (after card_level)
        # the attention core (after play_long: the newest addition last): only when asked for
        # (train_selfplay --core sets use_core) or when a saved network has one (load_state_dict)
        self.core = Core(width) if self.use_core else None
        # the damage-taken prediction (train_selfplay --aux-damage: how much of its own towers' health
        # it loses in the next DMG_AHEAD_MS of battle, read beside the win prediction from the same
        # numbers; learned only, never used to pick a move): only when asked for (use_dmg)
        self.dmg = nn.Linear(width + len(OPP_KINDS), 1) if self.use_dmg else None
        self.last_dmg = None
        # the damage-dealt prediction (train_selfplay --aux-dealt, user 2026-12-19: the damage-taken one's pair):
        # how much of the OPPONENT's towers' health goes in the next DMG_AHEAD_MS, the same way; learned only
        self.dealt = nn.Linear(width + len(OPP_KINDS), 1) if self.use_dealt else None
        self.last_dealt = None
        # the opponent's next play (train_selfplay --aux-next: which card it plays in the next
        # NEXT_AHEAD_MS of battle, id 0 for none; read from the decision vector the move picker reads, so
        # what it learns shapes what the picker sees; learned only, never used to pick a move): only when
        # asked for (use_next)
        self.nxt = nn.Linear(width, n_cards) if self.use_next else None
        self.last_next = None
        # where the opponent's next play goes and how soon (train_selfplay --aux-where / --aux-when: 6 areas,
        # 5 time bins; the same way as nxt, from the same vector): only when asked for (use_where, use_when)
        self.nxt_where = nn.Linear(width, 6) if self.use_where else None
        self.nxt_when = nn.Linear(width, 5) if self.use_when else None
        self.last_where = self.last_when = None
        # each card id's kind (KINDS index; the padding id 0 and unknown cards: troop)
        self.register_buffer("card_kind", card_kinds(n_cards))
        # the shared scorer for the hand's slots (SlotScore): only when asked for (use_slots) or when a
        # saved network has one (load_state_dict); built on, a network loaded from before it has it off
        self.slots = SlotScore(width, self.trunk[0].out_features) if self.use_slots else None
        # the opponent's real cards for the win prediction (OppReal): only when asked for (use_opp_real:
        # training with --opp-real, or resuming a run whose network has it); a network from before it
        # gets a fresh one that adds nothing until it learns (ADDED_LAYERS)
        self.opp_real = OppReal(n_cards) if self.use_opp_real else None
        # the attention core's third layer (2026-12-13): with the core, run after its two (Core.forward's
        # extra); its own layer so it learns at the new-layer boost, and a network saved before it gets
        # one that passes everything through unchanged (CoreBlock.quiet): it plays exactly as it did
        self.core3 = CoreBlock(Core.D, Core.HEADS).quiet() if self.core is not None else None
        # the left-right symmetric network (train_selfplay --sym, 2026-12-13): each decision also read
        # with its view flipped left-right, the two answers' move scores averaged (each move with its
        # mirror image's) and their win estimates too, so a move and its mirror move in the mirrored
        # situation always get the same chance. sym_on, saved with the weights: 1 for a network that
        # plays this way (one saved before it: 0, plays as it did); between, that far from its own view's
        # answer to the averaged one (train_selfplay --sym-ramp: switching it on at once halved how often
        # run3's network played a card - a move the two views disagree on loses in the average). A
        # network built `symmetric` reads both halves every time and blends by sym_on (the move server's
        # recorded passes then serve every kind); one built without reads only its own view
        self.register_buffer("sym_on", torch.tensor(1.0 if self.symmetric else 0.0))
        # the one-pass symmetric network (train_selfplay --canon, 2026-12-14): each decision turned to one of
        # its two left-right orientations by a fixed rule that always picks the opposite one for the
        # mirrored decision (_canon_score), read once, and the answer turned back, so a move and its mirror
        # move in the mirrored situation get the same chance at the cost of one pass, not two. A decision
        # that is its own mirror image (the rule can't pick: the opening's empty board) gets each move's
        # chance averaged with its mirror move's - from the same pass, as the mirror image reads the same.
        # canon_on, saved with the weights: 1 for a network that plays this way; 0 (one saved before it, a
        # frozen opponent) answers from its own view as it did. A network built `canonical` works the
        # orientation out every time and lets canon_on pick (the move server's recorded passes serve both)
        self.register_buffer("canon_on", torch.tensor(1.0 if self.canonical else 0.0))
        # form_ids, saved with the weights: 1 once the evo and hero forms' learned ids were started from
        # their base form's (copy_form_ids, 2026-12-20); 0 in a network saved before (it plays as it did)
        self.register_buffer("form_ids", torch.tensor(0.0))
        g = torch.Generator().manual_seed(20261214)     # (the rule's fixed numbers: the same in every process)
        self.register_buffer("_cw_grid", torch.randn(GRID_C, H, W, generator=g), persistent=False)
        self.register_buffer("_cw_unit", torch.randn(UNIT_F, generator=g), persistent=False)
        self.register_buffer("_cw_shot", torch.randn(SHOT_F, generator=g), persistent=False)
        # (the play rows' first PLAY_F_OLD numbers as drawn before the evolution numbers, so the rule and
        # the numbers after it stay the same; the evolution numbers: 0 - the mirror doesn't change them)
        cw_play = torch.randn(PLAY_F_OLD, generator=g)
        self.register_buffer("_cw_scal", torch.randn(N_SCALARS, generator=g), persistent=False)
        self.register_buffer("_cw_play", torch.cat([cw_play, torch.zeros(PLAY_F - PLAY_F_OLD)]), persistent=False)
        corner, self.mirror_card = card_corners(n_cards)
        self.register_buffer("card_corner", corner, persistent=False)

    @torch.no_grad()
    def start_ability_save(self, bias: float | None = None):
        """The ability's save-up switched on for a network saved before it (where it loads as
        never chosen: upgrade_state_dict): no weights and a bias it is tried now and then from
        (ABILITY_SAVE_START); when to use it is learned from there. For the network in training
        only (the trainer calls it once, when its saved state is from before the move)."""
        self.pi_type.weight[OWN_SAVE_ABILITY].zero_()
        self.pi_type.bias[OWN_SAVE_ABILITY] = ABILITY_SAVE_START if bias is None else bias

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Also loads a network saved with an older set of save-up actions (run3 before update
        ~1625: none; ~1625-1940: to 6, 8 and 10 elixir), its snapshots included: see
        upgrade_state_dict. Everything else the network had learned stays as it was. A network
        from before the unit attention (UnitAttn) gets this network's own starting one, which
        changes nothing (its output starts at zero); the same for one from before the units on
        tiles (UnitTiles), for the per-card tile preferences (card_tile, zero), the cards' kinds
        (card_kind), the play history (PlayHist), the effects on units (UnitFx), the units' timers
        (UnitState) and the cards' and units' numbers (CardStat, UnitStat: saved with fewer columns
        than the data has now, the new columns' weights start at zero)."""
        sd = upgrade_state_dict(state_dict)
        # (the damage-taken prediction: a network without it ignores a saved one's; one with it keeps
        # its own starting one when the saved network has none - it picks no moves either way)
        if any(k.startswith("dmg.") for k in sd) != (self.dmg is not None):
            sd = {k: v for k, v in sd.items() if not k.startswith("dmg.")}
            if self.dmg is not None:
                sd.update({"dmg." + k: v.detach().clone() for k, v in self.dmg.state_dict().items()})
        if any(k.startswith("dealt.") for k in sd) != (self.dealt is not None):     # (the same for damage dealt)
            sd = {k: v for k, v in sd.items() if not k.startswith("dealt.")}
            if self.dealt is not None:
                sd.update({"dealt." + k: v.detach().clone() for k, v in self.dealt.state_dict().items()})
        # (the opponent's next-play guess, and where and when it comes: the same way)
        for name in ("nxt", "nxt_where", "nxt_when"):
            mod = getattr(self, name)
            if any(k.startswith(name + ".") for k in sd) != (mod is not None):
                sd = {k: v for k, v in sd.items() if not k.startswith(name + ".")}
                if mod is not None:
                    sd.update({name + "." + k: v.detach().clone() for k, v in mod.state_dict().items()})
        if self.core is None and any(k.startswith("core.") for k in sd):      # (a network saved with its core: built for it)
            self.core = Core(self.trunk[2].out_features).to(next(self.parameters()).device)
        if self.core is not None and self.core3 is None:        # (and its third layer: ADDED_LAYERS fills it in below)
            self.core3 = CoreBlock(Core.D, Core.HEADS).quiet().to(next(self.parameters()).device)
        # the shared slot scorer (SlotScore): built for a network saved with one; a network saved
        # before it gets this one's own with `on` off, so it plays exactly as it did
        # (the opponent's real cards, OppReal: a network built without it - an exam's, a tool's - drops
        # a saved one's: it picks no moves, so every network of a move server keeps one layout)
        if self.opp_real is None and any(k.startswith("opp_real.") for k in sd):
            sd = {k: v for k, v in sd.items() if not k.startswith("opp_real.")}
        if any(k.startswith("slots.") for k in sd):
            if self.slots is None:
                self.slots = SlotScore(self.trunk[2].out_features, self.trunk[0].out_features).to(next(self.parameters()).device)
        elif self.slots is not None:
            sd = dict(sd)
            sd.update({"slots." + k: v.detach().clone() for k, v in self.slots.state_dict().items()})
            sd["slots.on"] = torch.zeros_like(self.slots.on)
        # (and the units' timers: inputs added after the layer went in - idle_prog, idle_left, charge)
        # (and the play history's 5-minute age, added with the longer history, and its Mirror mark:
        # every layer that reads a play row - the newest plays', the older plays', the core's)
        for k in ("card_live.inp.weight", "card_stat.own.weight", "card_stat.a.weight", "card_stat.b.weight", "unit_stat.inp.weight",
                  "unit_state.net.0.weight", "play_hist.inp.0.weight", "play_long.inp.0.weight", "core.p_in.weight"):
            mod, _, par = k.rpartition(".")
            if k not in sd:
                continue
            want = self.get_submodule(mod).weight.shape[1]
            if k in sd and sd[k].shape[1] < want:
                sd = dict(sd)
                sd[k] = torch.cat([sd[k], sd[k].new_zeros(sd[k].shape[0], want - sd[k].shape[1])], 1)
        # the trunk saved with the side input (true blue / red, the last of the numbers, updates
        # 15395-~15400): that column dropped - as if it read the bottom side, 0
        want = self.trunk[0].weight.shape[1]
        if "trunk.0.weight" in sd and sd["trunk.0.weight"].shape[1] == want + 1:
            sd = dict(sd)
            sd["trunk.0.weight"] = sd["trunk.0.weight"][:, :want]
        self.added_layers = []                  # (the ADDED_LAYERS this load started switched off)
        for name in ADDED_LAYERS:
            if getattr(self, name, None) is None:       # (a layer this network doesn't have: the core when not asked for)
                continue
            if not any(k.startswith(name + ".") for k in sd):
                self.added_layers.append(name)
                sd = dict(sd)
                for k, v in getattr(self, name).state_dict().items():
                    sd[name + "." + k] = v.detach().clone()
        # the whole battle's plays (PlayLong) start as a copy of the newest 32's trained layers (it
        # knows already what a play means) with its own output at zero, so nothing changes at the
        # switch; a network from before the play history has nothing to copy
        if "play_long" in self.added_layers and "play_hist" not in self.added_layers:
            for k in list(sd):
                if k.startswith("play_hist.") and not k.startswith("play_hist.out."):
                    sd["play_long." + k[len("play_hist."):]] = sd[k].detach().clone()
        if "card_kind" not in sd:
            sd = dict(sd)
            sd["card_kind"] = self.card_kind.detach().clone()
        if "sym_on" not in sd:                  # (saved before the symmetric network: plays as it did)
            sd = dict(sd)
            sd["sym_on"] = torch.zeros_like(self.sym_on)
        if float(sd["sym_on"]) > 0 and not self.symmetric:
            self.symmetric = True               # (a symmetric one loaded where none was asked for: reads both halves)
        if "canon_on" not in sd:                # (saved before the one-pass symmetric network: plays as it did)
            sd = dict(sd)
            sd["canon_on"] = torch.zeros_like(self.canon_on)
        if float(sd["canon_on"]) > 0 and not self.canonical:
            self.canonical = True               # (a one-pass symmetric one loaded into a plain network)
        if "form_ids" not in sd:                # (saved before the forms' ids were copied: as it was)
            sd = dict(sd)
            sd["form_ids"] = torch.zeros_like(self.form_ids)
        return super().load_state_dict(sd, strict, assign)

    @torch.no_grad()
    def copy_form_ids(self, pairs) -> int:
        """Each evo or hero form's learned unit id set to its base form's (pairs: [(form id, base id)],
        form_id_pairs). Until 2026-12-20 every form had an id of its own, random and unrelated to its
        base's (cosine 0.04 on 65 forms at 30325; they had moved ~2% from their random start), so what
        the network learned about a Bat reached the evo Bat only through the game numbers they share.
        What tells them apart from then on: the numbers that differ (health, the evo's extras) and what
        they learn apart. For the network in training only, once (form_ids 0 -> 1). -> rows copied."""
        w = self.unit_emb.weight
        n = 0
        for form, base in pairs:
            if 0 < form < w.shape[0] and 0 < base < w.shape[0] and form != base:
                w[form].copy_(w[base])
                n += 1
        self.form_ids.fill_(1.0)
        return n

    # build the attention core (rl.model.Core) into new networks: train_selfplay --core
    use_core = False
    # build the damage-taken prediction into new networks: train_selfplay --aux-damage
    use_dmg = False
    use_dealt = False
    # build the opponent's next-play guess into new networks: train_selfplay --aux-next
    use_next = False
    # build the guesses where and when the opponent plays next: train_selfplay --aux-where / --aux-when
    use_where = use_when = False
    # read every decision both ways (the symmetric network): train_selfplay --sym, and every network of a
    # move server that serves a symmetric one (rl/exam.py; sym_on picks which answer each one gives)
    symmetric = False
    # turn every decision to one orientation (the one-pass symmetric network): train_selfplay --canon, and
    # every network of a move server that serves one (rl/exam.py; canon_on picks which answer each gives)
    canonical = False
    # build the shared slot scorer (SlotScore) into new networks: a run whose saved network has one,
    # and every network of its move server (an older one then loads with it off: the same moves)
    use_slots = False
    # build the opponent's-real-cards layer (OppReal) into new networks: train_selfplay --opp-real
    use_opp_real = False
    # the attention core left out of the pass (train_selfplay input_use measures what it changes)
    core_off = False
    # while learning, the core's in-between results worked out again on the way back instead of kept
    # (as play_long's are): less of the GPU's memory for more of its time. Off: they fit (see Core)
    core_checkpoint = False
    core_trim = True                        # the learning step leaves the core's empty rows out (Core.forward)
    # the learning step leaves the unit list's and the play history's empty rows out (_body: 64 unit
    # rows hold ~12 units and 96 play rows ~29 plays, 2026-12-07): the same numbers, less work.
    # False: every row, as when playing (the tests compare the two)
    row_trim = True

    # while learning, score tiles only for the rows that have a playable slot (see forward); False:
    # every row, as when playing (the tests compare the two)
    sparse_tiles = True

    @staticmethod
    def _rows(need: torch.Tensor) -> torch.Tensor:
        """The row numbers where `need` [B] is set; row 0 when none is, so every layer still takes
        part in the pass (its share of the learning signal an exact 0, as when all rows are done)."""
        rows = need.nonzero().squeeze(1)
        return rows if rows.numel() else rows.new_zeros(1)

    # the learning step's recorded body (graph_body): used in place of _body for a batch of its
    # size while learning in half precision; None: _body every time
    _graphed = None

    def forward(self, obs: dict, mask: torch.Tensor | None = None):
        """-> (flat logits [B, N_ACTIONS], value [B]). mask: [B, N_ACTIONS] bool legal actions."""
        if self.symmetric:
            return self._sym_forward(obs, mask)
        if self.canonical:
            return self._canon_forward(obs, mask)
        return self._one_view(obs, mask)

    def _canon_q(self, obs: dict) -> tuple:
        """-> ([B] the board picture's part, [B] the rest's) of a fixed number from what the left-right
        mirror changes (the board picture; the units', shots' and plays' rows; the scalars), the same
        whatever order the units and shots are listed in: the rule's half (_canon_score). In full precision."""
        from .mirror import SHOT_ON, UNIT_ON
        f = torch.float32
        mark = lambda ids: torch.sin(ids.to(f) * 12.9898 + 0.5)              # noqa: E731 (a fixed number per id)
        g = (obs["grid"].to(f) * self._cw_grid).flatten(1).sum(1)
        u = obs["units"].to(f)
        q = (torch.tanh(u @ self._cw_unit + mark(obs["unit_ids"])) * (u[..., UNIT_ON] > 0)).sum(1)
        if "shots" in obs:
            s, sid = obs["shots"].to(f), obs.get("shot_ids")
            q = q + (torch.tanh(s @ self._cw_shot + (0 if sid is None else mark(sid))) * (s[..., SHOT_ON] > 0)).sum(1)
        if "plays" in obs:                      # (the history keeps its order: each place its own number)
            p, pid = obs["plays"].to(f), obs.get("play_ids")
            k = torch.arange(p.shape[1], device=p.device, dtype=f)
            t = p @ self._cw_play + torch.sin(k * 0.731) + (0 if pid is None else mark(pid))
            q = q + (torch.tanh(t) * (p[..., 0] > 0)).sum(1)
        return g, q + obs["scalars"].to(f) @ self._cw_scal

    def _canon_score(self, obs: dict, mo: dict) -> tuple:
        """-> (flip [B]: read this decision mirrored, tie [B]: it is its own mirror image). The score
        q(decision) - q(its mirror) is exactly minus itself for the mirrored decision, so of a decision
        and its mirror image exactly one is read mirrored. Its own mirror image (a tie): judged without
        the board picture, which puts a unit on the middle line (the King Towers) in the column right of
        it, in either view - so the opening's two views differ there, and the picture still picks which
        of them is read (both then get the same answer)."""
        (ga, qa), (gb, qb) = self._canon_q(obs), self._canon_q(mo)
        d = (ga + qa) - (gb + qb)
        tie = (qa - qb).abs() <= self.CANON_TIE * (1 + qa.abs() + qb.abs())
        # (steadier, user 2026-12-14: the whole-board score above crosses 0 whenever troops move - the
        # reading direction flipped 16-72 times a battle - so it only breaks ties now; first the towers'
        # health left against right, then the lanes of the newest plays. Each is exactly minus itself
        # for the mirror image, so the rule stays exact)
        tw, ln = self._canon_steady(obs)
        flip = torch.where(tw != 0, tw > 0, torch.where(ln != 0, ln > 0, d > 0))
        tie = tie & (tw == 0) & (ln == 0)
        if "read" not in obs:                   # (saved before the direction was kept)
            return flip, tie
        # (the battle's kept direction, where it has one: rl/env.py READ_DIR, user 2026-12-21. The mirrored
        # decision carries the opposite, so of the two exactly one is still read mirrored)
        r = obs["read"].reshape(-1)
        return torch.where(r != 0, r > 0, flip), tie & (r == 0)

    CANON_TIE = 1e-6                       # (rounding is ~1e-7 of the numbers added up)
    CANON_PLAYS = 8                        # (the newest this many plays' lanes: _canon_steady)

    def _canon_steady(self, obs: dict) -> tuple:
        """-> ([B] the towers' health on the left minus the right - its own, and the enemy's counted
        1.37 times so equal damage to its left and their right doesn't cancel out; [B] of the newest
        CANON_PLAYS plays whose place it knows, those on the left minus those on the right, the middle
        line not counted). Both exactly minus themselves for the mirror image: each left tile's number
        less its mirror tile's, added up in the same order either way; the plays' sides are whole numbers."""
        # (plain slicing and Python numbers only: the move server replays this pass from a CUDA-graph
        # recording, where a tensor made from a list would be a copy to the card mid-recording)
        f = torch.float32
        g = obs["grid"].to(f)
        half = g.shape[-1] // 2
        diff = g[..., :half] - g[..., half:].flip(-1)                   # (each column less its mirror column)
        tw = diff[:, 3].flatten(1).sum(1) + 1.37 * diff[:, 7].flatten(1).sum(1)    # (towers' health: own, enemy's)
        if "plays" not in obs:
            return tw, torch.zeros_like(tw)
        from .mirror import PLAY_WHERE, PLAY_X
        p = obs["plays"][:, :self.CANON_PLAYS].to(f)
        x, known = p[..., PLAY_X], (p[..., 0] > 0) & (p[..., PLAY_WHERE] > 0)
        side = (x < 0.5 - 1e-4).to(f) - (x > 0.5 + 1e-4).to(f)       # (left +1, right -1; positions are 1/18000 apart)
        return tw, (side * known).sum(1)

    def _canon_forward(self, obs: dict, mask):
        """forward for the one-pass symmetric network (canon_on 1; 0: the own view's answer, as
        _one_view): each decision read in the orientation _canon_score picks, its move scores turned back
        (a move with no mirror move - a corner card at column 0 - ruled out when read mirrored); a tie
        gets each move's chance the mean of its own and its mirror move's. The win estimate is the
        orientation's own; the where-guess (last_where) turned back too."""
        from .mirror import mirror_mask, mirror_obs, slot_corner
        on = self.canon_on > 0.5
        cor = slot_corner(obs["hand"], obs["cycle"], self.card_corner, self.mirror_card)
        mo = mirror_obs(obs)
        flip, tie = self._canon_score(obs, mo)
        flip, tie = flip & on, tie & on
        pick = lambda a, b: torch.where(flip.view(-1, *[1] * (a.dim() - 1)), b, a)     # noqa: E731
        view = {k: pick(v, mo[k]) if torch.is_tensor(v) and mo[k] is not v else v for k, v in obs.items()}
        vmask = None if mask is None else pick(mask, mirror_mask(mask, cor))
        lg, v = self._one_view(view, vmask)
        lg = lg.float()
        idx, ok = mirror_index(cor)
        out = torch.where(flip[:, None], torch.where(ok, lg.gather(1, idx), -1e9), lg)
        if torch.is_grad_enabled() and self.last_where is not None:      # (worked out only then: else it is an earlier pass's)
            w = self.last_where                 # (6 areas, 3 * lane + depth: the lanes swap; a tie: the mean)
            sw = torch.cat([w[:, 3:], w[:, :3]], 1)
            self.last_where = torch.where(tie[:, None], 0.5 * (w + sw), torch.where(flip[:, None], sw, w))
        if mask is not None:
            out = out.masked_fill(~mask, -1e9)
        lp = torch.log_softmax(out, -1)
        lm = torch.where(ok, lp.gather(1, idx), -1e9)
        mean = torch.logaddexp(lp, lm) - math.log(2.0)
        return torch.where(tie[:, None], mean, out), v

    def _sym_forward(self, obs: dict, mask):
        """forward for the symmetric network: the decisions and their mirror images (rl.mirror) in one
        pass; each move's score the mean of its own and its mirror move's in the mirrored view (a corner
        card at column 0 has none: its own), the win estimate the mean of the two. sym_on (0 to 1) blends
        from the decision's own view's answer (0: exactly it) to that. The learning step's other outputs
        (last_*): own view."""
        from .mirror import mirror_mask, mirror_obs, slot_corner
        B = obs["grid"].shape[0]
        cor = slot_corner(obs["hand"], obs["cycle"], self.card_corner, self.mirror_card)
        mo = mirror_obs(obs)
        both = {k: torch.cat([v, mo[k]]) if torch.is_tensor(v) and v.dim() and v.shape[0] == B else v
                for k, v in obs.items()}
        lg, v = self._one_view(both, None if mask is None else torch.cat([mask, mirror_mask(mask, cor)]))
        la, lb = lg[:B], lg[B:]
        idx, ok = mirror_index(cor)
        avg = torch.where(ok, 0.5 * (la + lb.gather(1, idx)), la)
        al = self.sym_on.float()
        for k in ("last_dmg", "last_dealt", "last_next", "last_where", "last_when"):
            t = getattr(self, k, None)
            if t is not None:
                setattr(self, k, t[:B])
        d = avg.float() - la.float()
        d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))     # (masked moves: as they are)
        va = v[:B].float()
        return la.float() + al * d, va + al * (0.5 * (v[B:].float() - va))

    def _one_view(self, obs: dict, mask):
        """forward's answer from the decision's own view only."""
        gb = self._graphed
        if (gb is not None and torch.is_grad_enabled() and torch.is_autocast_enabled(obs["grid"].device.type)
                and obs["grid"].shape[0] == gb.rows):
            x, f1, u, h = gb(*(obs[k] for k in gb.keys))
        else:
            x, f1, u, h = self._body(obs)
        return self._head(obs, mask, x, f1, u, h)

    def _body(self, obs: dict):
        """Everything before the tile scores, the same shapes whatever the decisions: -> (x the
        decision's vector, f1 the board's first layer, u each unit's vector, h each card's vector)."""
        is_unit = obs["unit_ids"] > 0
        past = obs.get("plays")                 # (an observation built without the history: as if no plays)
        # While learning, the empty rows of the unit list and of the play history are left out: an
        # empty row is looked at by nothing and read by nothing, so the same numbers come out (to
        # rounding) for less work. Each unit is worked on alone as one flat list of the units there
        # are, then they look at each other with each decision's units in a row from 0 and the list
        # cut to the fullest; the plays likewise (PlayHist). Not while a pass is being recorded (its
        # sizes are fixed), and not when playing (the move server's recorded fixed-size passes).
        trim = (self.row_trim and torch.is_grad_enabled()
                and not (is_unit.is_cuda and torch.cuda.is_current_stream_capturing()))
        if trim:                                # (first: see filled)
            at_u = filled(is_unit)
            if past is not None:
                there = past[..., 0] > 0
                at_new, at_old = filled(there[:, :RECENT_PLAYS], True), filled(there[:, RECENT_PLAYS:], True)
        f1 = self.conv1(obs["grid"])
        g = self.cnn(f1)
        # each unit's and each card's code: its learned embedding plus its numbers from the game's data
        unit_num = self.unit_stat(self.stats_unit, self.stats_unit_real)
        # (looked up as an embedding: the same numbers, but its learning pass adds up each row's share in
        # one go - the plain index added them one by one, ~18% of a learning step, 2026-12-03 profile;
        # id 0 is padding, its row 0, so it takes no share)
        u_num = lambda ids: Fn.embedding(ids, unit_num, padding_idx=0)            # noqa: E731
        card_num = self.card_stat(self.stats_card_own, self.stats_card_a, self.stats_card_b, self.stats_card_real)
        cards = lambda ids: self.card_emb(ids) + Fn.embedding(ids, card_num, padding_idx=0)   # noqa: E731
        fx = obs.get("unit_fx")                 # (an observation built without the effects: as if none)
        us = obs.get("unit_state")              # (an observation built without the timers: as if none)
        if trim:
            flat, pos, count, K, _ = at_u
            B, N = is_unit.shape
            part = lambda t: t.reshape(B * N, -1).index_select(0, flat)           # noqa: E731 (the M units' rows of t)
            ids = obs["unit_ids"].reshape(-1).index_select(0, flat)
            emb = self.unit_emb(ids) + u_num(ids)                                # [M, 16]
            uf = self.unit_mlp(torch.cat([emb, part(obs["units"])], -1))         # [M, 64]
            if fx is not None:
                uf = uf + self.unit_fx(emb, part(fx), part(obs["unit_bits"]))
            if us is not None:
                uf = uf + self.unit_state(emb, part(us))
            d = uf.shape[-1]
            here = torch.arange(K, device=is_unit.device)[None] < count[:, None]
            uk = self.unit_attn(uf.new_zeros(B * K, d).index_copy(0, pos, uf).view(B, K, d), here)
            present = here.unsqueeze(-1).float()
            n = present.sum(1).clamp(min=1)
            u_mean = (uk * present).sum(1) / n
            u_max = (uk * present - (1 - present) * 1e4).max(1).values.clamp(min=0)
            # (each unit back in its own row for what reads the list afterwards; the empty rows 0)
            u = uk.new_zeros(B * N, d).index_copy(0, flat, uk.reshape(B * K, d).index_select(0, pos)).view(B, N, d)
        else:
            emb = self.unit_emb(obs["unit_ids"]) + u_num(obs["unit_ids"])
            e = torch.cat([emb, obs["units"]], -1)
            u = self.unit_mlp(e)
            if fx is not None:
                u = u + self.unit_fx(emb, fx, obs["unit_bits"])
            if us is not None:
                u = u + self.unit_state(emb, us)
            u = self.unit_attn(u, is_unit)
            present = is_unit.unsqueeze(-1).float()
            n = present.sum(1).clamp(min=1)
            u_mean = (u * present).sum(1) / n
            u_max = (u * present - (1 - present) * 1e4).max(1).values.clamp(min=0)
        h = cards(torch.cat([obs["hand"], obs["cycle"], obs["opp"]], 1))             # 5 + 3 + 8 cards
        live = obs.get("card_live")             # (an observation built without the evolution cycles: as if none)
        if live is not None:
            h = h + self.card_live(live.to(h.dtype))
        clv = obs.get("card_level")             # (an observation built without the card levels: all one level)
        if clv is not None:
            h = h + self.card_level(clv.to(h.dtype))
        sl = self.slots
        if sl is None:
            x = self.trunk(torch.cat([g, u_mean, u_max, h.flatten(1), obs["scalars"]], -1))
        else:
            # (SlotScore: on, the hand slots' own columns get zeros and one shared layer's sum over the
            # slots goes in beside them; off, as without it - the shared part times 0)
            on, sc = sl.on, obs["scalars"]
            keep = (1 - on).to(h.dtype)
            h_in = torch.cat([h[:, :N_SLOTS] * keep, h[:, N_SLOTS:]], 1)
            sc_in = torch.cat([sc[:, :SLOT_COST], sc[:, SLOT_COST:SLOT_READY + N_SLOTS] * keep.to(sc.dtype),
                               sc[:, SLOT_READY + N_SLOTS:]], -1)
            pre = self.trunk[0](torch.cat([g, u_mean, u_max, h_in.flatten(1), sc_in], -1))
            pre = pre + on.to(pre.dtype) * sl.hand(sl.slot_in(h, sc)).sum(1).to(pre.dtype)
            x = self.trunk[3](self.trunk[2](self.trunk[1](pre)))
        pc = None
        if past is not None and trim:
            # (the plays there are, as the units above: the newest for play_hist, the older for play_long)
            pid = obs["play_ids"]
            new, old = pid[:, :RECENT_PLAYS].reshape(-1).index_select(0, at_new[0]), pid[:, RECENT_PLAYS:].reshape(-1).index_select(0, at_old[0])
            x = x + self.play_hist(x, cards(new), past[:, :RECENT_PLAYS], at_new)
            x = x + torch.utils.checkpoint.checkpoint(self.play_long, x, cards(old), past[:, RECENT_PLAYS:], at_old,
                                                      use_reentrant=False, preserve_rng_state=False)
            if self.core is not None and not self.core_off:
                pc = cards(pid)
        elif past is not None:
            pc = cards(obs["play_ids"])
            x = x + self.play_hist(x, pc[:, :RECENT_PLAYS], past[:, :RECENT_PLAYS])
            # (while learning, its in-between results are worked out again on the way back instead of
            # kept: 96 plays of them per decision would not fit next to the rest in the GPU's 4 GB)
            if torch.is_grad_enabled():
                # (nothing random in it, so no random state kept: that read would stop a recording)
                x = x + torch.utils.checkpoint.checkpoint(self.play_long, x, pc[:, RECENT_PLAYS:], past[:, RECENT_PLAYS:],
                                                          use_reentrant=False, preserve_rng_state=False)
            else:
                x = x + self.play_long(x, pc[:, RECENT_PLAYS:], past[:, RECENT_PLAYS:])
        flying = obs.get("shots")               # (an observation built without the shots in flight: as if none)
        if flying is not None:
            sid = obs["shot_ids"]
            x = x + self.shots(self.unit_emb(sid) + u_num(sid), flying)
        tk = obs.get("tower_kind")              # (an observation built without the tower troops: Tower Princesses)
        if tk is not None:
            x = x + self.tower_kind(self.unit_emb(tk) + u_num(tk), tk)
        dk = obs.get("deck")                    # (an observation built without its deck: as if unknown)
        if dk is not None:
            x = x + self.own_deck(cards(dk), dk)
        if self.core is not None and not self.core_off:
            # the attention core, last: everything above looked at together (rl.model.Core)
            ids = torch.cat([obs["hand"], obs["cycle"], obs["opp"]], 1)
            args = (x, u, is_unit, h, ids) + ((pc[:, :RECENT_PLAYS], past[:, :RECENT_PLAYS]) if past is not None else (None, None))
            # (while learning the list's empty rows are left out - Core.forward's trim; not while a
            # pass is being recorded, whose sizes are fixed)
            trim = (self.core_trim and torch.is_grad_enabled()
                    and not (x.is_cuda and torch.cuda.is_current_stream_capturing()))
            slot_on = None if self.slots is None else self.slots.on
            if torch.is_grad_enabled() and self.core_checkpoint:
                dx, du = torch.utils.checkpoint.checkpoint(self.core, *args, trim, slot_on, self.core3,
                                                           use_reentrant=False, preserve_rng_state=False)
            else:
                dx, du = self.core(*args, trim, slot_on, self.core3)
            x, u = x + dx, u + du
        return x, f1, u, h

    def _head(self, obs: dict, mask, x, f1, u, h):
        """The action chances and the value from _body's vectors."""
        is_unit = obs["unit_ids"] > 0
        B = x.shape[0]
        hand = obs["hand"][:, :N_SLOTS]
        slot_kind = self.card_kind[hand]                                          # [B, 4]
        # While learning, the tile scores are worked out only for the decisions that can use them:
        # a slot with no legal tile (its card can't be played now - ~71% of decisions have none that
        # can, 2026-12-04) has all its tiles masked, so its scores change no chance and get no
        # learning signal, yet scoring them for every decision was about half of a learning step
        # (the three pickers' maps, forward and back). Each kind's picker runs on the rows with a
        # playable slot of that kind, the units-on-tiles map on the rows with any; the rest stay 0
        # under the mask. Same chances for every legal move, same learning signal (to rounding).
        # Playing (no learning) keeps every row: the move server's recorded passes are fixed-size.
        sparse = self.sparse_tiles and mask is not None and torch.is_grad_enabled()
        if sparse:
            playable = mask[:, PLAY_BASE:].reshape(B, N_SLOTS, CELLS).to(x.device).any(-1)   # [B, 4]
            rows = self._rows(playable.any(1))
            units_on = self.unit_tiles(u[rows], is_unit[rows], obs["units"][rows][..., :2]).flatten(2)
        else:
            units_on = self.unit_tiles(u, is_unit, obs["units"][..., :2]).flatten(2)   # [B, CELL_F, CELLS] (shared)
        # From here in full precision, whatever precision the caller runs the rest in (the learning
        # step's --half): the tile scores reach the tens of thousands (run3 ~12750: up to 172,000
        # before the scale), more than a 16-bit number holds, and they magnify small errors in what
        # they are made from - in half the per-tile features alone put the chance of the move played
        # off by 3% on average. Everything above (the board's and the units' layers, the trunk, the
        # play history) is fine in half: the learning signal comes out the same. Where the caller
        # runs in full precision already, this changes nothing.
        with torch.autocast(x.device.type, enabled=False):
            x, f1, units_on, h = x.float(), f1.float(), units_on.float(), h.float()
            t = self.pi_type(x)                                                   # [B, N_TYPES]
            sl = self.slots
            if sl is not None:
                # (SlotScore on: each slot's play and save-up scores from the one shared scorer in place
                # of the type head's own outputs for each slot; off: the type head's, as without it)
                s = sl.scores(x, sl.slot_in(h, obs["scalars"].float()))           # [B, 4, 2]
                use = sl.on > 0.5
                save = torch.where(use, s[..., 1], t[:, OWN_SAVE:OWN_SAVE + N_SLOTS])
                play = torch.where(use, s[..., 0], t[:, N_OTHER:])
                t = torch.cat([t[:, :OWN_SAVE], save, t[:, OWN_SAVE + N_SLOTS:N_OTHER], play], 1)
            ctx = self.cell_ctx(x)                                                # [B, 32]
            pos = self.tile_pos.pos[None].to(f1.dtype)                            # [1, POS_F, H, W]
            slot_in = torch.cat([x[:, None].expand(-1, N_SLOTS, -1), h[:, :N_SLOTS]], -1)        # [B, 4, width + 16]
            # Each slot's tile scores: its kind's query . (cells_k(f1, ctx, pos) + units on the tile),
            # cells_k a 1x1 conv, ReLU, 1x1 conv. Worked out in a cheaper order with the same result:
            # the first conv split by input (the context is one vector a battle and the positions one
            # map for all, so only f1 is done per tile), and the query taken back through the second
            # conv instead of the second conv run on every tile (run3 ~11720: 3 pickers done the plain
            # way made training ~2x slower)
            q_sel = x.new_zeros(B, N_SLOTS, CELL_F) if sparse else None
            tile = x.new_zeros(B, N_SLOTS, CELLS) if sparse else None
            for k in range(len(KINDS)):                                           # each slot by its card's kind
                c1, c2 = self.cells[k][0], self.cells[k][2]
                w1 = c1.weight
                on = (slot_kind == k).unsqueeze(-1)                               # [B, 4, 1]
                f1_k, ctx_k, slot_k = f1, ctx, slot_in
                if sparse:                                                        # (this kind's rows only)
                    rk = self._rows((on.squeeze(-1) & playable).any(1))
                    f1_k, ctx_k, slot_k, on = f1[rk], ctx[rk], slot_in[rk], on[rk]
                pre = (Fn.conv2d(f1_k, w1[:, :32]) + Fn.conv2d(pos, w1[:, 64:])
                       + Fn.linear(ctx_k, w1[:, 32:64, 0, 0], c1.bias)[:, :, None, None])
                hid = torch.relu(pre).flatten(2)                                  # [rows, 64, CELLS]
                q = self.queries[k](slot_k) * on.to(slot_k.dtype)                 # [rows, 4, CELL_F] (other kinds' slots: 0)
                tk = torch.einsum("bsh,bhc->bsc", q @ c2.weight[:, :, 0, 0].to(q.dtype), hid) + (q @ c2.bias.to(q.dtype))[..., None]
                if sparse:
                    tile, q_sel = tile.index_add(0, rk, tk), q_sel.index_add(0, rk, q)
                else:
                    tile = tk if tile is None else tile + tk
                    q_sel = q if q_sel is None else q_sel + q
            # (the units on tiles: one map for all kinds)
            if sparse:
                tile = tile.index_add(0, rows, torch.einsum("bsf,bfc->bsc", q_sel[rows], units_on))
            else:
                tile = tile + torch.einsum("bsf,bfc->bsc", q_sel, units_on)
            tile = tile / TILE_SCALE + self.card_tile(hand).to(tile.dtype)        # [B, 4, CELLS]
            if mask is not None:
                tm = mask[:, PLAY_BASE:].reshape(B, N_SLOTS, CELLS).to(tile.device)
                tile = tile.masked_fill(~tm, -1e9)
            tile = Fn.log_softmax(tile, -1)
            play = t[:, N_OTHER:, None] + tile                                    # [B, 4, CELLS]
            logits = torch.cat([t[:, :ABILITY2], t.new_full((B, 1), -1e9), t[:, ABILITY2:N_OTHER],
                                play.reshape(B, N_SLOTS * CELLS)], 1)
            kind = obs.get("opp_kind")
            if kind is None:
                kind = x.new_zeros(B, len(OPP_KINDS))
            vin = torch.cat([x, kind.float()], -1)
            if self.dmg is not None and torch.is_grad_enabled():
                self.last_dmg = self.dmg(vin).squeeze(-1)       # (read by the learning step: --aux-damage)
            if self.dealt is not None and torch.is_grad_enabled():
                self.last_dealt = self.dealt(vin).squeeze(-1)   # (read by the learning step: --aux-dealt)
            if self.nxt is not None and torch.is_grad_enabled():
                self.last_next = self.nxt(x)                    # (read by the learning step: --aux-next)
            if self.nxt_where is not None and torch.is_grad_enabled():
                self.last_where = self.nxt_where(x)             # (--aux-where)
            if self.nxt_when is not None and torch.is_grad_enabled():
                self.last_when = self.nxt_when(x)               # (--aux-when)
            v = self.v(vin).squeeze(-1)
            real = obs.get("opp_real")
            if real is not None and self.opp_real is not None:
                v = v + self.opp_real(real).to(v.dtype)
            return logits, v


# the observation parts ClashNet._body reads (the optional ones only when there)
BODY_KEYS = ("grid", "units", "unit_ids", "hand", "cycle", "opp", "scalars", "plays", "play_ids", "unit_fx", "unit_bits",
             "unit_state", "shots", "shot_ids", "card_live", "card_level", "tower_kind", "deck")


class _Replay(torch.autograd.Function):
    """The recorded body as one step of the learning graph: forward = copy the inputs in, replay
    the forward recording; backward = copy the incoming gradients in, replay the backward one."""

    @staticmethod
    def forward(ctx, gb, *xs_and_params):
        xs = xs_and_params[:len(gb.static_in)]
        for s, x in zip(gb.static_in, xs):
            if s.data_ptr() != x.data_ptr():
                s.copy_(x)
        gb.fwd.replay()
        ctx.gb = gb
        return tuple(o.detach() for o in gb.static_out)

    @staticmethod
    def backward(ctx, *gouts):
        gb = ctx.gb
        for s, g in zip(gb.static_gout, gouts):
            if g is None:
                s.zero_()
            elif s.data_ptr() != g.data_ptr():
                s.copy_(g)
        gb.bwd.replay()
        return (None,) + (None,) * len(gb.static_in) + tuple(
            None if g is None else g.detach() for g in gb.static_grads)


class GraphedBody:
    """A recorded learning pass through ClashNet._body, forward and back, for batches of `rows`
    decisions in half precision. Its ~1,000 GPU jobs a minibatch go as one each way, so a busy CPU
    (the battle workers) slows the learning step less (2026-12-05: a busy CPU made it ~1.8x slower;
    recorded: ~10% faster under that load). Same maths, same weights (it reads them where they are).
    A plain object, so the network doesn't count it as one of its layers."""

    def __init__(self, net, obs: dict):
        self.keys = tuple(k for k in BODY_KEYS if obs.get(k) is not None)
        self.static_in = tuple(obs[k].detach().clone(memory_format=torch.preserve_format) for k in self.keys)
        self.rows = self.static_in[0].shape[0]
        self.params = [p for p in net.parameters() if p.requires_grad]
        dev = self.static_in[0].device
        body = lambda: net._body(dict(zip(self.keys, self.static_in)))        # noqa: E731
        amp = lambda: torch.autocast(dev.type, dtype=torch.float16, cache_enabled=False)   # noqa: E731
        grads = lambda out, gout: torch.autograd.grad(out, self.params, gout, allow_unused=True)  # noqa: E731
        # ("thread_local": the move server's thread keeps its own GPU work going meanwhile)
        cap = torch.cuda.Stream(device=dev)
        cap.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap):
            for _ in range(3):                  # (warm-up off the record: cuDNN / cuBLAS choices)
                with amp():
                    out = body()
                grads(out, [torch.ones_like(o) for o in out])
        torch.cuda.current_stream().wait_stream(cap)
        torch.cuda.synchronize()
        self.fwd, self.bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.fwd, stream=cap, capture_error_mode="thread_local"), amp():
            out = body()
        self.static_out = tuple(out)
        self.static_gout = tuple(torch.empty_like(o) for o in out)
        with torch.cuda.graph(self.bwd, pool=self.fwd.pool(), stream=cap, capture_error_mode="thread_local"):
            self.static_grads = grads(self.static_out, self.static_gout)
        torch.cuda.synchronize()

    def __call__(self, *xs):
        return _Replay.apply(self, *xs, *self.params)

    def __deepcopy__(self, memo):
        return None                             # (a copied network - the probe's - plays plain passes)


def graph_body(net, obs: dict) -> GraphedBody:
    """Record net._body for batches like `obs` (each part's size, kind and layout as the learning
    step passes them) and put it in use (net._graphed). In half precision, as --half learns; the
    network's weights may change in place afterwards (the optimizer), not be replaced. A failed
    recording leaves nothing in use and its memory given back."""
    net._graphed = None
    try:
        net._graphed = GraphedBody(net, obs)
    except BaseException:
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        raise
    return net._graphed


OLD_SAVES = 3                              # the 6 / 8 / 10 elixir save-ups (run3 updates ~1625-1940)
# the type head's bias for an ability's save-up in a network saved before that move (run3 until
# 2026-12-20): never chosen, so a saved network - a frozen opponent, a league snapshot - plays
# exactly as it did. The network in training gets a real start instead: ClashNet.start_ability_save
ABILITY_SAVE_OFF = -30.0
# ... and the bias it starts from in the network in training, with no weights: tried now and then.
# Measured 2026-12-20 on snapshot 30325's own play (watch/ability_save_start.py, 14 battles, 1,013
# moves where it is offered - 36 a side a battle, 86% of them with no card playable): chosen at
# 2.8% of those, about once a battle (the press itself: 11% where offered). A copy of the press's
# row was tried first: 54% (up to 99% in a battle) - the press's row had never been taught what to
# say where the elixir is short. The least-chosen wait's bias (-2.0, how the first save-ups
# started): 0.6%, once in five battles
ABILITY_SAVE_START = 0.0


def ability_save_missing(sd: dict) -> bool:
    """Was this state saved before the ability's save-up (its type head one row short)?"""
    for k in ("pi_type.bias", "pi.bias"):
        if k in sd:
            return sd[k].shape[0] < N_TYPES
    return False


def card_corners(n_cards: int) -> tuple:
    """-> ([n_cards + 1] bool: each card id the game places on a tile's corner (rl.mirror.corner_table),
    the Mirror card's id or 0): for the symmetric network's mirror moves. All False when the card list
    doesn't match."""
    out, mirror = torch.zeros(n_cards + 1, dtype=torch.bool), 0
    try:
        from .cards import CardTable
        from .engine import MIRROR
        from .env import Vocab
        table = CardTable()
        vocab = Vocab(table)
        if len(vocab.cards) == n_cards + 1 or len(vocab.cards) == n_cards:
            for name, i in vocab.card_id.items():
                if i <= n_cards:
                    out[i] = table.anchor(name) == "corner"
            mirror = vocab.card_id.get(MIRROR, 0)
    except Exception:                           # noqa: BLE001 (no card data: every card on its tile's centre)
        pass
    return out, mirror


def mirror_index(corner: torch.Tensor) -> tuple:
    """corner [B, N_SLOTS] (rl.mirror.slot_corner) -> (idx [B, N_ACTIONS]: each move's mirror move, as
    rl.mirror.mirror_act; ok [B, N_ACTIONS]: False where it has none - a corner card at column 0)."""
    a = torch.arange(N_ACTIONS, device=corner.device)
    tile = a >= PLAY_BASE
    rel = (a - PLAY_BASE).clamp(min=0)
    slot, cell = (rel // CELLS).clamp(max=N_SLOTS - 1), rel % CELLS
    row, col = cell // W, cell % W
    c = corner[:, slot]                                             # [B, N_ACTIONS]
    ncol = torch.where(c, W - col, W - 1 - col)
    new = torch.where(tile, PLAY_BASE + slot * CELLS + row * W + ncol.clamp(max=W - 1), a)
    return new, ~tile | (ncol < W)


# an evo / hero form's unit name -> its base form's: Bat_EV1 -> Bat, KnightHero -> Knight. Only
# names whose base is itself a unit name (65 in rl/unit_ids.json, 2026-12-20); a form's own pieces
# (Archer_EV1_Arrow, BalloonHero_Bomb...) have no plain base and keep their own ids
FORM_SUFFIXES = (r"_EV\d$", r"_Hero$", r"Hero$")


def form_base(name: str, names) -> str | None:
    import re
    for pat in FORM_SUFFIXES:
        b = re.sub(pat, "", name)
        if b != name and b in names:
            return b
    return None


def form_id_pairs(vocab) -> list:
    """[(form's unit id, base's unit id)] for every evo / hero form in rl/unit_ids.json with a base
    form there (form_base), by vocab.unit (the ids the network reads)."""
    from .env import UNIT_IDS
    names = set(UNIT_IDS["names"])
    return [(vocab.unit(n), vocab.unit(b)) for n in sorted(names) for b in [form_base(n, names)] if b]


def card_kinds(n_cards: int) -> torch.Tensor:
    """[n_cards + 1] long: each card id's KINDS index from the card data (rl.env.Vocab ids; the
    padding id and anything unknown: 0, troop). Zeros when the card list doesn't match."""
    out = torch.zeros(n_cards + 1, dtype=torch.long)
    try:
        from .cards import CardTable
        from .env import Vocab
        table = CardTable()
        vocab = Vocab(table)
        if len(vocab.cards) == n_cards + 1 or len(vocab.cards) == n_cards:
            for name, i in vocab.card_id.items():
                kind = (table.cards.get(name) or {}).get("kind")
                if kind in KINDS and i <= n_cards:
                    out[i] = KINDS.index(kind)
    except Exception:                           # noqa: BLE001 (no card data: all troops)
        pass
    return out


def upgrade_state_dict(sd: dict) -> dict:
    """A state dict from an older action layout (see ClashNet.load_state_dict) -> the current one;
    others unchanged. Three older layouts: no save-ups at all, the three fixed save-ups (to 6, 8
    and 10 elixir), and the hand's and the bank's without the ability's. The type head's rows for
    the hand's and the bank's save-ups: from no save-ups, no weights and the least-chosen wait's
    bias; from the fixed ones, their average (what it had learned about when to save), with the
    bias lowered so that saving as a whole starts out as likely as before. The ability's save-up
    (all three): a row that is never chosen (ABILITY_SAVE_OFF), so the network plays as it did."""
    import math
    pre = len(SAVES) - 1                        # the hand's and the bank's (the ability's is the last)
    n = N_TYPES - len(SAVES)
    out = dict(sd)
    for k in ("pi_type.weight", "pi.weight", "pi_type.bias", "pi.bias"):
        if k not in sd:
            continue
        old = sd[k]
        if old.shape[0] == n:                                   # no save-ups yet
            if k.endswith("weight"):
                new = old.new_zeros((pre,) + tuple(old.shape[1:]))
            else:
                new = old.new_full((pre,), float(old[:OWN_SAVE - 1].min()))     # (not the ability)
            rest = old[OWN_SAVE:]
        elif old.shape[0] == n + OLD_SAVES:                     # the fixed save-ups
            saves = old[OWN_SAVE:OWN_SAVE + OLD_SAVES].mean(0)
            if k.endswith("bias"):
                saves = saves + math.log(OLD_SAVES / pre)
            new = saves.unsqueeze(0).expand((pre,) + tuple(saves.shape)).clone()
            rest = old[OWN_SAVE + OLD_SAVES:]
        elif old.shape[0] == n + pre:                           # all but the ability's save-up
            new, rest = old[OWN_SAVE:OWN_SAVE + pre], old[OWN_SAVE + pre:]
        else:
            continue
        if k.endswith("weight"):
            off = old.new_zeros((1,) + tuple(old.shape[1:]))
        else:
            off = old.new_full((1,), ABILITY_SAVE_OFF)
        out[k] = torch.cat([old[:OWN_SAVE], new, off, rest], 0)
    # from before the tiles' position features: their weights in the tile head's first layer
    # are small random ones (the size of the others), the features zero - so the network plays as
    # before, and both can learn (zero weights on zero features would never move)
    for key in ["cell.0.weight"] + [f"cells.{i}.0.weight" for i in range(len(KINDS))]:
        w = sd.get(key)
        if w is not None and w.shape[1] == 64:
            g = torch.Generator().manual_seed(0)
            extra = torch.randn((w.shape[0], POS_F) + tuple(w.shape[2:]), generator=g) * float(w.float().std())
            out[key] = torch.cat([w, extra.to(w.dtype)], 1)
    if "tile_pos.pos" not in sd and "conv1.0.weight" in sd:
        out["tile_pos.pos"] = torch.zeros(POS_F, H, W)
    # from before the tile pickers per kind and the 64 tile numbers (run3 ~11650): each kind's
    # picker a copy of the one shared picker; the 32 new numbers: zero in the per-cell features
    # (and in the units on tiles), small random in the queries - the scores don't change, and
    # both can learn (zero on both sides would never move)
    if "cell.2.weight" in out and "cells.0.2.weight" not in out:
        g = torch.Generator().manual_seed(1)
        def widen(t, rows, fill):
            """t with its first dimension padded to `rows`: zeros, or random the size of t's values."""
            if t.shape[0] >= rows:
                return t
            shape = (rows - t.shape[0],) + tuple(t.shape[1:])
            add = (torch.randn(shape, generator=g) * float(t.float().std()) if fill == "random"
                   else torch.zeros(shape)).to(t.dtype)
            return torch.cat([t, add], 0)
        cell = {k[len("cell."):]: out.pop(k) for k in [k for k in out if k.startswith("cell.")]}
        query = {k[len("query."):]: out.pop(k) for k in [k for k in out if k.startswith("query.")]}
        for i in range(len(KINDS)):
            for k, v in cell.items():
                out[f"cells.{i}.{k}"] = widen(v, CELL_F, "zero") if k.startswith("2.") else v.clone()
            out[f"queries.{i}.weight"] = widen(query["weight"], CELL_F, "random")
            out[f"queries.{i}.bias"] = widen(query["bias"], CELL_F, "zero")
        for k in ("unit_tiles.net.4.weight", "unit_tiles.net.4.bias"):
            if k in out:
                out[k] = widen(out[k], CELL_F, "zero")
    return out


def masked_dist(logits: torch.Tensor, mask: torch.Tensor):
    return torch.distributions.Categorical(logits=logits.masked_fill(~mask, -1e9))


# How a move is picked at play time (exams, matches, the viewer; training always samples as is):
#   False         sampled from the network's probabilities, as in training
#   True          the single most likely move
#   T (a number)  sampled from the logits divided by T: below 1 sharper, 0 the most likely
#   ("split", T)  what kind of move (each wait, the ability, each save-up, or a play) sampled as in
#                 training, and for a play its card and tile sampled at T: the timing stays as
#                 varied as in training, only what and where get sharper (user 2026-12-05:
#                 near-greedy play, a dial because always the same move is predictable)
# HastyCR measured that sampling at 1 costs ~20 points of win rate against sampling at 0.1.
from .pick import pick_how  # noqa: E402,F401  (kept under this name; rl/pick.py: read without loading torch)


def _sharp(lg: torch.Tensor, t: float) -> torch.Tensor:
    return lg.argmax(-1) if t <= 0 else torch.distributions.Categorical(logits=lg / t).sample()


_DRAW_TABLES: dict = {}


def draw_table(device) -> torch.Tensor:
    """The shared move draws (paired search copies, rl/search.py; user 2026-12-10): DRAW_ROWS rows
    of numbers in (0, 1), one per action, the same on every device (made on the CPU from a fixed
    seed). A move drawn with row d is argmax(logits + Gumbel noise of row d): still a sample of the
    network's odds, and two battle copies drawing with the same row pick the same move wherever
    their odds are alike, so luck in the moves is shared by the options a search compares."""
    from .env import DRAW_ROWS
    key = str(device)
    t = _DRAW_TABLES.get(key)
    if t is None:
        g = torch.Generator().manual_seed(20261210)
        t = torch.rand((DRAW_ROWS, N_ACTIONS), generator=g).clamp_(1e-7, 1 - 1e-7).to(device)
        _DRAW_TABLES[key] = t
    return t


def pick_moves(logits: torch.Tensor, mask: torch.Tensor, how=False, draw=None):
    """Moves for a batch (how: see pick_how) -> (actions, their log-probabilities under the
    network's own distribution, temperature 1). draw: for sampled moves, each row's row of the
    shared move draws (draw_table), -1 for a draw of its own."""
    lg = logits.masked_fill(~mask, -1e9)
    d = torch.distributions.Categorical(logits=lg)
    if how is False or how is None:
        a = d.sample()
        if draw is not None:
            dr = torch.as_tensor(draw, device=lg.device, dtype=torch.long)
            on = dr >= 0
            if bool(on.any()):
                u = draw_table(lg.device)[dr.clamp_min(0)]
                a = torch.where(on, (lg - torch.log(-torch.log(u))).argmax(-1), a)
    elif isinstance(how, (tuple, list)) and how[0] == "rank":
        # ("rank", slot, i): the i-th most likely tile for the card in `slot` (rl/search.py's
        # candidates); the most likely move when that card has fewer legal tiles
        _, slot, i = how
        tiles = lg[:, PLAY_BASE + slot * CELLS:PLAY_BASE + (slot + 1) * CELLS]
        top = tiles.topk(int(i) + 1, -1)
        a = torch.where(top.values[:, -1] > -1e8, top.indices[:, -1] + PLAY_BASE + slot * CELLS, lg.argmax(-1))
    elif isinstance(how, (tuple, list)) and how[0] == "top":
        # ("top", lo, hi): the most likely legal move among actions lo..hi-1 (rl/search.py's
        # ChoiceSearch: the network's own pick within a kind of move); the most likely move when
        # none of them is legal
        _, lo, hi = how
        part = lg[:, int(lo):int(hi)]
        best = part.max(-1)
        a = torch.where(best.values > -1e8, best.indices + int(lo), lg.argmax(-1))
    elif isinstance(how, (tuple, list)):
        a = d.sample()
        on, dr = None, None
        if draw is not None:
            # (paired search copies, user 2026-12-16: the kind of move from the row's shared draw as a
            # sampled move takes it, the card and tile from another fixed row of the table - the same
            # row gives the same pick)
            dr = torch.as_tensor(draw, device=lg.device, dtype=torch.long)
            on = dr >= 0
            if bool(on.any()):
                tab = draw_table(lg.device)
                a = torch.where(on, (lg - torch.log(-torch.log(tab[dr.clamp_min(0)]))).argmax(-1), a)
            else:
                on = None
        play = a >= PLAY_BASE
        if bool(play.any()):
            a = a.clone()
            sub, t = lg[play, PLAY_BASE:], float(how[1])
            pick = _sharp(sub, t)
            if on is not None and bool(on[play].any()):
                rows = (dr[play].clamp_min(0) * 7919 + 1) % tab.shape[0]
                g = sub.argmax(-1) if t <= 0 else (sub / t - torch.log(-torch.log(tab[rows][:, PLAY_BASE:]))).argmax(-1)
                pick = torch.where(on[play], g, pick)
            a[play] = pick + PLAY_BASE
    else:
        a = _sharp(lg, 0.0 if how is True else float(how))
    return a, d.log_prob(a)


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

    def __init__(self, net: ClashNet, greedy=False):
        self.net, self.greedy = net, greedy         # greedy: how a move is picked (pick_how)

    @torch.no_grad()
    def __call__(self, obs, mask, info):
        m = torch.as_tensor(mask).unsqueeze(0)
        logits, _ = self.net(to_torch(obs), m)
        return int(pick_moves(logits, m, self.greedy)[0][0])
