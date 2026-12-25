"""Left-right mirror of stored observations, action masks and moves, for mirror training (--mirror,
user 2026-12-13): each battle also learned as if every side's view were flipped left-right, so a
lesson on one lane teaches the other lane too (it defended pushes down its less-used lane with ~57%
of its plays vs ~98% on its favorite, and lost a tower there ~1.8x as often per push).

mirror_obs(obs) is exactly what Encoder.observe gives with that side's flip turned the other way
(tests: Mirror.test_mirror_is_the_flipped_view), on the stored tensors: the board's columns reversed,
each unit's / shot's / play's x as 1 - x and its left-right motion and aim negated, the two princess
towers' health swapped. mirror_mask / mirror_act map the tile moves the same way: a tile's column c as
W - 1 - c, and for a card the game places on a tile's corner (Cards.anchor, e.g. Tesla, Goblin Drill)
as W - c (the corner on the other side of the tile is the next tile's: Encoder.action_mask)."""
from __future__ import annotations

import torch

from .env import CELLS, N_SLOTS, PLAY_BASE, UNIT_STATE, H, W

# where the left-right numbers are in each row (rl/env.py Encoder.observe)
UNIT_X, UNIT_ON, UNIT_DX = 0, 9, (17, 20)        # x, "a unit or spell is here", target / motion dx
STATE_DX = tuple(i for i, n in enumerate(UNIT_STATE) if n.endswith("_dx"))      # "unit_state": to its next spots dx
SHOT_X, SHOT_ON, SHOT_DX = 1, 0, (4, 6)          # x, "a shot is here", motion / to-target dx
PLAY_X, PLAY_WHERE = 2, 4                        # x, "where it was played is known"
TOWERS = ((6, 7), (9, 10))                       # scalars: own / enemy princess towers (view left, right)


def corner_table(vocab, cards) -> torch.Tensor:
    """[n card ids] True for a card the game places on a tile's corner."""
    t = torch.zeros(len(vocab.cards) + 1, dtype=torch.bool)
    for name, i in vocab.card_id.items():
        t[i] = cards.anchor(name) == "corner"
    return t


def slot_corner(hand, cycle, corner, mirror_id: int) -> torch.Tensor:
    """[B, 4] whether each hand slot's card is placed on a corner: for a Mirror, the card it would copy
    (its side's last card played that isn't a Mirror, from the obs "cycle": the last three plays)."""
    h = hand[:, :N_SLOTS].long()
    out = corner.to(h.device)[h]
    if mirror_id:
        cyc = cycle.long()
        copy = torch.zeros(len(h), dtype=torch.long, device=h.device)
        for k in range(cyc.shape[1]):              # (the newest non-Mirror wins: oldest first, overwritten)
            c = cyc[:, k]
            copy = torch.where((c > 0) & (c != mirror_id), c, copy)
        out = torch.where(h == mirror_id, corner.to(h.device)[copy][:, None].expand_as(h), out)
    return out


def mirror_obs(obs: dict) -> dict:
    """The observations as the same side would see them with its view flipped left-right."""
    out = dict(obs)
    out["grid"] = torch.flip(obs["grid"], dims=[-1])
    if "units" in obs:                          # (each part only where the observation has it)
        out["units"] = _units(obs["units"])
    if "unit_state" in obs:
        out["unit_state"] = obs["unit_state"].clone()
        for k in STATE_DX:
            out["unit_state"][..., k] = -obs["unit_state"][..., k]
    if "shots" in obs:
        out["shots"] = _shots(obs["shots"])
    if "plays" in obs:
        out["plays"] = _plays(obs["plays"])
    if "read" in obs:                           # (which way round it is read: the other)
        out["read"] = -obs["read"]
    sc = obs["scalars"].clone()
    for a, b in TOWERS:
        sc[..., a], sc[..., b] = obs["scalars"][..., b], obs["scalars"][..., a]
    out["scalars"] = sc
    return out


def _units(units):
    u = units.clone()
    on = u[..., UNIT_ON] > 0
    u[..., UNIT_X] = torch.where(on, 1 - u[..., UNIT_X], u[..., UNIT_X])
    for k in UNIT_DX:
        u[..., k] = -u[..., k]
    return u


def _shots(shots):
    s = shots.clone()
    on = s[..., SHOT_ON] > 0
    s[..., SHOT_X] = torch.where(on, 1 - s[..., SHOT_X], s[..., SHOT_X])
    for k in SHOT_DX:
        s[..., k] = -s[..., k]
    return s


def _plays(plays):
    p = plays.clone()
    on = p[..., PLAY_WHERE] > 0
    p[..., PLAY_X] = torch.where(on, 1 - p[..., PLAY_X], p[..., PLAY_X])
    return p


def _cells(x, corner):
    """Tile values [B, N_SLOTS, H, W] mirrored: columns reversed, a corner card's shifted by one."""
    flip = torch.flip(x, dims=[-1])
    # (a corner card: new[c] = old[W - c] for c >= 1, new[0] = nothing)
    shifted = torch.cat([torch.zeros_like(x[..., :1]), flip[..., :-1]], -1)
    return torch.where(corner[:, :, None, None], shifted, flip)


def mirror_mask(mask, corner):
    """[B, N_ACTIONS] legal moves as they are in the mirrored view (corner: slot_corner)."""
    m = mask.clone()
    t = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, H, W)
    m[:, PLAY_BASE:] = _cells(t, corner).reshape(len(mask), -1)
    return m


def mirror_act(act, corner):
    """[B] moves as made in the mirrored view: a tile's column mirrored, other moves as they are."""
    a = act.long()
    tile = a >= PLAY_BASE
    rel = (a - PLAY_BASE).clamp(min=0)
    slot, cell = rel // CELLS, rel % CELLS
    row, col = cell // W, cell % W
    cor = corner.gather(1, slot.clamp(max=N_SLOTS - 1)[:, None])[:, 0]
    ncol = torch.where(cor, W - col, W - 1 - col)
    ok = ncol < W                                   # (a corner card at column 0 has no mirror: dropped)
    new = PLAY_BASE + slot * CELLS + row * W + ncol.clamp(max=W - 1)
    return torch.where(tile, new, a), ~tile | ok
