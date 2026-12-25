"""A saved AI's network, whichever kind it is: rl.symnet.SymNet (run5 on) or rl.model.ClashNet (run3 and before).
Everything that opens a saved AI - the trainer, the move server, exams, tools - goes through here, so that both
kinds can play in one process and what a file says about its network (its size, whether it saves up) is never lost."""
from __future__ import annotations


def weights(st) -> dict:
    """The weights of a saved file (the trainer's and human_teach.py's files keep them under "net")."""
    return st["net"] if isinstance(st, dict) and "net" in st else st


def is_sym(st) -> bool:
    from .symnet import is_sym as f
    return f(weights(st))


def ids() -> tuple:
    """(unit names, cards) the inputs are numbered by now."""
    from .cards import CardTable
    from .env import Vocab
    v = Vocab(CardTable())
    return len(v.units), len(v.cards)


def net_for(st, counts=None):
    """The network of a saved file with its weights in, on the CPU, ready to play. counts: ids()."""
    counts = counts or ids()
    if is_sym(st):
        from .symnet import from_saved
        net = from_saved(st if "net" in st else {"net": st})
        got = net.unit_emb.weight.shape[0] - 1, net.card_emb.weight.shape[0] - 1
        if got != counts:
            raise ValueError(f"this network knows {got} units and cards, the inputs now have {counts}")
    else:
        from .model import ClashNet
        net = ClashNet(*counts)                 # (load_state_dict adds the parts the saved one has)
        net.load_state_dict(weights(st))
    return net.eval()


def load(path, counts=None):
    """net_for a file."""
    import torch
    return net_for(torch.load(path, map_location="cpu", weights_only=False), counts)


def alike(a, b) -> bool:
    """Do two networks have the same layers, so that one's weights can be copied into the other's memory?"""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    x, y = a.state_dict(), b.state_dict()
    return list(x) == list(y) and all(x[k].shape == y[k].shape for k in x)
