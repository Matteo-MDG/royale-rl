"""How a saved AI's moves are picked when it plays for real, from its text ("snap.pt@split0.1").

Apart from rl.model on purpose: reading a pick must not load torch. The exam's battle programs
read it and never load the network (the move server picks for them); with torch loaded each of
them reserved ~0.8 GB of memory more (20 exam programs: ~16 GB, 2026-12-12)."""


def pick_how(text: str):
    """A play-time pick from its text: "" or "t1" sample, "t0" / "greedy" most likely, "t0.3", "split0.3"."""
    text = (text or "").strip().lower()
    if text in ("", "sample"):
        return False
    if text == "greedy":
        return True
    if text.startswith("split"):
        return ("split", float(text[5:] or 0))
    if text.startswith("t"):
        t = float(text[1:])
        return False if t == 1 else True if t <= 0 else t
    raise ValueError(f"unknown move pick {text!r}: use t<temperature>, split<temperature> or greedy")
