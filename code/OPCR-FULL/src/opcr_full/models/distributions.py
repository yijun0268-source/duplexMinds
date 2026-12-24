"""Identical sampling and replay distributions for both native action heads."""

import math


def temperatures(sampling):
    text = sampling.get("temperature", 1.0)
    function = sampling.get("function_temperature", text)
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or not .1 <= v <= 2 for v in (text, function)):
        raise ValueError("Sampling temperatures must be finite and in [0.1, 2]")
    return float(text), float(function)


def logprobs(logits, temperature):
    # Keep the exact historical path at T=1 for checkpoint/replay compatibility.
    values = logits.float()
    if temperature != 1:
        values = values / temperature
    return values.log_softmax(-1)


def function_logprobs(logits, temperature, states, pad, sotc, eotc, eotr):
    """Constrain native channel boundaries, never tool names or GT parameters.

    0: idle (PAD/SOTC); 1: call body (vocabulary except SOTC/EOTR);
    2: after injected observation (PAD/EOTR); 3: exhausted single-turn
    knowledge budget (PAD only). Used identically in sampling and replay.
    """
    import torch

    values = logits.float() / temperature
    state = torch.as_tensor(states, device=values.device).reshape(-1, 1)
    tokens = torch.arange(values.shape[-1], device=values.device).reshape(1, -1)
    allowed = ((state == 0) & ((tokens == pad) | (tokens == sotc)))
    allowed |= ((state == 1) & (tokens != sotc) & (tokens != eotr))
    allowed |= ((state == 2) & ((tokens == pad) | (tokens == eotr)))
    allowed |= ((state == 3) & (tokens == pad))
    return values.masked_fill(~allowed, float("-inf")).log_softmax(-1)
