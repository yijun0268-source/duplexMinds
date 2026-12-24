"""Per-policy-token objective; separate text/function actions, no observer loss."""

import torch


def loss(current, old, reference, mask, advantage, clip=0.2, beta=0.01):
    if (
        current.shape != old.shape
        or current.shape != reference.shape
        or current.shape != mask.shape
    ):
        raise ValueError("Action probability/mask shapes differ")
    if not mask.bool().any():
        raise ValueError("No policy action tokens")
    values = current[mask.bool()].float()
    old = old[mask.bool()].detach().float()
    reference = reference[mask.bool()].detach().float()
    if not all(torch.isfinite(x).all() for x in (values, old, reference)):
        raise ValueError("Nonfinite log probabilities")
    ratio = (values - old).exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    delta = reference - values
    kl = torch.expm1(delta) - delta
    objective = (-surrogate + beta * kl).mean()
    if not torch.isfinite(objective):
        raise ValueError("Nonfinite GRPO objective")
    return objective, {
        "kl": float(kl.detach().mean()),
        "ratio_mean": float(ratio.detach().mean()),
        "clip_fraction": float(((ratio.detach() - 1).abs() > clip).float().mean()),
        "action_tokens": int(mask.sum()),
    }
