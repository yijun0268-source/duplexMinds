"""Inspect sampling/replay likelihoods without weakening the training gate."""


def likelihood_audit(current, sampled, mask, mean_limit, token_limit):
    import torch

    if current.shape != sampled.shape or current.shape != mask.shape:
        raise ValueError("Replay likelihood and action-mask shapes differ")
    mask = mask.bool()
    errors = (current.detach() - sampled.detach()).abs()[mask]
    finite = bool(torch.isfinite(errors).all())
    count = errors.numel()
    mean = float(errors.mean()) if count and finite else None
    maximum = float(errors.max()) if count and finite else None
    worst = []
    if count and finite:
        positions = mask.nonzero()[errors.argsort(descending=True)[:5]]
        for channel, position in positions.tolist():
            worst.append(
                {
                    "channel": channel,
                    "position": position,
                    "sampled_logprob": float(sampled[channel, position]),
                    "replayed_logprob": float(current.detach()[channel, position]),
                }
            )
    return {
        "passed": bool(count and finite and mean <= mean_limit and maximum <= token_limit),
        "action_tokens": count,
        "finite": finite,
        "mean_error": mean,
        "max_error": maximum,
        "mean_limit": mean_limit,
        "token_limit": token_limit,
        "worst_tokens": worst,
    }


def select_verified_groups(rows, reports):
    """Reject complete groups for finite outliers; fail on invalid likelihoods.

    This gate uses likelihoods only, never rewards or candidate correctness.
    NaN/Inf or an empty action trace indicates invalid inputs and is fatal.
    """
    if len(reports) != len(rows) or sorted(r["row_index"] for r in reports) != list(
        range(len(rows))
    ):
        raise ValueError("Replay audit must cover every candidate exactly once")
    severe = [
        report for report in reports
        if not report["finite"] or not report["action_tokens"]
    ]
    if severe:
        raise RuntimeError("Replay audit found nonfinite or empty likelihoods")
    rejected = {rows[r["row_index"]]["group_id"] for r in reports if not r["passed"]}
    accepted = [row for row in rows if row["group_id"] not in rejected]
    return accepted, sorted(rejected)
