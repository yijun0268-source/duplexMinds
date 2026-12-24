"""Business-first group advantage; auxiliary differences cannot reverse its order."""

import math
from statistics import mean, pstdev


def group_advantages(
    main_rewards, interaction_rewards, full_success, auxiliary_limit=0.1, epsilon=1e-8
):
    n = len(main_rewards)
    if n < 2 or len(interaction_rewards) != n or len(full_success) != n:
        raise ValueError("Expected equal-length GRPO groups with at least two candidates")
    if (
        any(not math.isfinite(v) for v in [*main_rewards, *interaction_rewards])
        or not 0 <= auxiliary_limit <= 0.1
    ):
        raise ValueError("Invalid reward or auxiliary bound")
    mu, sd = mean(main_rewards), pstdev(main_rewards)
    business = [(r - mu) / sd for r in main_rewards] if sd > epsilon else [0.0] * n
    eligible = [i for i, ok in enumerate(full_success) if ok]
    auxiliary = [0.0] * n
    scale = auxiliary_limit
    distinct = sorted(set(business))
    if len(distinct) > 1:
        scale = min(scale, min(b - a for a, b in zip(distinct, distinct[1:])) / 4)
    if len(eligible) >= 2:
        center = mean(interaction_rewards[i] for i in eligible)
        centered = {i: interaction_rewards[i] - center for i in eligible}
        maximum = max(abs(v) for v in centered.values())
        if maximum > epsilon:
            for i, value in centered.items():
                auxiliary[i] = scale * value / maximum
    combined = [a + b for a, b in zip(business, auxiliary)]
    return {
        "advantages": combined,
        "business_advantages": business,
        "auxiliary_advantages": auxiliary,
        "business_mean": mu,
        "business_std": sd,
        "auxiliary_effective_limit": scale,
        "usable": any(abs(v) > epsilon for v in combined),
        "auxiliary_eligible_count": len(eligible),
    }
