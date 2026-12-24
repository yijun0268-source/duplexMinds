"""Single shuffled pass; count visited tasks separately from optimizer steps."""

import random


def shuffled_ids(ids, seed):
    result = list(ids)
    if not result or len(set(result)) != len(result):
        raise ValueError("Training IDs must be nonempty and unique")
    random.Random(seed).shuffle(result)
    return result


def next_task_count(remaining, pending_records, world_size, microbatch, accumulation, group_size):
    target = world_size * microbatch * accumulation
    if pending_records < 0 or pending_records > target or pending_records % group_size:
        raise ValueError("Pending records must contain complete current-policy groups")
    if target % group_size:
        raise ValueError("Global batch must fit complete GRPO groups")
    return min(remaining, (target - pending_records) // group_size)


def learning_rate_factor(local_step, warmup, maximum, offset=0):
    import math

    step = local_step + offset
    return min(1, (step + 1) / warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(step, maximum) / maximum))
    )
