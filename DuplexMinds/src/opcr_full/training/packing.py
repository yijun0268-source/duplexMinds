"""Pad native replay across FSDP ranks without adding observation-token losses."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from opcr_full.paths import path


def pack(row, front, device):
    record = torch.load(path(row["trajectory_path"]), map_location="cpu", weights_only=True)
    reference = torch.load(
        path(row["reference_logprob_path"]), map_location="cpu", weights_only=True
    )
    length = torch.tensor(record["text"].numel(), device=device, dtype=torch.int64)
    dist.all_reduce(length, op=dist.ReduceOp.MAX)
    n = int(length)
    if record.get("sampling", {}).get("function_protocol") == "boundary_v1":
        if record["function_states"].numel() != record["text"].numel():
            raise ValueError("Function boundary states must cover every recorded frame")
        # FSDP aligns sequence lengths across ranks. These extra frames are
        # observer-only PADs; their grammar state must be padded as well.
        record["function_states"] = F.pad(
            record["function_states"],
            (0, n - record["function_states"].numel()),
            value=0,
        )
    for key in ("text", "function", "text_mask", "function_mask"):
        value = record[key]
        record[key] = F.pad(
            value,
            (0, n - value.numel()),
            value=front.text_pad_id if key in {"text", "function"} else 0,
        )
    record["old_logprobs"] = F.pad(
        record["old_logprobs"], (0, n - record["old_logprobs"].shape[-1])
    )
    reference = F.pad(reference, (0, n - reference.shape[-1])).to(device)
    samples = max(record["waveform"].shape[-1], (n - record["prompt_ids"].numel() + 8) * 1280)
    record["waveform"] = F.pad(record["waveform"], (0, samples - record["waveform"].shape[-1]))
    return record, reference
