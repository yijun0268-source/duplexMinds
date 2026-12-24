"""Native full-front policy with FSDP parameter/gradient/Adam sharding.

All acoustic encoder, projection, embedding, backbone and output-head parameters
participate. TTS is not part of the front; it is preserved in official exports.
"""

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from .voicechat import load_front, replay

GROUPS = ("audio_encoder", "audio_projection", "input_embedding", "language_backbone", "text_head", "function_head")


class FullReplay(nn.Module):
    def __init__(self, front, device):
        super().__init__()
        self.front, self.device = front, device
        for module in front.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0
        # The native hybrid backbone exposes the HF checkpointing hook, but its
        # input embedding lives on the front rather than the backbone itself.
        front.llm.embeddings = front.embed_tokens
        try:
            front.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            front.llm.disable_input_require_grads()
        finally:
            del front.llm.embeddings

    def forward(self, record):
        return replay(self.front, record, self.device, gradient=True)


def build(cfg, device, report):
    front = load_front(cfg["model"]["initial_checkpoint"], device, report, cfg["model"]["precision"])
    front.requires_grad_(True)
    count = sum(p.numel() for p in front.parameters())
    if count != cfg["model"]["trainable_parameters"]:
        raise ValueError("Full front parameter count differs from the SFT initialization")
    if any("lora" in name.lower() for name, _ in front.named_parameters()):
        raise ValueError("An adapter was unexpectedly attached to the full model")
    classes = {type(layer) for layer in front.llm.layers} | {type(layer) for layer in front.perception.encoder.layers}
    model = FSDP(
        FullReplay(front, device), device_id=torch.device(device), use_orig_params=True,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=ModuleWrapPolicy(classes),
        ignored_modules=[front.perception.preprocessor], limit_all_gathers=True,
    )
    if not all(p.requires_grad and p.dtype == torch.float32 for p in model.parameters()):
        raise ValueError("Every full-model master parameter must be trainable FP32")
    local = torch.tensor(sum(p.numel() for p in model.parameters()), device=device)
    dist.all_reduce(local)
    if int(local) != count:
        raise ValueError("FSDP shards do not cover the full front exactly once")
    torch.cuda.empty_cache()
    return model, front


def gradient_report(model, device):
    sums = torch.zeros(len(GROUPS) + 1, dtype=torch.float64, device=device)
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not parameter.numel():
            continue
        group = ("audio_projection" if "front.perception.proj." in name else
                 "audio_encoder" if "front.perception." in name else
                 "input_embedding" if "front.embed_tokens." in name else
                 "language_backbone" if "front.llm." in name else
                 "function_head" if "front.function_head." in name else
                 "text_head" if "front.lm_head." in name else None)
        if group is None:
            raise ValueError("Unclassified full-model gradient: " + name)
        sums[GROUPS.index(group)] += parameter.grad.float().square().sum().double()
        sums[-1] += (~torch.isfinite(parameter.grad)).sum().double()
    dist.all_reduce(sums)
    values = sums.cpu().tolist()
    return {"finite": values[-1] == 0, "norms": {g: values[i] ** .5 for i, g in enumerate(GROUPS)}}
