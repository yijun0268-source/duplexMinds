"""Resident BF16 Qwen with length-bucketed, left-padded batch generation.

This backend uses the verified platform Transformers/Torch combination. It does
not require a CUDA-only serving engine. Each row is a separate chat conversation.
"""

import json
from pathlib import Path
import time

from opcr_full.paths import ROOT, digest
from .prompts import PROMPTS, validate_payload, parse_result


def completion_tokens(tokens, eos_ids, pad_id):
    """Determine stopping before removing PAD (PAD may equal EOS)."""
    ids = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
    stops = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
    for index, token in enumerate(ids):
        if token in stops:
            return ids[:index], "stop"
    return [x for x in ids if x != pad_id], "length"


class QwenBatchModel:
    def __init__(self, cfg):
        import torch
        from transformers import AutoTokenizer, AutoModelForImageTextToText

        self.torch = torch
        self.cfg = cfg["judge"]
        model_path = self.cfg["model_path"]
        if str(ROOT).startswith("/cpfs_intern/"):
            model_path = model_path.replace("/mnt/workspace/", "/cpfs_intern/")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
            padding_side="left",
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        self.model.eval().requires_grad_(False)
        self.identity = {
            "name": "Qwen3.8-27B",
            "backend": "transformers_batched",
            "config_hash": digest(json.loads((Path(model_path) / "config.json").read_text())),
            "prompt_hash": digest(PROMPTS),
            "thinking": False,
            "precision": "bfloat16",
        }

    def encode(self, kind, payload):
        validate_payload(kind, payload)
        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": PROMPTS[kind]},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) > self.cfg["max_context_tokens"]:
            raise ValueError(
                "Judge context limit exceeded; reference/history cannot be silently truncated"
            )
        return ids

    def generate(self, kind, encoded):
        torch = self.torch
        batch = self.tokenizer.pad({"input_ids": encoded}, padding=True, return_tensors="pt").to(
            "cuda:0"
        )
        started = time.monotonic()
        limit = (
            self.cfg["solve_max_new_tokens"]
            if kind == "solve"
            else self.cfg["judge_max_new_tokens"]
        )
        with torch.inference_mode():
            output = self.model.generate(
                **batch,
                max_new_tokens=limit,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        generated = output[:, batch["input_ids"].shape[1] :].cpu()
        elapsed = time.monotonic() - started
        results = []
        for ids, tokens in zip(encoded, generated):
            body, finish_reason = completion_tokens(
                tokens, self.model.generation_config.eos_token_id, self.tokenizer.pad_token_id)
            raw = self.tokenizer.decode(body, skip_special_tokens=True).strip()
            try:
                if finish_reason != "stop" and kind != "solve":
                    raise ValueError("Verdict was truncated before EOS")
                result = parse_result(kind, raw)
                result.update(
                    raw_output=raw,
                    model=self.identity,
                    input_tokens=len(ids),
                    output_tokens=len(body),
                    finish_reason=finish_reason,
                    batch_seconds=elapsed,
                    batch_size=len(encoded),
                )
                results.append({"result": result})
            except (ValueError, TypeError) as exc:
                results.append({"error": f"Invalid judge output: {exc}", "raw_output": raw})
        return results
