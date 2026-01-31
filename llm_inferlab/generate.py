import time
from dataclasses import asdict
from typing import Dict, Any

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed, BitsAndBytesConfig

from .config import ModelConfig, DecodeConfig

def _dtype_from_str(s: str):
    if s == "float16":
        return torch.float16
    if s == "bfloat16":
        return torch.bfloat16
    return torch.float32

class HFGenerator:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)

        kwargs = dict(
            device_map="auto" if cfg.device == "cuda" else None,
            dtype=_dtype_from_str(cfg.dtype),
        )

        if cfg.load_4bit:
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=_dtype_from_str(cfg.dtype),
            )
            kwargs["quantization_config"] = quant_cfg

        self.model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs)
        self.model.eval()

    @torch.inference_mode()
    def generate_one(self, prompt: str, dc: DecodeConfig) -> Dict[str, Any]:
        if dc.seed is not None:
            set_seed(dc.seed)

        inputs = self.tokenizer(prompt, return_tensors="pt")
        if self.cfg.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        prompt_tokens = int(inputs["input_ids"].shape[-1])

        t0 = time.perf_counter()
        out = self.model.generate(
            **inputs,
            max_new_tokens=dc.max_new_tokens,
            do_sample=dc.do_sample,
            temperature=dc.temperature if dc.do_sample else None,
            top_p=dc.top_p if dc.do_sample else None,
            top_k=dc.top_k if (dc.do_sample and dc.top_k and dc.top_k > 0) else None,
            num_beams=dc.num_beams,
            repetition_penalty=dc.repetition_penalty,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        latency_s = time.perf_counter() - t0

        full_text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        total_tokens = int(out.shape[-1])
        completion_tokens = total_tokens - prompt_tokens
        tok_per_sec = completion_tokens / latency_s if latency_s > 0 else 0.0

        return {
            "decode": asdict(dc),
            "latency_s": latency_s,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tok_per_sec": tok_per_sec,
            "text": full_text,
        }

    @torch.inference_mode()
    def generate_batch(self, prompts, dc: DecodeConfig):
        if dc.seed is not None:
            set_seed(dc.seed)

        # tokenize as a batch with padding
        inputs = self.tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        if self.cfg.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        # prompt tokens (sum across batch)
        prompt_tokens = int(inputs["attention_mask"].sum().item())

        t0 = time.perf_counter()
        out = self.model.generate(
            **inputs,
            max_new_tokens=dc.max_new_tokens,
            do_sample=dc.do_sample,
            temperature=dc.temperature if dc.do_sample else None,
            top_p=dc.top_p if dc.do_sample else None,
            top_k=dc.top_k if (dc.do_sample and dc.top_k and dc.top_k > 0) else None,
            num_beams=dc.num_beams,
            repetition_penalty=dc.repetition_penalty,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        latency_s = time.perf_counter() - t0

        # decode each output row
        texts = self.tokenizer.batch_decode(out, skip_special_tokens=True)

        # completion tokens estimate (sum across batch)
        # out shape: (batch, total_len). Total prompt len differs per sample due to padding,
        # so approximate via generated tokens per sample = total_len - per-sample prompt len
        # per-sample prompt len computed from attention_mask.
        per_prompt_lens = inputs["attention_mask"].sum(dim=1).tolist()
        total_len = out.shape[-1]
        completion_tokens = int(sum(max(total_len - int(pl), 0) for pl in per_prompt_lens))

        tok_per_sec = completion_tokens / latency_s if latency_s > 0 else 0.0

        return {
            "batch_size": len(prompts),
            "latency_s": latency_s,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tok_per_sec": tok_per_sec,
            "texts": texts,
        }
