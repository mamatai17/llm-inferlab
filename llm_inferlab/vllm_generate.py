import time
from dataclasses import asdict
from typing import Dict, Any, List

from vllm import LLM, SamplingParams

from .config import ModelConfig, DecodeConfig


class VLLMGenerator:
    def __init__(self, cfg: ModelConfig, gpu_memory_utilization: float = 0.75):
        self.cfg = cfg
        self.llm = LLM(
            model=cfg.model_name,
            dtype=cfg.dtype,
            gpu_memory_utilization=0.82,
            max_model_len=2048,
            enforce_eager=True,
        )

    from vllm import SamplingParams
    def _sampling_params(self, dc: DecodeConfig) -> SamplingParams:
        # vLLM (v0.15) supports greedy and sampling, but not beam/best_of reliably.
        if dc.do_sample:
            return SamplingParams(
                max_tokens=dc.max_new_tokens,
                temperature=dc.temperature,
                top_p=dc.top_p,
                top_k=dc.top_k if (dc.top_k and dc.top_k > 0) else -1,
            )

        # greedy
        return SamplingParams(
            max_tokens=dc.max_new_tokens,
            temperature=0.0,
            top_p=1.0,
        )

    def generate_one(self, prompt: str, dc: DecodeConfig) -> Dict[str, Any]:
        sp = self._sampling_params(dc)

        t0 = time.perf_counter()
        outputs = self.llm.generate([prompt], sp)
        latency_s = time.perf_counter() - t0

        out = outputs[0].outputs[0]
        completion_tokens = len(out.token_ids)

        return {
            "decode": asdict(dc),
            "latency_s": latency_s,
            "prompt_tokens": None,
            "completion_tokens": completion_tokens,
            "tok_per_sec": completion_tokens / latency_s,
            "text": out.text,
        }

    def generate_batch(self, prompts: List[str], dc: DecodeConfig) -> Dict[str, Any]:
        sp = self._sampling_params(dc)

        t0 = time.perf_counter()
        outputs = self.llm.generate(prompts, sp)
        latency_s = time.perf_counter() - t0

        texts = []
        completion_tokens = 0

        for o in outputs:
            out = o.outputs[0]
            texts.append(out.text)
            completion_tokens += len(out.token_ids)

        return {
            "batch_size": len(prompts),
            "latency_s": latency_s,
            "prompt_tokens": None,
            "completion_tokens": completion_tokens,
            "tok_per_sec": completion_tokens / latency_s,
            "texts": texts,
        }
