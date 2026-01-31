from .config import ModelConfig

def load_backend(backend: str, cfg: ModelConfig):
    backend = backend.lower()
    if backend == "hf":
        from .generate import HFGenerator
        return HFGenerator(cfg)
    if backend == "vllm":
        from .vllm_generate import VLLMGenerator
        return VLLMGenerator(cfg)
    raise ValueError(f"Unknown backend: {backend}")
