from dataclasses import dataclass
from typing import Optional, Literal

DType = Literal["float16", "bfloat16", "float32"]

@dataclass(frozen=True)
class ModelConfig:
    model_name: str
    device: str = "cuda"
    dtype: DType = "float16"
    load_4bit: bool = False  # useful for 7B on 8GB VRAM

@dataclass(frozen=True)
class DecodeConfig:
    name: str
    max_new_tokens: int = 128
    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    num_beams: int = 1
    repetition_penalty: float = 1.0
    seed: Optional[int] = 42
