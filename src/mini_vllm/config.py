import json
from dataclasses import dataclass
from pathlib import Path

import torch

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


@dataclass
class ModelConfig:
    """Konfiguracja architektury modelu wczytywana z pliku `config.json`."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True
    dtype: torch.dtype = torch.bfloat16
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    model_type: str = "qwen2"

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) musi być podzielne przez "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) musi być podzielne przez "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        """Wczytuje `config.json` (ze ścieżki do pliku lub katalogu modelu)."""
        config_path = Path(path)
        if config_path.is_dir():
            config_path = config_path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Nie znaleziono pliku konfiguracji: {config_path}")

        raw = json.loads(config_path.read_text(encoding="utf-8"))
        raw_dtype = str(raw.get("torch_dtype", raw.get("dtype", "bfloat16"))).lower()
        if raw_dtype not in _DTYPE_MAP:
            raise ValueError(
                f"Nieobsługiwany typ torch_dtype: {raw_dtype!r}. "
                f"Dozwolone: {sorted(_DTYPE_MAP)}"
            )

        return cls(
            vocab_size=int(raw["vocab_size"]),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            max_position_embeddings=int(raw.get("max_position_embeddings", 32768)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
            dtype=_DTYPE_MAP[raw_dtype],
            bos_token_id=raw.get("bos_token_id"),
            eos_token_id=raw.get("eos_token_id"),
            model_type=str(raw.get("model_type", "qwen2")),
        )
