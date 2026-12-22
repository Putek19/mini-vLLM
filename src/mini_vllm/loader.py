from pathlib import Path

import torch
from safetensors import safe_open

from mini_vllm.config import ModelConfig


def _resolve_safetensors_paths(model_path: str | Path) -> tuple[list[Path], Path | None]:
    path = Path(model_path)
    if path.is_file():
        config_candidate = path.parent / "config.json"
        return [path], config_candidate if config_candidate.is_file() else None

    if path.is_dir():
        shards = sorted(path.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"Brak plików .safetensors w katalogu: {path}")
        config_candidate = path / "config.json"
        return shards, config_candidate if config_candidate.is_file() else None

    raise FileNotFoundError(f"Nie znaleziono ścieżki modelu: {path}")


def _resolve_tie_word_embeddings(
    config: ModelConfig | None,
    config_path: Path | None,
) -> bool:
    if config is not None:
        return config.tie_word_embeddings
    if config_path is not None:
        return ModelConfig.from_json(config_path).tie_word_embeddings
    return False


def load_weights(
    model_path: str | Path,
    config: ModelConfig | None = None,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Wczytuje tensory wag z plików `.safetensors` (ścieżka do pliku lub katalogu modelu)."""
    shard_paths, config_path = _resolve_safetensors_paths(model_path)
    tie_word_embeddings = _resolve_tie_word_embeddings(config, config_path)

    weights: dict[str, torch.Tensor] = {}
    for shard_path in shard_paths:
        with safe_open(shard_path, framework="pt", device=device) as f:
            for key in f.keys():
                if key == "__metadata__":
                    continue
                tensor = f.get_tensor(key)
                weights[key] = tensor
    if tie_word_embeddings and "lm_head.weight" not in weights and "model.embed_tokens.weight" in weights:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]

    return weights

