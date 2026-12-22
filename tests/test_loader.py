import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

from mini_vllm.config import ModelConfig
from mini_vllm.loader import load_weights

MODEL_DIR = Path(__file__).resolve().parents[1] / "weights" / "Qwen2.5-0.5B"


@pytest.fixture(scope="module")
def reference_state_dict() -> dict[str, torch.Tensor]:
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16)
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    del model
    return state_dict


def test_model_config_parses_qwen_hyperparameters() -> None:
    ref_cfg = AutoConfig.from_pretrained(MODEL_DIR)
    for config_path in (MODEL_DIR, MODEL_DIR / "config.json"):
        cfg = ModelConfig.from_json(config_path)

        assert cfg.vocab_size == ref_cfg.vocab_size == 151936
        assert cfg.hidden_size == ref_cfg.hidden_size == 896
        assert cfg.intermediate_size == ref_cfg.intermediate_size == 4864
        assert cfg.num_hidden_layers == ref_cfg.num_hidden_layers == 24
        assert cfg.num_attention_heads == ref_cfg.num_attention_heads == 14
        assert cfg.num_key_value_heads == ref_cfg.num_key_value_heads == 2
        assert cfg.head_dim == ref_cfg.hidden_size // ref_cfg.num_attention_heads == 64
        assert cfg.max_position_embeddings == ref_cfg.max_position_embeddings == 32768
        assert cfg.rms_norm_eps == pytest.approx(ref_cfg.rms_norm_eps)
        assert cfg.rms_norm_eps == pytest.approx(1e-6)
        assert cfg.rope_theta == pytest.approx(1_000_000.0)
        assert cfg.tie_word_embeddings is ref_cfg.tie_word_embeddings is True
        assert cfg.dtype == torch.bfloat16


def test_load_weights_100_percent_parity_with_transformers(
    reference_state_dict: dict[str, torch.Tensor],
) -> None:
    cfg = ModelConfig.from_json(MODEL_DIR)
    weights = load_weights(MODEL_DIR, config=cfg, device="cpu")

    assert "__metadata__" not in weights

    actual_keys = set(weights.keys())
    expected_keys = set(reference_state_dict.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    assert actual_keys == expected_keys, (
        f"Niezgodność kluczy! Brakujące: {missing}, Nadmiarowe: {extra}"
    )

    for key, ref_tensor in reference_state_dict.items():
        actual_tensor = weights[key]
        assert actual_tensor.shape == ref_tensor.shape, (
            f"Kształt dla {key}: {actual_tensor.shape} != {ref_tensor.shape}"
        )
        assert actual_tensor.dtype == ref_tensor.dtype == torch.bfloat16, (
            f"Dtype dla {key}: {actual_tensor.dtype} != {ref_tensor.dtype}"
        )
        assert torch.equal(actual_tensor, ref_tensor), f"Niezgodne wartości bitowe dla {key}"
        assert torch.allclose(actual_tensor, ref_tensor, atol=0, rtol=0), (
            f"Niezgodność torch.allclose dla {key}"
        )


def test_weight_tying_shares_physical_storage(tmp_path: Path) -> None:
    cfg = ModelConfig.from_json(MODEL_DIR)
    weights = load_weights(MODEL_DIR, config=cfg, device="cpu")
    assert weights["lm_head.weight"].data_ptr() == weights["model.embed_tokens.weight"].data_ptr()

    untied_dir = tmp_path / "untied_model"
    untied_dir.mkdir()
    untied_config = {
        "model_type": "qwen2",
        "vocab_size": 16,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (untied_dir / "config.json").write_text(json.dumps(untied_config), encoding="utf-8")

    embed = torch.randn(16, 8, dtype=torch.bfloat16)
    lm_head = torch.randn(16, 8, dtype=torch.bfloat16)
    save_file(
        {
            "model.embed_tokens.weight": embed,
            "lm_head.weight": lm_head,
        },
        str(untied_dir / "model.safetensors"),
        metadata={"format": "pt"},
    )

    cfg_untied = ModelConfig.from_json(untied_dir)
    untied_weights = load_weights(untied_dir, config=cfg_untied, device="cpu")

    assert "__metadata__" not in untied_weights
    assert untied_weights["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert untied_weights["lm_head.weight"].dtype == torch.bfloat16
    assert (
        untied_weights["lm_head.weight"].data_ptr()
        != untied_weights["model.embed_tokens.weight"].data_ptr()
    )
    assert torch.equal(untied_weights["model.embed_tokens.weight"], embed)
    assert torch.equal(untied_weights["lm_head.weight"], lm_head)
