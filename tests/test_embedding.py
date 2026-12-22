from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from mini_vllm.config import ModelConfig
from mini_vllm.layers import Embedding
from mini_vllm.loader import load_weights
from mini_vllm.tokenizer import Tokenizer

MODEL_DIR = Path(__file__).resolve().parents[1] / "weights" / "Qwen2.5-0.5B"


def test_tokenizer_bpe_and_chatml_properties() -> None:
    tok = Tokenizer(MODEL_DIR)

    assert tok.eos_token_id == 151643
    assert tok.im_start_id == 151644
    assert tok.im_end_id == 151645
    assert {151643, 151645}.issubset(tok.stop_token_ids)

    sample = "Zażółć gęślą jaźń 🚀 mini-vLLM"
    ids = tok.encode(sample)
    assert isinstance(ids, torch.Tensor)
    assert ids.ndim == 2
    assert ids.shape[0] == 1
    assert ids.dtype == torch.long
    assert int(ids.min().item()) >= 0
    assert int(ids.max().item()) < tok.vocab_size
    assert tok.decode(ids) == sample

    assert tok.encode("kot", return_tensors=False) != tok.encode(" kot", return_tensors=False)

    messages = [{"role": "user", "content": "Cześć!"}]
    prompt = tok.apply_chat_template(messages, tokenize=False)
    assert isinstance(prompt, str)
    assert "<|im_start|>user\nCześć!<|im_end|>" in prompt
    assert "<|im_start|>assistant\n" in prompt

    prompt_ids = tok.apply_chat_template(messages, tokenize=True)
    assert isinstance(prompt_ids, torch.Tensor)
    assert prompt_ids.ndim == 2
    assert prompt_ids.shape[0] == 1
    assert prompt_ids.dtype == torch.long


def test_embedding_matches_transformers_on_qwen_weights() -> None:
    cfg = ModelConfig.from_json(MODEL_DIR)
    weights = load_weights(MODEL_DIR, config=cfg, device="cpu")
    ref_model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16)
    ref_embed = ref_model.get_input_embeddings()

    emb = Embedding.from_config(cfg, weight=weights["model.embed_tokens.weight"])
    assert emb.weight.data_ptr() == weights["lm_head.weight"].data_ptr()

    tok = Tokenizer(MODEL_DIR)
    chat_ids = tok.apply_chat_template([{"role": "user", "content": "Kim jesteś?"}], tokenize=True)
    torch.manual_seed(42)
    rand_ids = torch.randint(0, cfg.vocab_size, (4, 64), dtype=torch.long)

    with torch.no_grad():
        for ids in (chat_ids, rand_ids):
            batch, seq_len = ids.shape
            out = emb(ids)
            ref_out = ref_embed(ids)

            assert out.shape == ref_out.shape == (batch, seq_len, 896)
            assert out.dtype == torch.bfloat16
            assert out.is_contiguous() is True
            assert torch.allclose(out, ref_out, atol=0, rtol=0)
            assert torch.equal(out, ref_out)


def test_embedding_accepts_and_casts_int32_indices() -> None:
    torch.manual_seed(0)
    weight = torch.randn(32, 16, dtype=torch.bfloat16)
    emb = Embedding(vocab_size=32, hidden_size=16, dtype=torch.bfloat16, weight=weight)

    ids_i32 = torch.tensor([[0, 5, 17, 31, 3], [4, 2, 19, 1, 0]], dtype=torch.int32)
    ids_i64 = ids_i32.to(torch.long)

    with torch.no_grad():
        out_i32 = emb(ids_i32)
        out_i64 = emb(ids_i64)

    assert out_i32.shape == (2, 5, 16)
    assert out_i32.dtype == torch.bfloat16
    assert torch.equal(out_i32, out_i64)


def test_embedding_rejects_negative_and_out_of_bounds_indices() -> None:
    weight = torch.randn(32, 16, dtype=torch.bfloat16)
    emb = Embedding(vocab_size=32, hidden_size=16, dtype=torch.bfloat16, weight=weight)

    for bad_val in (-1, -100, 32):
        bad_ids = torch.tensor([[0, bad_val, 3]], dtype=torch.long)
        with pytest.raises(IndexError):
            emb(bad_ids)


def test_embedding_rejects_invalid_ndim_and_non_integer_dtypes() -> None:
    weight = torch.randn(32, 16, dtype=torch.bfloat16)
    emb = Embedding(vocab_size=32, hidden_size=16, dtype=torch.bfloat16, weight=weight)

    for bad_shape_ids in (
        torch.zeros((5,), dtype=torch.long),
        torch.zeros((2, 5, 1), dtype=torch.long),
    ):
        with pytest.raises(ValueError):
            emb(bad_shape_ids)

    for bad_dtype in (torch.float32, torch.bool):
        bad_dtype_ids = torch.zeros((2, 5), dtype=bad_dtype)
        with pytest.raises((TypeError, ValueError)):
            emb(bad_dtype_ids)
