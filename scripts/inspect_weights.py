import argparse
import time
from pathlib import Path

import torch

from mini_vllm.config import ModelConfig
from mini_vllm.loader import load_weights

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "weights" / "Qwen2.5-0.5B"
BYTES_PER_MB = 1_000_000
BYTES_PER_MIB = 1024 * 1024


def classify_tensor(name: str) -> str:
    if "embed_tokens" in name or "lm_head" in name:
        return "Embedding / LM Head"
    if ".self_attn." in name:
        return "Attention (q/k/v/o + bias)"
    if ".mlp." in name:
        return "MLP (gate/up/down)"
    if "norm" in name:
        return "RMSNorm"
    return "Other"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect weights and memory usage for mini-vLLM")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    cfg = ModelConfig.from_json(args.model_dir)

    t0 = time.perf_counter()
    weights = load_weights(args.model_dir, config=cfg, device=args.device)
    load_time_ms = (time.perf_counter() - t0) * 1000.0

    total_keys = len(weights)
    all_params = 0
    all_bytes = 0
    unique_params = 0
    unique_bytes = 0
    seen_ptrs: set[int] = set()
    category_params: dict[str, int] = {}
    category_bytes: dict[str, int] = {}
    dtypes: set[torch.dtype] = set()

    for name, tensor in weights.items():
        n_params = tensor.numel()
        n_bytes = n_params * tensor.element_size()
        dtypes.add(tensor.dtype)

        all_params += n_params
        all_bytes += n_bytes

        ptr = tensor.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)

        unique_params += n_params
        unique_bytes += n_bytes
        cat = classify_tensor(name)
        category_params[cat] = category_params.get(cat, 0) + n_params
        category_bytes[cat] = category_bytes.get(cat, 0) + n_bytes

    saved_bytes = all_bytes - unique_bytes

    print(f"Model directory : {args.model_dir}")
    print(f"Device          : {args.device}")
    print(f"Dtypes          : {sorted(str(d) for d in dtypes)}")
    print(f"Load time       : {load_time_ms:.2f} ms")
    print()
    print(f"Total keys      : {total_keys}")
    print(f"Unique buffers  : {len(seen_ptrs)}")
    print(f"Unique params   : {unique_params:,}")
    print(
        f"Unique memory   : {unique_bytes:,} B "
        f"({unique_bytes / BYTES_PER_MB:.2f} MB / {unique_bytes / BYTES_PER_MIB:.2f} MiB)"
    )
    print(
        f"Without tying   : {all_bytes:,} B "
        f"({all_bytes / BYTES_PER_MB:.2f} MB / {all_bytes / BYTES_PER_MIB:.2f} MiB)"
    )
    print(
        f"Saved by tying  : {saved_bytes:,} B "
        f"({saved_bytes / BYTES_PER_MB:.2f} MB / {saved_bytes / BYTES_PER_MIB:.2f} MiB)"
    )
    print()
    print("Parameter breakdown (unique buffers):")
    for cat, params in sorted(category_params.items(), key=lambda item: item[1], reverse=True):
        pct = (params / unique_params) * 100.0 if unique_params else 0.0
        cat_mb = category_bytes[cat] / BYTES_PER_MB
        print(f"  {cat:<28} {params:>13,} ({pct:5.2f}%)  |  {cat_mb:7.2f} MB")


if __name__ == "__main__":
    main()
