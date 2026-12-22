from pathlib import Path

import torch
from transformers import AutoTokenizer


class Tokenizer:
    """Wrapper wokół lokalnego tokenizera Hugging Face (wyłącznie do tokenizacji i ChatML)."""

    def __init__(self, model_path: str | Path) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(Path(model_path))

    @property
    def vocab_size(self) -> int:
        return len(self._tokenizer)

    @property
    def bos_token_id(self) -> int | None:
        return self._tokenizer.bos_token_id

    @property
    def eos_token_id(self) -> int:
        if self._tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer nie definiuje eos_token_id.")
        return int(self._tokenizer.eos_token_id)

    @property
    def pad_token_id(self) -> int:
        if self._tokenizer.pad_token_id is not None:
            return int(self._tokenizer.pad_token_id)
        return self.eos_token_id

    def _resolve_special_token_id(self, token: str) -> int | None:
        tid = self._tokenizer.convert_tokens_to_ids(token)
        if not isinstance(tid, int) or tid < 0:
            return None
        if self._tokenizer.unk_token_id is not None and tid == self._tokenizer.unk_token_id:
            return None
        return tid

    @property
    def im_start_id(self) -> int | None:
        return self._resolve_special_token_id("<|im_start|>")

    @property
    def im_end_id(self) -> int | None:
        return self._resolve_special_token_id("<|im_end|>")

    @property
    def stop_token_ids(self) -> set[int]:
        ids = {self.eos_token_id}
        if self.im_end_id is not None:
            ids.add(self.im_end_id)
        return ids

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_tensors: bool = True,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor | list[int]:
        ids = self._tokenizer.encode(text, add_special_tokens=add_special_tokens)
        if not return_tensors:
            return ids
        return torch.tensor([ids], dtype=torch.long, device=device)

    def decode(
        self,
        token_ids: list[int] | torch.Tensor,
        skip_special_tokens: bool = True,
    ) -> str:
        if isinstance(token_ids, torch.Tensor):
            if token_ids.ndim == 2:
                if token_ids.shape[0] != 1:
                    raise ValueError(
                        f"decode obsługuje batch=1 dla tensorów 2D, otrzymano kształt {tuple(token_ids.shape)}."
                    )
                ids = token_ids[0].detach().cpu().tolist()
            elif token_ids.ndim == 1:
                ids = token_ids.detach().cpu().tolist()
            else:
                raise ValueError(
                    f"decode oczekuje tensora 1D [S] lub 2D [1, S], otrzymano kształt {tuple(token_ids.shape)}."
                )
        else:
            ids = list(token_ids)
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor | str:
        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        prompt_str = str(prompt)
        if not tokenize:
            return prompt_str
        return self.encode(
            prompt_str,
            add_special_tokens=False,
            return_tensors=True,
            device=device,
        )
