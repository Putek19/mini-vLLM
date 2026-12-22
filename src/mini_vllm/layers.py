import torch
from torch import nn

from mini_vllm.config import ModelConfig


class Embedding(nn.Module):
    """Własna warstwa osadzeń tokenów bez użycia `nn.Embedding` ani `F.embedding`."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
        weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if weight is not None:
            if weight.shape != (vocab_size, hidden_size):
                raise ValueError(
                    f"Niepoprawny kształt wagi Embedding: {tuple(weight.shape)} "
                    f"!= ({vocab_size}, {hidden_size})."
                )
            self.weight = nn.Parameter(weight, requires_grad=False)
        else:
            self.weight = nn.Parameter(
                torch.empty((vocab_size, hidden_size), dtype=dtype, device=device),
                requires_grad=False,
            )

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

    @classmethod
    def from_config(
        cls,
        config: ModelConfig,
        weight: torch.Tensor | None = None,
        device: str | torch.device = "cpu",
    ) -> "Embedding":
        return cls(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            dtype=config.dtype,
            device=device,
            weight=weight,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Zwraca osadzenia dla podanych identyfikatorów tokenów."""
        if input_ids.dim() != 2:
            raise ValueError(f"Niepoprawny wymiar wejścia: {input_ids.dim()} != 2.")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"Niepoprawny typ wejścia: {input_ids.dtype}.")
        
        input_ids = input_ids.to(torch.int64)

        if (input_ids < 0).any() or (input_ids >= self.vocab_size).any():
            raise IndexError("Indeksy tokenów poza zakresem słownika.")

        return self.weight[input_ids]
