import numpy as np
import torch
from einops import rearrange
from jaxtyping import Int
from numpy.typing import NDArray


def get_batch(
    dataset: NDArray, batch_size: int, context_length: int, device: str
) -> tuple[
    Int[torch.Tensor, "batch_size context_length"],
    Int[torch.Tensor, "batch_size context_length"],
]:
    rng = np.random.default_rng()
    starts = rng.integers(0, len(dataset) - context_length, size=batch_size)
    offsets = rearrange(starts, "... -> ... 1") + np.arange(context_length)
    x = torch.as_tensor(dataset[offsets], dtype=torch.long).to(device)
    y = torch.as_tensor(dataset[offsets + 1], dtype=torch.long).to(device)
    return x, y
