from dataclasses import dataclass

import torch


@dataclass
class RecurrentState:
    """RVM's recurrent states of one player, (1, C, H/2..H/16, W/2..W/16) each: its memory of the earlier frames,
    with the birth (`created_at`) of the player it belongs to, None when not known."""
    created_at: float | None
    r1: torch.Tensor
    r2: torch.Tensor
    r3: torch.Tensor
    r4: torch.Tensor

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.r1, self.r2, self.r3, self.r4
