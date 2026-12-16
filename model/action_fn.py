"""Action projection head (action_fn): 4096 -> 1536 -> 1536 (LayerNorm) -> 512 with GELU."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ActionHead(nn.Module):
    """Maps frozen Qwen3-8B action embeddings (B, 4096) to L2-normalized 512-d latent vectors."""

    def __init__(self, hidden_size: int = 4096, width: int = 1536, projection_dim: int = 512):
        super().__init__()
        self.inp = nn.Linear(hidden_size, width)
        self.hidden = nn.ModuleList([nn.Linear(width, width)])
        self.norms = nn.ModuleList([nn.LayerNorm(width)])
        self.out = nn.Linear(width, projection_dim)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        x = self.act(self.inp(x))
        x = self.act(self.norms[0](self.hidden[0](x)))
        x = self.out(x)
        return F.normalize(x, dim=-1) if normalize else x
