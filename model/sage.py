"""Sage dual-encoder System-1 model combining StateHead, ActionHead, and learned logit_scale."""
import math
import torch
import torch.nn as nn

from model.state_fn import StateHead
from model.action_fn import ActionHead


class SageModel(nn.Module):
    """System-1 contrastive decision model over precomputed or live Qwen3-8B embeddings."""

    def __init__(
        self,
        hidden_size: int = 4096,
        width: int = 1536,
        projection_dim: int = 512,
        init_temp: float = 0.07,
        max_scale: float = 100.0,
        freeze_logit_scale: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.width = width
        self.projection_dim = projection_dim
        self.max_scale = max_scale

        self.state_head = StateHead(hidden_size, width, projection_dim)
        self.action_head = ActionHead(hidden_size, width, projection_dim)
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / init_temp), dtype=torch.float32),
            requires_grad=not freeze_logit_scale,
        )

    def scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=self.max_scale)

    def encode_state(self, q: torch.Tensor) -> torch.Tensor:
        return self.state_head(q, normalize=True)

    def encode_action(self, a: torch.Tensor) -> torch.Tensor:
        return self.action_head(a, normalize=True)

    def forward(self, q: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_q = self.encode_state(q)
        z_a = self.encode_action(a)
        return z_q, z_a, self.scale()

    @torch.no_grad()
    def score_options(self, q: torch.Tensor, options: torch.Tensor) -> torch.Tensor:
        """Single-pass System-1 scoring: returns probabilities over K candidate actions.
        q: (B, D), options: (B, K, D) -> probs: (B, K)
        """
        b, k, d = options.shape
        z_q = self.encode_state(q)
        z_opt = self.encode_action(options.view(b * k, d)).view(b, k, -1)
        logits = self.scale() * torch.einsum("bh,bkh->bk", z_q, z_opt)
        return torch.softmax(logits, dim=-1)
