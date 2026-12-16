"""Frozen Qwen3-8B backbone wrapper for last-token L2-normalized embeddings."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenQwenBackbone(nn.Module):
    """Extracts last-token hidden states (4096-d, L2-normalized) from frozen Qwen/Qwen3-8B."""

    def __init__(self, model_name: str = "Qwen/Qwen3-8B", max_tokens: int = 2047, dtype=torch.bfloat16):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, torch_dtype=dtype)
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        last_idx = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        emb = out.last_hidden_state[batch_idx, last_idx].float()
        return F.normalize(emb, dim=-1)
