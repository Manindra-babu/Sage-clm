"""Bidirectional InfoNCE contrastive loss with same-document masking and optional hard negatives."""
import torch
import torch.nn.functional as F


def contrastive_loss(
    z_q: torch.Tensor,
    z_a: torch.Tensor,
    scale: torch.Tensor,
    doc_ids: torch.Tensor,
    z_neg: torch.Tensor | None = None,
    neg_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute symmetric InfoNCE loss.

    Args:
        z_q: (B, P) L2-normalized state embeddings.
        z_a: (B, P) L2-normalized action embeddings.
        scale: scalar temperature scale (<= 100).
        doc_ids: (B,) integer document IDs for same-document masking.
        z_neg: optional (K, M, P) L2-normalized hard-negative action embeddings (K <= B).
        neg_counts: optional (K,) valid negative counts per row (0..M).
    """
    bsz = z_q.size(0)
    dev = z_q.device

    logits = (scale * (z_q.float() @ z_a.float().t()))
    same_doc = doc_ids[None] == doc_ids[:, None]
    same_doc.fill_diagonal_(False)
    logits = logits.masked_fill(same_doc, float("-inf"))

    targets = torch.arange(bsz, device=dev)
    loss_a2s = F.cross_entropy(logits.t(), targets)

    if z_neg is not None and neg_counts is not None:
        k_rows, max_negs, _ = z_neg.shape
        neg_logits = scale * torch.einsum("bp,bmp->bm", z_q[:k_rows].float(), z_neg.float())
        mask = torch.arange(max_negs, device=dev)[None] >= neg_counts[:, None]
        neg_logits = neg_logits.masked_fill(mask, float("-inf"))
        if k_rows < bsz:
            pad = torch.full((bsz - k_rows, max_negs), float("-inf"), device=dev, dtype=neg_logits.dtype)
            neg_logits = torch.cat([neg_logits, pad], dim=0)
        loss_s2a = F.cross_entropy(torch.cat([logits, neg_logits], dim=1), targets)
    else:
        loss_s2a = F.cross_entropy(logits, targets)

    loss = 0.5 * (loss_s2a + loss_a2s)
    with torch.no_grad():
        top1 = (logits.argmax(dim=1) == targets).float().mean().item()
    return loss, {"top1_inbatch": top1, "loss_s2a": loss_s2a.item(), "loss_a2s": loss_a2s.item()}
