"""Validation and representation-collapse evaluation for Sage."""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def collapse_metrics(z: torch.Tensor) -> dict[str, float]:
    """Compute embedding std and effective rank to detect representation collapse."""
    z_f = z.float()
    per_dim_std = z_f.std(dim=0).mean().item()
    centered = z_f - z_f.mean(dim=0, keepdim=True)
    # SVD on (N, P) -> singular values of centered embeddings
    s = torch.linalg.svdvals(centered)
    p = s / (s.sum() + 1e-12)
    entropy = -(p * torch.log(p + 1e-12)).sum()
    erank = torch.exp(entropy).item()
    return {"std": per_dim_std, "erank": erank}


@torch.no_grad()
def eval_general(
    model,
    xq: np.ndarray,
    xa: np.ndarray,
    xd: np.ndarray,
    device: torch.device,
    prefix: str = "gen",
    batch_size: int = 1024,
) -> dict[str, float]:
    model.eval()
    raw_model = model.module if hasattr(model, "module") else model
    scale = raw_model.scale()
    losses, hits, total = [], 0, 0
    perm = np.random.default_rng(0).permutation(len(xq))
    last_zq, last_za = None, None

    eff_bs = min(batch_size, len(xq))
    for i in range(0, len(perm) - eff_bs + 1, eff_bs):
        sel = np.sort(perm[i : i + eff_bs])
        q = torch.from_numpy(xq[sel]).to(device, non_blocking=True).float()
        a = torch.from_numpy(xa[sel]).to(device, non_blocking=True).float()
        d = torch.from_numpy(xd[sel]).to(device, non_blocking=True)
        zq, za, _ = model(q, a)
        last_zq, last_za = zq, za
        same = d[None] == d[:, None]
        same.fill_diagonal_(False)
        lg = (scale * (zq @ za.t())).masked_fill(same, float("-inf"))
        y = torch.arange(len(sel), device=device)
        loss = 0.5 * (F.cross_entropy(lg, y) + F.cross_entropy(lg.t(), y))
        losses.append(loss.item())
        hits += (lg.argmax(dim=1) == y).sum().item()
        total += len(sel)

    out = {f"{prefix}_loss": float(np.mean(losses)), f"{prefix}_top1": hits / max(total, 1)}
    if last_zq is not None and last_za is not None:
        cm_q = collapse_metrics(last_zq)
        cm_a = collapse_metrics(last_za)
        out[f"{prefix}_state_std"] = cm_q["std"]
        out[f"{prefix}_state_erank"] = cm_q["erank"]
        out[f"{prefix}_action_std"] = cm_a["std"]
        out[f"{prefix}_action_erank"] = cm_a["erank"]
    model.train()
    return out


@torch.no_grad()
def eval_hard_negatives(
    model,
    hq: np.ndarray,
    ha: np.ndarray,
    hneg: np.ndarray,
    hc: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> dict[str, float]:
    model.eval()
    raw_model = model.module if hasattr(model, "module") else model
    scale = raw_model.scale()
    dim = raw_model.hidden_size
    hits, total, losses = 0, 0, []

    for i in range(0, len(hq), batch_size):
        j = min(i + batch_size, len(hq))
        q = torch.from_numpy(hq[i:j]).to(device, non_blocking=True).float()
        a = torch.from_numpy(ha[i:j]).to(device, non_blocking=True).float()
        n = torch.from_numpy(hneg[i:j]).to(device, non_blocking=True).float()
        c = torch.from_numpy(hc[i:j].astype(np.int64)).to(device, non_blocking=True)

        zq, za, _ = model(q, a)
        zn = raw_model.encode_action(n.view(-1, dim)).view(j - i, hneg.shape[1], -1)
        pos = (zq * za).sum(dim=-1, keepdim=True)
        neg = torch.einsum("bh,bkh->bk", zq, zn).masked_fill(
            torch.arange(hneg.shape[1], device=device)[None] >= c[:, None], -9.0
        )
        valid = c > 0
        hits += (pos[valid, 0] > neg[valid].max(dim=1).values).sum().item()
        total += valid.sum().item()

        lg = scale * torch.cat([pos, neg], dim=1)
        mask = torch.cat([torch.zeros_like(pos, dtype=torch.bool), neg <= -9.0], dim=1)
        lg = lg.masked_fill(mask, float("-inf"))
        losses.append(F.cross_entropy(lg[valid], torch.zeros(valid.sum(), dtype=torch.long, device=device)).item())

    model.train()
    return {"hn_top1": hits / max(total, 1), "hn_loss": float(np.mean(losses)), "hn_n": total}
