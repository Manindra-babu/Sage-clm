"""Config-driven trainer for Sage with DDP/single-GPU, bf16, TensorBoard, collapse checks, and resume."""
import argparse
import json
import math
import os
import threading
import time

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

from data.dataset import HOLD_GEN, HOLD_HN, discover_chunks, iter_pooled_batches, load_validation_sets
from eval.evaluate import collapse_metrics, eval_general, eval_hard_negatives
from losses.contrastive import contrastive_loss
from model.sage import SageModel


def setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    return world_size, rank, local_rank


def build_lr_lambda(schedule: str, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if schedule == "cosine" and total_steps > warmup_steps:
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0
    return lr_lambda


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    world_size, rank, local_rank = setup_distributed()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    seed = int(cfg.get("seed", 1234)) + rank
    torch.manual_seed(seed)
    np.random.seed(seed)

    stage = cfg["stage"]
    data_cfg = cfg["data"]
    m_cfg = cfg["model"]
    t_cfg = cfg["train"]
    l_cfg = cfg.get("logging", {})

    out_dir = os.path.expanduser(t_cfg["output_dir"])
    if is_main:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "config_used.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

    model = SageModel(
        hidden_size=m_cfg["hidden_size"],
        width=m_cfg["width"],
        projection_dim=m_cfg["projection_dim"],
        init_temp=m_cfg["init_temp"],
        max_scale=m_cfg["max_scale"],
        freeze_logit_scale=m_cfg.get("freeze_logit_scale", False),
    ).to(device)

    init_ckpt = t_cfg.get("init_ckpt")
    if init_ckpt:
        ck = torch.load(os.path.expanduser(init_ckpt), map_location="cpu", weights_only=True)
        model.state_head.load_state_dict(ck["state_head"])
        model.action_head.load_state_dict(ck["action_head"])
        model.logit_scale.data.copy_(torch.as_tensor(ck["logit_scale"]).float().to(device))

    if t_cfg.get("compile", False):
        model = torch.compile(model)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    raw_model = model.module if hasattr(model, "module") else model
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(t_cfg["lr"]), weight_decay=float(t_cfg.get("weight_decay", 0.0)))
    max_steps = t_cfg.get("max_steps") or 30000
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt,
        build_lr_lambda(t_cfg.get("lr_schedule", "constant"), int(t_cfg.get("warmup_steps", 0)), int(max_steps)),
    )

    data_dir = os.path.expanduser(data_cfg["data_dir"])
    all_chunks = discover_chunks(data_dir)
    if stage == "mid" or (stage == "post" and data_cfg.get("use_hard_negs", False)):
        train_chunks = [c for c in all_chunks if c[0] == "shard_00" and c[1] < 28]
    else:
        train_chunks = [c for c in all_chunks if c not in HOLD_GEN and c not in HOLD_HN]

    if not train_chunks:
        raise RuntimeError(f"No training chunks found in {data_dir}/qa")

    aq = aa = ad = vq = va = vd = None
    if stage == "post":
        import glob, zlib
        import pyarrow.parquet as pq
        metas = sorted(glob.glob(os.path.join(data_dir, "agent", "vec", "*_meta.parquet")))
        if not metas:
            raise RuntimeError(f"No agent vec files found in {data_dir}/agent/vec")
        aq_all = np.concatenate([np.load(m.replace("_meta.parquet", "_q.npy")) for m in metas])
        aa_all = np.concatenate([np.load(m.replace("_meta.parquet", "_a.npy")) for m in metas])
        rows = [pq.read_table(m, columns=["traj", "split", "config"]) for m in metas]
        trajs = sum((r.column("traj").to_pylist() for r in rows), [])
        cfgs = sum((r.column("config").to_pylist() for r in rows), [])
        ad_all = np.fromiter((zlib.crc32((c + t).encode()) for c, t in zip(cfgs, trajs)), dtype=np.int64, count=len(trajs))
        isval = np.array(sum((r.column("split").to_pylist() for r in rows), [])) == "val"
        vq, va, vd = aq_all[isval], aa_all[isval], ad_all[isval]
        aq, aa, ad = aq_all[~isval], aa_all[~isval], ad_all[~isval]
        if is_main:
            print(f"Agent data: {len(aq)} train steps, {len(vq)} val steps from {len(metas)} configs", flush=True)

    gen_val, hn_val = load_validation_sets(data_dir, all_chunks) if is_main else (None, None)

    step, epoch, best, stale = 0, 0, float("inf"), 0
    latest_path = os.path.join(out_dir, "latest.pt")
    if os.path.exists(latest_path):
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        raw_model.state_head.load_state_dict(ck["state_head"])
        raw_model.action_head.load_state_dict(ck["action_head"])
        raw_model.logit_scale.data.copy_(ck["logit_scale"].to(device))
        opt.load_state_dict(ck["opt"])
        if "scheduler" in ck:
            scheduler.load_state_dict(ck["scheduler"])
        step, epoch, best, stale = ck["step"], ck["epoch"], ck["best"], ck["stale"]
        if is_main:
            print(f"Resumed {stage} at step={step}, epoch={epoch}", flush=True)

    writer = SummaryWriter(log_dir=os.path.join(out_dir, "tb")) if (is_main and l_cfg.get("tensorboard", True)) else None
    log_f = open(os.path.join(out_dir, "log.jsonl"), "a", encoding="utf-8") if is_main else None

    use_bf16 = t_cfg.get("precision", "bf16") == "bf16" and device.type == "cuda"
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16)

    def save_checkpoint(full: bool):
        nonlocal best, stale
        if not is_main:
            return
        metrics = {}
        if gen_val is not None:
            metrics.update(eval_general(model, gen_val["q"], gen_val["a"], gen_val["doc"], device))
        if hn_val is not None and (full or stage != "pre"):
            metrics.update(eval_hard_negatives(model, hn_val["q"], hn_val["a"], hn_val["n"], hn_val["c"], device))
        if stage == "post" and vq is not None:
            metrics.update(eval_general(model, vq, va, vd, device, prefix="agent"))

        score_key = {"pre": "gen_loss", "mid": "hn_loss", "post": "agent_loss"}.get(stage, "gen_loss")
        score = metrics.get(score_key, float("inf"))
        if score < best - 1e-4:
            best, stale = score, 0
            blob = {
                "state_head": raw_model.state_head.state_dict(),
                "action_head": raw_model.action_head.state_dict(),
                "logit_scale": raw_model.logit_scale.detach().cpu(),
                "step": step,
                "epoch": epoch,
                "cfg": cfg,
            }
            torch.save(blob, os.path.join(out_dir, "best.pt"))
            metrics["best"] = True
        else:
            stale += 1

        metrics.update(step=step, epoch=epoch, scale=raw_model.scale().item(), minutes=(time.time() - t0) / 60.0)
        print(json.dumps(metrics), flush=True)
        log_f.write(json.dumps(metrics) + "\n")
        log_f.flush()
        if writer:
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    writer.add_scalar(f"val/{k}", v, step)

        torch.save(
            {
                "state_head": raw_model.state_head.state_dict(),
                "action_head": raw_model.action_head.state_dict(),
                "logit_scale": raw_model.logit_scale.detach().cpu(),
                "opt": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "epoch": epoch,
                "best": best,
                "stale": stale,
                "cfg": cfg,
            },
            latest_path,
        )

    t0 = time.time()
    if step == 0:
        save_checkpoint(True)

    max_epochs = int(t_cfg.get("max_epochs", 16))
    patience = int(t_cfg.get("early_stop_patience", 9))
    grad_accum = int(t_cfg.get("grad_accum_steps", 1))
    grad_clip = float(t_cfg.get("grad_clip", 1.0))
    eval_every = int(t_cfg.get("eval_every", 1000))
    full_eval_every = int(t_cfg.get("full_eval_every", 4000))
    log_every = int(l_cfg.get("log_every", 50))
    batch_size = int(data_cfg["batch_size"]) // world_size

    while epoch < max_epochs and stale < patience and not (t_cfg.get("max_steps") and step >= t_cfg["max_steps"]):
        rng = np.random.default_rng(int(cfg.get("seed", 1234)) + epoch)
        perm_chunks = [train_chunks[i] for i in rng.permutation(len(train_chunks))]
        shard_slice = perm_chunks[rank::world_size]
        stop = threading.Event()
        if stage == "post":
            replay_ratio = float(data_cfg.get("replay_ratio", 0.4))
            n_qa = int(batch_size * replay_ratio)
            n_ag = batch_size - n_qa
            rg = np.random.default_rng(seed + 7 + step)
            def post_loader():
                for b in iter_pooled_batches(
                    data_dir=data_dir,
                    order=shard_slice,
                    pool_chunks=int(data_cfg.get("pool_chunks", 6)),
                    batch_size=n_qa,
                    with_negs=bool(data_cfg.get("use_hard_negs", True)),
                    seed=seed + epoch,
                    stop=stop,
                    repeats=int(data_cfg.get("pool_repeats", 1)),
                ):
                    idx = np.sort(rg.integers(0, len(aq), n_ag))
                    out_b = {
                        "q": np.concatenate([b["q"], aq[idx]]),
                        "a": np.concatenate([b["a"], aa[idx]]),
                        "doc": np.concatenate([b["doc"], ad[idx]]),
                    }
                    if "n" in b:
                        out_b["n"], out_b["c"] = b["n"], b["c"]
                    yield out_b
            loader = post_loader()
        else:
            loader = iter_pooled_batches(
                data_dir=data_dir,
                order=shard_slice,
                pool_chunks=int(data_cfg.get("pool_chunks", 24)),
                batch_size=batch_size,
                with_negs=bool(data_cfg.get("use_hard_negs", False)),
                seed=seed + epoch,
                stop=stop,
                repeats=int(data_cfg.get("pool_repeats", 1)),
            )

        opt.zero_grad(set_to_none=True)
        t_step = time.time()
        for micro_idx, batch in enumerate(loader, 1):
            q = torch.from_numpy(batch["q"]).to(device, non_blocking=True).float()
            a = torch.from_numpy(batch["a"]).to(device, non_blocking=True).float()
            doc = torch.from_numpy(batch["doc"]).to(device, non_blocking=True)

            with amp_ctx:
                z_q, z_a, scale = model(q, a)
                z_neg, neg_c = None, None
                if "n" in batch:
                    n_t = torch.from_numpy(batch["n"]).to(device, non_blocking=True).float()
                    neg_c = torch.from_numpy(batch["c"].astype(np.int64)).to(device, non_blocking=True)
                    z_neg = raw_model.encode_action(n_t.view(-1, m_cfg["hidden_size"])).view(
                        n_t.size(0), n_t.size(1), -1
                    )
                loss, loss_info = contrastive_loss(z_q, z_a, scale, doc, z_neg=z_neg, neg_counts=neg_c)
                scaled_loss = loss / grad_accum

            scaled_loss.backward()

            if micro_idx % grad_accum == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip).item()
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                step += 1

                if is_main and (step == 1 or step % log_every == 0):
                    dt = max(time.time() - t_step, 1e-6)
                    pairs_per_sec = (batch_size * grad_accum * world_size) / dt
                    cm_q = collapse_metrics(z_q.detach())
                    cm_a = collapse_metrics(z_a.detach())
                    lr_now = scheduler.get_last_lr()[0]
                    gpu_mem = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
                    print(
                        f"step {step} | loss {loss.item():.4f} | top1 {loss_info['top1_inbatch']:.3f} | "
                        f"scale {scale.item():.1f} | grad {grad_norm:.2f} | {pairs_per_sec:.0f} pairs/s | "
                        f"erank {cm_q['erank']:.1f}/{cm_a['erank']:.1f}",
                        flush=True,
                    )
                    if writer:
                        writer.add_scalar("train/loss", loss.item(), step)
                        writer.add_scalar("train/top1_inbatch", loss_info["top1_inbatch"], step)
                        writer.add_scalar("train/lr", lr_now, step)
                        writer.add_scalar("train/grad_norm", grad_norm, step)
                        writer.add_scalar("train/scale", scale.item(), step)
                        writer.add_scalar("train/pairs_per_sec", pairs_per_sec, step)
                        writer.add_scalar("train/gpu_mem_gb", gpu_mem, step)
                        writer.add_scalar("collapse/state_std", cm_q["std"], step)
                        writer.add_scalar("collapse/state_erank", cm_q["erank"], step)
                        writer.add_scalar("collapse/action_std", cm_a["std"], step)
                        writer.add_scalar("collapse/action_erank", cm_a["erank"], step)
                t_step = time.time()

                if step % eval_every == 0:
                    save_checkpoint(step % full_eval_every == 0)

                if (t_cfg.get("max_steps") and step >= t_cfg["max_steps"]) or stale >= patience:
                    stop.set()
                    break

        stop.set()
        epoch += 1
        save_checkpoint(True)

    if is_main:
        if writer:
            writer.close()
        if log_f:
            log_f.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
