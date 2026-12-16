"""Embed agent (state, action) pairs using frozen Qwen/Qwen3-8B (last-token pooling, L2-norm, float16)."""
import argparse
import glob
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
CAP = 2047


def state_ids(tok, raw: str) -> list[int]:
    msgs = json.loads(raw)
    kept, total = [], 0
    for m in reversed(msgs):
        kept.append(m)
        total += len(m["content"])
        if total > 16000:
            break
    kept.reverse()
    try:
        ids = tok.apply_chat_template(kept, tokenize=True, add_generation_prompt=False)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
    except Exception:
        ids = tok("\n\n".join(m["content"] for m in kept), add_special_tokens=False)["input_ids"]
    return list(ids)[-CAP:]


@torch.inference_mode()
def embed_sequences(model, id_lists: list[list[int]], pad_id: int, batch_size: int = 128, device: str = "cuda", label: str = "") -> np.ndarray:
    order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
    out = np.empty((len(id_lists), model.config.hidden_size), dtype=np.float16)
    t0 = time.time()
    for i in range(0, len(order), batch_size):
        idxs = order[i : i + batch_size]
        seqs = [id_lists[j] for j in idxs]
        max_len = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for row, s in enumerate(seqs):
            inp[row, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[row, : len(s)] = 1
        h = model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
        last = mask.sum(dim=1) - 1
        vec = h[torch.arange(len(seqs), device=device), last].float()
        vec = F.normalize(vec, dim=-1).to(torch.float16).cpu().numpy()
        for row, orig_idx in enumerate(idxs):
            out[orig_idx] = vec[row]
        done = min(i + batch_size, len(order))
        if done == len(order) or (done // batch_size) % 20 == 0:
            print(f"  {label}: {done}/{len(order)} ({time.time()-t0:.1f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--per-config-cap", type=int, default=8000, help="Max pairs per config (0 = all)")
    args = ap.parse_args()

    data_dir = os.path.expanduser(args.data_dir)
    pairs_dir = os.path.join(data_dir, "agent", "pairs")
    vec_dir = os.path.join(data_dir, "agent", "vec")
    os.makedirs(vec_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(pairs_dir, "*.parquet")))
    todo = [f for f in files if not os.path.exists(os.path.join(vec_dir, os.path.basename(f)[:-8] + "_meta.parquet"))]
    if not todo:
        print("All agent configs already embedded.", flush=True)
        return

    print(f"Loading {MODEL_ID} ({REV}) for {len(todo)}/{len(files)} configs (cap={args.per_config_cap})...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REV)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModel.from_pretrained(
        MODEL_ID, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    )
    model.eval()

    for idx, path in enumerate(todo, 1):
        name = os.path.basename(path)[:-8]
        out = os.path.join(vec_dir, name)
        t0 = time.time()
        tab = pq.read_table(path)
        if args.per_config_cap > 0 and len(tab) > args.per_config_cap:
            tab = tab.slice(0, args.per_config_cap)
        print(f"[{idx}/{len(todo)}] Tokenizing {name} ({len(tab)} pairs)...", flush=True)
        st = [state_ids(tok, s) for s in tab.column("state").to_pylist()]
        ac = [tok(a or " ", add_special_tokens=False)["input_ids"][:CAP] or [220] for a in tab.column("action").to_pylist()]
        q = embed_sequences(model, st, pad_id, batch_size=args.batch_size, label=f"{name}:q")
        a = embed_sequences(model, ac, pad_id, batch_size=args.batch_size, label=f"{name}:a")
        np.save(out + "_q.npy", q)
        np.save(out + "_a.npy", a)
        pq.write_table(tab.select(["config", "traj", "step", "split"]), out + "_meta.parquet")
        print(f"[{idx}/{len(todo)}] SAVED {name}: {len(st)} pairs in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
