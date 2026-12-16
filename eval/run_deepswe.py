"""Fine-tune Sage (post/best.pt) on DeepSWE passing rollouts and evaluate 38 held-out tasks."""
import json
import os
import subprocess
import sys

import torch
from huggingface_hub import snapshot_download

CLM_DIR = os.path.expanduser("~/clm_official")
CLM_COMMIT = "d5f9ef0fd9bde185df0ceaad4f4ecc6cfe8c34f6"


def sh(args, cwd=CLM_DIR):
    p = subprocess.run(args, cwd=cwd, text=True, capture_output=True)
    if p.stdout:
        print(p.stdout[-2500:], flush=True)
    if p.stderr:
        print(p.stderr[-1000:], flush=True)
    if p.returncode != 0:
        raise SystemExit(p.returncode)
    return p.stdout


def main():
    if not os.path.exists(CLM_DIR):
        sh(["git", "clone", "https://github.com/Contrastive-LM/CLM.git", CLM_DIR], cwd=os.path.expanduser("~"))
        sh(["git", "checkout", CLM_COMMIT])

    sys.path.insert(0, os.path.join(CLM_DIR, "preprocessing"))
    import hf_embeddings

    heads_dir = snapshot_download("Contrastive-LM/deepswe-clm-heads-8k", local_dir=os.path.expanduser("~/deepswe_tmp/heads"))
    src = hf_embeddings.download("tarsur385/deepswe-prm-embeddings-8k", os.path.expanduser("~/deepswe_tmp/eval_data"))

    with open(os.path.join(src, "metadata.json")) as f:
        meta = json.load(f)["samples"]
    with open(os.path.join(heads_dir, "heldout_tasks.json")) as f:
        heldout = set(json.load(f))

    keep = [i for i, m in enumerate(meta) if m["task_id"] not in heldout and float(m.get("reward") or 0) > 0.5]
    print(f"DeepSWE train pairs: {len(keep)} across {len({meta[i]['task_id'] for i in keep})} tasks", flush=True)

    train_dir = os.path.expanduser("~/deepswe_tmp/train_data")
    os.makedirs(train_dir, exist_ok=True)
    idx = torch.tensor(keep)
    torch.save(torch.load(os.path.join(src, "state_embeddings.pt"))[idx], os.path.join(train_dir, "state_embeddings.pt"))
    torch.save(torch.load(os.path.join(src, "action_embeddings.pt"))[idx], os.path.join(train_dir, "action_embeddings.pt"))
    with open(os.path.join(train_dir, "metadata.json"), "w") as f:
        json.dump({"num_samples": len(keep), "hidden_size": 4096, "samples": [meta[i] for i in keep]}, f)

    out_dir = os.path.expanduser("~/sage_runs/deepswe")
    os.makedirs(out_dir, exist_ok=True)
    init_ckpt = os.path.expanduser("~/sage_runs/post/best.pt")

    sh([
        sys.executable, "train/finetune.py",
        "--task", "clm",
        "--init-ckpt", init_ckpt,
        "--out-dir", out_dir,
        "--emb-dir", train_dir,
        "--holdout-tasks", os.path.join(heads_dir, "heldout_tasks.json"),
        "--batch", "512",
        "--seed", "1234",
        "--epochs", "20",
        "--patience", "5",
    ])

    res = sh([
        sys.executable, "evaluation/bon_eval.py",
        "--hf-dataset", "tarsur385/deepswe-prm-embeddings-8k",
        "--checkpoint", os.path.join(out_dir, "best_head.pt"),
        "--tasks-file", os.path.join(heads_dir, "heldout_tasks.json"),
        "--n", "4",
        "--window", "12",
    ])
    print("DEEPSWE_SUMMARY:", [l for l in res.splitlines() if "[bon]" in l and ("%" in l or "random" in l)], flush=True)


if __name__ == "__main__":
    main()
