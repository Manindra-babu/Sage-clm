"""Download Nemotron Qwen3-8B precomputed Q&A embeddings and hard negatives.

Safe to rerun: skips files whose local size already matches HuggingFace metadata.
Supports --mode smoke (tiny subset for Phase 5) or --mode full (all ~1.25 TB).
"""
import argparse
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

from huggingface_hub import HfApi, hf_hub_download

QA_REPO = "Contrastive-LM/CLM-v0.1-Pretrain-Nemotron"
QA_REV = "05ca7d05c043350326c5e86c589b9542962747b4"
NEG_REPO = "jackyk02/nemotron_dqa_qwen3_8b_neg_embeddings"

SMOKE_TRAIN_CHUNKS = {f"shard_00/chunk_{i:04d}" for i in range(4)}
VAL_GEN_CHUNKS = {f"shard_05/chunk_{i:04d}" for i in (83, 84)}
VAL_HN_CHUNKS = {f"shard_00/chunk_{i:04d}" for i in (28, 29)}


def list_repo_files(api: HfApi, repo: str, rev: str | None, suffixes: tuple[str, ...]) -> dict[str, int]:
    out = {}
    for entry in api.list_repo_tree(repo, repo_type="dataset", revision=rev, recursive=True):
        if hasattr(entry, "size") and entry.path.endswith(suffixes):
            out[entry.path] = entry.size
    return out


def download_one(repo: str, rev: str | None, dst_root: str, rel_path: str, expected_size: int) -> int:
    dst = os.path.join(dst_root, rel_path)
    if os.path.exists(dst) and os.path.getsize(dst) == expected_size:
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local_file = hf_hub_download(repo, rel_path, repo_type="dataset", revision=rev, local_dir=tmp)
        part = dst + ".part"
        shutil.copyfile(local_file, part)
        os.replace(part, dst)
    return expected_size


def filter_smoke(files: dict[str, int], allowed_prefixes: set[str]) -> dict[str, int]:
    return {p: s for p, s in files.items() if any(p.startswith(pref) for pref in allowed_prefixes)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="Root directory for cached shards")
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    data_dir = os.path.expanduser(args.data_dir)
    api = HfApi()
    qa_files = list_repo_files(api, QA_REPO, QA_REV, (".npy", ".parquet"))
    neg_files = list_repo_files(api, NEG_REPO, None, (".npy", ".parquet", "metadata.json"))

    if args.mode == "smoke":
        qa_prefixes = SMOKE_TRAIN_CHUNKS | VAL_GEN_CHUNKS | VAL_HN_CHUNKS
        qa_files = filter_smoke(qa_files, qa_prefixes)
        neg_files = filter_smoke(neg_files, VAL_HN_CHUNKS)

    qa_gb = sum(qa_files.values()) / 1e9
    neg_gb = sum(neg_files.values()) / 1e9
    print(f"[{args.mode}] QA: {len(qa_files)} files ({qa_gb:.2f} GB) | NEG: {len(neg_files)} files ({neg_gb:.2f} GB)", flush=True)

    jobs = [(QA_REPO, QA_REV, os.path.join(data_dir, "qa"), p, s) for p, s in sorted(qa_files.items())]
    jobs += [(NEG_REPO, None, os.path.join(data_dir, "neg"), p, s) for p, s in sorted(neg_files.items())]

    t0 = time.time()
    downloaded = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, *j): j[3] for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                downloaded += fut.result()
            except Exception as exc:
                failed += 1
                print(f"FAILED {futs[fut]}: {exc}", flush=True)
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} files checked, {downloaded/1e9:.2f} GB downloaded in {(time.time()-t0)/60:.1f} min", flush=True)

    if failed:
        raise SystemExit(f"{failed} file downloads failed")
    print("Download complete.", flush=True)


if __name__ == "__main__":
    main()
