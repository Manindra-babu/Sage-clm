"""Build (state, action) pairs from neulab/adp-v2 for Sage post-training."""
import argparse
import json
import os
import random
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi

REPO = "neulab/adp-v2"
VISION = {"android_in_the_wild", "androidcontrol", "omniact", "screenagent", "llava_plus"}
QUOTA, PER_TRAJ, MAX_CHARS = 30000, 6, 24000


def obs_text(obs) -> str:
    if not isinstance(obs, dict):
        return ""
    parts = []
    for r in obs.get("results") or []:
        c = r.get("content") or ((r.get("extra") or {}).get("web") or {}).get("axtree")
        if c:
            parts.append(c if isinstance(c, str) else json.dumps(c))
    return "\n".join(parts)


def action_text(step) -> str:
    parts = [step["message"]] if isinstance(step.get("message"), str) and step["message"].strip() else []
    for t in step.get("tool_calls") or []:
        parts.append(f"{t.get('function_name')}({json.dumps(t.get('arguments'), ensure_ascii=False)})")
    return "\n".join(parts).strip()


def pairs_from(rec, rng: random.Random):
    hist, out = [], []
    steps = rec.get("steps") or []
    acting = [s for s in steps if s.get("source") == "agent" and action_text(s)]
    if len(acting) < 2:
        return []
    for i, s in enumerate(steps):
        src, msg = s.get("source"), s.get("message")
        if src in ("system", "user"):
            if isinstance(msg, str) and msg:
                hist.append({"role": src, "content": msg[:MAX_CHARS]})
        elif src == "agent":
            a = action_text(s)
            if a:
                if hist:
                    out.append((list(hist), a[:MAX_CHARS], i))
                hist.append({"role": "assistant", "content": a[:MAX_CHARS]})
            o = obs_text(s.get("observation"))
            if o:
                hist.append({"role": "user", "content": o[:MAX_CHARS]})
    rng.shuffle(out)
    return out[:PER_TRAJ]


def build_config(config: str, out_dir: str) -> tuple[str, int]:
    dst = os.path.join(out_dir, f"{config}.parquet")
    if os.path.exists(dst):
        return config, pq.read_metadata(dst).num_rows

    rng = random.Random(zlib.crc32(config.encode()))
    files = sorted(
        x.path
        for x in HfApi().list_repo_tree(REPO, f"{config}/raw", repo_type="dataset")
        if x.path.endswith(".jsonl") and "full_std" in x.path
    )
    rows, recs = [], 0
    for f in files:
        if len(rows) >= QUOTA:
            break
        for attempt in range(3):
            rows_before = len(rows)
            try:
                r = requests.get(f"https://huggingface.co/datasets/{REPO}/resolve/main/{f}", stream=True, timeout=120)
                r.raise_for_status()
                for line in r.iter_lines():
                    if len(rows) >= QUOTA:
                        break
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    recs += 1
                    tid = str(rec.get("trajectory_id") or rec.get("session_id") or recs)
                    split = "val" if zlib.crc32(tid.encode()) % 100 < 3 else "train"
                    for state, action, step in pairs_from(rec, rng):
                        rows.append(
                            {
                                "config": config,
                                "traj": tid,
                                "step": step,
                                "split": split,
                                "state": json.dumps(state, ensure_ascii=False),
                                "action": action,
                            }
                        )
                r.close()
                break
            except Exception:
                rows = rows[:rows_before]
                if attempt == 2:
                    raise

    if rows:
        os.makedirs(out_dir, exist_ok=True)
        part = dst + ".part"
        pq.write_table(pa.Table.from_pylist(rows), part, compression="zstd")
        os.replace(part, dst)
    print(f"{config}: {recs} recs -> {len(rows)} pairs", flush=True)
    return config, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    out_dir = os.path.join(os.path.expanduser(args.data_dir), "agent", "pairs")
    configs = [
        x.path
        for x in HfApi().list_repo_tree(REPO, repo_type="dataset")
        if not x.path.startswith(".") and "." not in x.path and x.path not in VISION
    ]
    print(f"Building agent pairs for {len(configs)} configs...", flush=True)
    total = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_config, c, out_dir): c for c in configs}
        for fut in as_completed(futs):
            try:
                _, n = fut.result()
                total += n
            except Exception as exc:
                print(f"FAILED {futs[fut]}: {exc}", flush=True)
    print(f"DONE agent pairs: {total}", flush=True)


if __name__ == "__main__":
    main()
