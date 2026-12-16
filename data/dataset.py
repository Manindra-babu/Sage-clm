"""Sharded .npy / .parquet data loader with deterministic splits and doc_id hashing."""
import glob
import os
import queue
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq

HOLD_GEN = {("shard_05", 83), ("shard_05", 84)}
HOLD_HN = {("shard_00", 28), ("shard_00", 29)}


def discover_chunks(data_dir: str) -> list[tuple[str, int]]:
    data_dir = os.path.expanduser(data_dir)
    out = []
    for p in sorted(glob.glob(os.path.join(data_dir, "qa", "shard_*", "chunk_*_q.npy"))):
        shard = os.path.basename(os.path.dirname(p))
        chunk_idx = int(os.path.basename(p).split("_")[1])
        out.append((shard, chunk_idx))
    return out


def chunk_stem(data_dir: str, chunk: tuple[str, int], kind: str = "qa") -> str:
    return os.path.join(os.path.expanduser(data_dir), kind, chunk[0], f"chunk_{chunk[1]:04d}")


def read_chunk(data_dir: str, chunk: tuple[str, int], with_negs: bool = False) -> dict[str, np.ndarray]:
    s = chunk_stem(data_dir, chunk, "qa")
    d = {
        "q": np.load(s + "_q.npy"),
        "a": np.load(s + "_a.npy"),
    }
    ids = pq.read_table(s + "_meta.parquet", columns=["doc_id"]).column("doc_id").to_pylist()
    d["doc"] = np.fromiter((zlib.crc32(x.encode()) for x in ids), dtype=np.int64, count=len(ids))
    if with_negs:
        ns = chunk_stem(data_dir, chunk, "neg")
        d["n"] = np.load(ns + "_n.npy")
        d["c"] = np.load(ns + "_ncnt.npy")
    return d


def load_validation_sets(data_dir: str, available_chunks: list[tuple[str, int]] | None = None):
    avail = set(available_chunks if available_chunks is not None else discover_chunks(data_dir))
    gen_chunks = sorted(c for c in HOLD_GEN if c in avail)
    hn_chunks = sorted(c for c in HOLD_HN if c in avail)

    gen = None
    if gen_chunks:
        parts = [read_chunk(data_dir, c, with_negs=False) for c in gen_chunks]
        gen = {k: np.concatenate([p[k] for p in parts]) for k in ("q", "a", "doc")}

    hn = None
    if hn_chunks:
        parts = [read_chunk(data_dir, c, with_negs=True) for c in hn_chunks]
        hn = {k: np.concatenate([p[k] for p in parts]) for k in ("q", "a", "doc", "n", "c")}

    return gen, hn


def iter_pooled_batches(
    data_dir: str,
    order: list[tuple[str, int]],
    pool_chunks: int,
    batch_size: int,
    with_negs: bool,
    seed: int,
    stop: threading.Event,
    repeats: int = 1,
):
    """Stream shuffled batches from pooled chunks using background reader + dealer threads."""
    pools: queue.Queue = queue.Queue(maxsize=1)
    out_q: queue.Queue = queue.Queue(maxsize=8)

    def put(where: queue.Queue, item):
        while not stop.is_set():
            try:
                where.put(item, timeout=1)
                return
            except queue.Full:
                pass

    def reader():
        with ThreadPoolExecutor(max_workers=min(pool_chunks, 16)) as ex:
            for i in range(0, len(order), pool_chunks):
                if stop.is_set():
                    return
                parts = list(ex.map(lambda c: read_chunk(data_dir, c, with_negs), order[i : i + pool_chunks]))
                data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                del parts
                put(pools, data)
        put(pools, None)

    def dealer():
        rng = np.random.default_rng(seed)
        while not stop.is_set():
            try:
                data = pools.get(timeout=1)
            except queue.Empty:
                continue
            if data is None:
                break
            n_rows = len(data["q"])
            eff_batch = min(batch_size, n_rows)
            for _ in range(repeats):
                idx = rng.permutation(n_rows)
                for j in range(0, len(idx) - eff_batch + 1, eff_batch):
                    if stop.is_set():
                        return
                    sel = np.sort(idx[j : j + eff_batch])
                    put(out_q, {k: v[sel] for k, v in data.items()})
        put(out_q, None)

    threading.Thread(target=reader, daemon=True).start()
    threading.Thread(target=dealer, daemon=True).start()

    while not stop.is_set():
        try:
            item = out_q.get(timeout=5)
        except queue.Empty:
            continue
        if item is None:
            return
        yield item
