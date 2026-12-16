# Model Card: Sage (System-1 Contrastive Language Model)

## Model Details
- **Model Name:** Sage
- **Model Type:** System-1 Dual-Encoder Contrastive Decision Model (CLM-8B rebuild)
- **Backbone:** 8B-parameter transformer backbone (8.19B full / ~7.57B encoder, **frozen**, `lm_head` skipped, last-token pooling → 4096-d L2-normalized)
- **Trainable Parameters:** ~18.9M (`StateHead` 9.44M + `ActionHead` 9.44M + scalar `logit_scale`)
  - Head architecture: `Linear(4096, 1536) -> GELU -> Linear(1536, 1536) -> LayerNorm(1536) -> GELU -> Linear(1536, 512)` + L2 normalization
- **Precision:** `fp32` heads over `bf16`/`fp16` frozen 8B backbone embeddings
- **Hardware:** 1× NVIDIA DGX B200 (183 GB VRAM)
- **Checkpoint:** `checkpoints/post/best.pt` (`73 MB`)

## Intended Use
- **Primary use:** Fast, single-pass decision scoring and option ranking given a situation (state) and a finite set of candidate options (actions).
- **Out-of-scope:** Free-form autoregressive text generation (`Sage` has no `lm_head` and cannot generate open-ended prose). Domain-specific option sets (e.g., narrow CLI commands or support queues) benefit from a brief task-specific fine-tune.

## Training Data & Procedure
1. **Pre-training (30,000 steps, batch 16,384, lr `0.00653`):** Large-scale general state-action Q&A pairs (same-document masking, symmetric InfoNCE).
2. **Mid-training (1,260 steps, batch 16,384, lr `0.001`):** Hard-negative state-action pairs (up to 10 hard negatives per pair).
3. **Post-training (400 steps, batch 16,384, lr `0.0003`, frozen `logit_scale`):** 60% multi-step agent trajectories + 40% hard-negative replay.

## Evaluation Summary
- **General Retrieval Val (in-batch 1,024):** `82.65%` top-1 (`gen_loss = 0.6675`)
- **Hard-Negative Retrieval Val (191,161 pairs):** **`68.90%`** top-1 (`hn_loss = 0.9336`, vs. `8.05%` untrained)
- **Multi-Step Agent Val (in-batch 1,024):** `20.28%` top-1 (`agent_loss = 3.1990`, up from `0.65%` pre-post-training)
- **Code Patch Verification Best-of-4 (38 held-out tasks):** **`29 / 38` (`76.32%`)** (random: `28/38`, oracle: `34/38`)
- **Representation Collapse:** None (`erank = 312.7 / 294.8` on general val; `275.1 / 219.3` on code verification)
- **Latency (B200):** `0.224 ms` (heads only, `K=4`), **`17.40 ms`** end-to-end (`512`-token state + 8B backbone + `Sage` heads)
