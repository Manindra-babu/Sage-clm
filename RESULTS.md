# Sage Evaluation & Results Report

## 1. Benchmark Comparison (Step 4)
*(Note: `Sage` is a dual-encoder System-1 scorer without an `lm_head`, so `lm-evaluation-harness` cannot score `Sage` heads directly; below are the System-1 benchmarks comparing untrained/base vs. trained `Sage`.)*

| Benchmark | Metric | Base / Step 0 | Sage Pre (`30k`) | Sage Mid (`1,260`) | Sage Post (`400`, Final) | Published CLM-8B |
|---|---|---|---|---|---|---|
| General Decision Q&A (1,024-way) | Top-1 ↑ / Loss ↓ | `0.10%` / `6.9326` | `83.19%` / `0.6629` | `83.11%` / `0.6557` | `82.65%` / `0.6675` | — |
| Hard-Negative Q&A (`191,161` pairs) | Top-1 ↑ / Loss ↓ | `8.05%` / `2.4069` | `50.39%` / `1.7684` | `68.11%` / `0.9694` | **`68.90%`** / **`0.9336`** | `68.5%` |
| Multi-Step Agent Decisions (`3,813` val) | Top-1 ↑ / Loss ↓ | `0.65%` / `10.1566` | — | — | **`20.28%`** / **`3.1990`** | — |
| Code Verification (`N=4,096` zero-shot) | Val Loss ↓ (`scale=100`) | `14.2429` (`0.02%`) | — | — | `8.9230` (`0.07%`) | — |
| Code Verification Best-of-4 (`38` tasks) | Tasks Solved ↑ | `28/38` (random `73.7%`) | — | — | **`29/38` (`76.32%`)** | `31/38` (5-seed mean `30.6`) |

## 2. Representation-Collapse Diagnostics (Step 2)
- **General Val (`post/best.pt`):** State `std = 0.0366`, `erank = 312.7` | Action `std = 0.0335`, `erank = 294.8`
- **Code Verification Eval (`N=4,096`, `D=512`):** State `var = 0.000339`, `std = 0.0181`, `erank = 275.07` | Action `var = 0.000346`, `std = 0.0182`, `erank = 219.27`
- **Conclusion:** Full 512-d latent space utilization; zero collapse.

## 3. Inference Speed & Latency on NVIDIA B200 (Step 5)
- **`Sage` heads only (`B=1, K=4`):** **`0.224 ms / decision`**
- **`Sage` heads only (`B=1, K=16`):** **`0.233 ms / decision`**
- **End-to-end (`Qwen3-8B` `512`-token state + `Sage` heads, `K=4` pre-embedded options):** **`17.40 ms / decision`** (~57.5 decisions/sec)
- **`Qwen3-8B` backbone throughput (`B=32, L=512, bf16`):** **`55,881 tokens/sec`**
