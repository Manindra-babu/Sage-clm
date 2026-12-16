# Sage — System-1 Contrastive Decision Model

**Sage** is a fast **System-1 decision-making and action-routing model** built on an **8B-parameter transformer backbone** with dual contrastive projection heads (`state_head`, `action_head`), optional LoRA fine-tuning, and a confidence-gated System-2 escalation router (`SageRouter`).

Given a state (user query, tool context, or multi-turn agent trajectory) and a set of candidate actions, Sage scores every candidate in a single bi-encoder forward pass using symmetric InfoNCE contrastive alignment—delivering high-accuracy System-1 decisions without autoregressive token generation.

---

## Key Results

| Benchmark | Frozen 8B Backbone | Sage Heads Only | Sage + LoRA | Eval Set |
| :--- | :---: | :---: | :---: | :--- |
| **Tool / API Selection (`K=2..10`)** | `63.62%` | `92.02%` | **`99.22%`** | `n = 514` |
| **Multi-Step Agent Trajectories (`K=16` dup-masked)** | — | `42.34%` | **`95.36%`** (`100.0%` Top-5, `0.9758` MRR) | `n = 496` (16 envs) |
| **General Decision Retrieval** | — | **`82.65%`** | — | Held-out val |
| **Hard-Negative Decision Retrieval** | — | **`68.90%`** | — | Held-out val |
| **Code Patch Verification** | — | **`76.32%`** (`29/38`) | — | Held-out tasks |

---

## Architecture

- **Backbone:** 8B-parameter transformer encoder (`~7.57B` active encoder parameters without `lm_head`, 4096-d last-token L2-normalized embeddings; frozen during base pre/mid/post stages and adapted with PEFT LoRA for domain specialization)
- **State Head (`model/state_fn.py`):** `4096 → 1536 (GELU) → 1536 (LayerNorm + GELU) → 512` → L2-normalized (`9.44M` params)
- **Action Head (`model/action_fn.py`):** `4096 → 1536 (GELU) → 1536 (LayerNorm + GELU) → 512` → L2-normalized (`9.44M` params)
- **Parameter Summary:**
  - **Base Sage (Heads Only):** `~18.9M` trainable parameters (`StateHead` + `ActionHead` + `logit_scale`, `72.06 MB` checkpoint) over frozen `~7.57B` backbone
  - **Tool Routing LoRA:** `15.34M` (`15,335,424`) trainable LoRA parameters (`0.20%` of `7.58B` total) + `18.9M` heads
  - **Multi-Step Trajectory LoRA:** `43.65M` (`43,646,976`) trainable LoRA parameters (`0.57%` of `7.61B` total) + `18.9M` heads
- **Training Objective (`losses/contrastive.py`):** Bidirectional symmetric InfoNCE with same-`doc_id` masking, learned temperature (`scale <= 100`), hard negatives in mid-training, and replay in post-training
- **Confidence-Gated Routing (`eval/sage_router.py`):**
  - **System-1 Direct:** When `max(softmax_probs) >= confidence_threshold` (default `0.75`), Sage returns the top action immediately.
  - **System-2 Escalation:** When `confidence < threshold`, `SageRouter` flags `escalated_to_system2=True` and delegates to an optional `system2_fn(state_text, options)` callback.

---

## Repository Layout

```text
├── api/              # Token-gated FastAPI server & serverless Modal deployment
├── configs/          # YAML configs (sage_smoke, sage_pre, sage_mid, sage_post)
├── data/             # Dataset preparation and sharded batch loader
├── eval/             # Evaluation suite, collapse diagnostics, and SageRouter
├── losses/           # Symmetric InfoNCE contrastive loss with masking & hard negatives
├── model/            # SageModel, StateHead, ActionHead, and backbone wrapper
├── scripts/          # Remote DGX sync & tmux runner utilities
├── tests/            # Unit tests for shapes, gradients, masking, and collapse metrics
├── train/            # Distributed (DDP / torchrun) training loop with bf16 & TensorBoard
├── web/              # Interactive Decision Tester UI & "Sage Plays Dino" live demo
├── MODEL_CARD.md     # Model card & training details
└── RESULTS.md        # Detailed benchmark results
```

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Use `SageRouter` in Python

Place your trained weights in `checkpoints/` (not tracked in Git due to file size) and run:

```python
from eval.sage_router import SageRouter

# Multi-step agent trajectory router (95.36% Top-1)
router = SageRouter(
    ckpt_path="checkpoints/adp_lora/best.pt",
    lora_dir="checkpoints/adp_lora/lora_adapter",
    confidence_threshold=0.75,
)

# Or tool/function router (99.22% Top-1)
# router = SageRouter(
#     ckpt_path="checkpoints/tool_router_lora/best.pt",
#     lora_dir="checkpoints/tool_router_lora/lora_adapter",
#     confidence_threshold=0.75,
# )

result = router.decide(
    "Check the live video stream from the front door camera at 1080p.",
    [
        "get_camera_live_feed: Retrieves the live feed from a security camera (params: camera_id, stream_quality)",
        "send_email: Sends an email to a recipient (params: to, subject, body)",
        "get_stock_price: Get the current stock price of a company (params: company)",
    ],
)
print(result["choice"], result["confidence"], result["escalated_to_system2"])
```

### 3. Interactive Web Tester & "Sage Plays Dino" (`web/`)

Start the local web server (connects to a running `SageRouter` backend via `JUPYTER_TOKEN` in `.env` or environment variables):

```bash
python web/server.py
```

Then open:
- `http://localhost:8765` — **Sage Decision Tester** (custom situations, editable choices, live ranked probabilities)
- `http://localhost:8765/dino.html` — **Sage Plays Dino** (live System-1 `JUMP` / `DUCK` / `RUN` autopilot)

### 4. Request API Access (Token-Gated Endpoint)

Want to integrate **Sage** into your own application?

1. Open an access request here: **[Request API Access](https://github.com/Manindra-babu/Sage-clm/issues/new?template=request_api_access.yml)**
2. Once approved, you will receive an API token (`sage_sk_...`) and endpoint URL privately.
3. Call `POST /v1/decide` from your project:

```python
import requests

resp = requests.post(
    "https://<your-endpoint>/v1/decide",
    headers={"Authorization": "Bearer sage_sk_YOUR_TOKEN"},
    json={
        "state_text": "Check the live video stream from the front door camera at 1080p.",
        "options": [
            "get_camera_live_feed: Retrieves live security camera feed",
            "send_email: Sends an email",
            "get_stock_price: Get stock price",
        ],
    },
)
print(resp.json()["choice"], resp.json()["confidence"])
```

### 5. Run Tests

```bash
pytest
```

---

## Training Pipeline

1. **Pre-training (`configs/sage_pre.yaml`):** 30,000 steps on general state-action pairs (`gen_top1=83.19%`).
2. **Mid-training (`configs/sage_mid.yaml`):** 1,260 steps with hard-negative mining (`hn_top1=68.11%`).
3. **Post-training (`configs/sage_post.yaml`):** 400 steps on multi-step agent trajectories with replay (`gen_top1=82.65%`, `hn_top1=68.90%`).
4. **Domain LoRA Specialization:**
   - **Tool Routing LoRA:** `99.22%` Top-1 (`n=514`, `K=2..10`)
   - **Multi-Step Trajectory LoRA:** `95.36%` Top-1 (`n=496`, `K=16` dup-masked across 16 agent environments)
