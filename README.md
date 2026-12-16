# Sage — System-1 Decision & Action-Routing API

[![Request API Access](https://img.shields.io/badge/Request_API_Access-0ea5e9?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Manindra-babu/Sage-clm/issues/new?template=request_api_access.yml)
![Parameters](https://img.shields.io/badge/Parameters-8B-10b981?style=for-the-badge)
![Tool Routing](https://img.shields.io/badge/Tool_Routing-99.22%25-38bdf8?style=for-the-badge)
![Agent Decisions](https://img.shields.io/badge/Multi--Step_Decisions-95.36%25-6366f1?style=for-the-badge)

**Sage** is an **8B-parameter System-1 decision-making model** designed to pick the right action, tool, or next step from a set of candidate options in a single fast forward pass.

Instead of generating slow token-by-token text, Sage scores every candidate action simultaneously with calibrated confidence and optional System-2 escalation (`SageRouter`).

---

## Get Your Access & Use It in Your Project

### 1. Request an API Token

> [!TIP]
> **Want to use Sage in your app or agent?** Click the button below to submit your use case — once approved, your personal API token (`sage_sk_...`) and endpoint URL will be sent to your email.
>
> [![Request API Access](https://img.shields.io/badge/🚀_Request_API_Access-10b981?style=for-the-badge)](https://github.com/Manindra-babu/Sage-clm/issues/new?template=request_api_access.yml)

1. Click **Request API Access** above and fill in your **name**, **contact email**, and **project use case**.
2. Once approved, you will receive your personal API token (`sage_sk_...`) and active endpoint URL by email.

### 2. Set Up Your Token in Your Project

Once you receive your **API URL** and **API Token** (`sage_sk_...`) by email, store them in your project's `.env` file (never hardcode your token in public code):

```env
SAGE_API_URL=https://your-endpoint/v1/decide
SAGE_API_TOKEN=sage_sk_your_token_here
```

Or export them in your terminal:

```bash
# Linux / macOS
export SAGE_API_URL="https://your-endpoint/v1/decide"
export SAGE_API_TOKEN="sage_sk_your_token_here"
```
```powershell
# Windows PowerShell
$env:SAGE_API_URL="https://your-endpoint/v1/decide"
$env:SAGE_API_TOKEN="sage_sk_your_token_here"
```

### 3. Call Sage from Python
```python
import os
import requests

API_URL = os.environ["SAGE_API_URL"]
API_TOKEN = os.environ["SAGE_API_TOKEN"]

response = requests.post(
    API_URL,
    headers={"Authorization": f"Bearer {API_TOKEN}"},
    json={
        "state_text": "Check the live video stream from the front door camera at 1080p.",
        "options": [
            "get_camera_live_feed: Retrieves the live feed from a security camera",
            "send_email: Sends an email to a recipient",
            "get_stock_price: Get the current stock price of a company",
        ],
    },
    timeout=30,
)

data = response.json()
print("Decision:", data["choice"])
print("Confidence:", f"{data['confidence'] * 100:.1f}%")
```

### 4. Call Sage from JavaScript / Node.js
```javascript
const res = await fetch(process.env.SAGE_API_URL, {
  method: "POST",
  headers: {
    "Authorization": `Bearer ${process.env.SAGE_API_TOKEN}`,
    "Content-Type": "application/json",
  },
  body: JSON.stringify({
    state_text: "Restart the crashing payment-service pods in production.",
    options: [
      "k8s_rollout_restart: Restart a Kubernetes deployment",
      "run_sql_query: Execute a read-only SQL query",
      "send_email: Send an email notification",
    ],
  }),
});
const data = await res.json();
console.log(data.choice, data.confidence);
```

### 5. Call Sage via `curl`
```bash
curl -X POST "$SAGE_API_URL" \
  -H "Authorization: Bearer $SAGE_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "state_text": "Restart the crashing payment-service pods in production.",
    "options": [
      "k8s_rollout_restart: Restart a Kubernetes deployment",
      "run_sql_query: Execute a read-only SQL query",
      "send_email: Send an email notification"
    ]
  }'
```

### Example Response
```json
{
  "choice": "k8s_rollout_restart: Restart a Kubernetes deployment",
  "confidence": 0.9921,
  "escalated_to_system2": false,
  "latency_ms": 142.5,
  "probs": {
    "k8s_rollout_restart: Restart a Kubernetes deployment": 0.9921,
    "run_sql_query: Execute a read-only SQL query": 0.0064,
    "send_email: Send an email notification": 0.0015
  }
}
```

---

## Verified Performance

| Task | Accuracy (Top-1) | Eval Scope |
| :--- | :---: | :--- |
| **Tool & API Selection (`K=2..10`)** | **`99.22%`** | `n = 514` held-out queries |
| **Multi-Step Agent Decisions (`K=16` unique)** | **`95.36%`** (`100.0%` Top-5, `0.9758` MRR) | `n = 496` across 16 environments |
| **General Decision Retrieval** | **`82.65%`** | Held-out validation |
| **Code Patch Verification** | **`76.32%`** | Held-out tasks |

---

## Architecture & Parameters

- **Backbone:** 8B-parameter transformer encoder (`~7.57B` active encoder parameters, 4096-d last-token L2-normalized embeddings)
- **Projection Heads (`StateHead` + `ActionHead`):** `4096 → 1536 (GELU) → 1536 (LayerNorm + GELU) → 512` (`~18.9M` parameters)
- **Domain LoRA Adapters:** `15.34M` trainable params (Tool Routing) / `43.65M` trainable params (Multi-Step Trajectories)
- **Confidence-Gated Routing (`eval/sage_router.py`):** Returns System-1 decisions directly when `confidence >= 0.75`, or flags `escalated_to_system2: true` for fallback reasoning.

---

## Repository Structure

```text
├── .github/ISSUE_TEMPLATE/   # "Request API Access" GitHub form
├── api/                      # Token-gated FastAPI server (app.py & modal_app.py)
├── eval/                     # SageRouter & evaluation utilities
├── losses/                   # Symmetric InfoNCE contrastive loss
├── model/                    # SageModel, StateHead, ActionHead, backbone wrapper
├── notebooks/                # Google Colab T4 API & token-approval notebook
├── tests/                    # Unit tests
├── train/                    # Training loop
├── web/                      # Local Decision Tester & Dino demo UI
└── requirements.txt
```
