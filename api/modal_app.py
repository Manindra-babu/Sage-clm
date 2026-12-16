"""Serverless 24/7 GPU deployment for Sage on Modal (scales to $0 when idle)."""
import os
import time
import modal

APP_NAME = "sage-decision-api"
WEIGHTS_URL = "https://github.com/Manindra-babu/Sage-clm/releases/download/v1.0-weights/tool_router_lora.zip"
BACKBONE_ID = "Qwen/Qwen3-8B"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("wget", "unzip")
    .pip_install(
        "torch",
        "transformers",
        "peft",
        "bitsandbytes",
        "accelerate",
        "fastapi",
        "pydantic",
        "uvicorn",
    )
    .run_commands(
        f"mkdir -p /opt/sage && wget -q {WEIGHTS_URL} -O /tmp/weights.zip && unzip -qo /tmp/weights.zip -d /opt/sage"
    )
    .add_local_dir("model", remote_path="/opt/sage/model")
    .add_local_dir("api", remote_path="/opt/sage/api")
)

app = modal.App(APP_NAME, image=image)


@app.cls(
    gpu="T4",
    scaledown_window=120,
    secrets=[modal.Secret.from_name("sage-api-keys")],
)
class SageService:
    @modal.enter()
    def load(self):
        import sys
        import torch
        from peft import PeftModel
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

        sys.path.insert(0, "/opt/sage")
        from model.sage import SageModel

        self.device = torch.device("cuda")
        ck = torch.load("/opt/sage/checkpoints/tool_router_lora/best.pt", map_location="cpu", weights_only=False)
        m_cfg = ck["cfg"]["model"]
        self.sage = SageModel(
            hidden_size=m_cfg["hidden_size"],
            width=m_cfg["width"],
            projection_dim=m_cfg["projection_dim"],
            init_temp=m_cfg["init_temp"],
            max_scale=m_cfg["max_scale"],
        ).to(self.device)
        self.sage.state_head.load_state_dict(ck["state_head"])
        self.sage.action_head.load_state_dict(ck["action_head"])
        self.sage.logit_scale.data.copy_(torch.as_tensor(ck["logit_scale"]).float().to(self.device))
        self.sage.eval()

        self.tok = AutoTokenizer.from_pretrained(BACKBONE_ID)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        base = AutoModel.from_pretrained(BACKBONE_ID, quantization_config=bnb, device_map="auto")
        self.qwen = PeftModel.from_pretrained(base, "/opt/sage/checkpoints/tool_router_lora/lora_adapter")
        self.qwen.eval()

    def _encode_ids(self, id_lists: list[list[int]]):
        import torch
        import torch.nn.functional as F

        ml = max(len(s) for s in id_lists)
        inp = torch.full((len(id_lists), ml), self.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((len(id_lists), ml), dtype=torch.long, device=self.device)
        for r, s in enumerate(id_lists):
            inp[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            mask[r, : len(s)] = 1
        h = self.qwen(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
        last = mask.sum(dim=1) - 1
        return F.normalize(h[torch.arange(len(id_lists), device=self.device), last].float(), dim=-1)

    def decide(self, state_text: str, options: list[str], threshold: float = 0.75) -> dict:
        import torch

        with torch.inference_mode():
            t0 = time.perf_counter()
            s_ids = self.tok.apply_chat_template(
                [{"role": "user", "content": state_text}], tokenize=True, add_generation_prompt=False
            )
            if hasattr(s_ids, "keys"):
                s_ids = s_ids["input_ids"]
            q_emb = self._encode_ids([list(s_ids)[-1024:]])
            a_emb = self._encode_ids([self.tok(o, add_special_tokens=False)["input_ids"][:256] or [220] for o in options]).unsqueeze(0)
            probs = self.sage.score_options(q_emb, a_emb)[0].tolist()
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            conf = probs[best_idx]
            return {
                "choice": options[best_idx],
                "confidence": round(conf, 4),
                "escalated_to_system2": conf < threshold,
                "latency_ms": dt_ms,
                "probs": {o: round(p, 4) for o, p in sorted(zip(options, probs), key=lambda x: -x[1])},
            }

    @modal.asgi_app()
    def fastapi_app(self):
        import sys
        sys.path.insert(0, "/opt/sage")
        from api.app import create_app

        return create_app(self.decide)
