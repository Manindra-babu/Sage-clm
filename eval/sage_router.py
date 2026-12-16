"""System-1 + System-2 confidence-gated decision router for Sage."""
import os
import time
from typing import Callable

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from model.sage import SageModel

QWEN_ID = "Qwen/Qwen3-8B"
QWEN_REV = "b968826d9c46dd6066d109eabc6255188de91218"


class SageRouter:
    """Fast System-1 decision scorer with optional System-2 escalation when confidence < threshold."""

    def __init__(
        self,
        ckpt_path: str = "~/sage_runs/post/best.pt",
        lora_dir: str | None = None,
        confidence_threshold: float = 0.75,
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.threshold = confidence_threshold

        ck = torch.load(os.path.expanduser(ckpt_path), map_location="cpu", weights_only=False)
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

        self.tok = AutoTokenizer.from_pretrained(QWEN_ID, revision=QWEN_REV)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        base = AutoModel.from_pretrained(
            QWEN_ID, revision=QWEN_REV, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=str(self.device)
        )
        if lora_dir and os.path.exists(os.path.expanduser(lora_dir)):
            from peft import PeftModel
            base = PeftModel.from_pretrained(base, os.path.expanduser(lora_dir))
        self.qwen = base
        self.qwen.eval()

    @torch.inference_mode()
    def _encode_ids(self, id_lists: list[list[int]]) -> torch.Tensor:
        ml = max(len(s) for s in id_lists)
        inp = torch.full((len(id_lists), ml), self.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((len(id_lists), ml), dtype=torch.long, device=self.device)
        for r, s in enumerate(id_lists):
            inp[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            mask[r, : len(s)] = 1
        h = self.qwen(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
        last = mask.sum(dim=1) - 1
        vec = h[torch.arange(len(id_lists), device=self.device), last].float()
        return F.normalize(vec, dim=-1)

    def embed_state(self, state_text: str) -> torch.Tensor:
        ids = self.tok.apply_chat_template(
            [{"role": "user", "content": state_text}], tokenize=True, add_generation_prompt=False
        )
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return self._encode_ids([list(ids)[-1024:]])

    def embed_options(self, options: list[str]) -> torch.Tensor:
        id_lists = [self.tok(o, add_special_tokens=False)["input_ids"][:256] or [220] for o in options]
        return self._encode_ids(id_lists)

    @torch.inference_mode()
    def decide(
        self,
        state_text: str,
        options: list[str],
        system2_fn: Callable[[str, list[str]], str] | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        q_emb = self.embed_state(state_text)
        a_emb = self.embed_options(options).unsqueeze(0)
        probs = self.sage.score_options(q_emb, a_emb)[0].tolist()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        conf = probs[best_idx]
        escalated = conf < self.threshold
        chosen = system2_fn(state_text, options) if (escalated and system2_fn is not None) else options[best_idx]
        return {
            "choice": chosen,
            "system1_choice": options[best_idx],
            "confidence": round(conf, 4),
            "escalated_to_system2": escalated,
            "latency_ms": round(dt_ms, 2),
            "probs": {o: round(p, 4) for o, p in sorted(zip(options, probs), key=lambda x: -x[1])},
        }


if __name__ == "__main__":
    router = SageRouter(
        ckpt_path="~/sage_runs/tool_router_lora/best.pt",
        lora_dir="~/sage_runs/tool_router_lora/lora_adapter",
        confidence_threshold=0.75,
    )
    demos = [
        (
            "Check the live video stream from the front door camera at 1080p.",
            [
                "get_camera_live_feed: Retrieves the live feed from a security camera (params: camera_id, stream_quality)",
                "send_email: Sends an email to a recipient (params: to, subject, body)",
                "get_stock_price: Get the current stock price of a company (params: company)",
                "delete_user_account: Permanently deletes a user account (params: user_id)",
            ],
        ),
        (
            "What is the current share price of NVIDIA?",
            [
                "get_camera_live_feed: Retrieves the live feed from a security camera (params: camera_id, stream_quality)",
                "get_stock_price: Get the current stock price of a company (params: company)",
                "book_flight: Book a flight ticket (params: origin, destination, date)",
            ],
        ),
    ]
    for q, opts in demos:
        res = router.decide(q, opts)
        print(f"\nQuery: {q}")
        print(f"Decision: {res['choice']} | conf={res['confidence']*100:.1f}% | escalated={res['escalated_to_system2']} | {res['latency_ms']} ms")
