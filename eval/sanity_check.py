"""Live System-1 sanity check: loads ~/sage_runs/post/best.pt + frozen Qwen3-8B and scores sample decisions."""
import argparse
import time

import torch

from model.backbone import FrozenQwenBackbone
from model.sage import SageModel


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/jupyter-24b11ai060@adityau-96e2d/sage_runs/post/best.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    m_cfg = ck["cfg"]["model"]

    sage = SageModel(
        hidden_size=m_cfg["hidden_size"],
        width=m_cfg["width"],
        projection_dim=m_cfg["projection_dim"],
        init_temp=m_cfg["init_temp"],
        max_scale=m_cfg["max_scale"],
    ).to(device)
    sage.state_head.load_state_dict(ck["state_head"])
    sage.action_head.load_state_dict(ck["action_head"])
    sage.logit_scale.data.copy_(torch.as_tensor(ck["logit_scale"]).float().to(device))
    sage.eval()

    backbone = FrozenQwenBackbone("Qwen/Qwen3-8B", dtype=torch.bfloat16).to(device)
    tok = backbone.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def embed(texts):
        enc = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        return backbone(enc["input_ids"], enc["attention_mask"])

    cases = [
        (
            "Customer: I was charged twice on my credit card this month and need a refund.",
            ["Route to billing support", "Route to hardware repair", "Route to password reset"],
        ),
        (
            "The unit test failed with ModuleNotFoundError: No module named 'yaml'. What should the agent do next?",
            ["Install PyYAML in the environment", "Delete the test suite", "Restart the monitor"],
        ),
    ]

    for state_txt, options in cases:
        t0 = time.time()
        q_emb = embed([state_txt])
        a_emb = embed(options).unsqueeze(0)
        probs = sage.score_options(q_emb, a_emb)[0].tolist()
        dt_ms = (time.time() - t0) * 1000.0
        print(f"\nSituation: {state_txt}")
        print(f"Latency: {dt_ms:.1f} ms")
        for opt, p in sorted(zip(options, probs), key=lambda x: -x[1]):
            print(f"  {p*100:5.1f}%  {opt}")


if __name__ == "__main__":
    main()
