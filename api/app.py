"""Token-gated FastAPI server for Sage System-1 decisions."""
import os
import time
from collections import defaultdict, deque
from typing import Callable

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

RATE_LIMIT_PER_MIN = int(os.environ.get("SAGE_RATE_LIMIT", "30"))
_WINDOW: dict[str, deque[float]] = defaultdict(deque)


def _load_keys() -> dict[str, str]:
    raw = os.environ.get("SAGE_API_KEYS", "")
    keys: dict[str, str] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" in entry:
            k, label = entry.split(":", 1)
            keys[k.strip()] = label.strip()
        else:
            keys[entry] = "user"
    return keys


def verify_token(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer API token")
    token = authorization.split(" ", 1)[1].strip()
    allowed = _load_keys()
    if token not in allowed:
        raise HTTPException(status_code=401, detail="Invalid API token")

    now = time.time()
    q = _WINDOW[token]
    while q and now - q[0] > 60.0:
        q.popleft()
    if len(q) >= RATE_LIMIT_PER_MIN:
        raise HTTPException(status_code=429, detail="Rate limit exceeded (try again in a minute)")
    q.append(now)
    return allowed[token]


class DecideRequest(BaseModel):
    state_text: str = Field(..., min_length=1, max_length=8000)
    options: list[str] = Field(..., min_length=2, max_length=32)


def create_app(decide_fn: Callable[[str, list[str]], dict]) -> FastAPI:
    app = FastAPI(title="Sage Decision API", version="1.0.0")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/decide")
    def decide(req: DecideRequest, _caller: str = Depends(verify_token)):
        return decide_fn(req.state_text, req.options)

    return app
