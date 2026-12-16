"""Run commands on the remote DGX B200 via JupyterHub API (with optional tmux)."""
import argparse
import base64
import json
import os
import uuid
import requests
import websocket

BASE = os.environ.get("JUPYTER_BASE", "http://10.10.50.250/user/24b11ai060@adityauniversity.in")
TOK = os.environ.get("JUPYTER_TOKEN", "")
HDR = {"Authorization": f"token {TOK}"}
REMOTE_DIR = "/home/jupyter-24b11ai060@adityau-96e2d/Sage"
DGX_ENV_BIN = "/home/jupyter-24b11ai060@adityau-96e2d/.conda/envs/dgx_env/bin"


def ensure_server():
    r = requests.get(f"{BASE}/api/status", headers=HDR, allow_redirects=False, timeout=10)
    if r.status_code == 200:
        return
    hub = BASE.split("/user/")[0]
    requests.post(f"{hub}/hub/api/users/24b11ai060@adityauniversity.in/server", headers=HDR, timeout=60)


def run_code(py_code: str, timeout: int = 120):
    ensure_server()
    k = requests.post(f"{BASE}/api/kernels", headers=HDR, json={"name": "python3"}, timeout=15).json()
    kid = k["id"]
    ws_base = BASE.replace("http://", "ws://").replace("https://", "wss://")
    origin = "/".join(BASE.split("/")[:3])
    try:
        ws = websocket.create_connection(
            f"{ws_base}/api/kernels/{kid}/channels",
            header=[f"Authorization: token {TOK}"],
            origin=origin,
            timeout=timeout,
        )
        msg_id = str(uuid.uuid4())
        req = {
            "header": {"msg_id": msg_id, "username": "agent", "session": str(uuid.uuid4()), "msg_type": "execute_request", "version": "5.3"},
            "parent_header": {},
            "metadata": {},
            "content": {"code": py_code, "silent": False, "store_history": False, "user_expressions": {}, "allow_stdin": False},
            "channel": "shell",
        }
        ws.send(json.dumps(req))
        while True:
            m = json.loads(ws.recv())
            if m.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            mt = m.get("msg_type")
            if mt == "stream":
                print(m["content"]["text"], end="", flush=True)
            elif mt == "error":
                print("\n".join(m["content"]["traceback"]), flush=True)
            elif mt == "status" and m["content"].get("execution_state") == "idle":
                break
        ws.close()
    finally:
        requests.delete(f"{BASE}/api/kernels/{kid}", headers=HDR, timeout=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", help="Bash command to run on DGX inside ~/Sage")
    ap.add_argument("--tmux", default="", help="Optional tmux session name to launch in background")
    ap.add_argument("--log", default="", help="Optional log file path (used with --tmux)")
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    full_cmd = f'export PATH="{DGX_ENV_BIN}:$PATH"; cd "{REMOTE_DIR}" && {args.cmd}'
    if args.tmux:
        log_part = f' > "{args.log}" 2>&1' if args.log else ""
        wrapped = f"tmux kill-session -t {args.tmux} 2>/dev/null || true; tmux new-session -d -s {args.tmux} 'bash -lc {json.dumps(full_cmd + log_part)}'"
    else:
        wrapped = full_cmd

    b64 = base64.b64encode(wrapped.encode("utf-8")).decode("ascii")
    py = (
        "import base64, subprocess\n"
        f"cmd = base64.b64decode('{b64}').decode('utf-8')\n"
        "p = subprocess.run(['bash', '-lc', cmd], text=True, capture_output=True)\n"
        "print(p.stdout, end='')\n"
        "if p.stderr: print(p.stderr, end='')\n"
        "if p.returncode != 0: raise SystemExit(p.returncode)\n"
    )
    run_code(py, timeout=args.timeout)


if __name__ == "__main__":
    main()
