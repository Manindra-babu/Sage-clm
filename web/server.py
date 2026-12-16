import json
import os
import threading
import time
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import requests
import websocket

JH_BASE = "http://10.10.50.250/user/24b11ai060@adityauniversity.in"
JH_TOKEN = os.environ.get("JUPYTER_TOKEN", "")
WEB_DIR = os.path.dirname(os.path.abspath(__file__))

_lock = threading.Lock()
_kernel_id = None


def _get_kernel():
    global _kernel_id
    s = requests.Session()
    s.headers.update({"Authorization": f"token {JH_TOKEN}"})
    if _kernel_id:
        r = s.get(f"{JH_BASE}/api/kernels/{_kernel_id}", timeout=10)
        if r.status_code == 200:
            return _kernel_id
    # Wake server if needed
    r0 = s.get(f"{JH_BASE}/api/status", timeout=15)
    if r0.status_code != 200:
        s.post("http://10.10.50.250/hub/api/users/24b11ai060@adityauniversity.in/server", timeout=30)
        for _ in range(20):
            if s.get(f"{JH_BASE}/api/status", timeout=10).status_code == 200:
                break
            time.sleep(1)
    r = s.post(f"{JH_BASE}/api/kernels", json={"name": "python3"}, timeout=15)
    r.raise_for_status()
    _kernel_id = r.json()["id"]
    return _kernel_id


def _run_dgx_py(code: str, timeout: int = 15) -> str:
    global _kernel_id
    with _lock:
        try:
            kid = _get_kernel()
            ws_url = JH_BASE.replace("http://", "ws://") + f"/api/kernels/{kid}/channels"
            origin = "/".join(JH_BASE.split("/")[:3])
            ws = websocket.create_connection(
                ws_url,
                header=[f"Authorization: token {JH_TOKEN}"],
                origin=origin,
                timeout=timeout,
            )
            msg_id = f"sage-{time.time_ns()}"
            ws.send(json.dumps({
                "header": {"msg_id": msg_id, "username": "sage", "session": "sage", "msg_type": "execute_request", "version": "5.3"},
                "parent_header": {},
                "metadata": {},
                "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {}, "allow_stdin": False},
                "channel": "shell",
            }))
            out = []
            try:
                while True:
                    m = json.loads(ws.recv())
                    if m.get("parent_header", {}).get("msg_id") != msg_id:
                        continue
                    mt = m.get("msg_type")
                    if mt == "stream":
                        out.append(m["content"]["text"])
                    elif mt == "error":
                        raise RuntimeError("\n".join(m["content"].get("traceback", ["error"])))
                    elif mt == "status" and m["content"].get("execution_state") == "idle":
                        break
            finally:
                ws.close()
            return "".join(out).strip()
        except Exception:
            _kernel_id = None
            raise


class SageWebHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def log_message(self, format, *args):
        pass

    def _send_json(self, code: int, obj: dict):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/health":
            try:
                res = _run_dgx_py(
                    "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8787/health', timeout=5).read().decode())",
                    timeout=15,
                )
                self._send_json(200, {"live": '"ok"' in res})
            except Exception as e:
                self._send_json(200, {"live": False, "error": str(e)})
            return
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/decide":
            self.send_response(404)
            self.end_headers()
            return
        import base64
        n = int(self.headers.get("Content-Length", "0"))
        b64 = base64.b64encode(self.rfile.read(n)).decode("ascii")
        try:
            code = (
                "import base64, urllib.request\n"
                f"data = base64.b64decode('{b64}')\n"
                "req = urllib.request.Request('http://127.0.0.1:8787/decide', data=data, headers={'Content-Type': 'application/json'})\n"
                "print(urllib.request.urlopen(req, timeout=15).read().decode('utf-8'))\n"
            )
            raw = _run_dgx_py(code, timeout=20)
            self._send_json(200, json.loads(raw))
        except Exception as e:
            self._send_json(502, {"error": str(e)})


if __name__ == "__main__":
    print("Sage Decision Tester running at http://localhost:8765", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8765), SageWebHandler).serve_forever()
