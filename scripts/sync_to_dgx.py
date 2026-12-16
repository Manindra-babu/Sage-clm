"""Sync local CLM workspace files to ~/Sage on the remote DGX via JupyterHub Contents API."""
import os
import requests

BASE = os.environ.get("JUPYTER_BASE", "http://10.10.50.250/user/24b11ai060@adityauniversity.in")
TOK = os.environ.get("JUPYTER_TOKEN", "")
HDR = {"Authorization": f"token {TOK}"}
LOCAL_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REMOTE_ROOT = "Sage"
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv"}


def ensure_dir(rel_dir: str):
    path = f"{REMOTE_ROOT}/{rel_dir}".strip("/")
    requests.put(f"{BASE}/api/contents/{path}", headers=HDR, json={"type": "directory"}, timeout=15)


def upload_file(rel_path: str):
    local_path = os.path.join(LOCAL_ROOT, rel_path)
    with open(local_path, "r", encoding="utf-8") as f:
        content = f.read()
    remote_path = f"{REMOTE_ROOT}/{rel_path.replace(os.sep, '/')}"
    r = requests.put(
        f"{BASE}/api/contents/{remote_path}",
        headers=HDR,
        json={"type": "file", "format": "text", "content": content},
        timeout=30,
    )
    r.raise_for_status()


def ensure_server():
    r = requests.get(f"{BASE}/api/status", headers=HDR, allow_redirects=False, timeout=10)
    if r.status_code == 200:
        return
    hub = BASE.split("/user/")[0]
    requests.post(f"{hub}/hub/api/users/24b11ai060@adityauniversity.in/server", headers=HDR, timeout=60)


def main():
    ensure_server()
    ensure_dir("")
    count = 0
    for root, dirs, files in os.walk(LOCAL_ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel_dir = os.path.relpath(root, LOCAL_ROOT)
        if rel_dir != ".":
            ensure_dir(rel_dir.replace(os.sep, "/"))
        for fname in files:
            if fname.endswith((".pyc", ".pt", ".npy")):
                continue
            rel_file = fname if rel_dir == "." else os.path.join(rel_dir, fname)
            upload_file(rel_file)
            count += 1
    print(f"Synced {count} files to ~/{REMOTE_ROOT}")


if __name__ == "__main__":
    main()
