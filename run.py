"""
run.py
------
One-command launcher for the backend:

    python run.py

Starts the FastAPI server and opens the upload page in your default browser
once it's listening. Equivalent to running uvicorn by hand from backend/, but
it works from any directory and saves you pasting the URL.

    python run.py --port 8001     # different port
    python run.py --no-reload     # don't restart on code changes
    python run.py --no-browser    # don't open a browser (e.g. on a server)

The frontend is a separate process -- see README.md ("cd frontend; npm run dev").
"""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import webbrowser
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent / "backend"


def _port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((host, port)) != 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-reload", action="store_true", help="disable auto-restart on code changes")
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    args = parser.parse_args()

    if not BACKEND_DIR.is_dir():
        print(f"error: backend/ not found next to {Path(__file__).name}", file=sys.stderr)
        return 1

    try:
        import uvicorn
    except ImportError:
        print("error: uvicorn is not installed. Run:\n"
              "    pip install -r backend/requirements.txt", file=sys.stderr)
        return 1

    if not _port_is_free(args.host, args.port):
        print(f"error: port {args.port} is already in use -- another server is probably still\n"
              f"running. Stop it, or start this one on a different port:\n"
              f"    python run.py --port {args.port + 1}", file=sys.stderr)
        return 1

    url = f"http://{args.host}:{args.port}/"
    if not args.no_browser:
        # Fires from this (parent) process only, so --reload restarts don't
        # each pop open another tab. The delay gives the model engine time to
        # warm up, otherwise the browser races the server and shows a refused
        # connection.
        threading.Timer(2.0, webbrowser.open, args=(url,)).start()
        print(f"[run.py] Opening {url} in your browser...")

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=not args.no_reload,
        app_dir=str(BACKEND_DIR),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
