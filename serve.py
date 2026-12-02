"""
Serves the dashboard at http://localhost:8000 (Python standard library only).
You can also just open dashboard/index.html in a browser - both work the same.

Run: python serve.py            (another port: PORT=8001 python serve.py)
"""
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent / "dashboard"
PORT = int(os.environ.get("PORT", "8000"))

if __name__ == "__main__":
    if not (ROOT / "dashboard_data.js").exists():
        raise SystemExit("dashboard/dashboard_data.js is missing - run the pipeline first (./run_all.sh).")
    server = ThreadingHTTPServer(("0.0.0.0", PORT), partial(SimpleHTTPRequestHandler, directory=str(ROOT)))
    print(f"Dashboard: http://localhost:{PORT}   (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
