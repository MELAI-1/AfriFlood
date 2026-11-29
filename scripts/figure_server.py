"""Local server for rendering Excalidraw figures with Excalidraw's own renderer.

    python scripts/figure_server.py            # serves the repo on 127.0.0.1:8765

Open http://127.0.0.1:8765/scripts/export_excalidraw.html?f=/paper/figures/<name>.excalidraw
The page renders the scene and POSTs an SVG and a 2x PNG back. They are saved
next to the scene, but only under paper/figures/.
"""

from __future__ import annotations

import http.server
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
FIGS = (ROOT / "paper" / "figures").resolve()


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def do_POST(self):  # noqa: N802
        q = parse_qs(urlparse(self.path).query)
        name = Path(q.get("name", [""])[0]).name
        target = (FIGS / name).resolve()
        if not name.endswith((".svg", ".png")) or target.parent != FIGS:
            self.send_error(400, "only paper/figures/*.svg|*.png")
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        target.write_bytes(body)
        self.send_response(204)
        self.end_headers()
        print(f"saved {target.relative_to(ROOT)} ({len(body)} bytes)", flush=True)


if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
