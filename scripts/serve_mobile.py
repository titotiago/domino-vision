"""Serve the phone app from this Mac.

  python scripts/serve_mobile.py            http://localhost:8443  (this Mac only)
  python scripts/serve_mobile.py --lan      https://<this Mac's address>:8443 for a phone on the same Wi-Fi

A phone only gives camera access to secure (https) pages, so --lan makes a
self-signed certificate in .cert (kept out of the served folder); the phone shows a warning that has to
be accepted once."""
import argparse
import http.server
import socket
import ssl
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "mobile"


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".wasm": "application/wasm", ".webmanifest": "application/manifest+json",
                      ".onnx": "application/octet-stream"}

    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def end_headers(self):
        # lets the browser run the models on several threads
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def send_head(self):
        parts = [p for p in self.path.split("?")[0].split("/") if p]
        private = {"node_modules", "package.json", "package-lock.json"} | ({"test"} if LAN else set())
        if any(p.startswith(".") or p in private for p in parts):
            self.send_error(404)
            return None
        return super().send_head()

    def log_message(self, *a):
        pass


def lan_address() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))   # no packet is sent; this only picks the outgoing interface
        return s.getsockname()[0]
    finally:
        s.close()


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8443)
ap.add_argument("--lan", action="store_true", help="serve over https to other devices on this network")
a = ap.parse_args()
LAN = a.lan

if a.lan:
    ip = lan_address()
    cert = ROOT.parent / ".cert"   # outside the served folder: the key must never be downloadable
    cert.mkdir(exist_ok=True)
    if not (cert / f"{ip}.pem").exists():
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
                        "-keyout", str(cert / f"{ip}.key"), "-out", str(cert / f"{ip}.pem"), "-subj", f"/CN={ip}",
                        "-addext", f"subjectAltName=IP:{ip}"], check=True, capture_output=True)
    server = http.server.ThreadingHTTPServer(("0.0.0.0", a.port), Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert / f"{ip}.pem", cert / f"{ip}.key")
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    print(f"On the iPhone (same Wi-Fi), open:  https://{ip}:{a.port}/", flush=True)
else:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"http://localhost:{a.port}/", flush=True)
server.serve_forever()
