#!/usr/bin/env python3
"""Serve the Arbor page on this machine only: GET / returns the latest index.html, POST /refresh rebuilds it
(the page's refresh button; at most one rebuild per 30 s), everything else is 404."""
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path.home() / '.claude' / 'lineage-hub' / 'index.html'
HUB = Path(__file__).resolve().parent / 'hub.py'
LOCK, LAST = threading.Lock(), [0.0]


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split('?')[0].split('#')[0] != '/' or not PAGE.exists():
            return self.send_error(404)
        body = PAGE.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        # the custom header keeps other websites from triggering a rebuild (they cannot send it cross-origin)
        if self.path != '/refresh' or self.headers.get('X-Arbor') != '1':
            return self.send_error(404)
        with LOCK:  # clicks during a rebuild wait for it, then fall under the 30 s limit
            if time.time() - LAST[0] > 30:
                try:
                    subprocess.run([sys.executable, str(HUB)], capture_output=True, timeout=240,
                                   env={**os.environ, 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin'})
                except (OSError, subprocess.TimeoutExpired):
                    pass
                LAST[0] = time.time()
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1]) if len(sys.argv) > 1 else 8427), H).serve_forever()
