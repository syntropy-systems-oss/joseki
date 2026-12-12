"""Relay a container's loopback HTTP requests over an attached OCI exec process."""

from __future__ import annotations

import http.client
import json
import select
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .execution import Session

MAX_BODY = 16 * 1024 * 1024
MAX_FRAME = 6 * MAX_BODY + 4096
FORWARD_TIMEOUT = 3660
SSE_KEEPALIVE_INTERVAL = 15.0
ROUTES = {
    "GET": ("/models", "/v1/models", "/joseki/state", "/v1/joseki/state"),
    "POST": (
        "/chat/completions",
        "/v1/chat/completions",
        "/joseki/test",
        "/v1/joseki/test",
        "/joseki/submit",
        "/v1/joseki/submit",
    ),
}


class RelayHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:  # noqa: ARG002
        return

    def relay(self) -> None:
        headers_sent = False
        client_gone = False
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= MAX_BODY:
                self.send_error(413)
                return
            body = self.rfile.read(length).decode()
            want_stream = False
            if self.command == "POST" and self.path.rstrip("/") in ROUTES["POST"]:
                try:
                    parsed_body = json.loads(body)
                    want_stream = isinstance(parsed_body, dict) and bool(parsed_body.get("stream", False))
                except ValueError:
                    want_stream = False
            request = [self.command, self.path, self.headers.get("Authorization", ""), body]
            print(json.dumps(request), flush=True)

            if want_stream:
                while True:
                    ready, _, _ = select.select([sys.stdin.buffer], [], [], SSE_KEEPALIVE_INTERVAL)
                    if ready:
                        raw = sys.stdin.buffer.readline(MAX_FRAME)
                        break
                    if not client_gone:
                        try:
                            if not headers_sent:
                                self.send_response(200)
                                self.send_header("Content-Type", "text/event-stream")
                                self.send_header("Cache-Control", "no-cache")
                                self.send_header("Connection", "close")
                                self.end_headers()
                                headers_sent = True
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                        except OSError:
                            client_gone = True
            else:
                raw = sys.stdin.buffer.readline(MAX_FRAME)

            if client_gone:
                return
            status, mime, result = json.loads(raw)
            data = result.encode()
            if headers_sent:
                if status == 200 and "event-stream" in str(mime or "").lower():
                    self.wfile.write(data)
                else:
                    err_event = json.dumps({"error": {"status": status, "message": result}})
                    self.wfile.write(f"data: {err_event}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
                return
            self.send_response(status)
            self.send_header("Content-Type", mime or "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (ValueError, OSError):
            if not headers_sent and not client_gone:
                self.send_error(502)

    do_POST = do_GET = relay


def forward(proc: subprocess.Popen, port: int) -> None:
    assert proc.stdin is not None and proc.stdout is not None
    while line := proc.stdout.readline(MAX_FRAME):
        if not line.endswith(b"\n"):
            break
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=FORWARD_TIMEOUT)
        try:
            method, path, auth, body = json.loads(line)
            if path.rstrip("/") not in ROUTES.get(method, ()):
                result = [404, "text/plain", "Unsupported metering endpoint"]
            else:
                conn.request(method, path, body=body.encode(), headers={"Authorization": auth})
                response = conn.getresponse()
                result = [response.status, response.getheader("Content-Type"), response.read().decode()]
        except (ValueError, TypeError, AttributeError, OSError, http.client.HTTPException):
            result = [502, "text/plain", "Invalid proxy request or response"]
        finally:
            conn.close()
        try:
            proc.stdin.write(json.dumps(result).encode() + b"\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            break


@contextmanager
def container_proxy(session: Session, host_port: int) -> Iterator[str]:
    from .execution import stop_process

    proc = session.popen(
        ["python", "-I", "-u", "-c", Path(__file__).read_text()], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    assert proc.stdout is not None and proc.stdin is not None
    try:
        if not select.select([proc.stdout], [], [], 15)[0]:
            raise RuntimeError("Container metering transport did not start")
        port = int(proc.stdout.readline(16))
        worker = threading.Thread(target=forward, args=(proc, host_port), daemon=True)
        worker.start()
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        stop_process(proc)
        proc.stdin.close()
        proc.stdout.close()


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 0), RelayHandler) as server:
        print(server.server_port, flush=True)
        server.serve_forever()
