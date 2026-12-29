import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

TOKENS = 5
FIRST_DELAY_S = 0.05
TOKEN_DELAY_S = 0.01


class FakeLLM(BaseHTTPRequestHandler):
    """Streams TOKENS chunks. The requested model name selects a failure mode."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        mode = body["model"]
        if self.path != "/v1/chat/completions" or mode == "http-error":
            self.send_error(500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if mode == "stream-error":
            self.event({"error": {"message": "out of memory"}})
            return
        self.event({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
        time.sleep(FIRST_DELAY_S)
        for i in range(TOKENS):
            if i:
                time.sleep(TOKEN_DELAY_S)
            self.event({"choices": [{"delta": {"content": f"t{i} "}}]})
        if mode == "truncated":
            return
        self.event({"choices": [], "usage": {"completion_tokens": TOKENS}})
        self.wfile.write(b"data: [DONE]\n\n")

    def event(self, payload):
        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_llm():
    with ThreadingHTTPServer(("127.0.0.1", 0), FakeLLM) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}/v1"
        server.shutdown()
