import json
import select
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

HTTP_FAILURES = {"http-500": 500, "http-429": 429}
STREAM_FAILURES = {"stream-error", "truncated", "stall"}


class FakeServer(ThreadingHTTPServer):
    """Fake OpenAI-compatible server. Tests change the attributes to control it."""

    # The default backlog of 5 drops connections when many clients connect at once.
    request_queue_size = 128

    def __init__(self):
        super().__init__(("127.0.0.1", 0), FakeLLM)
        self.url = f"http://127.0.0.1:{self.server_port}/v1"
        self.tokens = 5
        self.first_delay_s = 0.05
        self.token_delay_s = 0.01
        # One entry per incoming request, in arrival order: a failure name, or None to succeed.
        # Requests after the end of the list succeed.
        self.failures: list[str | None] = []
        # Request bodies in arrival order.
        self.bodies: list[dict] = []
        # A stalled request counts as in flight until the client's disconnect is noticed.
        self.in_flight = 0
        self.max_in_flight = 0
        self.lock = threading.Lock()

    def start_request(self, body: dict) -> str | None:
        """Record the request as in flight and return the failure to inject, if any."""
        with self.lock:
            self.bodies.append(body)
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            failure = self.failures.pop(0) if self.failures else None
        if failure and failure not in HTTP_FAILURES and failure not in STREAM_FAILURES:
            raise ValueError(f"unknown failure: {failure}")
        return failure


class FakeLLM(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.counted = True
        try:
            self.respond(body, self.server.start_request(body))
        finally:
            self.finish_request()

    def finish_request(self):
        """Stop counting this request. Call before the write that lets the client move on,
        or its next request could overlap with this one."""
        if self.counted:
            self.counted = False
            with self.server.lock:
                self.server.in_flight -= 1

    def respond(self, body, failure):
        if self.path != "/v1/chat/completions" or failure in HTTP_FAILURES:
            self.finish_request()
            self.send_error(HTTP_FAILURES.get(failure, 404))
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.event({"choices": [{"delta": {"role": "assistant", "content": ""}}]})

        tokens = min(self.server.tokens, body.get("max_tokens", self.server.tokens))
        time.sleep(self.server.first_delay_s)
        for i in range(tokens):
            if i:
                time.sleep(self.server.token_delay_s)
            self.event({"choices": [{"delta": {"content": f"t{i} "}}]})
            # Stream failures happen after the first token.
            if failure == "stream-error":
                self.finish_request()
                self.event({"error": {"message": "out of memory"}})
                return
            if failure == "truncated":
                return
            if failure == "stall":
                # Readable means the client gave up and closed the connection.
                select.select([self.connection], [], [])
                return
        # One token per word, plus nothing for a chat template.
        prompt_tokens = len(body["messages"][0]["content"].split())
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": tokens}
        self.event({"choices": [], "usage": usage})
        self.finish_request()
        self.wfile.write(b"data: [DONE]\n\n")

    def event(self, payload):
        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_llm():
    with FakeServer() as server:
        # The short poll interval keeps shutdown fast.
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        yield server
        server.shutdown()
