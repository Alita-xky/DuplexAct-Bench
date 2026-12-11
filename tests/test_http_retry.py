"""GPT calls retry transient failures (503, dropped body) and fail fast on other errors."""
from __future__ import annotations

import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from fd_benchmark.scoring import http_retry


class _Handler(BaseHTTPRequestHandler):
    plan: list = []

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        kind = _Handler.plan.pop(0)
        if kind == "ok":
            body = json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif kind == "cut":  # promise a body, send half of it
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b'{"choices": [')
        else:
            self.send_response(int(kind))
            self.send_header("Content-Length", "0")
            self.end_headers()

    def log_message(self, *a):
        pass


class HttpRetryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}/v1/chat/completions"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        p = mock.patch.object(http_retry, "_pause", lambda attempt: 0.0)
        p.start()
        self.addCleanup(p.stop)

    def call(self, plan, use_async):
        _Handler.plan = list(plan)
        kw = dict(headers={}, payload={"x": 1}, timeout_s=5)
        if use_async:
            return asyncio.run(http_retry.apost_json(self.url, **kw))
        return http_retry.post_json(self.url, **kw)

    def test_transient_errors_are_retried(self):
        for use_async in (False, True):
            data = self.call(["503", "cut", "429", "ok"], use_async)
            self.assertIn("choices", data)
            self.assertEqual(_Handler.plan, [])

    def test_client_error_fails_at_once(self):
        for use_async in (False, True):
            with self.assertRaises(Exception):
                self.call(["400", "ok"], use_async)
            self.assertEqual(_Handler.plan, ["ok"])

    def test_gives_up_after_four_attempts(self):
        for use_async in (False, True):
            with self.assertRaises(Exception):
                self.call(["503"] * 4 + ["ok"], use_async)
            self.assertEqual(_Handler.plan, ["ok"])


if __name__ == "__main__":
    unittest.main()
