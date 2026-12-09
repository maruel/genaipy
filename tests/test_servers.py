#!/usr/bin/env python3
# Copyright 2026 Marc-Antoine Ruel. All rights reserved.
# Use of this source code is governed under the Apache License, Version 2.0
# that can be found in the LICENSE file.

"""Offline HTTP protocol regressions; model libraries are replaced at import."""

import contextlib
import http.server
import importlib
import io
import json
import sys
import threading
import types
import unittest
import urllib.error
import urllib.request
from unittest import mock


def load_runtime(name):
    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        float16="float16",
        float32="float32",
    )
    dependencies = {lib: types.ModuleType(lib) for lib in ("diffusers", "huggingface_hub", "transformers")}
    dependencies["torch"] = torch
    with mock.patch.dict(sys.modules, dependencies):
        return importlib.import_module(name)


class ServerTests(unittest.TestCase):
    def start(self, module):
        server = http.server.HTTPServer(("127.0.0.1", 0), module.Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def request(self, url, body=None, headers=None):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **(headers or {})})
        # Ignore proxies inherited from the test runner.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            return opener.open(req, timeout=2)
        except urllib.error.HTTPError as err:
            return err

    def test_readiness_line(self):
        for name, loader in (("image_gen", "load_segmind_ssd_1b_lcm_lora"), ("llm", "load_model")):
            with self.subTest(module=name):
                module = load_runtime(name)
                httpd = mock.Mock(server_address=("127.0.0.1", 8765))
                output = io.StringIO()
                with (
                    mock.patch.object(sys, "argv", [name + ".py"]),
                    mock.patch.object(module, loader),
                    mock.patch.object(module.http.server, "HTTPServer", return_value=httpd) as server,
                    mock.patch.object(module.threading, "Thread") as thread,
                    contextlib.redirect_stdout(output),
                ):
                    self.assertEqual(module.main(), 0)
                server.assert_called_once_with(("127.0.0.1", 0), module.Handler)
                thread.assert_called_once_with(target=module.exit_on_stdin_eof, daemon=True)
                self.assertEqual(output.getvalue(), '{"url": "http://127.0.0.1:8765"}\n')
                httpd.serve_forever.assert_called_once_with()
                httpd.server_close.assert_called_once_with()

    def test_exit_on_stdin_eof(self):
        for name in ("image_gen", "llm"):
            with self.subTest(module=name):
                module = load_runtime(name)
                stdin = mock.Mock(buffer=io.BytesIO(b"ignored"))
                with mock.patch.object(sys, "stdin", stdin), mock.patch.object(module.os, "_exit") as exit_:
                    module.exit_on_stdin_eof()
                self.assertEqual(stdin.buffer.tell(), 7)
                exit_.assert_called_once_with(0)

    def test_llm_sync_stream_and_shutdown(self):
        module = load_runtime("llm")
        pipeline = mock.Mock(return_value=[{"generated_text": "Hello"}])
        with mock.patch.object(module.Handler, "_pipe", pipeline):
            root = self.start(module)
            for stream in (False, True):
                body = json.dumps({"messages": [{"role": "user", "content": "Hi"}], "stream": stream}).encode()
                with self.request(root + "/v1/chat/completions", body) as response:
                    self.assertEqual(response.status, 200)
                    if stream:
                        self.assertEqual(response.headers["Content-Type"], "text/event-stream")
                        frames = response.read().decode().split("\n\n")
                        self.assertEqual(
                            json.loads(frames[0].removeprefix("data: "))["choices"][0]["delta"]["content"], "Hello"
                        )
                        self.assertEqual(frames[1], "data: [DONE]")
                    else:
                        self.assertEqual(json.load(response)["choices"][0]["message"]["content"], "Hello")
            with self.request(root + "/api/quit", b"{}") as response:
                self.assertEqual(json.load(response), {"quitting": True})

    def test_shutdown_response(self):
        for name in ("image_gen", "llm"):
            for body in (b"", b"{}"):
                with self.subTest(module=name, body=body):
                    root = self.start(load_runtime(name))
                    with self.request(root + "/api/quit", body) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(json.load(response), {"quitting": True})

    def test_shutdown_consumes_body_before_reply(self):
        for name in ("image_gen", "llm"):
            for body in (b"", b"{}"):
                with self.subTest(module=name, body=body):
                    module = load_runtime(name)
                    handler = module.Handler.__new__(module.Handler)
                    handler.headers = {"Content-Length": str(len(body))}
                    handler.rfile = io.BytesIO(body)
                    handler.server = mock.Mock()

                    def check_reply(data, status=200, handler=handler, body=body):
                        self.assertEqual(handler.rfile.tell(), len(body))
                        self.assertEqual(data, {"quitting": True})
                        self.assertEqual(status, 200)

                    handler.reply_json = mock.Mock(side_effect=check_reply)
                    with mock.patch.object(module.threading, "Thread") as thread:
                        handler.on_quit()
                    handler.reply_json.assert_called_once()
                    thread.assert_called_once_with(target=handler.server.shutdown, daemon=True)
                    thread.return_value.start.assert_called_once()

    def test_shutdown_rejects_invalid_body_lengths(self):
        for name in ("image_gen", "llm"):
            for length in ("-1", "invalid", "1048577"):
                with self.subTest(module=name, length=length):
                    module = load_runtime(name)
                    handler = module.Handler.__new__(module.Handler)
                    handler.headers = {"Content-Length": length}
                    handler.rfile = mock.Mock()
                    handler.reply_json = mock.Mock()
                    with mock.patch.object(module.threading, "Thread") as thread:
                        handler.on_quit()
                    self.assertEqual(handler.reply_json.call_args.kwargs["status"], 400)
                    handler.rfile.read.assert_not_called()
                    thread.assert_not_called()

    def test_llm_rejects_invalid_requests_and_recovers(self):
        module = load_runtime("llm")
        pipeline = mock.Mock(return_value=[{"generated_text": "Hello"}])
        with mock.patch.object(module.Handler, "_pipe", pipeline):
            root = self.start(module)
            for body in (
                b"{",
                b"[]",
                b"{}",
                b"\xff",
                b'{"content":"\xff"}',
                b'{"messages":[{"role":"user","content":"Hi"}],"max_tokens":0}',
            ):
                with self.request(root + "/v1/chat/completions", body) as response:
                    self.assertEqual(response.status, 400)
            for length in ("-1", "invalid", "1048577"):
                with self.request(root + "/v1/chat/completions", b"x", {"Content-Length": length}) as response:
                    self.assertEqual(response.status, 400)
            pipeline.assert_not_called()
            pipeline.side_effect = RuntimeError("model failure")
            body = b'{"messages":[{"role":"user","content":"Hi"}]}'
            with self.request(root + "/v1/chat/completions", body) as response:
                self.assertEqual(response.status, 500)
            pipeline.side_effect = None
            with self.request(root + "/v1/chat/completions", body) as response:
                self.assertEqual(response.status, 200)

    def test_image_validation_and_model_failure(self):
        module = load_runtime("image_gen")
        root = self.start(module)
        for body in (b"{", b"[]", b"{}", b"\xff", b'{"content":"\xff"}', b'{"message":"image","steps":-1,"seed":1}'):
            with self.request(root + "/api/generate", body) as response:
                self.assertEqual(response.status, 400)
        for length in ("-1", "invalid", "1048577"):
            with self.request(root + "/api/generate", b"x", {"Content-Length": length}) as response:
                self.assertEqual(response.status, 400)
        with mock.patch.object(module.Handler, "gen_image", side_effect=RuntimeError("model failure")):
            with self.request(root + "/api/generate", b'{"message":"image","steps":1,"seed":1}') as response:
                self.assertEqual(response.status, 500)
        image = mock.Mock()
        image.save.side_effect = lambda output, **kwargs: (
            output.write(b"png") if isinstance(output, io.BytesIO) else None
        )
        with mock.patch.object(module.Handler, "gen_image", return_value=image):
            with self.request(root + "/api/generate", b'{"message":"image","steps":1,"seed":1}') as response:
                self.assertEqual(json.load(response)["image"], "cG5n")


if __name__ == "__main__":
    sys.exit(0 if unittest.main(exit=False).result.wasSuccessful() else 1)
