# SPDX-License-Identifier: GPL-3.0-or-later
"""Web UI checks confined to a temporary tree and the local loopback server."""
import contextlib
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import threading
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "webui-dev.py"


def offline_handler():
    args = [str(SCRIPT), "--offline", "--port", "0"]
    with mock.patch.object(sys, "argv", args), mock.patch("http.server.ThreadingHTTPServer") as constructor, \
            contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    return constructor.call_args.args[1]


class WebUI(unittest.TestCase):
    def test_preset_paths_match_mounted_and_writable_files(self):
        models = offline_handler().models
        p = {"id": "test"}
        text = ("--diffusion-model=net.safetensors\n--llm\n/app0/models/text/llm.gguf\n"
                "--tokenizer=tokenizers/test.json\n--vae\n/data/PS5SD/models/vae/first.safetensors")
        self.assertTrue(models._parse(p, text))
        self.assertEqual(p["files"], ["net.safetensors", "text/llm.gguf", "tokenizers/test.json",
                                      "vae/first.safetensors"])

    def test_cancelled_image_stays_cancelled(self):
        generate = runpy.run_path(str(SCRIPT))["MockGenerate"]()
        with mock.patch("time.time", return_value=100) as clock:
            _, submitted = generate.handle("POST", "/sdcpp/v1/img_gen", b'{"width": 8, "height": 8}')
            url = "/sdcpp/v1/jobs/" + submitted["id"]
            self.assertEqual(generate.handle("GET", url, None)[1]["status"], "generating")
            self.assertIsNone(generate.handle("GET", url + "/cancel", None))
            self.assertEqual(generate.handle("POST", url + "/cancel", b"{}")[1]["status"], "cancelled")
            for now in (100.1, 200):
                clock.return_value = now
                code, job = generate.handle("GET", url, None)
                self.assertEqual((code, job["status"]), (200, "cancelled"))
                self.assertTrue(job["cancel_requested"])
                self.assertIsNone(job.get("result"))

    def test_cancel_does_not_replace_a_completed_image(self):
        generate = runpy.run_path(str(SCRIPT))["MockGenerate"]()
        with mock.patch("time.time", return_value=100) as clock:
            _, submitted = generate.handle("POST", "/sdcpp/v1/img_gen", b'{"width": 8, "height": 8}')
            url = "/sdcpp/v1/jobs/" + submitted["id"]
            clock.return_value = 101
            done = generate.handle("GET", url, None)
            self.assertEqual(done[1]["status"], "completed")
            self.assertEqual(generate.handle("POST", url + "/cancel", b"{}"), done)
            self.assertEqual(generate.handle("GET", url, None), done)

    def test_windows_sources_and_mixed_endings(self):
        bundle = runpy.run_path(str(SCRIPT))["bundle"]
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "page.html").write_bytes(b"start\r\n@@include app.css\r\n@@include body.js\nend\r\n")
            (folder / "app.css").write_bytes(b"first\r\nsecond\r\n")
            (folder / "body.js").write_bytes(b"last")
            with mock.patch.dict(bundle.__globals__, SRC=str(folder)):
                self.assertEqual(bundle(), b"start\nfirst\nsecond\nlast\nend\n")

    def test_real_page_resolves_all_includes(self):
        data = runpy.run_path(str(SCRIPT))["bundle"]()
        self.assertNotIn(b"@@include ", data)
        self.assertIn(b"function fitBody()", data)
        self.assertIn(b'id="fit-hint"', data)

    def test_offline_never_proxies_missing_routes_or_settings(self):
        handler = offline_handler()
        self.assertIsNone(handler.target)
        # Bind only the local client class imported above. An attempted
        # outgoing connection by the dev server is a test failure.
        with mock.patch("http.client.HTTPConnection", side_effect=AssertionError("unexpected upstream")) as upstream, \
                ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
            worker.start()
            try:
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                try:
                    for method, route, expected in (
                            ("GET", "/", 200), ("GET", "/ps5sd/v1/app/settings", 200),
                            ("GET", "/ps5sd/v1/app/models", 200),
                            ("GET", "/ps5sd/v1/app/docs/KLEIN-PERF.md", 200),
                            ("GET", "/ps5sd/v1/app/docs/PKG-LIBRARY.md", 200),
                            ("GET", "/ps5sd/v1/app/docs/openapi.json", 200),
                            ("GET", "/ps5sd/v1/app/docs/../version.hpp", 404),
                            ("GET", "/unmapped", 404), ("POST", "/unmapped", 404)):
                        with self.subTest(method=method, route=route):
                            client.request(method, route, body=b"{}" if method == "POST" else None)
                            response = client.getresponse()
                            content = response.read()
                            self.assertEqual(response.status, expected)
                            if route == "/":
                                self.assertIn("connect-src 'self' blob: data:;",
                                              response.getheader("Content-Security-Policy"))
                                self.assertEqual(response.getheader("X-DNS-Prefetch-Control"), "off")
                            if route.endswith("openapi.json"):
                                self.assertIn("paths", json.loads(content))
                            if route.endswith("models"):
                                self.assertTrue(json.loads(content)["models"])
                finally:
                    client.close()
            finally:
                server.shutdown()
                worker.join()
            upstream.assert_not_called()


if __name__ == "__main__":
    unittest.main()
