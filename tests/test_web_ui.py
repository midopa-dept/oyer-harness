"""Only synthetic SQLite data and ephemeral loopback listeners."""
import contextlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import skipIf
from unittest.mock import Mock, patch
from urllib.request import Request
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests"), str(ROOT / "tools")]

import wait_ready
from test_v03_ask import DISSENT, FIELD, FORMS, NEW, STATUTE, FAKE, qa
from test_v03_library import LibBase
from oyer_harness import ask, llm, web_index, web_ui


class Model(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        if self.path == "/v1/models":
            return self.send_json({"data": [{"id": "local"}, {"id": "<b>test</b>"}]})
        self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.server.entered.set()
        self.server.resume.wait(5)
        if getattr(self.server, "trickle", False):
            try:
                self.send_response(200)
                self.end_headers()
                for _ in range(100):
                    self.wfile.write(b" ")
                    time.sleep(0.04)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # Windows can report a cancelled write as WSAECONNABORTED (10053).
                self.server.closed.set()
            return
        if self.server.redirect:
            self.send_response(307)
            self.send_header("Location", self.server.redirect)
            return self.end_headers()
        result = self.server.answers[0]
        if len(self.server.answers) > 1:
            self.server.answers.pop(0)
        self.send_json({"choices": [{"message": {"content": json.dumps(result)}}]})


def start(test, server):
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    test.addCleanup(server.server_close)
    test.addCleanup(thread.join, 2)
    test.addCleanup(server.shutdown)
    return server


def fetch(port, path, payload=None, headers=None):
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10)) as conn:
        if payload is not None and not isinstance(payload, bytes):
            payload = json.dumps(payload).encode()
        conn.request("GET" if payload is None else "POST", path, body=payload, headers=headers or {})
        r = conn.getresponse()
        body = r.read().decode()
        return r.status, r.headers, json.loads(body) if r.headers.get_content_type() == "application/json" else body


class WebTest(LibBase):
    def setUp(self):
        super().setUp()
        with patch("socket.getfqdn", return_value="localhost"):
            self.model = start(self, ThreadingHTTPServer(("127.0.0.1", 0), Model))
        self.model.requests = []
        self.model.answers = [qa(STATUTE)]
        self.model.redirect = None
        self.model.entered, self.model.resume = threading.Event(), threading.Event()
        self.model.resume.set()
        self.web = start(self, web_ui.Server(self.k.index, 0, probes=[(self.model.server_port, "Mock")]))
        self.port = self.web.server_port
        self.url = f"http://127.0.0.1:{self.model.server_port}/v1"
        self.data = dict(question=FIELD, base_url=self.url, model="local", mode="qa",
                         use_cjk_bias=False, use_cjk_guard=True)
        page = fetch(self.port, "/")[2]
        self.token = re.search(r'name="oyer-token" content="([^"]+)"', page)[1]
        self.headers = {"X-Oyer-Token": self.token, "Content-Type": "application/json"}

    def post(self, **changes):
        return fetch(self.port, "/api/ask", self.data | changes, self.headers)

    def source(self, key):
        return fetch(self.port, "/api/source?" + urlencode({"key": key}))

    def test_host_origin_and_token(self):
        for host in ("invalid.example", "localhost", "127.0.0.1:0"):
            self.assertEqual(fetch(self.port, "/", headers={"Host": host})[0], 403)
        self.assertEqual(fetch(self.port, "/", headers={"Host": f"localhost:{self.port}"})[0], 200)
        for headers in ({}, {"X-Oyer-Token": "bad"}, self.headers | {"Origin": "null"},
                        self.headers | {"Origin": "https://invalid.example"},
                        self.headers | {"Origin": "http://127.0.0.1:1"}):
            self.assertEqual(fetch(self.port, "/api/ask", self.data, headers)[0], 403)
        self.assertFalse(self.model.requests)
        with web_ui.Server(self.k.index, 0) as other:
            self.assertNotEqual(other.token, self.token)
        self.headers["Origin"] = f"http://127.0.0.1:{self.port}"
        self.assertEqual(self.post()[0], 200)

    def test_overruled_retrial_numbers(self):
        for no in ("95재다199", "94재다260"):
            with contextlib.closing(sqlite3.connect(self.k.index)) as db, db:
                db.execute("UPDATE precedents SET overruled_by=? WHERE case_no='2011다90002'", (no,))
            with web_index.open_index(self.k.index) as index:
                row = web_index.WebLibrary(index).precedent("2011다90002")
                self.assertEqual(row["overruled_by"], [no])

    def test_empty_statute_tool(self):
        for query in ("", "  \t"):
            with web_index.open_index(self.k.index) as index:
                self.assertEqual(list(web_index.WebLibrary(index).search_statutes(query)), [])
            self.model.answers = [{"tool_calls": [{"name": "statute_search", "arguments": {"query": query}}]},
                                  qa(STATUTE)]
            self.assertTrue(self.post()[2]["grounded"])

    def test_deadline_default_override_and_limits(self):
        from oyer_harness import cli
        args = ["--index", str(self.k.index), "--no-browser"]
        with patch.dict(os.environ), patch("sys.stdout"), patch.object(web_ui, "Server") as server:
            os.environ.pop("OYER_WEB_DEADLINE", None)
            self.assertEqual(web_ui.main(args), 0)
            self.assertEqual(server.call_args.kwargs["deadline_s"], 300)
            os.environ["OYER_WEB_DEADLINE"] = "4.25"
            self.assertEqual(cli.main(["web", *args]), 0)
            self.assertEqual(server.call_args.kwargs["deadline_s"], 4.25)
            self.assertEqual(web_ui.main(args + ["--deadline", "3600"]), 0)
            self.assertEqual(server.call_args.kwargs["deadline_s"], 3600)
            for value in ("0", "-1", "nan", "inf", "3600.1", "bad"):
                os.environ["OYER_WEB_DEADLINE"] = value
                for flags in ([], ["--deadline", value]):
                    with patch("sys.stderr"), self.assertRaises(SystemExit) as exc:
                        web_ui.main(args + flags)
                    self.assertEqual(exc.exception.code, 2)

    def test_early_disconnect(self):
        for error in (ConnectionResetError, BrokenPipeError):
            for lines in ([error], [b"GET / HTTP/1.1\r\n", b"Host: localhost\r\n", error]):
                handler = object.__new__(web_ui.Handler)
                handler.rfile = Mock()
                handler.rfile.readline.side_effect = lines
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    handler.handle_one_request()
                self.assertTrue(handler.close_connection)
                self.assertEqual(err.getvalue(), "")

    def test_ipv6_model_ports(self):
        for scheme, kind, default in (("http", "HTTPConnection", 80), ("https", "HTTPSConnection", 443)):
            for suffix, port in (("", default), (":8080", 8080)):
                base = f"{scheme}://[::1]{suffix}/v1"
                self.assertTrue(web_ui.valid_url(base))
                with patch.object(http.client, kind) as connect:
                    response = connect.return_value.getresponse.return_value.__enter__.return_value
                    response.status, response.read.return_value = 200, b"{}"
                    request = Request(base + "/chat/completions", data=b"{}")
                    self.assertEqual(web_ui.Consultation(10).open(request, 2).read(), b"{}")
                    connect.assert_called_once_with("::1", port, timeout=2)

    def test_rare_case_round_trip(self):
        with contextlib.closing(sqlite3.connect(self.k.index)) as db, db:
            db.execute("UPDATE precedents SET case_no='93추175' WHERE case_no='2011다90002'")
            db.execute("UPDATE case_nos SET case_no='93추175' WHERE case_no='2011다90002'")
        key = "precedent:93추175"
        self.assertIn(NEW["quote"], self.source(key)[2]["text"])
        self.model.answers = [{"tool_calls": [{"name": "case_text", "arguments": {"case_no": "93추175"}}]},
                              qa(NEW | {"source_key": key})]
        self.assertEqual(self.post()[2]["citations"][0]["source_key"], key)
        with contextlib.closing(sqlite3.connect(self.k.index)) as db, db:
            db.execute("UPDATE precedents SET decided_on='' WHERE case_no='93추175'")
        self.assertEqual(self.source(key)[0], 404)

    def test_dissent_after_twelve_masks(self):
        prefix = "2099다1 " * 12
        with contextlib.closing(sqlite3.connect(self.k.index)) as db, db:
            pid, stop, tail = db.execute("""SELECT p.id,c.stop,substr(p.body,c.stop-19,20)
                FROM precedents p JOIN chunks c ON c.prec_id=p.id
                WHERE p.case_no='2011다90002' AND c.is_law=0 ORDER BY c.start LIMIT 1""").fetchone()
            db.execute("UPDATE precedents SET body=?||body WHERE id=?", (prefix, pid))
            db.execute("UPDATE chunks SET start=start+?,stop=stop+? WHERE prec_id=?", (len(prefix), len(prefix), pid))
        displayed = self.source(NEW["source_key"])[2]["text"]
        self.assertEqual(displayed.count("[시점 미확인]"), 12)
        self.assertGreaterEqual(displayed.index(tail), stop + len(prefix))
        self.model.answers = [qa(NEW | {"quote": tail})]
        result = self.post(question=FIELD + " 2011다90002")[2]
        self.assertFalse(result["citations"])
        self.assertEqual(result["unverified_quotes"][0]["reason"], "not_law_source")

    def test_malformed_reply_budget(self):
        opening = "<think>" * 20000
        braces = "{" * 140000
        start = time.perf_counter()
        self.assertEqual(llm.strip_think("answer" + opening), "answer")
        self.assertEqual(llm.json_objects(braces), [])
        self.assertLess(time.perf_counter() - start, 0.2)
        obj = {"x": ["}", "{", '"', "\\", {"nested": 2}]}
        self.assertEqual(llm.json_objects("{broken} " + json.dumps(obj) + " {}"), [obj, {}])

    def test_trickle_deadline_releases_slot(self):
        self.model.closed = threading.Event()
        self.model.trickle = True
        self.web.deadline_s = 0.35
        start = time.monotonic()
        status, _, result = self.post()
        self.assertEqual(status, 504)
        self.assertIn("시간", result["error"])
        self.assertLess(time.monotonic() - start, 1.5)
        self.assertFalse(self.web.busy.locked())
        self.assertTrue(self.model.closed.wait(1))
        self.model.trickle = False
        self.web.deadline_s = 5
        self.assertEqual(self.post()[0], 200)

    def test_symbol_only_input_and_tool(self):
        with web_index.open_index(self.k.index) as idx:
            lib = web_index.WebLibrary(idx)
            for question in ("???", "!!!", "🧩", "\0", "민법\0질문"):
                status, _, result = self.post(question=question)
                self.assertEqual(status, 400)
                self.assertIn("질문", result["error"])
            self.assertEqual(lib.search("???", budget=2000)["results"], [])
        self.assertFalse(self.model.requests)
        self.model.answers = [{"tool_calls": [{"name": "precedent_search", "arguments": {"query": "!!!"}}]},
                              qa(STATUTE)]
        self.assertTrue(self.post()[2]["grounded"])

    def test_error_response_starts_with_slot_free(self):
        handler = object.__new__(web_ui.Handler)
        handler.server = self.web
        handler.path = "/api/ask"
        from email.message import Message
        handler.headers = Message()
        handler.headers["X-Oyer-Token"] = self.token
        raw = json.dumps(self.data).encode()
        handler.headers["Content-Length"] = str(len(raw))
        for error, status in ((TimeoutError, 504), (ValueError, 502)):
            handler.rfile = io.BytesIO(raw)
            with patch.object(self.web, "consult", side_effect=error), patch.object(
                    handler, "respond", side_effect=lambda *_: self.assertFalse(self.web.busy.locked())) as send:
                handler.do_POST()
                self.assertEqual(send.call_args.args[0], status)

    def test_disconnected_post(self):
        handler = object.__new__(web_ui.Handler)
        handler.server = self.web
        from email.message import Message
        raw = json.dumps(self.data).encode()
        handler.path = "/api/ask"
        handler.headers = Message()
        handler.headers["X-Oyer-Token"] = self.token
        handler.headers["Content-Length"] = str(len(raw))
        for error in (BrokenPipeError, ConnectionResetError, TimeoutError):
            handler.rfile = io.BytesIO(raw)
            with patch.object(handler, "respond", side_effect=error) as send:
                handler.do_POST()
                self.assertEqual(send.call_args.args[0], 200)
                self.assertFalse(self.web.busy.locked())

    def test_direct_import_orders_on_311(self):
        code = """import importlib, sys
sys.version_info = (3, 11, 9, 'final', 0)
importlib.import_module('oyer_harness.' + sys.argv[1])
from oyer_harness import search, library, run_ab, web_ui, mcp_server, ask, cli
assert type(search.__loader__).__name__ == 'SearchLoader'
assert library.SearchEngineV2 is search.SearchEngineV2
"""
        for first in ("library", "run_ab", "search", "harness_v03", "donate", "guided", "mcp_server", "cli"):
            with self.subTest(first=first):
                subprocess.run([sys.executable, "-BS", "-c", code, first], cwd=ROOT / "src",
                               check=True, timeout=10)

    def test_truncated_answer(self):
        self.model.answers = [{}]
        status, _, result = self.post()
        self.assertEqual(status, 200)
        self.assertTrue(result["parse_failed"])
        self.assertIsNone(result["answer"])
        self.assertFalse(result["abstained"])
        self.model.answers = [qa(confidence="low", conclusion=ask.UNKNOWN)]
        self.assertFalse(self.post()[2]["parse_failed"])

    def test_bind(self):
        with self.assertRaises(ValueError):
            web_ui.Server(self.k.index, 0, host="invalid.example")
        self.assertEqual(self.web.server_address, ("127.0.0.1", self.port))

    def test_headers_and_assets(self):
        for path in ("/", "/style.css", "/app.js", "/api/health", "/api/detect-llm",
                     "/api/source", "/../README.md", "/api/ask"):
            status, headers, body = fetch(self.port, path, b"" if path == "/api/ask" else None)
            self.assertEqual(status, 403 if path == "/api/ask" else 404 if path in ("/api/source", "/../README.md") else 200)
            self.assertEqual(headers["Content-Security-Policy"],
                             "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                             "img-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
            for name, value in (("Cache-Control", "no-store"), ("X-Frame-Options", "DENY"),
                                ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer")):
                self.assertEqual(headers[name], value)
            self.assertEqual(self.token in str(body), path == "/")
            if path == "/":
                self.assertIn(ask.DISCLAIMER, body)
                self.assertIn(web_ui.SOURCE_URL, body)
                self.assertIn("변호사법 제109조", body)
                self.assertIn("AGPL-3.0-or-later §13", body)
            if path == "/app.js":
                self.assertNotRegex(body, r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval|new\s+Function")
                self.assertIn("textContent", body)
                for label in ask.LABELS.values():
                    self.assertIn(label, body)

    def test_health_and_detection(self):
        info = fetch(self.port, "/api/health")[2]
        with web_index.open_index(self.k.index) as idx:
            dates = dict(idx.db.execute("SELECT court,max(decided_on) FROM precedents GROUP BY court"))
        self.assertEqual(info, dict(court_dates=dates, ok=True, app="oyer-harness-web", version=web_ui.__version__,
                                    index_loaded=True, cutoff=self.k.exam.cutoff, law_as_of=self.k.exam.law_as_of,
                                    cjk_bias_loaded=False))
        self.assertEqual(fetch(self.port, "/api/detect-llm")[2]["servers"],
                         [dict(name="Mock", base_url=self.url, models=["local", "<b>test</b>"])])
        self.assertEqual(wait_ready.probe(self.port), wait_ready.OURS)
        self.assertEqual(bool(web_ui.Server.allow_reuse_address), os.name != "nt")
        self.assertEqual(wait_ready.probe(self.model.server_port), wait_ready.OTHERS)

    def test_no_external_urls_or_credentials(self):
        with patch.object(ask, "ChatClient", side_effect=AssertionError) as client:
            for url in ("https://example.com/v1", "file:///index", "ftp://localhost", "http://@localhost",
                        "http://localhost:98765", "http://localhost/#x", "http://localhost/v1?x=1",
                        "http://localhost/other", None):
                self.assertEqual(self.post(base_url=url)[0], 400, url)
            client.assert_not_called()
        self.model.redirect = self.url + "/other"
        self.assertEqual(self.post()[0], 502)
        self.assertEqual(len(self.model.requests), 1)

    def test_input_limits(self):
        self.assertEqual(fetch(self.port, "/api/ask", b"x" * 32769, self.headers)[0], 413)
        for bad in (b"[", [], 8, b'{"x":"\\ud800"}', b"[" * 1500):
            self.assertEqual(fetch(self.port, "/api/ask", bad, self.headers)[0], 400)
        for fields in (dict(question=" "), dict(question="a" * 4001), dict(model=12),
                       dict(mode="other"), dict(use_cjk_guard=1), dict(use_cjk_bias=True)):
            self.assertEqual(self.post(**fields)[0], 400)
        self.assertFalse(self.model.requests)

    def test_busy_and_failure_release(self):
        self.model.resume.clear()
        responses = []
        thread = threading.Thread(target=lambda: responses.append(self.post()[0]))
        thread.start()
        try:
            self.assertTrue(self.model.entered.wait(4))
            status, _, body = self.post()
            self.assertEqual(status, 429)
            self.assertIn("error", body)
        finally:
            self.model.resume.set()
            thread.join(10)
        self.assertEqual(responses, [200])
        with patch.object(ask, "solve_ask", side_effect=RuntimeError("internal detail")):
            status, _, body = self.post()
            self.assertEqual(status, 502)
            self.assertNotRegex(str(body), "internal detail|Traceback")
        self.assertFalse(self.web.busy.locked())

    def test_modes_and_quotes(self):
        for mode, make in FORMS.items():
            with self.subTest(mode=mode):
                self.model.answers = [make(STATUTE, NEW, FAKE)]
                status, _, body = self.post(mode=mode, question=FIELD + " 민법 제454조와 2011다90002")
                self.assertEqual(status, 200, body)
                self.assertEqual([c["quote"] for c in body["citations"]], [STATUTE["quote"], NEW["quote"]])
                self.assertEqual(body["answer"]["citations"], body["citations"])
                self.assertEqual(body["unverified_quotes"][0]["reason"], "quote_mismatch")
                self.assertEqual(body["confidence"], body["answer"]["confidence"])
                self.assertIn("elapsed_s", body)
                self.assertEqual(body["disclaimer"], ask.DISCLAIMER)
                self.assertNotIn("responses", body)
                for field in ask.FIELDS[mode]:
                    self.assertTrue(body["answer"][field])

    def test_guard_and_profile(self):
        self.web.bias = {"7": -80}
        self.web.profile = ask.load_profile("qwen4")
        self.model.answers = [qa(STATUTE, conclusion="因此 동의"), qa(STATUTE, conclusion="따라서 동의")]
        body = self.post(use_cjk_bias=True)[2]
        self.assertTrue(body["cjk_guard_triggered"] and body["cjk_guard_accepted"])
        self.assertEqual(body["answer"]["conclusion"], "따라서 동의")
        self.assertEqual(self.model.requests[0]["model"], "local")
        self.assertEqual(self.model.requests[0]["logit_bias"], self.web.bias)
        self.model.answers = [qa(STATUTE, conclusion="因此 동의")]
        self.assertFalse(self.post(use_cjk_guard=False)[2]["cjk_guard_triggered"])
        self.assertNotIn("logit_bias", self.model.requests[-1])

    def test_model_tools_and_dissent(self):
        self.model.answers = [
            {"tool_calls": [{"name": "read_source", "arguments": {"source_key": NEW["source_key"]}}]},
            qa(NEW, DISSENT),
        ]
        result = self.post(question="민법 제454조에 관해 알려주세요.")[2]
        self.assertEqual([x["quote"] for x in result["citations"]], [NEW["quote"]])
        self.assertEqual(result["unverified_quotes"][0]["reason"], "not_law_source")
        self.assertIn(NEW["source_key"], self.model.requests[1]["messages"][-1]["content"])

    def test_abstention(self):
        self.model.answers = [qa(confidence="low", conclusion=ask.UNKNOWN)]
        result = self.post()[2]
        self.assertTrue(result["abstained"])
        self.assertFalse(result["grounded"])
        self.assertEqual(result["citations"], [])

    def test_future_statute_notice(self):
        with contextlib.closing(sqlite3.connect(self.k.index)) as db, db:
            db.execute("UPDATE meta SET value='9999-01-01' WHERE key='law_as_of'")
            db.execute("UPDATE statutes SET effective_from='9999-01-01'")
        self.assertIn("시행 전", self.source(STATUTE["source_key"])[2]["warning"])
        response = self.post()[2]
        self.assertTrue(response["statute_warnings"])
        self.assertIn("시행 전", response["citations"][0]["warning"])

    def test_source_dates_redaction_and_readonly(self):
        with web_index.open_index(self.k.index) as idx:
            self.assertEqual(idx.db.execute("PRAGMA query_only").fetchone()[0], 1)
            with self.assertRaises(sqlite3.OperationalError):
                idx.db.execute("CREATE TABLE blocked(x)")
            for citation in (STATUTE, NEW):
                key = citation["source_key"]
                self.assertEqual(self.source(key)[2]["text"], idx.source(key)["body"])
        with contextlib.closing(sqlite3.connect(self.k.index)) as db, db:
            db.execute("UPDATE statutes SET body=body||' 2099다12345'")
        self.assertNotIn("2099다12345", self.source(STATUTE["source_key"])[2]["text"])
        with contextlib.closing(sqlite3.connect(self.k.index)) as db, db:
            db.execute("UPDATE statutes SET effective_from='2099-01-01'")
            db.execute("UPDATE precedents SET decided_on=?", (self.k.exam.cutoff,))
        for key in (NEW["source_key"], STATUTE["source_key"], "precedent:2000다987654", "unknown", "rule:x"):
            self.assertEqual(self.source(key)[0], 404)

    def test_stdlib_import_startup_and_consultation(self):
        program = """import sys
from oyer_harness import web_ui, mcp_server
assert sys.flags.no_site and 'numpy' not in sys.modules
with web_ui.Server(sys.argv[1], 0) as s:
 print(s.server_port, s.token, flush=True)
 s.timeout = 10
 s.handle_request()
 for thread in __import__('threading').enumerate()[1:]:
  thread.join(10)
"""
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        with subprocess.Popen([sys.executable, "-B", "-S", "-c", program, str(self.k.index)], cwd=ROOT,
                              env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
            line = child.stdout.readline()
            if not line:
                self.fail(child.stderr.read())
            port, token = line.split()
            result = fetch(int(port), "/api/ask", self.data, {"X-Oyer-Token": token})[2]
            self.assertEqual(child.wait(timeout=15), 0)
            self.assertEqual(child.stderr.read(), "")
            self.assertTrue(result["grounded"])

    def test_cli_and_compat_loader(self):
        code = """from oyer_harness._compat311 import load_search
load_search()
from oyer_harness.cli import main
raise SystemExit(main(['web','--help']))"""
        proc = subprocess.run([sys.executable, "-BS", "-c", code], cwd=ROOT / "src",
                              encoding="utf-8", capture_output=True, check=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        for flag in ("--index", "--port", "--deadline", "--no-browser", "--cjk-logit-bias", "--profile", "--no-download"):
            self.assertIn(flag, proc.stdout)

    @skipIf(os.name == "nt", "macOS launcher requires a POSIX shell")
    def test_launcher_checks(self):
        for shell in ("bash", "zsh"):
            if shell == "zsh" and not shutil.which(shell):
                continue
            subprocess.run([shell, "-n", str(ROOT / "start-mac.command")], check=True)
        folder = self.d / "sample folder"
        folder.mkdir()
        for name in ("tools", "launch", "src"):
            shutil.copytree(ROOT / name, folder / name)
        cmd = shutil.copy2(ROOT / "start-mac.command", folder)
        env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
        for key in ("OYER_WEB_INDEX", "OYER_WEB_PORT", "OYER_NO_AUTO_DOWNLOAD"):
            env.pop(key, None)

        def check(expected, **options):
            p = subprocess.run([cmd, "--check"], env=env | options, text=True, capture_output=True, timeout=10)
            self.assertEqual(p.returncode, expected, p.stdout + p.stderr)
            self.assertNotIn("Traceback", p.stderr)

        check(1)
        # 답할 사람이 없거나 껐으면 접속하지 않고 받는 법만 알린다
        for flags, word in (([], "download-db"), (["--no-download"], "꺼져 있습니다")):
            p = subprocess.run([cmd, *flags], env=env, stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=10)
            self.assertEqual((p.returncode, p.stderr), (1, ""))
            self.assertIn(word, p.stdout)
        self.assertFalse((folder / "data").exists())
        self.assertEqual(subprocess.run([cmd, "--other"], env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=10).returncode, 2)
        check(0, OYER_WEB_INDEX=str(self.k.index))
        check(2, OYER_WEB_PORT="65536")
        data = folder / "data"
        data.mkdir()
        # 배포한 색인이 아닌 파일은 어떤 이름으로 놓아도 자동으로 열지 않는다. 직접 지정하면 연다
        for name in ("legal_search.db", "legal_search_20270101-c.db"):
            shutil.copy2(self.k.index, data / name)
            check(1)
        check(0, OYER_WEB_INDEX=str(self.k.index))

    @skipIf(os.name != "nt", "Windows 의 배치 파일을 돌린다")
    def test_windows_launcher_flags(self):
        """py 가 있을 때와 없을 때 모두 --check 와 --no-download 가 전해지고, 모르는 인자는 거부한다."""
        folder = self.d / "sample folder"
        folder.mkdir()
        for name in ("tools", "launch", "src"):
            shutil.copytree(ROOT / name, folder / name)
        bat = shutil.copy2(ROOT / "start-windows.bat", folder)
        base = {k: v for k, v in os.environ.items() if not k.startswith("OYER_")}
        with socket.socket() as spare:
            spare.bind(("127.0.0.1", 0))
            base["OYER_WEB_PORT"] = str(spare.getsockname()[1])
        system = os.path.join(os.environ["SystemRoot"], "System32")
        for path in (os.environ["PATH"], os.pathsep.join((str(Path(sys.executable).parent), system))):
            env = {k: v for k, v in base.items() if k.upper() != "PATH"} | {"PATH": path}

            def go(*flags, **more):
                p = subprocess.run(["cmd", "/d", "/c", Path(bat).name, *flags], cwd=folder, env=env | more, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
                return p.returncode, p.stdout.decode("utf-8", "replace")
            for flags in (["--check"], ["--no-download", "--check"], ["--check", "--no-download"]):
                self.assertEqual(go(*flags, OYER_WEB_INDEX=str(self.k.index))[0], 0, flags)
            self.assertEqual(go("--check")[0], 1)
            code, out = go("--no-download")
            self.assertEqual((code, "꺼져 있습니다" in out), (1, True), out)
            code, out = go("a&b file.db")  # 공백을 넣어 cmd에 따옴표로 묶인 인자 하나를 준다
            self.assertEqual((code, "Supported options" in out), (1, True), out)

    def test_windows_encoding(self):
        bat = (ROOT / "start-windows.bat").read_bytes().decode("ascii")
        self.assertIn("\r\n", bat)
        self.assertNotRegex(bat.replace("\r\n", ""), r"[\r\n]")
        # 끌어다 놓은 파일의 경로가 명령이 되지 않게, 받은 인자는 따옴표 안에서 견주기만 하고 정해 둔 두 글만 넘긴다
        self.assertEqual(sorted(re.findall(r"%~?\w+%?", bat)), sorted(["%~1"] * 3 + ["%~dp0"] + ["%CHECK%", "%NODOWNLOAD%"] * 2))
        self.assertEqual(re.findall(r'if "%~1"=="([^"]*)" goto \w+\r\n', bat), ["", "--check", "--no-download"])
        self.assertEqual(re.findall(r'set "([^"]*)"', bat), ["CHECK=", "NODOWNLOAD=", "CHECK=--check", "NODOWNLOAD=--no-download"])
        self.assertEqual(re.findall(r"(\S+)(?: -3)? -IBS -X utf8 tools\\launch_windows\.py %CHECK% %NODOWNLOAD%\r\n", bat), ["py", "python"])
        for label in set(re.findall(r"goto (\w+)", bat)):
            self.assertEqual(bat.count(f"\r\n:{label}\r\n"), 1, label)
        for name in ("nodata", "nopython", "portbusy"):
            self.assertTrue((ROOT / "launch" / (name + ".txt")).read_text(encoding="utf-8").strip())
