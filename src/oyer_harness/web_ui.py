"""Local legal search and citation verification. No site packages or credentials required."""
import argparse
from concurrent.futures import Future
import html
import io
import ipaddress
import http.client
import json
import os
import re
import secrets
import socket
import sqlite3
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from . import __version__, ask, download, web_index
from .corpus import check_path
from .mcp_server import statute_dates

SOURCE_URL = "https://github.com/midopa-dept/oyer-harness"
HOST = "127.0.0.1"
PORT = 8797
PROBES = ((1234, "LM Studio"), (11434, "Ollama"), (8080, "llama-server"))
ASSETS = Path(__file__).with_name("web")
TYPES = {"/": "text/html", "/app.js": "text/javascript", "/style.css": "text/css"}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
       "img-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
MAX_BODY = 32 * 1024


def detect(probes):
    servers = []
    for port, name in probes:
        conn = http.client.HTTPConnection(HOST, port, timeout=0.6)
        try:
            conn.request("GET", "/v1/models")
            reply = conn.getresponse()
            if reply.status != 200:
                continue
            raw = reply.read(262145)
            if len(raw) > 262144:
                continue
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("data"), list):
                continue
            models = [item["id"] for item in data["data"][:128]
                      if isinstance(item, dict) and isinstance(item.get("id"), str)
                      and item["id"].strip() and len(item["id"]) <= 512]
            servers.append(dict(name=name, base_url=f"http://{HOST}:{port}/v1", models=models))
        except (ValueError, RecursionError, OSError, http.client.HTTPException):
            continue
        finally:
            conn.close()
    return servers


def valid_url(url):
    if not isinstance(url, str) or ask.url_problem(url, local_only=True):
        return False
    # Restrict local-only further to loopback and RFC1918, excluding shared space.
    parsed = urlsplit(url)
    host = parsed.hostname
    if host != "localhost":
        ip = ipaddress.ip_address(host)
        if not ip.is_loopback and not ip.is_private:
            return False
    authority = f"[{host}]" if ":" in host else host
    if parsed.port is not None:
        authority += f":{parsed.port}"
    return (parsed.netloc.lower() == authority and parsed.port != 0
            and parsed.path in ("", "/", "/v1", "/v1/"))


class Consultation:
    """One monotonic budget for retrieval, generation, retries and correction."""

    def __init__(self, seconds):
        self.end = time.monotonic() + seconds
        self.cancelled = threading.Event()
        self.socket = None

    def remaining(self):
        seconds = self.end - time.monotonic()
        if seconds <= 0 or self.cancelled.is_set():
            raise TimeoutError
        return seconds

    def sleep(self, seconds):
        self.cancelled.wait(min(seconds, self.remaining()))
        self.remaining()

    def run(self, solve, data):
        result = Future()

        def work():
            try:
                result.set_result(solve(data, self))
            except Exception as exc:
                result.set_exception(exc)

        threading.Thread(target=work, daemon=True).start()
        try:
            return result.result(timeout=self.remaining())
        except TimeoutError:
            self.cancelled.set()
            # A socket timeout alone resets every time another byte arrives.
            sock = self.socket
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            raise

    def open(self, request, timeout):
        # Direct connections only, with no proxies, redirects or ambient auth.
        url = urlsplit(request.full_url)
        connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        port = url.port if url.port is not None else (443 if url.scheme == "https" else 80)
        conn = connection(url.hostname, port, timeout=min(timeout, self.remaining()))
        try:
            conn.connect()
            self.socket = conn.sock
            self.remaining()
            conn.request("POST", url.path, request.data, dict(request.header_items()))
            with conn.getresponse() as response:
                limit = 2 * 1024 * 1024
                raw = response.read(limit + 1)
                self.remaining()
                if len(raw) > limit:
                    raise ask.LLMError("모델 응답 크기 초과")
                if not 200 <= response.status < 300:
                    raise HTTPError(request.full_url, response.status, response.reason,
                                    response.headers, io.BytesIO(raw))
                return io.BytesIO(raw)
        finally:
            self.socket = None
            conn.close()


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"  # Windows에서는 켜면 두 서버가 같은 포트를 나눠 잡을 수 있다

    def __init__(self, index, port=PORT, *, host=HOST, probes=PROBES, profile=None, bias=None, deadline_s=300):
        if host != HOST:
            raise ValueError("127.0.0.1 전용 서버입니다.")
        self.index = check_path(index)
        with web_index.open_index(self.index) as db:
            self.health = dict(ok=True, app="oyer-harness-web", version=__version__,
                               index_loaded=True, cutoff=db.cutoff, law_as_of=db.as_of, court_dates=db.court_dates,
                               cjk_bias_loaded=bool(bias))
        self.profile, self.bias, self.probes = profile, bias, probes
        self.token = secrets.token_urlsafe(32)
        self.deadline_s = deadline_s
        self.busy = threading.Lock()
        super().__init__((HOST, port), Handler)
        self.hosts = (f"{HOST}:{self.server_port}", f"localhost:{self.server_port}")

    def server_bind(self):
        # HTTPServer.server_bind calls getfqdn, which can trigger a resolver lookup.
        from socketserver import TCPServer
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address

    def consult(self, data):
        return Consultation(self.deadline_s).run(self._solve, data)

    def _solve(self, data, budget):
        profile = self.profile
        options = ask.client_values(argparse.Namespace(model=data["model"], max_tokens=None), profile)
        options["model"] = data["model"].strip()
        llm = ask.ChatClient(data["base_url"], opener=budget.open, sleep=budget.sleep,
                             logit_bias=self.bias if data.get("use_cjk_bias") else None,
                             phases=profile.phases if profile else None, **options)
        start = time.monotonic()
        with web_index.open_index(self.index) as db:
            db.db.set_progress_handler(budget.cancelled.is_set, 1000)
            library = web_index.WebLibrary(db)
            row = ask.solve_ask(data["question"].strip(), llm, library,
                                mode=data.get("mode", "qa"), recall_fn=web_index.recall,
                                cjk_guard=data.get("use_cjk_guard", True), phases=bool(profile),
                                max_turns=profile.max_turns if profile else ask.DEFAULT_TURNS,
                                calls_per_turn=profile.max_tool_calls_per_turn if profile else ask.MAX_TOOL_CALLS_PER_TURN)
            answer = row["answer"] or {}
            for citation in answer.get("citations", []):
                if citation["source_key"].startswith("statute:"):
                    citation.update(statute_dates(db.source(citation["source_key"])))
        public = {k: row[k] for k in ("answer", "unverified_quotes", "grounded", "abstained",
                                       "cjk_guard_triggered", "cjk_guard_accepted", "all_verified")}
        return dict(public, statute_warnings=library.warnings, parse_failed=row["answer"] is None, citations=answer.get("citations", []), confidence=answer.get("confidence", "low"),
                    elapsed_s=round(time.monotonic() - start, 2), disclaimer=ask.DISCLAIMER)


class Handler(BaseHTTPRequestHandler):
    server_version = "oyer-harness-web"
    sys_version = ""
    timeout = 10

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError):
            # A client can leave before the request line or headers arrive.
            self.close_connection = True

    def log_message(self, *args):
        pass  # Keep questions, source keys and client data out of logs.

    def end_headers(self):
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        if getattr(self, "path", None) == "/":
            self.send_header("Link", f'<{SOURCE_URL}>; rel="related"; title="AGPL-3.0-or-later Corresponding Source"')
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def respond(self, code, body, kind="application/json"):
        if kind == "application/json":
            body = json.dumps(body, allow_nan=False)
        raw = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def error(self, code, message):
        self.respond(code, {"error": message})

    def parse_request(self):
        if not super().parse_request():
            return False
        host = self.headers.get("Host")
        if (host not in self.server.hosts or len(self.headers.get_all("Host", [])) != 1
                or self.headers.get_all("Origin", []) not in ([], ["http://" + host])
                or self.headers.get("Sec-Fetch-Site") == "cross-site"):
            self.error(403, "이 컴퓨터의 검색 창에서만 사용할 수 있습니다.")
            return False
        return True

    def do_GET(self):
        try:
            self.get_resource()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            self.error(500, "자료를 읽지 못했습니다. 검색 색인을 확인하세요.")

    def get_resource(self):
        path, _, query = self.path.partition("?")
        if path in TYPES:
            asset = ASSETS / ("index.html" if path == "/" else path[1:])
            body = asset.read_text(encoding="utf-8")
            if path == "/":
                body = body.replace("{{TOKEN}}", self.server.token).replace("{{NOTICE}}", html.escape(ask.DISCLAIMER))
            return self.respond(200, body, TYPES[path])
        if path == "/api/health":
            return self.respond(200, self.server.health)
        if path == "/api/detect-llm":
            return self.respond(200, {"servers": detect(self.server.probes)})
        if path == "/api/source":
            keys = parse_qs(query).get("key", [])
            if len(keys) == 1 and len(keys[0]) <= 512:
                key = keys[0]
                with web_index.open_index(self.server.index) as index:
                    row = index.source(key)
                    if row:
                        canonical = ("precedent:" + row["case_no"] if "case_no" in row.keys()
                                     else f"statute:{row['law']}:{row['article']}")
                        if canonical == key and index.safe(key) == key:
                            return self.respond(200, dict(source_key=key, text=index.safe(row["body"]), **statute_dates(row)))
        self.error(404, "원문이나 요청한 페이지를 찾지 못했습니다.")

    def do_POST(self):
        try:
            self.post_question()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass  # The client left while the consultation was running.

    def post_question(self):
        tokens = self.headers.get_all("X-Oyer-Token", [])
        if len(tokens) != 1 or not secrets.compare_digest(tokens[0].encode(), self.server.token.encode()):
            return self.error(403, "페이지를 새로 고친 뒤 다시 시도하세요.")
        if self.path != "/api/ask":
            return self.error(404, "요청한 기능이 없습니다.")
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                or not re.fullmatch("[0-9]+", lengths[0])):
            return self.error(400, "요청 길이가 올바르지 않습니다.")
        if len(lengths[0]) > 8 or int(lengths[0]) > MAX_BODY:
            return self.error(413, "질문을 줄여 주세요. 요청은 32 KiB까지 가능합니다.")
        try:
            raw = self.rfile.read(int(lengths[0]))
            if len(raw) != int(lengths[0]):
                raise ValueError
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError
            for key, size in (("question", 4000), ("model", 512)):
                value = data.get(key)
                if not isinstance(value, str) or not value.strip() or len(value) > size:
                    raise ValueError
                value.encode("utf-8")
            if "\0" in data["question"] or not any(c.isalnum() for c in data["question"]):
                return self.error(400, "질문에 검색할 글자나 숫자를 넣고 제어 문자를 제거하세요.")
            if data.get("mode", "qa") not in ask.MODES or any(
                    type(data.get(k, False)) is not bool for k in ("use_cjk_guard", "use_cjk_bias")):
                raise ValueError
            if not valid_url(data.get("base_url")):
                return self.error(400, "로컬 모델 서버 주소를 확인하세요.")
            if data.get("use_cjk_bias") and not self.server.bias:
                return self.error(400, "토큰 억제 파일을 불러오지 않았습니다.")
        except (ValueError, RecursionError):
            return self.error(400, "질문은 1~4,000자입니다. 모델과 입력값을 확인하세요.")
        if not self.server.busy.acquire(blocking=False):
            return self.error(429, "다른 검색이 진행 중입니다. 끝난 뒤 다시 시도하세요.")
        # Free the slot before writing any response, including 502 and 504.
        try:
            try:
                result = self.server.consult(data)
            finally:
                self.server.busy.release()
        except TimeoutError:
            return self.error(504, "검색 제한 시간이 지났습니다. 질문을 줄이거나 모델 상태를 확인하세요.")
        except Exception:
            return self.error(502, "답변을 받지 못했습니다. 모델과 로컬 서버를 확인하세요.")
        self.respond(200, result)


def deadline_seconds(value):
    seconds = float(value)
    if not 0 < seconds <= 3600:
        raise argparse.ArgumentTypeError("검색 제한 시간은 0초 초과 3600초 이하여야 합니다.")
    return seconds


def add_arguments(parser):
    parser.add_argument("--deadline", type=deadline_seconds, default=os.getenv("OYER_WEB_DEADLINE", "300"),
                        metavar="SECONDS", help="검색 제한 시간 (OYER_WEB_DEADLINE, 기본 300초, 최대 3600초)")
    parser.add_argument("--index", type=Path, help="직접 고른 검색 색인. 배포한 파일과 대조하지 않는다. 없으면 data 폴더의 배포 색인을 확인해 쓰고, 거기에도 없으면 내려받을지 묻는다")
    parser.add_argument("--index-checked", action="store_true", help=argparse.SUPPRESS)  # 실행 파일이 먼저 확인하고 알렸다
    parser.add_argument("--no-download", action="store_true", help=f"색인이 없어도 내려받기를 권하지 않는다 ({download.OPT_OUT}=1 과 같다)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--profile", help="모델 생성 설정 (모델 ID는 화면에서 선택)")
    parser.add_argument("--cjk-logit-bias", type=Path, help="토큰 억제 JSON 파일")


CUSTOM = "직접 지정한 색인을 엽니다. 배포한 파일과 대조하지 않았습니다."


def pick_index(args):
    """직접 준 색인은 그대로 쓰되 대조하지 않았다고 알린다. 주지 않으면 기본 폴더의 배포 색인만 확인해서 쓴다."""
    if args.index is not None:
        index = check_path(args.index)
        if not args.index_checked:
            print(CUSTOM, flush=True)
        return index
    folder = download.default_folder()
    check_path(folder)
    return download.default_index(folder, no_download=args.no_download)


def run(args):
    try:
        if not 1 <= args.port <= 65535:
            raise ValueError
        index = pick_index(args)
        if index is None:
            return 2
        bias = ask.load_bias(check_path(args.cjk_logit_bias)) if args.cjk_logit_bias else None
        profile = ask.load_profile(args.profile) if args.profile else None
        with Server(index, args.port, bias=bias, profile=profile, deadline_s=args.deadline) as server:
            url = f"http://{HOST}:{server.server_port}/"
            print(f"oyer-harness  {url}  종료하려면 Ctrl+C를 누르세요.", flush=True)
            if not args.no_browser:
                threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except (KeyError, ValueError, OSError, sqlite3.Error):
        print("시작할 수 없습니다. 포트, 검색 색인 및 설정 파일을 확인하세요.", file=sys.stderr)
        return 2
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
