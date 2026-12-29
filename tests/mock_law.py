"""시험이 쓰는 가짜 국가법령정보센터와 가짜 파일 서버. 판결·법령은 지어낸 것이고, 127.0.0.1 밖으로 나가지 않는다."""

import contextlib
import http.server
import io
import re
import urllib.error
import urllib.parse
import urllib.request
from xml.sax.saxutils import escape

OC = "mock-user+1"


def http_error(code):
    return urllib.error.HTTPError("https://example.invalid/", code, "x", {}, None)


def sc(seq, day, no=None, **kw):
    return {"seq": str(seq), "no": no or f"{day[:4]}다{seq}", "day": day, "name": f"모의 {seq}", **kw}


def cc(seq, day, sign="마", panel="430201", **kw):
    return {"seq": str(seq), "no": f"{day[:4]}헌{sign}{seq}", "day": day, "name": f"모의 {seq}", "panel": panel, **kw}


def law(name, law_id, *versions, kind="법률"):
    """versions: (일련번호, 시행일, 현행연혁, 제개정구분, {조: 글})"""
    return {"name": name, "law_id": law_id, "kind": kind, "versions": [{"mst": str(m), "eff": e, "status": s, "revision": r, "arts": a} for m, e, s, r, a in versions]}


class MockLaw:
    """요청 주소를 읽어 목록·본문 XML 을 내는 가짜 법령정보센터.

    prec·detc: [{seq, no, day, name, …}] · laws: [{name, law_id, kind, versions: [{mst, eff, status, revision, arts: {조: 글}}]}]
    fault(kind, params, n): 예외나 바이트를 돌려주면 그것으로 답한다. kind 는 'prec-list'·'prec'·'detc-list'·'detc'·'law-list'·'law' 다.
    """

    def __init__(self, prec=(), detc=(), laws=(), *, fault=None, ignore_days=False):
        self.rows = {"prec": list(prec), "detc": list(detc)}
        self.laws, self.fault, self.ignore_days = list(laws), fault, ignore_days
        self.calls: list[tuple[str, dict]] = []

    def count(self, kind: str) -> int:
        return sum(k == kind for k, _ in self.calls)

    def __call__(self, req, timeout=None):
        url = urllib.parse.urlsplit(req.full_url)
        q = dict(urllib.parse.parse_qsl(url.query))
        what = "law" if q["target"] in ("law", "eflaw") else q["target"]
        kind = what + ("-list" if url.path.endswith("lawSearch.do") else "")
        self.calls.append((kind, q))
        got = self.fault(kind, q, len(self.calls)) if self.fault else None
        if isinstance(got, BaseException):
            raise got
        return io.BytesIO(got if got is not None else getattr(self, "_" + kind.replace("-", "_"))(q).encode())

    def _page(self, q, rows):
        n, size = int(q.get("page", 1)), int(q["display"])
        return rows[(n - 1) * size:n * size]

    def _cases(self, q, tag, root, keys, days):
        a, b = (f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in q[days].split("~"))
        hit = [r for r in self.rows[q["target"]] if (self.ignore_days or a <= r["day"] <= b) and ("JO" not in q or q["JO"] in r.get("refs", ""))]
        hit.sort(key=lambda r: (r["day"], r["seq"]), reverse=q.get("sort", "ddes") == "ddes")
        body = "".join("<{0}>{1}<{2}>/DRF/lawService.do?OC={3}&amp;ID={4}</{2}></{0}>".format(
            tag, "".join(f"<{k}>{escape(v)}</{k}>" for k, v in zip(keys, (r["seq"], r["no"], r["day"].replace("-", "."), r["name"]))), "판례상세링크", q["OC"], r["seq"]) for r in self._page(q, hit))
        return f"<{root}><totalCnt>{len(hit)}</totalCnt>{body}</{root}>"

    def _prec_list(self, q):
        return self._cases(q, "prec", "PrecSearch", ("판례일련번호", "사건번호", "선고일자", "사건명"), "prncYd")

    def _detc_list(self, q):
        return self._cases(q, "Detc", "DetcSearch", ("헌재결정례일련번호", "사건번호", "종국일자", "사건명"), "edYd")

    def _item(self, q, root, fields):
        r = next((r for r in self.rows[q["target"]] if r["seq"] == q["ID"]), None)
        if r is None:
            return "<Law>일치하는 판례가 없습니다.</Law>"
        return f"<{root}>" + "".join(f"<{k}><![CDATA[{v}]]></{k}>" for k, v in fields(r).items()) + f"</{root}>"

    def _prec(self, q):
        return self._item(q, "PrecService", lambda r: {
            "판례정보일련번호": r["seq"], "사건번호": r["no"], "선고일자": r.get("detail_day", r["day"]).replace("-", ""), "사건명": r["name"], "법원명": r.get("court", "대법원"), "판결유형": "판결",
            "판시사항": r.get("issues", "모의 쟁점의 성립 여부(적극)"), "판결요지": r.get("holding", "모의 판결요지다."), "참조조문": r.get("refs", "민법 제750조"), "참조판례": r.get("cases", ""),
            "판례내용": r.get("body", "【주 문】<br/>상고를 기각한다.<br/>【이 유】<br/>모의 이유의 글이다.")})

    def _detc(self, q):
        return self._item(q, "DetcService", lambda r: {
            "헌재결정례일련번호": r["seq"], "사건번호": r["no"], "종국일자": r.get("detail_day", r["day"]).replace("-", ""), "사건명": r["name"], "사건종류명": "헌마",
            "재판부구분코드": r.get("panel", "430201"), "판시사항": r.get("issues", "모의 조항의 위헌 여부(소극)"), "결정요지": r.get("holding", "모의 결정요지다."),
            "전문": r.get("body", "【주 문】<br/>기각한다.<br/>【이 유】<br/>모의 이유의 글이다."), "참조조문": r.get("refs", "헌법 제10조"), "참조판례": "", "심판대상조문": ""})

    def _law_list(self, q):
        rows = [(law, v) for law in self.laws for v in law["versions"] if (q["LID"] == law["law_id"] if "LID" in q else q["query"].replace(" ", "") in law["name"].replace(" ", ""))]
        body = "".join("<law>" + "".join(f"<{k}>{escape(x)}</{k}>" for k, x in (
            ("법령일련번호", v["mst"]), ("현행연혁코드", v["status"]), ("법령명한글", v.get("name", law["name"])), ("법령ID", law["law_id"]), ("시행일자", v["eff"].replace("-", "")),
            ("제개정구분명", v.get("revision", "일부개정")), ("법령구분명", law.get("kind", "법률")))) + "</law>" for law, v in self._page(q, rows))
        return f"<LawSearch><totalCnt>{len(rows)}</totalCnt>{body}</LawSearch>"

    def _law(self, q):
        law, v = next(((law, v) for law in self.laws for v in law["versions"] if v["mst"] == q["MST"] and q.get("efYd", v["eff"].replace("-", "")) == v["eff"].replace("-", "")), (None, None))
        if v is None:
            return "<Law>일치하는 법령이 없습니다.</Law>"
        units = ""
        for label, text in v["arts"].items():
            n, br = re.fullmatch(r"제(\d+)조(?:의(\d+))?", label).groups()
            units += (f"<조문단위><조문번호>{n}</조문번호><조문가지번호>{br or ''}</조문가지번호><조문여부>조문</조문여부><조문제목>모의</조문제목>"
                      f"<조문시행일자>{v['eff'].replace('-', '')}</조문시행일자><조문내용><![CDATA[{label}(모의) {text}]]></조문내용></조문단위>")
        return (f"<법령><기본정보><법령ID>{law['law_id']}</법령ID><공포일자>{v['eff'].replace('-', '')}</공포일자><공포번호>1</공포번호><법령명_한글>{v.get('name', law['name'])}</법령명_한글>"
                f"<시행일자>{v['eff'].replace('-', '')}</시행일자><법종구분>{law.get('kind', '법률')}</법종구분><제개정구분>{v.get('revision', '일부개정')}</제개정구분></기본정보><조문>{units}</조문></법령>")


@contextlib.contextmanager
def serve(files: dict, laws: MockLaw | None = None):
    """메모리 HTTP 서버. files 는 {경로: 바이트 | 상태 코드 | 부를 것}, /DRF/ 아래는 laws 가 답한다. (주소, 받은 경로들)을 준다."""
    seen: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            path = urllib.parse.unquote(self.path)
            seen.append(path.split("?")[0])
            got = files.get(path)
            got = got() if callable(got) else got
            if laws is not None and path.startswith("/DRF/"):
                try:
                    got = laws(urllib.request.Request("http://x" + self.path)).read()
                except urllib.error.HTTPError as e:
                    got = e.code
                    e.close()
            if got is None or isinstance(got, int):
                self.send_response(got or 404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body, size = got if isinstance(got, tuple) else (got, len(got))  # (바이트, 거짓 길이) 면 중간에 끊긴 응답이다
            self.send_response(200)
            self.send_header("Content-Length", str(size))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    with memory_http(Handler) as base:
        yield base, seen


@contextlib.contextmanager
def memory_http(handler):
    """Exercise HTTP framing and urllib handlers without a listening socket."""
    from unittest.mock import patch

    class Connection:
        def __init__(self, address, *args, **kwargs):
            if address != ("127.0.0.1", 8080):
                raise AssertionError("unexpected HTTP destination")
            self.request = io.BytesIO()
            self.response = io.BytesIO()

        def setsockopt(self, *args):
            pass

        def sendall(self, data):
            self.request.write(data)

        def makefile(self, mode, *args):
            InMemory(self, ("127.0.0.1", 8080), None)
            return io.BytesIO(self.response.getvalue())

        def close(self):
            pass

    class InMemory(handler):
        def setup(self):
            self.request.request.seek(0)
            self.rfile, self.wfile = self.request.request, self.request.response

        def finish(self):
            pass

    with patch("socket.create_connection", Connection):
        yield "http://127.0.0.1:8080"


def through(base: str, real: str):
    """수집기의 요청 주소를 가짜 서버로 돌리는 opener. 프록시를 거치지 않는다."""
    o = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return lambda req, t: o.open(urllib.request.Request(req.full_url.replace(real, base + "/DRF/")), timeout=t)
