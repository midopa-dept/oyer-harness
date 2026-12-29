"""국가법령정보센터 Open API(DRF) 판례 클라이언트. 표준 라이브러리만 쓴다.

인증값(OC)은 요청 주소에만 들어가고 로그·예외·저장 자료에는 남기지 않는다. 요청 간격과 재시도를 지키고,
대법원 판례 가운데 선고일이 시점 상한(cutoff) 앞인 것만 돌려준다.
"""

import datetime
import html
import http.client
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from .common import EXAM_CUTOFF, in_time

BASE = "https://www.law.go.kr/DRF/"
MAX_BYTES = 32 * 1024 * 1024
BACKOFF = (1, 2, 4)
OC_ENV = "LAW_GO_KR_OC"


class LawApiError(Exception):
    """호출 실패. 메시지에 OC 가 들어가지 않는다."""


class LawApiAuthError(LawApiError):
    """인증 실패. 더 불러도 소용없으므로 부르는 쪽이 멈춘다."""


class NotFound404(LawApiError):
    """HTTP 404. 글이 없는 것일 수도, 서버가 막는 것일 수도 있다(가르는 일은 collect 가 한다)."""


AUTH_RE = re.compile(r"인증|검증에\s*실패|사용자\s*정보|등록되지|미등록|권한")


def plain(raw: bytes) -> str:
    """오류 안내로 보이는 응답의 앞부분을 글로."""
    return " ".join(re.sub(r"<[^>]+>", " ", raw[:4000].decode("utf-8", "replace")).split())


def load_oc() -> str:
    """환경변수 LAW_GO_KR_OC 하나만 본다. 없으면 빈 문자열이고, LawClient 가 망을 쓰기 전에 멈춘다."""
    return os.environ.get(OC_ENV, "").strip()


def _iso(s: str | None) -> str | None:
    """달력에 있는 날짜만 YYYY-MM-DD 로. 연도가 네 자리가 아니거나 없는 날이면 None."""
    d = re.findall(r"\d+", s or "")
    if len(d) == 1 and len(d[0]) == 8:
        d = [d[0][:4], d[0][4:6], d[0][6:]]
    if len(d) != 3 or len(d[0]) != 4:
        return None
    try:
        return datetime.date(*map(int, d)).isoformat()
    except (ValueError, OverflowError):
        return None


def _clean(s: str | None) -> str | None:
    t = re.sub(r"<br\s*/?>|</p\s*>|</div\s*>|</li\s*>", "\n", s or "", flags=re.I)
    t = html.unescape(re.sub(r"<[^>]+>", "", t))
    return "\n".join(x for x in (" ".join(y.split()) for y in t.splitlines()) if x) or None


def _case_no(s: str) -> str:
    return re.sub(r"\s+", "", s)


class LawClient:
    def __init__(self, oc: str, *, rate_per_sec: float = 2.0, timeout: float = 30.0, opener=None, sleep=time.sleep, clock=time.monotonic):
        if not oc:
            raise LawApiAuthError(f"OC 가 없다: 환경변수 {OC_ENV} 를 설정한다")
        self._oc = oc
        self._gap = 1.0 / rate_per_sec
        self._timeout = timeout
        self._open = opener or (lambda req, t: urllib.request.urlopen(req, timeout=t))
        self._sleep, self._clock = sleep, clock
        self._last: float | None = None
        self.calls = 0

    def __repr__(self) -> str:
        return "LawClient(oc=***)"

    def redact(self, s: str) -> str:
        for v in sorted({self._oc, urllib.parse.quote(self._oc, safe=""), urllib.parse.quote_plus(self._oc)}, key=len, reverse=True):
            s = s.replace(v, "***")
        return re.sub(r"(OC=)[^&\s\"'<>]*", r"\1***", s, flags=re.I)

    def _before_call(self) -> None:
        """HTTP 요청(재시도 포함) 하나를 보내기 직전. 호출 예산을 세는 쪽이 갈아 끼운다."""

    def _send(self, endpoint: str, params: dict) -> bytes:
        """간격과 재시도를 지켜 한 번 부르고 응답 바이트를 돌려준다."""
        url = f"{BASE}{endpoint}?" + urllib.parse.urlencode([("OC", self._oc), ("type", "XML"), *((k, str(v)) for k, v in params.items())])
        problem = ""
        for attempt in range(len(BACKOFF) + 1):
            self._before_call()
            if attempt:
                self._sleep(BACKOFF[attempt - 1])
            if self._last is not None:
                self._sleep(max(0.0, self._last + self._gap - self._clock()))
            self._last = self._clock()
            self.calls += 1
            try:
                with self._open(urllib.request.Request(url, headers={"User-Agent": "oyer-harness"}), self._timeout) as r:
                    raw = r.read(MAX_BYTES + 1)
                break
            except urllib.error.HTTPError as e:
                code = e.code
                e.close()
                if code in (401, 403):
                    raise LawApiAuthError(f"HTTP {code}") from None
                if code < 500:
                    raise (NotFound404 if code == 404 else LawApiError)(f"HTTP {code}") from None
                problem = f"HTTP {code}"
            except (http.client.HTTPException, OSError) as e:  # URLError·시간 초과·연결 끊김
                problem = type(e).__name__
        else:
            raise LawApiError(f"재시도 끝: {problem}")
        if len(raw) > MAX_BYTES or b"<!ENTITY" in raw[:8192]:
            raise LawApiError("읽지 않는 응답")
        return raw

    def _get(self, endpoint: str, params: dict) -> ET.Element:
        raw = self._send(endpoint, params)
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            root = None
        if root is None or root.tag not in ("PrecSearch", "PrecService"):
            if AUTH_RE.search(plain(raw)):
                raise LawApiAuthError("인증 실패로 보이는 응답")
            raise LawApiError("예상하지 못한 응답")
        return root

    def search(self, query: str | None = None, *, case_no: str | None = None, cutoff: str = EXAM_CUTOFF, display: int = 5) -> list[dict]:
        """대법원 판례 목록 [{seq, case_no, decided_on}]. query 는 본문 검색."""
        p = {"target": "prec", "curt": "대법원", "display": display, "page": 1, "prncYd": f"19000101~{cutoff.replace('-', '')}"}
        if case_no:
            p["nb"] = case_no
        if query:
            p.update(query=query, search=2)
        out = []
        for el in self._get("lawSearch.do", p).findall("prec"):
            seq, no, day = (el.findtext(k) or "" for k in ("판례일련번호", "사건번호", "선고일자"))
            day = _iso(day)
            if seq.strip() and no.strip() and in_time(day, cutoff):
                out.append({"seq": seq.strip(), "case_no": _case_no(html.unescape(no)), "decided_on": day})
        return out

    def precedent(self, seq: str, *, cutoff: str = EXAM_CUTOFF) -> dict | None:
        """판례 한 건의 원문. 대법원이 아니거나 선고일이 없거나 상한 앞이 아니거나 전문이 없으면 None."""
        el = self._get("lawService.do", {"target": "prec", "ID": seq})
        day = _iso(el.findtext("선고일자"))
        court = " ".join((el.findtext("법원명") or "").split())
        content = _clean(el.findtext("판례내용"))
        no = _case_no(html.unescape(el.findtext("사건번호") or ""))
        if not in_time(day, cutoff) or court != "대법원" or not content or not no:
            return None
        name = _clean(el.findtext("사건명")) or no
        part = {k: _clean(el.findtext(k)) for k in ("판시사항", "판결요지", "참조조문", "참조판례")}
        url = f"https://www.law.go.kr/LSW/precInfoP.do?precSeq={seq}&mode=0"
        y, m, d = (int(x) for x in day.split("-"))
        blocks = [f"# {name} [{court} {y}. {m}. {d}. 선고 {no} {_clean(el.findtext('판결유형')) or '판결'}]", f"출처: {url}"]
        for k, v in (*part.items(), ("전문", content)):
            if v:
                blocks += [f"【{k}】", v]
        clean = lambda s: self.redact(s) if s else s  # noqa: E731
        return {"case_no": no, "case_name": clean(name), "court": court, "decided_on": day, "holdings": clean(part["판시사항"]),
                "summary": clean(part["판결요지"]), "ref_articles": clean(part["참조조문"]), "ref_cases": clean(part["참조판례"]),
                "body": clean("\n\n".join(blocks) + "\n"), "source": url}
