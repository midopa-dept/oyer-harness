"""oyer ask: 자유 질문에 법령·판례 원문을 찾아 답하고, 답의 인용을 원문과 글자 그대로 대조한다.

  oyer ask "질문" [--mode qa|study|adversarial] [--local-only]
  oyer ask --questions-file 질문.jsonl --out-jsonl 답.jsonl [--resume]

순서: 자동 조회 → 도구 루프(기본 4턴) → 구조화한 답 → 검사 → 문제가 있으면 교정 한 번.
조회·도구·인용 대조는 평가 하네스(harness_v03)의 것을 그대로 쓴다. 여기 있는 것은 지시문, 답의 꼴, 답 전체를 보는 검사, 출력이다.

- 검사를 지난 인용만 answer.citations 에 남긴다. 지나지 못한 것은 unverified_quotes 에 까닭과 함께 둔다.
- 확인된 인용이 하나도 없으면 모델이 뭐라고 했든 confidence 는 low 다.
- 모델 서버 말고는 아무 데도 접속하지 않는다. --local-only 는 그 서버도 이 기기나 사설망의 주소로 묶는다.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import pathlib
import re
import secrets
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from difflib import SequenceMatcher

from . import __version__
from .cjk_guard import detect_cjk_leaks, load_bias, split_cjk_leaks
from .common import ROOT_ENV, case_list, find_cases, find_data_root, sha256_file, sha256_text, statute_refs, terms, write_text
from .corpus import check_path, ro
from .harness import MAX_TOOL_CALLS_PER_TURN, gate_quotes, usage_sum
from .harness_v03 import TOOL_DOC_V03, UNKNOWN_CASE, ToolBoxV3, gate_authority, recall_v03, run_tools_v03
from .library import Library
from .llm import ChatClient, LLMError, LLMFatal, RateLimitStop, Reply, json_objects
from .profile import load_exam, load_profile
from .run_ab import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, DEFAULT_TURNS, EXIT_LIMIT, MAX_CONSECUTIVE_ERRORS, append, code_sha, mend_tail, now, read_rows

DISCLAIMER = "참고용 원문 검색·정리 결과이며 법률 자문이 아닙니다. 구체적 사안은 원문과 법률 전문가에게 확인하세요."
BASE_URL = "http://127.0.0.1:8080/v1"
MAX_UNITS = 6  # 질문을 이만큼까지 나눠 자동 조회를 한다
UNKNOWN = "확인하지 못함"
TOOLS = ("statute_lookup", "statute_search", "precedent_search", "read_source", "case_text")
TOOL_DOC = "\n".join([x for x in TOOL_DOC_V03.split("\n") if not x.startswith("- vexations_check")] + ['- case_text {"case_no": "사건번호", "query": "핵심 용어"} : 그 판결의 쟁점, 변경 여부, 요지. query 를 주면 그 대목을 싣는다'])


class AskError(ValueError):
    """인자나 자료의 상태가 맞지 않는다."""


def say(s: str) -> None:
    print(s, file=sys.stderr, flush=True)


# ---------- 답의 꼴과 지시문 ----------

MODES = ("qa", "study", "adversarial")
HEAD = {"qa": "conclusion", "study": "conclusion", "adversarial": "judge_synthesis"}  # 결론을 적는 칸
_CITES = '"citations": [{"source_key": "statute:민법:제107조", "quote": "원문 구절", "relevance": "이 구절이 무엇을 떠받치는지 한 문장"}]'
_REST = '"exceptions_or_caveats": "예외, 반대로 볼 여지, 사실관계에 따라 달라지는 점", "confidence": "high|medium|low"'
_QA = '"conclusion": "질문에 대한 답 1–3문장", "reasoning": "조문과 판례를 들어 결론에 이르는 과정", '
FORMS = {
    "qa": "{" + _QA + _CITES + ", " + _REST + "}",
    "study": "{" + _QA + '"key_issues": ["쟁점을 물음의 꼴로"], "statute_vs_precedent": "조문의 문언과 판례가 갈리는 곳, 바뀐 판례. 갈리지 않으면 그렇다고 적는다", '
             '"check_questions": [{"question": "복습 질문", "answer": "근거를 붙인 짧은 답"}], ' + _CITES + ", " + _REST + "}",
    "adversarial": '{"plaintiff_view": "원고의 주장", "defendant_view": "피고의 주장", "judge_synthesis": "판사의 판단", ' + _CITES + ", " + _REST + "}",
}
LABELS = {"conclusion": "결론", "reasoning": "이유", "key_issues": "쟁점", "statute_vs_precedent": "조문과 판례", "check_questions": "복습 질문",
          "plaintiff_view": "원고", "defendant_view": "피고", "judge_synthesis": "판사", "exceptions_or_caveats": "예외와 유의점"}
FIELDS = {"qa": ("conclusion", "reasoning", "exceptions_or_caveats"),  # 비면 안 되는 칸. 보여 주는 차례이기도 하다
          "study": ("conclusion", "key_issues", "reasoning", "statute_vs_precedent", "exceptions_or_caveats", "check_questions"),
          "adversarial": ("plaintiff_view", "defendant_view", "judge_synthesis", "exceptions_or_caveats")}
CONFIDENCE = {"high": "high", "medium": "medium", "low": "low", "높음": "high", "보통": "medium", "중간": "medium", "낮음": "low"}
KOREAN = {"high": "높음", "medium": "보통", "low": "낮음"}
ROLE = {
    "qa": "당신은 대한민국 법률 질문에 답하는 법률 전문가다. 질문이 묻는 것에 먼저 답하고, 결론이 조건에 따라 갈리면 조건마다 결론을 적는다.",
    "study": "당신은 법학을 공부하는 사람을 돕는 튜터다. 결론만 주지 않고 쟁점이 무엇인지, 조문의 문언이 어디까지 말하고 판례가 무엇을 보태거나 달리 보는지, 판례가 바뀌었다면 무엇이 왜 바뀌었는지를 가려 준다. "
             "복습 질문은 2–4개이고, 답을 외웠는지가 아니라 요건과 예외를 가려내는지를 묻는다.",
    "adversarial": "당신은 한 사안을 원고, 피고, 판사의 세 자리에서 차례로 따진다. 형사사건이면 원고 자리는 검사, 피고 자리는 피고인이다. "
                   "원고와 피고는 저마다 주장·증명할 요건사실과 그 근거를 들고, 자기에게 불리한 판례도 숨기지 않고 어떻게 다른지 다툰다. "
                   "판사는 요건사실마다 증명책임이 누구에게 있는지 밝히고 어느 쪽이 이기는지 정한다. '양쪽 다 일리가 있다'로 끝내지 않는다. 사실이 모자라면 어떤 사실이 증명되면 누가 이기는지 적는다. "
                   "도덕적 훈계나 화해 권유는 쓰지 않는다. relevance 는 '원고:', '피고:', '판사:' 가운데 하나로 시작한다.",
}


def system_text(mode: str, cutoff, law_as_of, calls) -> str:
    return f"""{ROLE[mode]} 조문과 판례로 판단하고 자료로 확인한다. {cutoff} 앞에 선고된 판례와 {law_as_of} 에 시행 중인 조문만 쓴다.

규칙
1. 조문의 문언과 판례가 갈리면 판례를 따르고, 갈린다는 사실을 적는다.
2. quote 는 이번에 조회한 원문에서 글자 그대로 옮긴 이어진 구절이다(15–150자). 줄이거나 다듬거나 두 곳을 이어 붙이지 않는다. 결론을 떠받치는 핵심 문장을 고른다.
3. 사건번호는 이번 자료에서 본 것만 적는다. 기억에만 있는 판례는 번호를 적지 않는다.
4. "판례변경됨"이 붙은 판결은 바꾼 판결을 먼저 읽는다. 옛 판결을 들 때는 바꾼 판결의 번호와 변경 사실을 함께 적는다.
5. "판례 아님"이 붙은 반대의견 등은 법원의 판단이 아니다. 들어야 하면 relevance 에 어느 의견인지 적는다.
6. 자동 조회 자료에는 관련 없는 것도 섞여 있다. 판례 검색은 핵심 법률 용어 2–4개로 짧게 하고, 요지에 답이 없으면 read_source 로 이유를 읽는다. 조문이 다른 조문을 준용하면 그 조문의 요건까지 본다.
7. 맞는 근거를 찾지 못했으면 비슷한 자료로 대신하거나 지어내지 않는다. {HEAD[mode]} 에 "{UNKNOWN}"이라고 적고 무엇을 찾지 못했는지 밝힌 뒤, citations 는 빈 배열, confidence 는 low 로 둔다.

도구
{TOOL_DOC}

출력은 언제나 JSON 객체 하나뿐이다. 둘 가운데 하나를 쓴다.
(가) 도구를 부를 때(한 번에 최대 {calls}개): {{"tool_calls": [{{"name": "도구 이름", "arguments": {{…}}}}]}}
(나) 최종 답: 사용자 메시지의 "답 형식"."""


# ---------- 주소 ----------

# Loopback, RFC 1918 and shared address space. Construct ranges from network prefixes.
LOCAL_NETS = (ipaddress.ip_network("127.0.0.0/8"), ipaddress.ip_network("::1/128"),
              *(ipaddress.IPv4Network((prefix << (32 - bits), bits)) for prefix, bits in
                ((10, 8), (0xAC1, 12), (0xC0A8, 16), (0x191, 10))))


def url_problem(url: str, local_only: bool) -> str | None:
    """모델 서버의 주소로 쓸 수 없는 까닭. 이름은 localhost 만 믿는다. 다른 이름은 어디로 풀릴지 알 수 없으므로 --local-only 에서 받지 않는다."""
    if not re.fullmatch(r"[!-~]+", url) or "\\" in url:  # urlsplit 은 탭과 줄바꿈을 말없이 지운다
        return "빈칸·역빗금·아스키 밖의 글자가 있다"
    try:
        u = urllib.parse.urlsplit(url)
        host, _ = u.hostname, u.port
    except ValueError:
        return "주소를 읽을 수 없다"
    if u.scheme not in ("http", "https") or not host:
        return "http(s) 주소가 아니다"
    if "@" in u.netloc or "?" in url or "#" in url:
        return "계정(@)·질의(?)·조각(#)이 든 주소는 받지 않는다"
    if not local_only or host == "localhost":
        return None
    try:
        ip = ipaddress.ip_address(host) if "%" not in host else None
    except ValueError:
        ip = None
    return None if ip is not None and any(ip in n for n in LOCAL_NETS) else f"--local-only 인데 이 기기나 사설망의 주소가 아니다: {host}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **kw):
        return None


def local_opener():
    """환경의 프록시를 타지 않고 다른 주소로 넘겨지지도 않는다. 둘 다 질문을 밖으로 내보내는 길이다."""
    o = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    return lambda req, timeout: o.open(req, timeout=timeout)


# ---------- 질문 ----------


def load_battery(path: pathlib.Path) -> list[dict]:
    """질문 JSONL. id·question(·area) 만 받는다. 모범 답안 같은 다른 칸이 있으면 읽지 않는다."""
    out = []
    for i, line in enumerate(check_path(path).read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            q = json.loads(line)
        except ValueError:
            raise AskError(f"{path.name}:{i} JSON 이 아니다") from None
        if not isinstance(q, dict) or set(q) - {"id", "area", "question"} or not all(isinstance(v, str) for v in q.values()) or not all(q.get(k, "").strip() for k in ("id", "question")):
            raise AskError(f"{path.name}:{i} id·question(·area) 문자열만 받는다")
        out.append({"id": q["id"], "area": q.get("area", ""), "question": q["question"].strip()})
    if not out or len({q["id"] for q in out}) != len(out):
        raise AskError(f"{path.name}: 질문이 없거나 id 가 겹친다")
    return out


def plan_of(question: str) -> dict:
    """recall_v03 이 받는 꼴. 질문을 문장으로 나눠 문장마다 조회한다. 모델을 부르지 않는다."""
    parts = [s.strip() for s in re.split(r"(?<=다\.)\s+|(?<=[?!])\s+|\n+", question) if len(s.strip()) >= 8] or [question]
    while len(parts) > MAX_UNITS:  # 짧은 이웃끼리 붙인다
        i = min(range(len(parts) - 1), key=lambda k: len(parts[k]) + len(parts[k + 1]))
        parts[i:i + 2] = [parts[i] + " " + parts[i + 1]]
    return {"units": {str(i): s for i, s in enumerate(parts, 1)}, "combo": {}, "refs": statute_refs(question), "cases": find_cases(question)}


# ---------- 도구 ----------


class AskBox(ToolBoxV3):
    """평가 하네스의 도구에 사건번호로 바로 읽는 case_text 를 더하고 형식규칙 도구를 뺀 것.

    shown 은 자료에서 꺼내 모델에게 보인 글이다. 답에 적은 사건번호가 여기서 나왔는지 본다.
    모델이 적은 말을 되읊는 글(오류 안내, 도구 이름, 교정 문구)은 넣지 않는다. 넣으면 지어낸 번호가 한 번 되읊은 것만으로 본 번호가 된다.
    """

    def __init__(self, lib: Library):
        super().__init__(lib)
        self.shown: list[str] = []

    def _absent(self, no: str, room: int) -> str:
        text = super()._absent(no, room)
        if text != UNKNOWN_CASE:  # 목록에는 있는 번호와, 그 판결을 옮겨 적은 문장
            self.shown.append(text)
        return text

    def _call(self, name, args, room: int) -> tuple[bool, str]:
        ok, text = self._route(name, args, room)
        if ok:
            self.shown.append(text)
        return ok, text

    def _route(self, name, args, room: int) -> tuple[bool, str]:
        if name not in TOOLS:
            return False, f"없는 도구: {str(name)[:40]}. 쓸 수 있는 도구: {', '.join(TOOLS)}"
        if name != "case_text":
            return super()._call(name, args, room)
        no = args.get("case_no") if isinstance(args, dict) else None
        if not isinstance(no, str) or not no.strip() or set(args) - {"case_no", "query"}:
            return False, "인자 오류: case_text 는 case_no 와 query 만 받고 case_no 는 있어야 한다"
        # 없는 번호에 query 까지 넘기면 precedent_search 는 다른 판결을 찾아 온다
        return super()._call("precedent_search", args if self.lib.precedent(no) else {"case_no": no}, room)


def recall(question: str, box: AskBox) -> str:
    """자동 조회. 질문이 적은 사건번호가 자료에 없으면 없다고 알린다."""
    plan = plan_of(question)
    text = re.sub(r"^\[선지 (\d+)\]$", r"[질문 \1]", recall_v03({}, plan, box), flags=re.M)
    lost = [f"[질문의 사건번호 {c}] {box._absent(c, 700)}" for c in plan["cases"] if not box.lib.precedent(c)]
    return "\n\n".join([*lost, text])


# ---------- 답 읽기와 검사 ----------

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")  # 터미널을 조종하는 글자. 답은 화면에 그대로 찍힌다


def plain(v) -> str:
    if isinstance(v, (list, tuple)):
        return "\n".join(filter(None, map(plain, v)))
    return _CONTROL.sub("", "" if v is None else json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else str(v)).strip()


def read_answer(text: str, mode: str) -> tuple[list[dict] | None, dict | None]:
    """(도구 호출, 최종 답). 둘 다 있으면 최종 답을 쓴다."""
    objs = json_objects(text)
    if final := next((o for o in reversed(objs) if set(FIELDS[mode]) & set(o)), None):
        return None, final
    calls = next((o["tool_calls"] for o in reversed(objs) if isinstance(o.get("tool_calls"), list)), None)
    return [c for c in calls or [] if isinstance(c, dict)] or None, None


def normalize(raw: dict, mode: str) -> dict:
    items = lambda k: raw[k] if isinstance(raw.get(k), list) else [raw[k]] if raw.get(k) else []  # noqa: E731
    out: dict = {k: plain(raw.get(k)) for k in FIELDS[mode]}
    if mode == "study":
        out["key_issues"] = [s for x in items("key_issues") if (s := plain(x))]
        pairs = [{"question": plain(x.get("question")), "answer": plain(x.get("answer"))} if isinstance(x, dict) else {"question": plain(x), "answer": ""} for x in items("check_questions")]
        out["check_questions"] = [x for x in pairs if x["question"]]
    out["citations"] = [{k: plain(c.get(k)) for k in ("source_key", "quote", "relevance")} for c in items("citations") if isinstance(c, dict)]
    out["confidence"] = CONFIDENCE.get(plain(raw.get("confidence")).lower())
    return out


def prose(answer: dict) -> str:
    """답에서 인용 구절을 뺀 모델의 글."""
    return "\n".join([plain([list(x.values()) if isinstance(x, dict) else x for x in v] if isinstance(v, list) else v) for k, v in answer.items() if k not in ("citations", "confidence")]
                     + [c["relevance"] for c in answer["citations"]])


_CHANGED = re.compile(r"변경|폐기|바뀌|바뀐|바꾸|바꾼|바꿔|바꿨|뒤집|더\s?이상")
_UNCHANGED = re.compile(r"(?:변경|폐기)[가-힣]*\s*(?:(?:적|바|일|사실)[이가은는도]?\s*)?(?:없|않)|바뀌지\s*(?:는\s*)?않")
_OPINION = re.compile(r"(?:반대|별개|보충|소수)\s?의견")


def tells_change(answer: dict, old: str, new: list[str]) -> bool:
    """옛 판결이 바뀌었다고 말하는 문장이 있는가. 바꾼 판결의 번호가 있는 문장이거나, 옛 번호를 들며 바뀌었다고 하는 문장이어야 한다. '계약 변경' 이나 '변경된 적 없다' 는 아니다."""
    olds, news = set(case_list(old)), {n for x in new for n in case_list(x)}
    said = [(s, set(find_cases(s))) for s in re.split(r"(?<=[가-힣]\.)\s+|\n", prose(answer))]
    said += [(c["relevance"], set(find_cases(c["source_key"]))) for c in answer["citations"]]  # relevance 는 그 인용의 판결을 두고 하는 말이다
    return any(_CHANGED.search(s) and (cases & news or cases & olds and not _UNCHANGED.search(s)) for s, cases in said)


def describe(lib: Library, key: str) -> dict:
    """사람이 원문을 찾아갈 수 있게 제목과 주소를 붙인다."""
    kind, _, rest = key.partition(":")
    if kind != "precedent":
        return {"title": rest.replace(":", " "), "url": None}
    r = lib.engine.case_lookup(rest, max_chars=1)
    if r["status"] not in ("index", "archive"):  # 기존 자료 DB 에만 있는 판결
        r = lib.precedent(rest)
    url = str(r.get("source_url") or r.get("source") or "")
    return {"title": f"{r['court']} {r['decided_on']} 선고 {r['case_no']}" + (f" {r['case_name']}" if r["case_name"] else ""), "url": url if url.startswith("https://") else None}


def inspect(answer: dict | None, mode: str, box: AskBox, *, show: bool) -> tuple[list[dict], list[dict], list[dict]]:
    """(문제, 확인된 인용, 확인되지 않은 인용). show 면 바꾼 판결의 요지를 문제에 싣고 모델이 본 것으로 적는다."""
    if answer is None:
        return [{"code": "no_final_answer", "message": "최종 답 JSON 을 읽지 못했다"}], [], []
    known = set(find_cases("\n".join(box.shown)))  # 아래에서 바꾼 판결을 보이기 전의 것
    problems: list[dict] = []
    add = lambda code, msg: problems.append({"code": code, "message": msg})  # noqa: E731
    if missing := [k for k in (*FIELDS[mode], "confidence") if not answer[k]]:
        add("missing_field", f"비었거나 읽지 못한 칸: {', '.join(missing)}. 적을 것이 없으면 없다고 적는다")
    cites = {f"인용 {i}": c for i, c in enumerate(answer["citations"], 1)}
    found, good, bad = gate_quotes(cites, box, box.seen)
    problems += found
    for unit, c in cites.items():
        if not c["quote"]:
            bad.append({"unit": unit, "source_key": c["source_key"], "quote": "", "reason": "quote_empty"})
            add("quote_empty", f"{unit}: quote 가 비었다. 원문 구절을 옮기거나 인용을 뺀다")
    kept = []
    for g in good:
        said = cites[g["unit"]]["relevance"]
        kind, _, no = g["source_key"].partition(":")
        op = box.lib.dissent_of(no, g["quote"]) if kind == "precedent" else None
        if op and not _OPINION.search(said):
            bad.append({k: g[k] for k in ("unit", "source_key", "quote")} | {"reason": "not_law_source"})
            add("not_law_source", f"{g['unit']}: 인용한 문장은 {g['source_key']} 의 {op}이다. 법원의 판단이 아니다. 빼거나, 꼭 들어야 하면 relevance 에 {op}이라고 적는다")
            continue
        by = box.lib.precedent(no)["overruled_by"] if kind == "precedent" else []
        kept.append({k: g[k] for k in ("source_key", "quote", "level")} | {"relevance": said, **describe(box.lib, g["source_key"]), "opinion": op, "overruled_by": by})
    final = {**answer, "citations": kept}  # 답에 남는 것. 빠질 인용의 relevance 로 변경 사실을 알렸다고 칠 수 없다
    named = [c["source_key"].removeprefix("precedent:") for c in kept if c["overruled_by"]]
    for no in find_cases(prose(final)):
        if (r := box.lib.precedent(no)) and r["overruled_by"]:
            named.append(r["case_no"])
    for no in dict.fromkeys(named):
        by = box.lib.precedent(no)["overruled_by"]
        if not tells_change(final, no, by):
            got = gate_authority([{"unit": "판례변경", "source_key": f"precedent:{no}", "quote": ""}], box, show=show)
            if show:  # 옛 번호는 모델이 적은 것일 수 있으므로 그 뒤의 바꾼 판결만 적는다
                box.shown += [*by, got[0]["message"].partition("바꾼 판결 [")[2]]
            add("overruled_source", got[0]["message"] + " 변경 사실과 바꾼 판결의 번호를 답에 적거나, 바꾼 판결로 근거를 바꾼다")
    if unseen := [c for c in find_cases(prose(answer)) if c not in known]:
        add("unseen_case", f"이번 자료에 나오지 않은 사건번호를 적었다: {', '.join(unseen)}. 지우거나 \"{UNKNOWN}\"으로 바꾼다")
    if not cites and not abstains(answer, mode):
        add("no_citations", f"인용이 하나도 없다. 조회한 원문에서 결론을 떠받치는 구절을 인용한다. 맞는 원문이 정말 없으면 {HEAD[mode]} 에 \"{UNKNOWN}\"이라고 적고 confidence 를 low 로 한다")
    return problems, kept, bad


def abstains(answer: dict, mode: str) -> bool:
    return answer["confidence"] == "low" and "확인하지못" in re.sub(r"\s", "", answer[HEAD[mode]])


def correction(problems: list[dict], mode: str) -> str:
    return ("자동 검사에서 아래 문제가 나왔다.\n" + "\n".join(f"- {p['message']}" for p in problems)
            + "\n\n인용은 원문 구절을 글자 그대로 옮기고, 그럴 수 없는 인용은 뺀다. 그 인용에 기댄 결론이나 이유도 다시 본다. 문제가 없던 인용은 그대로 둔다. 도구는 더 쓸 수 없다.\n"
            f"답 전체를 JSON 으로만 다시 낸다: {FORMS[mode]}")


# ---------- 질문 하나 ----------


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate field")
    return obj


def _editable_leaks(answer, mode):
    """Keep citation relevance in authority checks, but out of optional cleanup."""
    def leaves(value):
        if isinstance(value, str):
            yield value
        else:
            for child in value.values() if isinstance(value, dict) else value:
                yield from leaves(child)

    return [hit for field in FIELDS[mode] for text in leaves(answer[field])
            for hit in detect_cjk_leaks(text)]


def _same_body(old, new):
    """Only replace leak spans. Guard against small but decisive changes like a negation."""
    parts = split_cjk_leaks(old)
    if len(parts) == 1:
        return False
    if set(find_cases(new)) - set(find_cases(old)):
        return False
    original_refs = statute_refs(old)
    if any(ref not in original_refs for ref in statute_refs(new)):
        return False
    # Also cover bare article numbers outside the parser's known statute syntax.
    articles = r"제\s*\d+\s*조(?:\s*의\s*\d+)?"
    if set(re.findall(articles, new)) - set(re.findall(articles, old)):
        return False

    # Require the original Korean fragments to survive in order. Similarity
    # alone would allow changing "있다" to "없다" at the end of a long field.
    body = " ".join(new.split())
    fixed = [" ".join(part.split()) for part in parts]
    if not body.startswith(fixed[0]) or not body.endswith(fixed[-1]):
        return False
    pos = len(fixed[0])
    for part in fixed[1:-1]:
        if part:
            at = body.find(part, pos)
            if at < 0:
                return False
            pos = at + len(part)
    if pos > len(body) - len(fixed[-1]):
        return False
    before = " ".join("".join(parts).split())
    after = " ".join("".join(split_cjk_leaks(new)).split())
    return len(before) < 12 or SequenceMatcher(None, before, after).ratio() >= 0.70


def _allowed_edit(old, new):
    """Only prose leaves with a hit can change. Preserve array shape and order."""
    if isinstance(old, str):
        if old == new:
            return True
        if not isinstance(new, str) or not new.strip() or plain(new) != new:
            return False
        return _same_body(old, new)
    if isinstance(old, list):
        return (isinstance(new, list) and len(old) == len(new) and bool(new)
                and all(_allowed_edit(a, b) for a, b in zip(old, new)))
    if isinstance(old, dict):
        return (isinstance(new, dict) and old.keys() == new.keys()
                and all(_allowed_edit(old[k], new[k]) for k in old))
    return False


def _rewrite(text, answer, mode):
    candidate = json.loads(text, object_pairs_hook=_unique_object)
    if not isinstance(candidate, dict) or candidate.keys() != answer.keys():
        return None
    if candidate["citations"] != answer["citations"] or candidate["confidence"] != answer["confidence"]:
        return None
    if candidate["confidence"] not in KOREAN:
        return None
    if not all(_allowed_edit(answer[k], candidate[k]) for k in FIELDS[mode]):
        return None
    if not all(all(c.values()) for c in candidate["citations"]):
        return None
    json.dumps(candidate, ensure_ascii=False).encode("utf-8")
    return candidate


def solve_ask(question: str, llm, lib: Library, *, mode: str = "qa", max_turns: int = DEFAULT_TURNS, calls_per_turn: int = MAX_TOOL_CALLS_PER_TURN, phases: bool = False, cjk_guard: bool = True, recall_fn=None) -> dict:
    """phases 면 단계의 이름을 적어 보낸다(프로필을 쓸 때)."""
    box = AskBox(lib)  # 과목으로 거르지 않는다. 한 질문이 여러 법에 걸칠 수 있다
    material = (recall_fn or recall)(question, box)
    msgs = [{"role": "system", "content": system_text(mode, lib.cutoff, lib.law_as_of, calls_per_turn)},
            {"role": "user", "content": f"## 질문\n{question}\n\n## 자료(자동 조회)\n{material}\n\n## 답 형식\n{FORMS[mode]}\n\n응답은 최대 {max_turns}번이고 마지막 응답은 최종 답이어야 한다."}]
    replies: list[Reply] = []
    box.shown += [question, material]

    def send(phase: str) -> Reply:
        r = llm.chat(msgs, phase=phase if phases else None)
        replies.append(r)
        msgs.append({"role": "assistant", "content": r.text or "(빈 응답)"})
        return r

    raw = None
    left = max_turns
    while left > 0:
        left -= 1
        r = send("tool" if left else "final")
        calls, raw = read_answer(r.text, mode)
        if raw or not left:
            break
        if calls:
            body = run_tools_v03(calls, box, calls_per_turn)
            if box.stop_tools:
                left = 1
        else:
            body = ("응답이 길이 상한에 걸려 잘렸다. 풀이 글을 쓰지 말고 " if r.finish_reason == "length" else "응답을 읽지 못했다. ") + "도구 호출이나 최종 답을 JSON 객체 하나로 낸다."
        msgs.append({"role": "user", "content": body + (f"\n\n남은 응답 {left}번." if left > 1 else "\n\n다음 응답이 마지막이다. 도구를 부르지 말고 최종 답을 낸다.")})

    answer = first = normalize(raw, mode) if raw else None
    problems, good, bad = inspect(answer, mode, box, show=True)
    first_problems, corrected = problems, bool(problems)
    if corrected:
        msgs.append({"role": "user", "content": correction(problems, mode)})
        _, again = read_answer(send("correction").text, mode)
        if again:
            answer = normalize(again, mode)
            problems, good, bad = inspect(answer, mode, box, show=False)
    before = _editable_leaks(answer, mode) if answer else []
    answer_before_cjk = None
    cjk_rate_limited = False
    after, accepted = before, False
    triggered = cjk_guard and bool(before)
    if triggered:
        msgs.append({"role": "user", "content": (
            "아래 답에서 표시한 외국어 표현만 자연스러운 한국어 법률 용어로 고친다. "
            "사실·판단·확신도와 다른 문구는 그대로 둔다. citations 배열 전체의 순서와 모든 항목, "
            "특히 quote 문자열은 한 바이트도 바꾸지 않는다. 도구 없이 같은 형식의 JSON 객체 하나만 낸다.\n"
            + json.dumps({"표시": before, "답": answer}, ensure_ascii=False))})
        try:
            candidate = _rewrite(send("correction").text, answer, mode)
        except RateLimitStop:
            # Keep the verified primary answer and let the batch writer stop after saving it.
            cjk_rate_limited = True
            candidate = None
        except (ValueError, RecursionError, LLMError):
            candidate = None
        if candidate:
            issues, verified, rejected = inspect(candidate, mode, box, show=False)
            remaining = _editable_leaks(candidate, mode)
            if (len(rejected) <= len(bad) and verified == good and len(remaining) < len(before)
                    and all(issue in problems for issue in issues)):
                answer_before_cjk = answer
                answer, problems, good, bad = candidate, issues, verified, rejected
                after, accepted = remaining, True
    said = answer and answer["confidence"]
    abstained = bool(answer) and not good and not bad and abstains(answer, mode)  # 아래에서 확신도를 낮추기 전에, 모델이 스스로 적은 값으로 본다
    if answer:
        answer = {**answer, "citations": good, "confidence": (said or "low") if good else "low"}
    refs = {(lib.resolve_law(x["law"]) or x["law"], x["article"]) for x in statute_refs(prose(answer) if answer else "") if x["law"]}
    old = {k: r["overruled_by"] for k in box.seen if k.startswith("precedent:") and (r := lib.precedent(k.removeprefix("precedent:"))) and r["overruled_by"]}
    return {"answer": answer, "grounded": bool(good), "abstained": abstained, "all_verified": bool(good) and not problems,
            "answer_before_cjk": answer_before_cjk, "cjk_rate_limited": cjk_rate_limited,
            "cjk_guard_triggered": triggered, "cjk_guard_accepted": accepted,
            "cjk_leaks_before": before, "cjk_leaks_after": after,
            "unverified_quotes": bad, "self_corrected": corrected, "gate_first": first_problems, "gate_final": problems, "first_answer": first if corrected else None, "model_confidence": said,
            "overruled_seen": old, "statutes_not_consulted": sorted(f"{a} {b}" for a, b in refs if f"statute:{a}:{b}" not in box.seen),
            "turns": len(replies), "tool_calls": box.calls, "sources_shown": list(box.seen), "recall_chars": len(material), **usage_sum(replies)}


# ---------- 보여 주기 ----------


def quoted(s: str) -> str:
    return "\n".join(f"> {x}".rstrip() for x in s.split("\n"))


def section(r: dict) -> str:
    """질문 하나의 답."""
    out = [quoted(r["question"])]
    if r["status"] != "ok":
        return "\n\n".join([*out, f"**답을 받지 못했다**: {plain(r['error'])}"])
    a = r["answer"]
    if not a:
        return "\n\n".join([*out, "**최종 답을 읽지 못했다.** 모델의 응답은 `--out-jsonl` 로 적은 파일의 `responses` 에 있다."])
    if not r["grounded"]:
        out.append(f"**{UNKNOWN}: 원문으로 확인된 근거가 없다.**" + ("" if r["abstained"] else " 아래 글은 확인되지 않은 모델의 말이다."))
    if r["gate_final"]:
        out.append("**주의: 자동 검사를 통과하지 못한 곳이 있다.**\n\n" + "\n".join("- " + " ".join(p["message"].split()) for p in r["gate_final"]))
    for k in FIELDS[r["mode"]]:
        v = a[k]
        if k == "key_issues":
            v = "\n".join(f"- {x}" for x in v)
        elif k == "check_questions":
            v = "\n".join(f"{i}. {x['question']}" + (f"\n   - 답: {x['answer']}" if x["answer"] else "") for i, x in enumerate(v, 1))
        out.append(f"## {LABELS[k]}\n\n{v or '(빈 칸)'}")
    cites = []
    for i, c in enumerate(a["citations"], 1):
        notes = [f"[⚠️ 판례변경됨: {', '.join(c['overruled_by'])}]" if c["overruled_by"] else "", f"[{c['opinion']} — 판례 아님]" if c["opinion"] else ""]
        cites.append("\n\n".join(filter(None, (f"{i}. **{c['title']}** `{c['source_key']}`" + (f" <{c['url']}>" if c["url"] else ""), " ".join(filter(None, notes)), quoted(c["quote"]), c["relevance"]))))
    out.append("## 원문에서 확인된 인용\n\n" + ("\n\n".join(cites) or "없음"))
    if r["unverified_quotes"]:
        out.append("## 확인되지 않아 뺀 인용\n\n" + "\n".join(f"- `{c['source_key'] or '(출처 없음)'}` {' '.join(c['quote'].split()) or '(빈 구절)'} (`{c['reason']}`)" for c in r["unverified_quotes"]))
    foot = [f"확신도 {KOREAN[a['confidence']]}(모델이 적은 값이며 맞을 확률이 아니다)" if r["grounded"] else "확신도 낮음(확인된 인용이 없어 낮춤)",
            f"인용 확인 {len(a['citations'])}건, 뺀 것 {len(r['unverified_quotes'])}건", "교정 1회" if r["self_corrected"] else "교정 없음", f"판례는 {r['cutoff']} 앞 선고분, 조문은 {r['law_as_of']} 시행 기준"]
    if r["overruled_seen"]:
        foot.append("조회한 판례 가운데 변경된 것: " + "; ".join(f"{k.removeprefix('precedent:')} → {', '.join(v)}" for k, v in r["overruled_seen"].items()))
    if r["statutes_not_consulted"]:
        foot.append(f"답에 나오지만 원문을 조회하지 않은 조문: {', '.join(r['statutes_not_consulted'])}")
    return "\n\n".join([*out, "## 확인 기록\n\n" + "\n".join(f"- {x}" for x in foot) + "\n- 인용 확인은 구절이 원문에 글자 그대로 있다는 것까지다. 그 구절이 결론을 뒷받침하는지는 사람이 본다."])


def brief(r: dict) -> str:
    if r["status"] != "ok":
        return f"{r['id']}: 오류 {plain(r['error'])}"
    state = "답을 읽지 못함" if not r["answer"] else UNKNOWN if not r["grounded"] else "검사 통과" if r["all_verified"] else "사람 확인 필요"
    return f"{r['id']}: {state} · 인용 {len((r['answer'] or {}).get('citations', ()))} · 뺀 인용 {len(r['unverified_quotes'])} · 교정 {int(r['self_corrected'])} · 턴 {r['turns']}"


def report(rows: list[dict], notices: list[str], full: bool = True) -> str:
    """마지막 줄은 언제나 고지다."""
    body = ["\n".join(brief(r) for r in rows)] if not full else [section(rows[0])] if len(rows) == 1 else [f"# {r['id']}{' · ' + r['area'] if r['area'] else ''}\n\n{section(r)}" for r in rows]
    return "\n\n".join([*filter(None, body), *(f"※ {n}" for n in notices), f"*{DISCLAIMER}*"])


def show(out: dict) -> str:
    return report(out["rows"], out["notices"], full=not out["batch"])


# ---------- 모의 모델 ----------


class MockClient:
    """도구 두 번 → 맞는 인용과 틀린 인용을 섞은 답 → 틀린 인용을 뺀 답. 배선 시험용이라 답의 내용에는 뜻이 없다."""

    model = "mock"

    def chat(self, messages: list[dict], phase: str | None = None) -> Reply:
        said = "\n".join(m["content"] for m in messages if m["role"] == "user")
        found = re.search(r"^(?:준용: )?\[(statute:([^:\]]+):([^\]]+))\](?: \(주의:[^\n]*?\))? ([^\n]{15,60})", said, re.M)
        if len(messages) == 2:
            law, art = found.group(2, 3) if found else ("민법", "제2조")
            out: dict = {"tool_calls": [{"name": "statute_lookup", "arguments": {"law_name": law, "article": art}},
                                        {"name": "precedent_search", "arguments": {"query": " ".join(terms(said.split("## 자료")[0], 3)) or "판례"}}]}
        else:
            mode = next(m for m in MODES if FORMS[m] in messages[1]["content"])
            out = {k: "모의" if found else f"{UNKNOWN}(모의)" for k in FIELDS[mode]} | {"citations": [], "confidence": "low"}
            if found:
                quote = found[4].strip()
                out["citations"] = [{"source_key": found[1], "quote": quote, "relevance": "모의"}]
                if "자동 검사에서" not in said:
                    out["citations"].append({"source_key": found[1], "quote": quote[:20] + " 원문에 없는 모의 구절이다", "relevance": "모의"})
        text = json.dumps(out, ensure_ascii=False)
        return Reply(text=text, raw_text=text, prompt_tokens=sum(len(m["content"]) for m in messages) // 2, completion_tokens=len(text) // 2, finish_reason="stop")


# ---------- 자료와 모델 열기 ----------

NO_ENCODER = "벡터 검색을 쓰지 않았다(어휘 검색만). 말을 바꾼 질문에 약하다. 벡터가 있으면 --encoder <모델 폴더> 를 더한다"


def data_root(a) -> pathlib.Path | None:
    root = a.data_root or find_data_root()
    return pathlib.Path(root).expanduser() if root else None


def find_index(a, exam) -> pathlib.Path:
    """--index, 아니면 데이터 폴더에서 회차의 색인, 회차도 없으면 상한이 가장 늦은 색인."""
    if a.index:
        if not a.index.is_file():
            raise AskError(f"색인이 없다: {a.index.name}")
        return a.index
    root = data_root(a)
    if root is None:
        raise AskError(f"색인을 모른다. --index 나 --data-root, 환경변수 {ROOT_ENV} 로 준다")
    want = exam.cutoff.replace("-", "") if exam else r"\d{8}"
    got = sorted(p for p in (root / "index").glob("legal_search_*.db") if re.fullmatch(rf"legal_search_{want}\.db", p.name))
    if not got:
        raise AskError(f"데이터 폴더에 {'회차 ' + exam.name + ' 의 ' if exam else ''}색인이 없다. oyer init 이나 oyer index 로 만든다")
    return got[-1]


def open_library(a) -> tuple[Library, list[str]]:
    """(자료, 알릴 것). 시점 상한과 법령 기준일은 색인이 스스로 적은 값이고, --exam 을 주면 그 회차와 같은지 본다."""
    exam = load_exam(a.exam) if a.exam else None
    if a.vectors and not a.encoder:
        raise AskError("--vectors 는 --encoder 와 함께 쓴다")
    index, root = find_index(a, exam), data_root(a)
    try:
        with contextlib.closing(ro(index)) as db:
            meta = dict(db.execute("SELECT key, value FROM meta WHERE key IN ('cutoff','law_as_of')"))
        when = {"cutoff": exam.cutoff, "law_as_of": exam.law_as_of} if exam else {k: meta[k] for k in ("cutoff", "law_as_of")}
    except (sqlite3.DatabaseError, KeyError):
        raise AskError(f"oyer 로 만든 색인이 아니다: {index.name}") from None
    archive = a.archive or (root / "archive" / "legal_archive.db" if root else None)
    if a.archive and not a.archive.is_file():
        raise AskError(f"아카이브가 없다: {a.archive.name}")
    vectors = a.vectors or (root / "vectors" if root else None)
    if a.encoder and vectors is None:
        raise AskError("벡터 저장소를 모른다. --vectors 나 --data-root 로 준다")
    try:
        encoder = open_encoder(index, a.encoder, a.device) if a.encoder else None
        lib = Library(index, archive=archive if archive and archive.is_file() else None, vectors=vectors if encoder else None, encoder=encoder,
                      retrieval="adaptive" if encoder else "lexical", **when)
    except ImportError as e:
        raise AskError(f"없는 꾸러미: {e.name}. pip install 'oyer-harness[index]'(벡터 검색은 [index,dense])로 깐다") from None
    return lib, [] if encoder else [NO_ENCODER]


def open_encoder(index: pathlib.Path, model: pathlib.Path, device: str):
    from .vectors import load_encoder
    return load_encoder(index, model, device=device)


def client_values(a, profile) -> dict:
    if profile:
        final = profile.phases["final"]
        return {"model": profile.model, "temperature": profile.temperature, "seed": profile.seed, "max_tokens": final.max_tokens, "extra_body": final.extra_body}
    return {"model": a.model or DEFAULT_MODEL, "temperature": 0.0, "seed": 0, "max_tokens": a.max_tokens or DEFAULT_MAX_TOKENS}


def make_client(a, profile):
    if a.mock:
        return MockClient()
    bias = load_bias(check_path(a.cjk_logit_bias)) if a.cjk_logit_bias else None
    return ChatClient(a.base_url, logit_bias=bias, api_key=os.environ.get(a.api_key_env, ""), session_id="oyer-ask-" + secrets.token_hex(8), timeout=a.timeout, phases=profile.phases if profile else None,
                      opener=local_opener() if a.local_only else None, **client_values(a, profile))


# ---------- 실행 ----------


def read_questions(a) -> list[dict]:
    given = [x for x in (a.text, a.question, a.questions_file) if x is not None]
    if len(given) != 1:
        raise AskError("질문을 하나만 준다: oyer ask \"질문\", --question, --questions-file 가운데 하나(표준 입력은 -)")
    if a.questions_file:
        return load_battery(a.questions_file)
    text = (sys.stdin.read() if given[0] == "-" else given[0]).strip()
    if not text:
        raise AskError("질문이 비었다")
    return [{"id": "q1", "area": "", "question": text}]


def check_args(a) -> None:
    if problem := url_problem(a.base_url, a.local_only):
        raise AskError(f"--base-url: {problem}")
    if a.profile and (a.model or a.max_tokens):
        raise AskError("--model·--max-tokens 는 프로필이 정한다. 프로필 파일에서 바꾸거나 --profile 을 뺀다")
    if (a.questions_file or a.resume) and not a.out_jsonl:
        raise AskError("--questions-file 과 --resume 에는 --out-jsonl 이 있어야 한다")
    files = [p.resolve() for p in (a.questions_file, a.out_jsonl, a.out_md) if p]
    if len(set(files)) != len(files):
        raise AskError("질문 파일과 결과 파일은 서로 달라야 한다")
    if not a.resume and (there := [p.name for p in (a.out_jsonl, a.out_md) if p and p.exists()]):
        raise AskError(f"이미 있는 파일은 덮어쓰지 않는다: {', '.join(there)}. 이어서 하려면 --resume, 새로 하려면 다른 이름을 쓴다")


def config_of(a, lib: Library, profile, turns: int, calls: int) -> dict:
    """같은 조건의 답만 한 파일에 모으려고 줄마다 적는다. 주소와 경로는 적지 않는다."""
    dense, v = lib.engine.dense, client_values(a, profile)
    return {"cjk_guard": not a.no_cjk_guard,
            "cjk_bias_sha256": sha256_file(check_path(a.cjk_logit_bias)) if a.cjk_logit_bias else None,
            "harness_version": __version__, "code_sha256": code_sha(), "mode": a.mode, **v, "model": "mock" if a.mock else v["model"], "profile": profile.name if profile else None,
            "profile_sha256": profile.sha256 if profile else None, "max_turns": turns, "max_tool_calls_per_turn": calls, "retrieval": lib.retrieval, "index_sha256": sha256_file(lib.engine.path),
            "vectors_sha256": sha256_file(dense.store.dir / "keys.db") if dense else None, "archive_sha256": sha256_file(lib.archive) if lib.archive else None,
            "prompt_sha256": sha256_text(system_text(a.mode, "C", "L", "N") + FORMS[a.mode]), "mock": a.mock}


def finished(path: pathlib.Path, questions: list[dict], config: dict) -> dict[str, dict]:
    """이미 답한 질문. 설정이나 질문이 다른 줄이 하나라도 있으면 이어 하지 않는다."""
    asked = {q["id"]: q["question"] for q in questions}
    rows = read_rows(path)
    if any(not isinstance(r, dict) or r.get("config") != config or r.get("id") not in asked or asked[r["id"]] != r.get("question") for r in rows):
        raise AskError(f"{path.name}: 설정이나 질문이 달라 이어서 할 수 없다")
    mend_tail(path)
    return {r["id"]: r for r in rows if r["status"] == "ok"}


def cmd(a) -> tuple[dict, int]:
    check_args(a)  # 주소는 질문을 읽거나 자료를 열기 전에 본다
    questions, profile = read_questions(a), load_profile(a.profile) if a.profile else None
    turns = a.max_turns or (profile.max_turns if profile else DEFAULT_TURNS)
    calls = profile.max_tool_calls_per_turn if profile else MAX_TOOL_CALLS_PER_TURN
    lib, notices = open_library(a)
    if a.mock:
        notices.insert(0, "모의 실행이다. 답은 가짜 모델이 만든 것이고 법률 내용이 아니다")
    with contextlib.closing(lib):
        config = config_of(a, lib, profile, turns, calls) if a.out_jsonl else None
        done = finished(a.out_jsonl, questions, config) if a.out_jsonl else {}
        llm, code, errors = make_client(a, profile), 0, 0
        for q in questions:
            if q["id"] in done:
                continue
            row = {**q, "mode": a.mode, "model": llm.model, "cutoff": lib.cutoff, "law_as_of": lib.law_as_of, "at": now(), "config": config}
            t0 = time.monotonic()
            try:
                row |= {"status": "ok", **solve_ask(q["question"], llm, lib, mode=a.mode, max_turns=turns, calls_per_turn=calls, phases=bool(profile), cjk_guard=not a.no_cjk_guard)}
                errors = 0
            except RateLimitStop as e:
                notices.append(f"사용 한도로 멈췄다: {plain(str(e))}. 한도가 풀리면 --out-jsonl 을 준 실행은 --resume 으로 이어 간다")
                code = EXIT_LIMIT
                break
            except LLMFatal as e:
                raise AskError(f"모델 서버: {plain(str(e))}") from None
            except LLMError as e:
                row |= {"status": "error", "error": str(e)}
                code, errors = 1, errors + 1
            row["wall_s"] = round(time.monotonic() - t0, 3)
            done[q["id"]] = row
            if a.out_jsonl:
                a.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
                append(a.out_jsonl, row)
            if a.questions_file:
                say(brief(row))
            if row.get("cjk_rate_limited"):
                notices.append("표현 교정 중 사용 한도에 도달해 원답을 유지하고 멈췄다. 저장한 결과는 --resume 으로 이어 간다")
                code = EXIT_LIMIT
                break
            if errors >= MAX_CONSECUTIVE_ERRORS:
                notices.append(f"오류가 {errors}번 이어져 멈췄다. --resume 으로 이어 간다")
                code = 3
                break
    rows = [done[q["id"]] for q in questions if q["id"] in done]
    if a.questions_file:
        notices.append(f"질문 {len(questions)}개 가운데 {sum(r['status'] == 'ok' for r in rows)}개에 답했다")
    if a.out_md and rows:
        write_text(a.out_md, report(rows, notices) + "\n")
    return {"mode": a.mode, "batch": bool(a.questions_file), "rows": rows, "notices": notices, "disclaimer": DISCLAIMER}, code


def turns_arg(s: str) -> int:
    if not 1 <= int(s) <= 12:
        raise ValueError
    return int(s)


def tokens_arg(s: str) -> int:
    if int(s) < 1:
        raise ValueError
    return int(s)


def add_arguments(s) -> None:
    s.add_argument("text", nargs="?", metavar="질문", help="질문. - 이면 표준 입력에서 읽는다")
    s.add_argument("--question", help="질문(위와 같다)")
    s.add_argument("--questions-file", type=pathlib.Path, help='질문 JSONL: {"id", "question", "area"(없어도 됨)}. --out-jsonl 과 함께 쓴다')
    s.add_argument("--mode", choices=MODES, default="qa", help="qa 질의응답, study 공부, adversarial 원고·피고·판사")
    s.add_argument("--local-only", action="store_true", help="모델 서버가 이 기기나 사설망의 주소가 아니면 시작하지 않는다")
    s.add_argument("--base-url", default=BASE_URL, help=f"OpenAI 호환 서버(기본 {BASE_URL})")
    s.add_argument("--api-key-env", default="OPENAI_API_KEY", help="인증값이 든 환경변수 이름(값을 인자로 받지 않는다)")
    s.add_argument("--profile", help="모델 프로필의 이름(deepseek·qwen4)이나 JSON 경로")
    s.add_argument("--model", help=f"프로필을 쓰지 않을 때의 모델 이름(기본 {DEFAULT_MODEL})")
    s.add_argument("--max-tokens", type=tokens_arg, help=f"프로필을 쓰지 않을 때의 출력 상한(기본 {DEFAULT_MAX_TOKENS})")
    s.add_argument("--max-turns", type=turns_arg, help=f"교정 앞까지 모델을 부르는 횟수의 상한, 1–12(프로필의 값, 없으면 {DEFAULT_TURNS})")
    s.add_argument("--timeout", type=float, default=600.0, help="모델 응답 한 번의 상한(초)")
    s.add_argument("--exam", help="시점을 회차로 못 박는다(bar14·bar15·bar16). 안 적으면 색인에 적힌 상한과 법령 기준일을 쓴다")
    s.add_argument("--index", type=pathlib.Path, help="검색 색인. 없으면 데이터 폴더에서 상한이 가장 늦은 것")
    s.add_argument("--archive", type=pathlib.Path, help="원문 아카이브. 없으면 데이터 폴더의 것")
    s.add_argument("--encoder", type=pathlib.Path, help="벡터 검색에 쓸 로컬 모델 폴더(KURE-v1). 없으면 어휘 검색만 한다")
    s.add_argument("--vectors", type=pathlib.Path, help="벡터 저장소 폴더. 없으면 데이터 폴더의 vectors")
    s.add_argument("--device", default="auto", help="질문을 벡터로 바꿀 장치(auto·cpu·mps·cuda)")
    s.add_argument("--out-md", type=pathlib.Path, help="답을 마크다운 파일로도 적는다")
    s.add_argument("--out-jsonl", type=pathlib.Path, help="답과 조회 기록을 한 줄씩 적는다")
    s.add_argument("--resume", action="store_true", help="같은 설정의 --out-jsonl 에 이어서 한다. 답한 질문은 건너뛴다")
    s.add_argument("--mock", action="store_true", help="모델 없이 가짜 응답으로 배선만 시험한다")
