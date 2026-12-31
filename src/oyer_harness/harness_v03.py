"""v0.3 의 풀이 루프와 다섯 도구. Library(새 색인) 위에서 돌고 harness.py 의 읽기·검사 함수를 그대로 쓴다.

v0.2 와 다른 점
  - 도구 결과는 글이고 예산 안에서 완성된다. 본문 글이 나온 원문만 인용할 수 있다(제목 줄만 본 판결은 거부한다).
  - 자동 자료를 지문별로 묶는다. 형식규칙은 엄한 문을 지난 것만, 지문마다 많아야 하나 싣는다.
  - 장부: 모델이 지문마다 적은 메모를 모아 마지막 턴 앞에 한 번 보인다. 답을 정하는 데도 검사에도 쓰지 않는다.
  - 교정은 한 번이고 그 안에서 도구를 한 턴 쓴다. 판정 복원으로 답을 정할 수 없을 때에만 검사에 통과한 교정안 전체를 쓴다.
  - 턴은 기본 4번이고, 판정하지 못한 지문이 남은 채 새 원문이 계속 나올 때만 프로필의 상한까지 는다.
이 모듈은 정답을 읽지 않는다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Protocol

from . import indexer as bi
from . import textindex as ix
from .common import ask_sentence, find_cases, sha256_text, statements, statute_refs, terms, textnorm
from .harness import (
    HARNESS_SYSTEM, MAX_TOOL_CALLS_PER_TURN, MIN_SCORE, RECALL_BUDGET, SEP, SPLIT_COVER, SPLIT_SCORE, analyze, as_choice, ask_text, fallback_choice, final_format, first_message,
    gate_logic, gate_quotes, normalize_checks, option_verdicts, read_reply, stated_choice, usage_sum)
from .library import Library
from .llm import Reply, json_objects
from .profile import Profile
from .search import LABELS, LINE_MAX, tail_clip
from .tools import TIMING_NOTE, TOOL_DOC, article_of, clip, diverges, rule_text

TOOL_RESULT_BUDGET_V03 = 9000
BASE_TURNS = 4
AIMED = 0.6  # 검색어 어간의 이 몫 이상이 단위의 글에 있으면 그 단위를 겨냥한 검색이다
WHY_MAX = 60
HOLDING_MAX = 350  # 자동 자료에 싣는 요지의 글자 수
BODY_MIN = 40  # 조문을 본 것으로 적으려면 적어도 이만큼은(짧은 조문은 전부) 실어야 한다
UNKNOWN_CASE = "자료에 없는 사건번호. 근거로 쓰지 않는다"
PLUGIN_HEAD = "2계층 — 개인 자료"

TOOL_DOC_V03 = """- statute_lookup {"law_name": "민법", "article": "제107조"} : 조문, 준용되는 조문, 그 조문의 대표 쟁점
- statute_search {"query": "검색어", "law_name": null} : 조문 검색
- precedent_search {"query": "핵심 용어 2–4개", "case_no": null} : 판례 검색. 사건번호를 알면 case_no 만 적는다
- read_source {"source_key": "precedent:사건번호", "offset": 0} : 원문 이어 읽기
- vexations_check {"query": "쟁점"} : 문언과 판례가 갈리는 쟁점 조회"""

_ARGS = {"statute_lookup": ({"law_name": str, "article": str}, {}), "statute_search": ({"query": str}, {"law_name": str}), "precedent_search": ({}, {"query": str, "case_no": str}),
         "read_source": ({"source_key": str}, {"offset": int}), "vexations_check": ({"query": str}, {})}
_ORDER = ("statute_lookup", "read_source", "vexations_check", "statute_search", "precedent_search")  # 짧은 것부터 싣고 남은 자리를 뒤에 준다


class SourcePlugin(Protocol):
    """개인 자료를 잇는 자리. 평가 실행기(run_ab)는 넘기지 않는다."""

    prefix: str  # 예: "book". 열쇠는 "book:…" 꼴이다

    def search(self, query: str, budget: int) -> list[tuple[str, str]]: ...  # (열쇠, 글)

    def source(self, key: str) -> str | None: ...


# ---------- 발문 ----------

# 잘못된 짝을 묻는 발문: '잘못 연결한 것은', '연결이 옳지 않은 것은', '바르게 짝지은 것이 아닌 것은'. 짝 자체를 두고 하는 말이어야 하고(민법상 '조합', '연결재무제표'는 아니다) 발문의 마지막 '것' 이어야 한다
_WRONG_LINK = re.compile(
    r"(?:(?:잘못|틀리게|않게|못하게)\s*(?:조합|연결|짝|묶)[^\s?.(（]{0,6}(?:\s*있는)?"
    r"|(?:조합|연결|짝)(?:이|은|으로|관계가|한|된|지은|지어진)?(?:\s*것(?:이|으로|으로서))?\s*(?:(?:옳|바르|올바르|맞|알맞|적절하|타당하)지\s*(?:않은|않는|못한|아니한)|잘못된|틀린)"
    r"|(?:바르|올바르|옳|맞|알맞)게\s*(?:조합|연결|짝|묶)[^?.(（]{0,12}?(?:않은|않는|아닌|못한|못된|아니한))"
    r"\s*것(?=[은인이]|을\s*고르)(?:은\s*어느\s*것)?[^것]*$")
_OX_CELL = re.compile(r"[(（]?([ㄱ-ㅎ])[.．)）]{0,2}\s*[:：]?\s*[(（]?\s*([○OoＯ〇×XxＸ✕])\s*[)）]?")
_PICKS = re.compile(r"[(（]?[ㄱ-ㅎ][)）]?(?:(?:[\s,，、·ㆍ․‧・/]|와|과|및)*[(（]?[ㄱ-ㅎ][)）]?)*[\s,.]*")
_NO_PICK = re.compile(r"(?:해당(?:\s*사항|하는\s*것)?이?\s*)?없(?:음|다)\s*[.]?")
LINK_NOTE = "선지 하나가 짝이나 조합 하나다. 선지에 든 짝이 모두 맞으면 그 선지를 O, 하나라도 틀리면 X 로 판정한다."
GROUP_NOTE = "선지는 답의 후보다. 발문이 묻는 지문을 빠짐없이 모은 선지(개수를 물으면 그 수가 맞는 선지) 하나를 O, 나머지를 X 로 판정하고 O 인 선지를 고른다."


def table_combo(option: str, kind: str) -> dict[str, str] | frozenset | None:
    """조합 선지를 엄격히 읽는다: 표에서 온 O·X('ㄱ: ○, ㄴ: ×'), 모두 고르는 문항의 'ㄱ, ㄴ' 과 '없음'. 다른 말이 하나라도 섞이면 None."""
    text = option.strip()
    if kind == "ox_matrix":
        cells = [_OX_CELL.fullmatch(c.strip()) for c in re.split(r"[,，/]", text)]
        return {m[1]: "O" if m[2] in "○OoＯ〇" else "X" for m in cells} if all(cells) and len({m[1] for m in cells}) == len(cells) else None
    if kind.startswith("select"):
        return frozenset(re.findall(r"[ㄱ-ㅎ]", text)) if _PICKS.fullmatch(text) else frozenset() if _NO_PICK.fullmatch(text) else None
    return None


def read_plan(q: dict) -> dict:
    """analyze 에 표·연결 선지를 더한 것.

    analyze 는 조합을 읽지 못하면 선지를 판정 단위로 쓰면서 극성을 '조합'인 채로 둔다. 그러면 gate_logic 이 '옳지 않은 것' 고르기로 검사해 맞는 답에 교정을 요구한다.
    짝 선지(linked)는 그 짝이 맞는지로 판정하고, 맞는 것(발문이 잘못된 짝을 물으면 틀린 것) 하나를 고르게 한다.
    '모두 고른 것'·'개수' 에서 읽지 못한 선지(grouped)는 답의 후보로 판정한다. 맞는 후보가 O 이므로 극성은 correct 지만, 발문의 뜻은 kind 로 남겨 지시문이 '옳지 않은 것' 을 '옳은 것' 이라고 하지 않게 한다.
    """
    plan = analyze(q)
    kind, combo = plan["kind"], {}
    if kind:
        combo = {k: table_combo(v, kind) for k, v in q["options"].items()}
    if plan["combo"] and (not kind.startswith("select") or None not in combo.values()):
        return plan
    wrong = bool(_WRONG_LINK.search(ask_sentence(q["stem"])))
    if kind is None:
        return {**plan, "polarity": "incorrect", "linked": True} if wrong else plan
    wrong = wrong and kind == "ox_matrix"
    units = statements(q["stem"])
    if units and not wrong and all(c is not None and (set(c) == set(units) if kind == "ox_matrix" else c <= set(units)) for c in combo.values()):
        return {**plan, "units": units, "combo": combo, "terms": {k: terms(v, 6) for k, v in units.items()}}
    plan = {**plan, "units": dict(q["options"]), "combo": {}, "terms": {k: terms(v, 6) for k, v in q["options"].items()}}
    if kind != "ox_matrix":
        return {**plan, "polarity": "correct", "grouped": True}
    return {**plan, "kind": None, "polarity": "incorrect" if wrong else "correct", "linked": True}


# ---------- 지시문 ----------


def _edit(text: str, *pairs: tuple[str, str]) -> str:
    for old, new in pairs:
        if text.count(old) != 1:
            raise RuntimeError(f"v0.2 지시문이 바뀌어 고칠 자리를 찾지 못했다: {old[:30]}")
        text = text.replace(old, new)
    return text


_LEDGER_FORM = '{"ledger": {"ㄱ": {"verdict": "O|X|?", "why": "60자 이내", "source_key": "…또는 null"}}, "tool_calls": [{"name": "도구 이름", "arguments": {…}}]}'


def system_text(calls, rules: bool = True) -> str:
    """v0.2 지시문에서 도구 목록과 몇 문장만 바꾼 것. rules 가 거짓이면(기존 DB 가 없으면) 형식규칙 도구를 뺀다."""
    doc = TOOL_DOC_V03 if rules else TOOL_DOC_V03.rsplit("\n", 1)[0]
    return _edit(
        HARNESS_SYSTEM, (TOOL_DOC, doc), (' "갈림 경고"는 그런 쟁점이다.', ""),
        ("\n\n도구\n", "\n6. 쟁점 끝의 (적극)·(소극)은 법원이 그 물음에 한 답이다. 지문의 O·X와 같은 뜻이 아니므로 물음과 지문을 맞춰 본다."
                       "\n7. 맞는 판결이 자료에 없으면 비슷한 판결로 대신하지 않는다. 근거 없이 아는 법리로 판정하고 그렇게 적는다."
                       "\n8. 조문이 다른 조문을 준용하면 준용되는 조문의 요건까지 본다.\n\n도구\n"),
        (f"(한 번에 최대 {MAX_TOOL_CALLS_PER_TURN}개)", f"(한 번에 최대 {calls}개)"),
        ('{"tool_calls": [{"name": "도구 이름", "arguments": {…}}]}', _LEDGER_FORM + "\n    ledger 는 지금까지 판단한 단위의 메모다. 바뀐 단위만 적고, 없으면 뺀다."))


def prompt_text() -> str:
    """실행 기록의 지시문 해시에 쓴다. 호출 수는 프로필의 해시가 따로 있다."""
    return system_text("N")


# ---------- 도구 ----------


def _label(op: str) -> str:
    return LABELS.get(op, f"[{op} — 판례 아님]")


def readable(body: str, n: int) -> bool:
    """본문을 n 자까지 실으면 읽었다고 할 만한가. 아니면 본 것으로 적지 않는다."""
    return n >= min(BODY_MIN, len(body))


class ToolBoxV3:
    """문항 하나 동안의 도구. 본문 글을 보인 원문(seen)과 청크(chunks)를 적고, 결과를 예산 안의 글로 돌려준다."""

    def __init__(self, lib: Library, *, subject: str | None = None, sources: Sequence[SourcePlugin] = ()):
        self.lib, self.subject, self.sources = lib.for_question(), subject, tuple(sources)
        self.seen: dict[str, None] = {}
        self.chunks: set[int] = set()
        self.ranges: set[tuple[int, int, int]] = set()
        self.rule_hits: dict[str, None] = {}
        self.calls: list[dict] = []
        self.routes: list[dict] = []
        self.asked: list[tuple[str, object]] = []  # ("query", 검색어) · ("statute", (법, 조)) · ("case", 번호)
        self._done: set[str] = set()
        self._batch: set[str] = set()
        self._reads: set[tuple[str, int]] = set()
        self.executed_ok = self.stalled = 0

    @property
    def stop_tools(self) -> bool:
        return self.executed_ok == 0 or self.stalled >= 2

    def progress(self) -> int:
        return len(self.seen) + len(self.chunks) + len(self.ranges) + len(self._reads)

    # gate_quotes 가 쓰는 두 조회. 개인 자료의 열쇠는 그 자료에 묻는다
    def source(self, key: str) -> tuple[str, str] | None:
        k = str(key or "").strip()
        for s in self.sources:
            if k.startswith(s.prefix + ":"):
                text = s.source(k)
                return (k, text) if text else None
        return self.lib.source(k)

    def passage(self, text: str, query: str, limit: int = 420) -> str:
        return self.lib.passage(text, query, limit)

    def call_many(self, jobs: list[tuple], budget: int) -> list[str]:
        """짧은 도구부터 부르고 남은 글자를 남은 호출 수로 나눠 준다. 돌려주는 차례는 부른 차례다."""
        before = self.progress()
        self.executed_ok = 0
        self._batch.clear()
        outs: dict[int, str] = {}
        rank = {n: i for i, n in enumerate(_ORDER)}
        order = sorted(range(len(jobs)), key=lambda i: (rank.get(jobs[i][0], 0) if isinstance(jobs[i][0], str) else 0, i))
        for n, i in enumerate(order):
            name, args = jobs[i]
            room = max(0, budget) // (len(order) - n)
            ok, text = self._call(name, args, room)
            self.executed_ok += int(ok)
            text = text[:room]  # 도구가 이미 맞춘다. 오류 글처럼 짧은 것이 아주 좁은 자리에 걸릴 때만 듣는다
            budget -= len(text)
            outs[i] = text
            self.calls.append({"name": clip(str(name), 60), "args": args, "ok": ok, "chars": len(text), "sha256": sha256_text(text), "head": text[:200]})
        self.stalled = self.stalled + 1 if self.progress() == before else 0
        return [outs[i] for i in range(len(jobs))]

    def _call(self, name, args, room: int) -> tuple[bool, str]:
        names = [n for n in _ARGS if n != "vexations_check" or self.lib.base]
        if not isinstance(name, str) or name not in names:
            return False, f"없는 도구: {clip(str(name), 40)}. 쓸 수 있는 도구: {', '.join(names)}"
        if not isinstance(args, dict):
            return False, "arguments 는 JSON 객체여야 한다"
        args = {k: v for k, v in args.items() if v is not None and k not in ("limit", "max_chars")}  # 이 둘은 예산이 정한다
        need, opt = _ARGS[name]
        kinds = {**need, **opt}
        missing, extra = sorted(set(need) - set(args)), sorted(set(args) - set(kinds))
        if missing or extra:
            return False, f"인자 오류: 빠짐 {missing}, 모름 {extra}"
        try:
            args = {k: kinds[k](v) for k, v in args.items()}
        except (TypeError, ValueError, OverflowError):
            return False, "인자 형식이 맞지 않는다"
        key = json.dumps([name, args], ensure_ascii=False, sort_keys=True)
        if key in self._done or key in self._batch:
            return False, "같은 조회를 이미 했다. 앞의 결과를 쓰거나 다른 조회를 한다"
        self._batch.add(key)
        ok, text, whole = getattr(self, name)(room=room, **args)
        if whole:  # 자리가 모자라 덜 보인 조회는 다시 부를 수 있다
            self._done.add(key)
        return ok, text

    # ---------- 조문 ----------

    @staticmethod
    def _statute_head(r) -> str:
        note = f" (주의: {TIMING_NOTE[r['timing']]})" if r["timing"] in TIMING_NOTE else ""
        return f"[statute:{r['law']}:{r['article']}]{note} "

    def borrowed(self, r) -> list[tuple[str, str]]:
        """이 조문이 준용하는 조문 [(법, 조)]. '준용' 이 든 문장만 보고 한 단계만 따라간다."""
        out: dict[tuple[str, str], None] = {}
        for m in re.finditer(r"[^\n]+?(?:다\.(?=\s|$)|$)", r["body"], re.M):
            if "준용" not in m[0]:
                continue
            s = re.sub(r"(제\s?\d{1,4}\s?조)\s*(?:내지|부터)\s*(?=제\s?\d{1,4}\s?조)", r"\1–", m[0])
            for ref in statute_refs(s, default_law=r["law"]):
                law = self.lib.resolve_law(ref["law"]) or ref["law"]
                if (law, ref["article"]) != (r["law"], r["article"]):
                    out[law, ref["article"]] = None
        return list(out)

    def statute_lookup(self, law_name: str, article: str, *, room: int) -> tuple[bool, str, bool]:
        law, art = self.lib.resolve_law(law_name), article_of(article)
        if not law:
            near = [x for x in self.lib.laws if textnorm(law_name)[:2] in textnorm(x)][:6]
            return False, f"자료에 없는 법령: {clip(law_name, 40)}" + (f". 비슷한 이름: {', '.join(near)}" if near else ""), True
        r = self.lib.statute(law, art) if art else None
        if not r and self.lib.statute(law, "전문"):
            return False, f"{law}: 조문 번호가 없는 법. article 에 '전문'이라고 적으면 글 전체를 읽는다", True
        if not r:
            return False, f"{law} {clip(article, 20)}: 자료에 없는 조문", True
        self.asked.append(("statute", (r["law"], r["article"])))
        extras: list[tuple[str, str | None]] = []  # (줄, 이 줄로 본문을 본 열쇠)
        more = []
        for i, (law2, art2) in enumerate(self.borrowed(r)):
            x = self.lib.statute(law2, art2)
            if i < 4 and x:
                extras.append(("준용: " + self._statute_head(x) + clip(x["body"], 200), f"statute:{x['law']}:{x['article']}"))
            else:
                more.append(f"{'' if law2 == r['law'] else law2 + ' '}{art2}" + (f"({x['title']})" if x and x.get("title") else "" if x else "(자료에 없음)"))
        if more:
            extras.append(("준용(번호만): " + clip(", ".join(more), 300), None))
        for u in self.lib.engine.article_lookup(f"{r['law']} {r['article']}", limit=5)["issues"]:
            q = re.sub(r"\s+", " ", u["question"]).strip()
            if u["polarity"] and not q.rstrip(" .)").endswith(u["polarity"]):
                q += f"({u['polarity']})"
            extras.append((f"대표 쟁점: precedent:{u['case_no']} · {'변경된 판례 · ' if 'warning' in u else ''}" + (q if len(q) <= 90 else "…" + q[-89:]), None))
        head = self._statute_head(r)
        keep = max(room // 2, room - sum(len(x) + 1 for x, _ in extras))
        n = max(0, min(2500, keep - len(head) - 6))
        out = head + clip(r["body"], n)
        whole = n >= len(r["body"])
        if readable(r["body"], n):
            self.seen[f"statute:{r['law']}:{r['article']}"] = None
        for line, key in extras:
            if len(out) + 1 + len(line) > room:
                whole = False
                continue
            out += "\n" + line
            if key:
                self.seen[key] = None
        return True, out, whole

    def statute_search(self, query: str, law_name: str | None = None, *, room: int) -> tuple[bool, str, bool]:
        law = self.lib.resolve_law(law_name) if law_name else None
        if law_name and not law:
            return False, f"자료에 없는 법령: {clip(law_name, 40)}", True
        self.asked.append(("query", query))
        lines, used = [], 0
        rows = [r for _, r in self.lib.search_statutes(query, law=law, limit=5, subject=self.subject)]
        for i, r in enumerate(rows):
            head = self._statute_head(r)
            n = max(0, min(500, (room - used) // (len(rows) - i) - len(head) - 7))
            if not readable(r["body"], n):
                break
            line = head + clip(r["body"], n)
            lines.append(line)
            used += len(line) + 1
            self.seen[f"statute:{r['law']}:{r['article']}"] = None
        return True, "\n".join(lines) or ("자리가 모자라 조문을 싣지 못했다" if rows else "찾은 조문이 없다"), len(lines) == len(rows)

    # ---------- 판례와 원문 ----------

    def labelled(self, key: str, body: str, a: int, b: int, room: int) -> tuple[str, int]:
        """body[a:b] 를 room 자 안에서. 법정·다수의견이 아닌 자리의 앞뒤에 표지를 넣는다. (글, 실제로 실은 끝자리)."""
        spans = self.lib.not_law_spans(key.removeprefix("precedent:")) if key.startswith("precedent:") else []
        marks: dict[int, str] = {}
        for s, e, op in spans:
            if s < b and e > a:
                marks[max(a, s)] = _label(op) + " "
        for s, e, op in spans:
            if a < e < b and not any(s2 <= e < e2 for s2, e2, _ in spans):
                marks.setdefault(e, f" [여기까지 {op}] ")
        out, at = "", a
        for i in [*sorted(marks), b]:
            part = body[at:i]
            if len(out) + len(part) > room:
                n = max(0, room - len(out))
                return out + part[:n], at + n
            out, at = out + part, i
            if i in marks:
                if len(out) + len(marks[i]) + 20 > room:
                    return out, at
                out += marks[i]
        return out, at

    def _mark_chunks(self, case_no: str, a: int, b: int) -> None:
        """이 자리에 온전히 든 청크는 이미 보인 것이다."""
        rows = self.lib.engine.db.execute("SELECT c.id,c.start,c.stop FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE p.case_no=? AND c.stop>? AND c.start<?", (case_no, a, b))
        for i, s, e in rows:
            self.ranges.add((i, max(a, s), min(b, e)))
            if a <= s and e <= b:
                self.chunks.add(i)

    def _show(self, r: dict, a: int, b: int, room: int) -> tuple[str, int]:
        key = f"precedent:{r['case_no']}"
        text, end = self.labelled(key, r["body"], a, b, room)
        if end > a:
            self.seen[key] = None
            if r["status"] == "index":
                self._mark_chunks(r["case_no"], a, end)
        return text, end

    def case_text(self, r: dict, query: str, room: int) -> str:
        """번호로 찾은 판결: 머리, 변경 경고, 쟁점, 요지(없으면 이유)."""
        lines = [f"[precedent:{r['case_no']}] {r['court']} {r['decided_on']}"]
        if r["overruled_by"]:
            lines.append(f"[⚠️ 판례변경됨: {', '.join(r['overruled_by'])}] 바꾼 판결을 먼저 읽는다")
        if r["holdings"]:
            lines.append("쟁점: " + clip(re.sub(r"\s+", " ", r["holdings"]), max(60, room // 5)))
        sec, body = ix.sections(r["body"]), r["body"]
        name = next((k for k in ("판결요지", "이유") if k in sec), None)
        a, b = sec[name] if name else (0, len(body))
        tail = "\n(이어 읽기: read_source offset {})"
        left = room - sum(len(x) + 1 for x in lines) - len(tail) - 14  # 이름표 7자와 이어 읽기 번호의 자리까지 뺀다. 덜 빼면 끝 글자가 잘리고 이어 읽기가 그 뒤부터다
        if b - a > left > 0 and query.strip():
            a, b = self.lib.engine._word_window(body, a, b, list(self.lib.engine.query_terms(query)[0]), left)
        text, end = self._show(r, a, b, max(0, left))
        return "\n".join([*lines, f"[{'결정요지' if name == '판결요지' and r['court'] == bi.CC else name or '본문'}] {text}"])[:max(0, room - len(tail) - 6)] + (tail.format(end) if end < len(body) else "")

    def precedent_search(self, query: str = "", case_no: str | None = None, *, room: int) -> tuple[bool, str, bool]:
        if not query.strip() and not case_no:
            return False, "query 나 case_no 가운데 하나는 있어야 한다", True
        first = ""
        if case_no:
            r = self.lib.precedent(case_no)
            no = (find_cases(case_no) or [case_no.strip()])[0]
            self.asked.append(("case", no))
            if r:
                return True, self.case_text(r, query, room), True
            first = self._absent(no, room)
            if not query.strip():
                return False, first, True
            room -= len(first) + 1
        self.asked.append(("query", query))
        extra = self._private(query, room // 4) if self.sources else ""
        got = self.lib.search(query, budget=max(0, room - len(extra) - bool(extra)), shown=frozenset(self.chunks), tool=True, ranges=self.ranges)
        self.take(got)
        return True, "\n".join(filter(None, (first, got["text"], extra))), True

    def take(self, got: dict) -> None:
        """엔진이 본문을 실은 판결만 본 것으로 적는다. 제목 줄은 적지 않고, 재인용은 옮긴 판결을 본 것이다."""
        for x in got["results"]:
            if not x["excerpts"]:
                continue
            self.seen[x["source_key"]] = None
            self.ranges.update((e["chunk"], e["start"], e["stop"]) for e in x["excerpts"] if "start" in e and "stop" in e)
            self.chunks |= {e["chunk"] for e in x["excerpts"] if e.get("full", True)}
        for p in got["proxy_holdings"]:
            self.seen[p["quoted_by"]] = None
        self.routes.append({"query": clip(got["query"], 80), **(got["route"] or {"side": "lexical", "why": "벡터 없음", "cover": None})})

    def _absent(self, no: str, room: int) -> str:
        """본문이 없는 번호. 상한 뒤 판결과 없는 번호는 같은 글이다. 상한 앞의 판결이 옮겨 적은 문장이 있으면 덧붙인다."""
        r = self.lib.engine.case_lookup(no)
        if r["status"] != "known_absent":
            return UNKNOWN_CASE
        out = f"본문 없음: {r['case_no']}(인용 {r['cited_by']}회). 이 번호를 근거로 쓰지 않는다"
        for p in r["proxy_holdings"][:2]:
            said = clip(re.sub(r"\s+", " ", p["text"]).strip(), 300)
            line = f'\n재인용(원문 없음): "{said}" ({p["quoted_by"]} 이 옮긴 문장. 인용은 이 열쇠로 한다)'
            if len(out) + len(line) <= room:
                out += line
                self.seen[p["quoted_by"]] = None
        return out

    def _private(self, query: str, room: int) -> str:
        """개인 자료의 결과. 공공 자료와 점수를 섞지 않고 뒤에 따로 붙인다."""
        out = PLUGIN_HEAD
        for s in self.sources:
            for key, text in s.search(query, max(0, room - len(out))):
                line = f"\n[{key}] {text}"
                if key.startswith(s.prefix + ":") and len(out) + len(line) <= room:
                    out += line
                    self.seen[key] = None
        return out if out != PLUGIN_HEAD else ""

    def read_source(self, source_key: str, offset: int = 0, *, room: int) -> tuple[bool, str, bool]:
        got = self.source(source_key)
        if not got:
            return False, UNKNOWN_CASE if find_cases(source_key) else f"자료에 없는 원문: {clip(source_key, 60)}", True
        key, body = got
        offset = min(max(0, offset), len(body))
        head, tail = f"[{key}] 전체 {len(body)}자 가운데 {offset}자부터\n", "\n(이어 읽기: offset {})"
        left = max(0, min(4000, room - len(head) - len(tail) - 6))
        if key.startswith("precedent:"):
            text, end = self._show(self.lib.precedent(key.removeprefix("precedent:")), offset, len(body), left)
        else:
            text, end = body[offset:offset + left], min(len(body), offset + left)
            if text:
                self.seen[key] = None
                self._rule_seen(key, text)
        if end > offset:
            self._reads.add((key, offset))
        whole = bool(text) or offset >= len(body)  # 자리가 모자라 한 글자도 못 실은 조회는 다시 부를 수 있다
        return True, head + (text or ("(자리가 모자라 싣지 못했다)" if not whole else "(더 없음)")) + (tail.format(end) if end < len(body) else ""), whole

    # ---------- 형식규칙 ----------

    def _rule_seen(self, key: str, text: str) -> None:
        if key.startswith("rule:"):
            self.rule_hits[key.removeprefix("rule:")] = None
            for quoted in re.findall(r'^판결 문장\((precedent:[^)\n]+)\): ".+"$', text, re.M):
                self.seen[quoted] = None

    def show_rule(self, r, text: str) -> None:
        self.seen[f"rule:{r['rule_id']}"] = None
        self._rule_seen(f"rule:{r['rule_id']}", text)

    def vexations_check(self, query: str, *, room: int) -> tuple[bool, str, bool]:
        self.asked.append(("query", query))
        arts = {(self.lib.resolve_law(x["law"]) or x["law"], x["article"]): 3.0 for x in statute_refs(query) if x["law"]}
        out = ""
        rows = [r for _, r in self.lib.match_rules(query, arts, subject=self.subject, limit=4)]
        shown = 0
        for i, r in enumerate(rows):
            line = f"[rule:{r['rule_id']}] " + rule_text(r, 350, brief=True)
            share = (room - len(out)) // (len(rows) - i) - 1
            if len(line) > share:
                line = clip(line, max(0, share - 6))
            if len(line) < 80:
                break
            out += ("\n" if out else "") + line
            shown += 1
            self.show_rule(r, line)
        return True, out or "찾은 쟁점이 없다", shown == len(rows)

    # ---------- 겨냥 ----------

    def aimed_at(self, unit: str) -> bool:
        """이 단위를 겨냥해 찾은 적이 있는가: 검색어 어간의 60% 이상이 단위 글에 있거나, 단위가 적은 조문·사건번호를 조회했다."""
        refs = {(self.lib.resolve_law(x["law"]) or x["law"], x["article"]) for x in statute_refs(unit) if x["law"]}
        cases = set(find_cases(unit))
        for kind, v in self.asked:
            if kind == "query":
                ts = terms(v, 14)
                if ts and sum(t in unit for t in ts) >= AIMED * len(ts):
                    return True
            elif v in (refs if kind == "statute" else cases):
                return True
        return False


# ---------- 자동 자료 ----------


def strict_card(unit: str, plan_refs: Sequence[tuple[str, str]], box: ToolBoxV3):
    """엄한 문: 원문을 대조했고, 지문 글자만으로 문턱을 넘고, 카드의 조문이 지문의 조문과 겹치는 규칙 하나."""
    for s, r in box.lib.match_rules(unit, None, subject=box.subject, limit=8, kinds=("split", "doctrine"), min_cover=SPLIT_COVER, strict=True):
        if r["quote_checked"] and s >= SPLIT_SCORE and diverges(r) and box.lib.rule_articles(r) & set(plan_refs):
            return r
    return None


# 문장이나 줄의 끝. 이어 붙은 결정요지는 '…아니한다.2. 다음 항목' 처럼 번호가 바로 온다. 판시사항은 마침표 없이 줄만 바뀐다
_END = re.compile(r"(?:다|\)|사례|음|함|임|됨|경우)[.](?=\D|$|\d{1,2}[.]\s)|(?=\n)")


def _term_weight(lib: Library, text: str, ts: Sequence[str]) -> float:
    """글에 든 질의 낱말의 무게 합. 낱말을 찾는 법은 엔진의 _word_window 와 같다."""
    form = lambda t: t[:-1] if t.endswith("다") and len(t) > 1 else t  # noqa: E731
    return sum(max(0.1, lib.engine.idf("precedents", t)) for t in set(ts) if re.search(r"\s?".join(map(re.escape, form(t))), text))


def holding_text(lib: Library, e: dict, unit: str, n: int = HOLDING_MAX) -> tuple[str, str | None, bool]:
    """발췌를 n 자 안에서 문장·줄 끝에 맞춰 싣는다. (글, 앞을 버렸으면 새로 고른 쟁점, 청크를 다 실었는가).

    한국어 문장은 끝에 결론이 있다. '…에 해당한다고' 에서 자르면 '할 수 없다' 가 사라져 뜻이 뒤집힌다. 그래서 지문과 가까운 문장들을 고른다.
    고른 창의 꼬리에 n 자를 넘는 문장의 앞 조각이 붙었으면, 그 앞의 완결된 문장들과 그 긴 문장 가운데 지문의 낱말이 더 든 쪽을 싣는다(같으면 앞쪽). 긴 문장 하나를 실을 때만 앞을 버린다.
    """
    pid, start, stop, body = lib.engine.db.execute("SELECT p.id, c.start, c.stop, p.body FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE c.id=?", (e["chunk"],)).fetchone()
    to_end = lambda i: i if body[i - 1:i] == "\n" else next((m.end() for m in _END.finditer(body, max(start, i - 3), stop) if m.end() >= i), stop)  # noqa: E731
    ts = list(lib.engine.query_terms(unit)[0])
    a, b = e["start"], to_end(e["stop"])
    if b - a > n:
        a, b = lib.engine._word_window(body, a, b, ts, n)
        cut, b = b, to_end(b)
        if b - a > n:
            tail = lambda s: s if b - s <= n else body.find(" ", b - n, b - 1) + 1 or b - n  # noqa: E731
            whole = max((m.end() for m in _END.finditer(body, a, cut) if body[a:m.end()].strip()), default=None)
            if whole is None:
                a = tail(a)
            elif _term_weight(lib, body[a:whole], ts) >= _term_weight(lib, body[tail(whole):b], ts):
                b = whole
            else:
                a = tail(whole)
    front, back = bool(body[start:a].strip()), bool(body[b:stop].strip())
    issue = tail_clip(lib.engine.issue_of(pid, ts), LINE_MAX) if front else None
    return ("(앞 줄임)… " if front else "") + body[a:b].strip() + (" …(잘림)" if back else ""), issue, not (front or back)


def recall_v03(q: dict, plan: dict, box: ToolBoxV3, *, auto_borrowed: bool = False) -> str:
    """문항이 적은 조문과 판례를 먼저 싣고, 지문을 돌아가며 한 겹씩 채운다. 실은 것만 본 것으로 적는다."""
    lib, used = box.lib, 0
    lead: list[str] = []
    name = "지문" if plan["combo"] else "선지"
    bundles: dict[str, list[str]] = {k: [] for k in plan["units"]}

    def room_for(cost: int) -> bool:
        nonlocal used
        if used + cost > RECALL_BUDGET:
            return False
        used += cost
        return True

    explicit = []
    for ref in plan["refs"][:8]:
        law = lib.resolve_law(ref["law"]) if ref["law"] else None
        r = lib.statute(law, ref["article"]) if law else None
        key = f"statute:{r['law']}:{r['article']}" if r else None
        if r and key not in box.seen and room_for(len(line := box._statute_head(r) + clip(r["body"], 900)) + len(SEP)):
            lead.append(line)
            box.seen[key] = None
            explicit.append(r)
    for c in plan["cases"]:
        r = lib.precedent(c)
        if r and f"precedent:{r['case_no']}" not in box.seen and used + 200 < RECALL_BUDGET:
            line = box.case_text(r, "", min(900, RECALL_BUDGET - used - len(SEP)))
            room_for(len(line) + len(SEP))
            lead.append(line)

    if auto_borrowed:
        for r in explicit:
            for law, art in box.borrowed(r)[:2]:
                if x := lib.statute(law, art):
                    key = f"statute:{x['law']}:{x['article']}"
                    body = x["body"]
                    line = "준용: " + box._statute_head(x) + (body if len(body) <= 240 else clip(body, 240 - len(" …(잘림)")))
                    if key not in box.seen and room_for(len(line) + len(SEP)):
                        lead.append(line)
                        box.seen[key] = None

    layers: dict[str, list] = {}
    for k, u in plan["units"].items():
        rows = [r for s, r in lib.search_statutes(u, limit=3, subject=box.subject, min_cover=0.2) if s >= MIN_SCORE]
        named = [(lib.resolve_law(x["law"]) or x["law"], x["article"]) for x in statute_refs(u) if x["law"]]
        got = lib.search(u, budget=1400, limit=2, tail=(0, 0), excerpt="holdings_even", recall=True)
        layers[k] = [("statute", rows[0]) if rows else None, *(("case", x) for x in got["results"][:2]), *[None] * (2 - len(got["results"][:2])),
                     ("rule", (u, named or [(r["law"], r["article"]) for r in rows]))]
        box.routes.append({"query": clip(u, 80), "auto": True, **(got["route"] or {})})

    def add(k: str, line: str) -> bool:
        head = 0 if bundles[k] else len(f"[{name} {k}]") + len(SEP)
        if not room_for(head + len(line) + 1):
            return False
        bundles[k].append(line)
        return True

    cards: set[str] = set()
    parts: set[tuple[int, str]] = set()  # 일부만 실은 청크와 그 글. 다 실은 것만 box.chunks 에 적어 도구가 나머지를 다시 보일 수 있게 한다
    for n in range(4):
        for k in bundles:
            kind, x = layers[k][n] or (None, None)
            if kind == "statute":
                key = f"statute:{x['law']}:{x['article']}"
                if key not in box.seen and add(k, box._statute_head(x) + clip(x["body"], 300)):
                    box.seen[key] = None
            elif kind == "case":
                e = next((e for e in x["excerpts"] if e["is_law"]), None)
                if not e:
                    continue
                text, other, whole = holding_text(lib, e, plan["units"][k])
                if e["chunk"] in box.chunks or (e["chunk"], text) in parts:
                    add(k, f"{x['source_key']} — 다른 묶음에 실은 판결")
                    continue
                issue = f"쟁점: {other}" if other else next((s for s in x["text"].split("\n") if s.startswith("쟁점: ")), "")
                warn = x["warning"] + " 바꾼 판결을 먼저 읽는다" if "warning" in x else ""
                if add(k, "\n".join(filter(None, (f"[{x['source_key']}] {x['court']} {x['decided_on']}", warn, issue, f"{e['label']} {text}")))):
                    box.seen[x["source_key"]] = None
                    parts.add((e["chunk"], text))
                    if whole:
                        box.chunks.add(e["chunk"])
            elif kind == "rule" and (r := strict_card(*x, box)) and r["rule_id"] not in cards:
                text = rule_text(r, 260, brief=True)
                if add(k, f"[참고 쟁점 · rule:{r['rule_id']}] {text}"):
                    cards.add(r["rule_id"])
                    box.show_rule(r, text)
    return SEP.join([*lead, *("\n".join([f"[{name} {k}]", *v]) for k, v in bundles.items() if v)]) or "(자동 조회 결과 없음)"


# ---------- 장부 ----------


def read_ledger(text: str, units) -> dict[str, dict]:
    """응답에 든 장부. 꼴이 틀린 칸은 버린다. 장부가 없거나 깨져도 오류가 아니다."""
    out: dict[str, dict] = {}
    for o in json_objects(text):
        led = o.get("ledger")
        for k, v in led.items() if isinstance(led, dict) else ():
            c = normalize_checks({k: v}, [k])[k]
            if k in units and c["verdict"]:
                why = v.get("why") if isinstance(v, dict) else None
                out[k] = {"verdict": c["verdict"], "why": clip(re.sub(r"\s+", " ", why).strip(), WHY_MAX) if isinstance(why, str) else "", "source_key": c["source_key"]}
    return out


def ledger_text(ledger: dict[str, dict], units) -> str:
    lines = []
    for k in units:
        c = ledger.get(k)
        lines.append(f"{k} ? — 판단 안 함" if not c else f"{k} {c['verdict']} — {c['why'] or '까닭 없음'}" + (f" ({c['source_key']})" if c["source_key"] else ""))
    return "지금까지의 장부\n" + "\n".join(lines) + "\n장부에 근거가 있는 지문은 그대로 옮긴다. 빈 지문과 ? 만 새로 판단한다. 처음부터 다시 풀지 않는다."


# ---------- 검사와 교정 ----------


def successor(lib: Library, case_no: str) -> dict | None:
    """이 판결을 바꾼 판결. 그것이 또 바뀌었으면 마지막 것."""
    r, seen = lib.precedent(case_no), {case_no}
    out = None
    while r and r["overruled_by"] and r["overruled_by"][-1] not in seen:
        seen.add(r["overruled_by"][-1])
        r = lib.precedent(r["overruled_by"][-1])
        out = r or out
    return out


def gate_authority(good: list[dict], box: ToolBoxV3, *, show: bool = True) -> list[dict]:
    """확인된 인용의 권위 문제 [{unit, source_key, code, message, …}]: 법정·다수의견이 아닌 문장, 변경된 판결.

    show 면 바꾼 판결의 요지를 글에 싣고 본 것으로 적는다. 모델에게 보내지 않을 검사에서는 끈다.
    """
    out = []
    for g in good:
        if not g["source_key"].startswith("precedent:"):
            continue
        no = g["source_key"].removeprefix("precedent:")
        r = box.lib.precedent(no)
        if op := box.lib.dissent_of(no, g["quote"]):
            out.append({**g, "code": "not_law_source", "opinion": op, "message": f"{g['unit']}: 인용한 문장은 {g['source_key']} 의 {op}이다. 법원의 판단이 아니므로 근거로 쓰지 않는다"})
        elif r and r["overruled_by"]:
            new, said = successor(box.lib, no) if show else None, ""
            if new:
                a, b = ix.sections(new["body"]).get("판결요지") or ix.sections(new["body"]).get("이유") or (0, len(new["body"]))
                said = f" 바꾼 판결 [precedent:{new['case_no']}] 의 요지: \"{box._show(new, a, b, 400)[0].strip()}\""
            out.append({**g, "code": "overruled_source", "overruled_by": r["overruled_by"],
                        "message": f"{g['unit']}: {g['source_key']} 는 {', '.join(r['overruled_by'])} 로 변경된 판례다. 변경된 부분이 이 쟁점인지 확인한다.{said}"})
    return out


def pick_option(plan: dict, checks: dict[str, dict]) -> int | None:
    """판정에서 바로 계산되는 정답 번호. 하나로 정해지지 않으면 None."""
    want = "O" if plan["combo"] or plan["polarity"] == "correct" else "X"
    hits = [k for k, v in option_verdicts(plan, checks).items() if v == want]
    return int(hits[0]) if len(hits) == 1 else None


def reject_flips(plan: dict, first: dict[str, dict], checks: dict[str, dict], good: list[dict], old_good: list[dict], fallen: set[str]) -> tuple[dict[str, dict], list[dict]]:
    """(되돌린 판정, 거부한 뒤집기). 교정에서 바뀐 O·X 는 교정 전에 없던 확인된 인용이 있어야 받는다. 첫 근거가 무너진 단위(fallen)는 뺀다."""
    ident = lambda g: (g["source_key"], textnorm(g["quote"]))  # noqa: E731
    old = {ident(g) for g in old_good}
    fresh = {g["unit"] for g in good if ident(g) not in old}
    out, rejected = dict(checks), []
    for k, c in first.items():
        if c["verdict"] in ("O", "X") and checks[k]["verdict"] != c["verdict"] and k not in fresh and k not in fallen:
            rejected.append({"unit": k, "first": c["verdict"], "proposed": checks[k]["verdict"], "source_key": checks[k]["source_key"], "quote": checks[k]["quote"]})
            out[k] = c
    return out, rejected


def correction_text(problems: list[dict], plan: dict, calls: int) -> str:
    lines = "\n".join(f"- {p['message']}" for p in problems)
    tools = (f"도구는 이번 응답에서 한 번만 더 쓸 수 있다(최대 {calls}개). 쓸 것이 없으면 바로 최종 답을 낸다." if calls else "도구는 더 쓸 수 없다.")
    return (f"자동 검사에서 아래 문제가 나왔다.\n{lines}\n\n이 문제는 {ask_text(plan)}다. 문제가 된 단위만 다시 본다. 판정을 정답에 억지로 끼워 맞추지 말고 법리로 다시 본다. "
            "O·X 를 바꾸려면 바꾼 판정을 뒷받침하는 새 인용이 있어야 한다. 없으면 처음 판정을 그대로 둔다. 원문에 없는 인용은 source_key 와 quote 를 null 로 바꾼다.\n"
            f"{tools}\n최종 답의 꼴: {final_format(plan)}")


# ---------- 풀이 ----------


def parse_jobs(calls: list[dict], most: int) -> list[tuple]:
    jobs = []
    for c in calls:
        if len(jobs) >= most:
            break
        fn = c.get("function") if isinstance(c.get("function"), dict) else {}
        name, args = c.get("name") or fn.get("name"), c.get("arguments", c.get("args", fn.get("arguments", {})))
        if isinstance(args, str):
            args = next(iter(json_objects(args)), None)
        if (name, args) not in jobs:
            jobs.append((name, args))
    return jobs


def run_tools_v03(calls: list[dict], box: ToolBoxV3, most: int, budget: int = TOOL_RESULT_BUDGET_V03) -> str:
    """머리표까지 합쳐 budget 자 안에서 돌려준다."""
    unique = parse_jobs(calls, len(calls))
    jobs = unique[:most]
    heads = [f"[{clip(str(name), 40)}]\n" for name, _ in jobs]
    tail = f"\n\n(한 번에 {most}개까지만 실행했다. 나머지 {len(unique) - most}개는 실행하지 않음)" if len(unique) > most else ""
    outs = box.call_many(jobs, budget - len(tail) - sum(len(h) + 2 for h in heads))
    return "\n\n".join(h + o for h, o in zip(heads, outs)) + tail


def solve_harness_v03(q: dict, llm, lib: Library, profile: Profile, *, auto_borrowed: bool = False, sources: Sequence[SourcePlugin] = ()) -> dict:
    plan = read_plan(q)
    units = plan["units"]
    box = ToolBoxV3(lib, subject=q["subject"], sources=sources)
    material = recall_v03(q, plan, box, auto_borrowed=auto_borrowed)
    limit, most = min(BASE_TURNS, profile.max_turns), profile.max_tool_calls_per_turn
    turns_note = (f"응답은 기본 {limit}번이다. 판정하지 못한 단위가 남은 채 새 원문이 계속 나오면 {profile.max_turns}번까지 는다. 마지막 응답은 미리 알리며, 그것은 최종 답이어야 한다."
                  if profile.max_turns > limit else f"응답은 최대 {limit}번이고 마지막 응답은 최종 답이어야 한다.")
    note = LINK_NOTE if plan.get("linked") else GROUP_NOTE if plan.get("grouped") else ""
    msgs = [{"role": "system", "content": system_text(most, bool(lib.base))},
            {"role": "user", "content": first_message(q, plan, material, limit).rsplit("\n\n", 1)[0] + "\n\n" + (f"{note}\n\n" if note else "") + turns_note}]
    replies: list[Reply] = []
    phases: dict[str, dict] = {}
    ledger: dict[str, dict] = {}
    length_asked = False

    def send(phase: str) -> Reply:
        r = llm.chat(msgs, phase=phase)
        replies.append(r)
        msgs.append({"role": "assistant", "content": r.text or "(빈 응답)"})
        t = phases.setdefault(phase, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "length_stops": 0})
        for k, v in (("calls", 1), ("prompt_tokens", r.prompt_tokens), ("completion_tokens", r.completion_tokens), ("length_stops", int(r.finish_reason == "length"))):
            t[k] += v
        ledger.update(read_ledger(r.text, units))
        return r

    def ask(phase: str) -> str:
        """상한에 걸려 읽을 것이 없으면 풀이 글 없이 JSON 만 다시 달라고 한 번만 묻는다(문항마다 한 번)."""
        nonlocal length_asked
        r = send(phase)
        if r.finish_reason == "length" and profile.on_length_stop == "ask_json_only_once" and not length_asked and not any(read_reply(r.text)):
            length_asked = True
            msgs.append({"role": "user", "content": "응답이 길이 상한에 걸려 잘렸다. 풀이 글을 쓰지 말고 JSON 객체 하나만 바로 낸다."})
            r = send(phase)
        return r.text

    # 도구 루프
    final, text, turn = None, "", 0
    while turn < limit:
        turn += 1
        text = ask("final" if turn == limit else "tool")
        calls, final = read_reply(text)
        if final or turn == limit:
            break
        before = box.progress()
        body = run_tools_v03(calls, box, most) if calls else "응답을 읽지 못했다. 도구 호출이나 최종 답을 JSON 객체 하나로 낸다."
        still_open = any(k not in ledger or ledger[k]["verdict"] == "?" or not ledger[k]["source_key"] for k in units)
        if calls and box.stop_tools:
            limit = turn + 1
        elif turn + 1 == limit and limit < profile.max_turns and box.progress() > before and still_open:
            limit += 1
        left = limit - turn
        if left > 1:
            body += f"\n\n남은 응답 {'적어도 ' if limit < profile.max_turns else ''}{left}번."
        else:
            body += f"\n\n{ledger_text(ledger, units)}\n\n다음 응답이 마지막이다. 도구를 부르지 말고 최종 답을 낸다."
        msgs.append({"role": "user", "content": body})

    flags: list[dict] = []

    def inspect(f: dict | None, checks: dict[str, dict], second: bool = False):
        """(문제, 확인된 인용, 확인되지 않은 인용)."""
        if not f:
            return [{"code": "no_final_answer", "message": "최종 답 JSON 을 읽지 못했다"}], [], []
        bad_quotes, good, bad = gate_quotes(checks, box, box.seen)
        authority = gate_authority(good, box, show=not second)
        flags.extend({k: v for k, v in x.items() if k != "message"} | {"after_correction": second} for x in authority)
        weak = [x for x in authority if x["code"] == "not_law_source"]
        good = [g for g in good if not any((g["unit"], g["quote"]) == (x["unit"], x["quote"]) for x in weak)]
        bad += [{"unit": x["unit"], "source_key": x["source_key"], "quote": x["quote"], "reason": x["code"]} for x in weak]
        # 변경은 다른 쟁점에 관한 것일 수 있으므로 교정 뒤에는 받아들인다
        authority = [x for x in authority if not (second and x["code"] == "overruled_source")]
        have = {g["unit"] for g in good}
        bare = [k for k in units if k not in have]
        logic = gate_logic(plan, f, checks)
        for p in logic:
            if plan.get("grouped"):
                p["message"] = p["message"].replace("'옳은 것'", "'발문의 답과 같은 것'")
            if p["code"] == "combo_no_match":
                p["message"] = p["message"].replace("적어도 한 지문의 판정이 틀렸다", f"확인된 근거가 없는 지문: {', '.join(bare) or '없음'}")
        lost = [k for k in bare if not box.aimed_at(units[k])] if profile.evidence_gate == "ask" else []
        if profile.evidence_gate == "zero_tool" and not second and not box.calls and not (logic or bad_quotes or authority):
            chosen = str(as_choice(f.get("final_choice")))
            if plan["combo"] or chosen in bare or (plan["polarity"] == "incorrect" and len(bare) >= 2):
                lost = bare
        none = [{"code": "no_evidence", "message": f"근거를 찾아보지 않은 단위: {', '.join(lost)}. 이 단위를 검색한다. 판정을 바꾸라는 뜻이 아니다"}] if lost else []
        return logic + bad_quotes + [{"code": x["code"], "message": x["message"]} for x in authority] + none, good, bad

    read_checks = lambda f: normalize_checks((f or {}).get("statement_checks" if plan["combo"] else "option_checks"), units)  # noqa: E731
    checks = read_checks(final)
    problems, good, bad = inspect(final, checks)
    choice = first_choice = as_choice(final.get("final_choice")) if final else None
    first_problems, second_choice, rejected, corrected = problems, None, [], False
    if problems:
        corrected = True
        allowed = profile.correction_tool_calls if final else 0
        msgs.append({"role": "user", "content": correction_text(problems, plan, allowed)})
        text2 = ask("correction")
        calls, again = read_reply(text2)
        if calls and allowed:  # 도구는 여기서 한 턴뿐이다
            msgs.append({"role": "user", "content": run_tools_v03(calls, box, allowed) + "\n\n다음 응답이 마지막이다. 도구를 부르지 말고 최종 답을 낸다."})
            text2 = ask("correction")
            _, again = read_reply(text2)
        if again:
            second_choice = choice = as_choice(again.get("final_choice"))
            new = read_checks(again)
            if final:
                fallen = {x["unit"] for x in flags}
                raw_new = new
                # 근거 검색 권고는 논리·인용·권위 검사와 구분한다.
                errors, new_good, _ = inspect(again, raw_new, True)
                new, rejected = reject_flips(plan, checks, raw_new, new_good, good, fallen)
                if rejected:
                    restored = pick_option(plan, new)
                    if (restored is None and second_choice is not None and not any(p["code"] != "no_evidence" for p in errors)
                            and all(c["verdict"] in ("O", "X") for c in raw_new.values())):
                        new, choice, rejected = raw_new, second_choice, []
                    else:
                        choice = restored or first_choice
                        again = {**again, "final_choice": choice}
                flags[:] = [x for x in flags if not x["after_correction"]]
            final, checks = again, new
            problems, good, bad = inspect(final, checks, True)
        elif not final:
            text = text2
    fallback = not final and not stated_choice(json_objects(text))[0]
    if fallback:
        choice = fallback_choice(text)
    have = {g["unit"]: 0 for g in good}
    for g in good:
        have[g["unit"]] += 1
    return {
        "final_choice": choice, "parse_fallback": fallback, "turns": len(replies), "tool_calls": box.calls, "vexations_hits": list(box.rule_hits),
        "verified_quotes": good, "unverified_quotes": bad, "self_corrected": corrected, "first_choice": first_choice, "second_choice": second_choice,
        "gate_first": first_problems, "gate_final": problems, "polarity": plan["polarity"], "combo_kind": plan["kind"], "polarity_understood": (final or {}).get("polarity_understood"),
        "option_checks": {k: {"verdict": v} for k, v in option_verdicts(plan, checks).items()} if plan["combo"] else checks, "statement_checks": checks if plan["combo"] else {},
        "sources_shown": list(box.seen), "recall_chars": len(material),
        "ledger": ledger, "ledger_differs": [k for k, c in ledger.items() if final and checks[k]["verdict"] and c["verdict"] != checks[k]["verdict"]],
        "evidence": {k: {"quotes": have.get(k, 0), "searched": box.aimed_at(u)} for k, u in units.items()}, "flip_rejected": rejected, "authority_flags": flags,
        "phase_tokens": phases, "routes": box.routes, "length_retry": length_asked, **usage_sum(replies)}
