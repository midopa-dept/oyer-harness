"""한 문항을 푸는 두 갈래.

Arm A(solve_baseline): 문항 글만 주고 한 번 묻는다.
Arm B(solve_harness): 0단계 문항 분석 → 1단계 조문·판례·형식규칙 자동 조회 → 2단계 도구 루프(최대 4턴)
  → 3단계 극성·모순·인용 검사와 한 번의 교정(합쳐 최대 5턴). 0·1·3단계의 검사는 모델을 부르지 않는다.

이 모듈은 정답을 읽지 않으며, 정답을 인자로 받는 함수도 없다.
"""

import json
import re

from .common import classify_ask, combo_option, quote_check, statements, statute_refs, terms
from .llm import Reply, json_objects
from .tools import TIMING_NOTE, TOOL_DOC, Corpus, ToolBox, clip, diverges

MAX_TOOL_CALLS_PER_TURN = 6
RECALL_BUDGET = 9000      # 1단계 자료의 글자 수 상한
TOOL_RESULT_BUDGET = 7000  # 도구 결과 한 턴의 글자 수 상한
SEP = "\n\n"              # 1단계 자료 사이의 구분자. 상한에 함께 센다
MIN_SCORE = 5.0
SPLIT_SCORE, SPLIT_COVER = 8.0, 0.3   # 원문을 대조한 갈림 경고의 문턱
NOTE_SCORE, NOTE_COVER = 12.0, 0.45   # 원문을 대조하지 않은 쟁점의 문턱
CIRCLED = "①②③④⑤"

KIND_TEXT = {
    None: {"correct": "옳은 것 하나를 고르는 문제", "incorrect": "옳지 않은 것 하나를 고르는 문제"},
    "ox_matrix": "지문마다 옳음(O)·옳지 않음(X)을 판정해 그 조합과 같은 선지를 고르는 문제",
    "select_correct": "옳은 지문만 모두 모은 선지를 고르는 문제",
    "select_incorrect": "옳지 않은 지문만 모두 모은 선지를 고르는 문제",
    "count_correct": "옳은 지문의 개수를 고르는 문제",
    "count_incorrect": "옳지 않은 지문의 개수를 고르는 문제",
}


def question_text(q: dict) -> str:
    return q["stem"] + "\n\n" + "\n".join(f"{CIRCLED[int(k) - 1]} {v}" for k, v in sorted(q["options"].items()))


# ---------- 응답 읽기 ----------


def as_choice(v) -> int | None:
    """정수 1–5, 또는 글자 전체가 '3'·'3번'·'③' 꼴일 때만 번호로 읽는다."""
    if type(v) is int:
        return v if 1 <= v <= 5 else None
    m = re.fullmatch(r"([1-5])\s*번?|([①-⑤])", v.strip()) if isinstance(v, str) else None
    if not m:
        return None
    return int(m.group(1)) if m.group(1) else CIRCLED.index(m.group(2)) + 1


def stated_choice(objs: list[dict]) -> tuple[bool, int | None]:
    """(final_choice 칸이 있었는가, 마지막으로 적은 값). 칸은 있는데 값이 틀렸으면 (True, None)."""
    last = next((o for o in reversed(objs) if "final_choice" in o), None)
    return last is not None, as_choice(last["final_choice"]) if last else None


_NUM = r"([\-−]?[0-9①-⑳])"
_ANSWER_RES = (re.compile(r"final_choice[^\w\-−.\[]{0,6}" + _NUM),
               re.compile(r"(?:정답|최종\s*답|답)\s*(?:은|는|:|：)?\s*(?:선지\s*)?\**\s*" + _NUM))
_JOIN = r"(?:또는|혹은|아니면|그리고|내지|이거나|거나|이나|나|및|와|과|or\b|and\b)"
_MARK = r"[,，、/·ㆍ∙;；&+|]"
_NEXT = r"(?:[\-*•][ \t]+)?(?:(?:최종\s*)?(?:정?답)\s*(?:은|는|:|：)?\s*)?(?:선지\s*|제\s*)?[\"'(*]*[\-−]?[\d①-⑳]"
# 답 번호 바로 뒤에 이어지면 한 자리 답이 아닌 것
_MORE_RE = re.compile(
    r"[.,]?\d|[ \t]*번?[\"'*)]*[ \t]*[\d①-⑳]"  # 숫자·소수, 나란히 적은 번호
    r"|[ \t]*번?[\"'*()]*[ \t]*(?:" + _MARK + r"|[~∼～–\-])[ \t]*(?:선지[ \t]*)?[\"'(*]*[\-−]?[\d①-⑳]"  # 같은 줄에서 쉼표·물결 등으로 이은 번호
    r"|\s*번?[\"'*()]*\s*(?:" + _MARK + r"\s*)*" + _JOIN + r"\s*(?:" + _MARK + r"\s*)*" + _NEXT +  # '또는' 따위로 이은 번호는 줄이 바뀌어도, 쉼표가 끼어도 복수 답이다
    r"|\s*번?[\"'*)]*\s*[이가]?\s*아[니닌]"  # '1번이 아니라 2번'
    # 쉼표 뒤나 다음 줄에 번호만 있으면 복수 답이고, '2번은 틀리다'·'2. …' 처럼 설명이 이어지면 아니다
    r"|[ \t]*번?[*)]*[ \t]*(?:" + _MARK + r")?[ \t]*\n\s*(?:[\-*•][ \t]+)?[(*]*[\d①-⑳]\s*번?[*)]*[ \t]*(?:이다|입니다)?[ \t]*\.?[ \t]*(?=\n|$)", re.I)


def fallback_choice(text: str) -> int | None:
    """JSON 에 답 칸이 없을 때 글에서 마지막으로 밝힌 답을 찾는다. 그 답이 한 자리 번호 하나가 아니면 답이 없는 것으로 본다."""
    text = re.sub(r"\s{10,}", lambda m: "\n" if "\n" in m[0] else " ", text)  # 공백만 길게 이어진 응답에서 아래 식이 느려지지 않게
    for p in _ANSWER_RES:
        found = list(p.finditer(text))
        if found:
            m = found[-1]
            before = _MORE_RE.match(text, found[-2].end()) if len(found) > 1 else None  # '정답은 1번 또는 정답은 2번'
            return None if _MORE_RE.match(text, m.end()) or (before and before.end() >= m.end()) else as_choice(m.group(1))
    return None


def usage_sum(replies: list[Reply]) -> dict:
    return {"prompt_tokens": sum(r.prompt_tokens for r in replies), "completion_tokens": sum(r.completion_tokens for r in replies),
            "elapsed_s": round(sum(r.elapsed_s for r in replies), 3), "usage_raw": [r.usage for r in replies],
            "reasoning_chars": [r.reasoning_chars for r in replies], "finish_reasons": [r.finish_reason for r in replies], "responses": [r.text for r in replies]}


# ---------- Arm A ----------

BASE_SYSTEM = """당신은 대한민국 변호사시험 선택형 문제를 푸는 법률 전문가다. 대한민국 현행 법령과 대법원 판례에 따라 판단한다.
발문이 옳은 것을 묻는지 옳지 않은 것을 묻는지 확인하고 선지를 하나씩 검토한 뒤 정답 번호 하나를 고른다.
출력은 JSON 객체 하나뿐이다: {"final_choice": 1부터 5까지의 정수, "brief_reason": "두 문장 이내"}"""


def solve_baseline(q: dict, llm) -> dict:
    r = llm.chat([{"role": "system", "content": BASE_SYSTEM}, {"role": "user", "content": question_text(q)}])
    stated, choice = stated_choice(json_objects(r.text))
    return {"final_choice": choice if stated else fallback_choice(r.text), "parse_fallback": not stated, "turns": 1, **usage_sum([r])}


# ---------- 0단계 ----------


def topic_phrase(stem_text: str) -> str:
    """'신주발행무효의 소에 관한 설명 중 …' 의 앞부분. '이에 관한'처럼 앞을 가리키기만 하면 빈 문자열."""
    m = re.search(r"([^.\n]{2,60}?)에 관한 (?:다음 )?설명", stem_text)
    return "" if not m or re.search(r"(?:^|\s)(?:이|위|아래|이 사례|위 사례)$", m.group(1)) else m.group(1)


def analyze(q: dict) -> dict:
    """극성, 판정할 단위(선지 또는 ㄱㄴㄷ 지문), 인용 조문, 단위별 핵심 용어. 모델을 부르지 않는다."""
    polarity, kind = classify_ask(q["stem"])
    units = statements(q["stem"]) if kind else {}
    combo = {k: combo_option(v, kind) for k, v in q["options"].items()} if kind else {}
    if kind and (not units or any(v is None for v in combo.values())):
        units, combo = {}, {}  # 상자를 읽지 못하면 선지 자체를 판정 단위로 쓴다
    return {"polarity": polarity, "kind": kind, "units": units or dict(q["options"]), "combo": combo,
            "refs": statute_refs(question_text(q)), "cases": list(q["cited_cases"]),
            "topic": terms(topic_phrase(q["stem"]), 4),
            "terms": {k: terms(v, 6) for k, v in (units or q["options"]).items()}}


# ---------- 1단계 ----------


def recall(q: dict, plan: dict, corpus: Corpus, box: ToolBox) -> str:
    """문항과 맞는 조문·판례·형식규칙을 먼저 찾아 붙인다. 보여 준 열쇠는 box.seen 에 남는다."""
    subject = q["subject"]
    used = 0
    parts: list[str] = []

    def add(line: str) -> bool:
        nonlocal used
        cost = len(line) + (len(SEP) if parts else 0)
        if used + cost > RECALL_BUDGET:
            return False
        used += cost
        parts.append(line)
        return True

    articles: dict[tuple, float] = {}
    shown: set[str] = set()

    def add_statute(r, n: int) -> None:
        key = f"statute:{r['law']}:{r['article']}"
        note = f" (주의: {TIMING_NOTE[r['timing']]})" if r["timing"] in TIMING_NOTE else ""
        if key not in shown and add(f"[{key}]{note}\n{clip(r['body'], n)}"):
            shown.add(key)
            box.show({"source_key": key})

    cited = []
    for ref in plan["refs"]:
        law = corpus.resolve_law(ref["law"]) if ref["law"] else None
        r = corpus.statute(law, ref["article"]) if law else None
        if r:
            articles[(law, ref["article"])] = 3.0
            cited.append(r)
    per_unit = {k: corpus.search_statutes(u, limit=3, subject=subject, min_cover=0.2) for k, u in plan["units"].items()}
    per_unit = {k: [r for s, r in rows if s >= MIN_SCORE] for k, rows in per_unit.items()}
    for rows in per_unit.values():
        for r in rows[:2]:
            articles.setdefault((r["law"], r["article"]), 1.0)

    def add_rules(checked: bool, limit: int, min_score: float, min_cover: float, title: str) -> None:
        """단위마다 갈리는 쟁점을 찾아 점수가 높은 것부터 limit 개까지 붙인다."""
        cards: dict[str, tuple[float, object]] = {}
        for u in plan["units"].values():
            for s, r in corpus.match_rules(u + " " + " ".join(plan["topic"]), articles, subject=subject, limit=3, kinds=("split", "doctrine"),
                                           min_cover=min_cover, strict=not checked):
                if bool(r["quote_checked"]) == checked and s >= min_score and diverges(r) and s > cards.get(r["rule_id"], (0.0, None))[0]:
                    cards[r["rule_id"]] = (s, r)
        for _, r in sorted(cards.values(), key=lambda x: (-x[0], x[1]["rule_id"]))[:limit]:
            card = box.rule_card(r, 260)
            if add(f"[{title} · {card['source_key']}] 문언만 읽은 결론과 판례의 결론이 다를 수 있는 쟁점\n{card['text']}"):
                box.show(card)

    # 판결 원문과 대조한 갈림은 맨 앞에, 대조하지 않은 쟁점은 더 엄하게 골라 조문·판례 뒤에 둔다
    add_rules(True, 4, SPLIT_SCORE, SPLIT_COVER, "갈림 경고")

    for r in cited[:8]:
        add_statute(r, 900)
    topic = [r for s, r in corpus.search_statutes(" ".join(plan["topic"]), limit=3, subject=subject, min_cover=0.5) if s >= MIN_SCORE] if plan["topic"] else []
    for r in topic:
        add_statute(r, 600)
    for n in range(2):  # 단위를 돌아가며 1등부터 붙여 앞 단위가 자리를 다 쓰지 않게 한다
        for rows in per_unit.values():
            if n < len(rows):
                add_statute(rows[n], 420)
    for c in plan["cases"]:
        r = corpus.precedent(c)
        key = f"precedent:{r['case_no']}" if r else None
        if r and add(f"[{key}] {r['decided_on']}\n{clip(r['summary'] or r['holdings'] or r['body'], 900)}"):
            box.show({"source_key": key})
    found = {k: [r for s, r in corpus.search_precedents(u + " " + " ".join(plan["topic"]), limit=2, min_cover=0.4) if s >= MIN_SCORE]
             for k, u in plan["units"].items()}
    for n in range(2):
        for k, rows in found.items():
            if n < len(rows) and (key := f"precedent:{rows[n]['case_no']}") not in shown:
                r = rows[n]
                if add(f"[{key}] {r['court']} {r['decided_on']}\n{corpus.passage(r['summary'] or r['holdings'] or r['body'], plan['units'][k], 480)}"):
                    shown.add(key)
                    box.show({"source_key": key})
    add_rules(False, 2, NOTE_SCORE, NOTE_COVER, "참고 쟁점(원문 미대조)")
    return SEP.join(parts) or "(자동 조회 결과 없음)"


# ---------- 2단계 ----------

HARNESS_SYSTEM = f"""당신은 대한민국 변호사시험 선택형 문제를 푸는 법률 전문가다. 대한민국 현행 법령과 대법원 판례에 따라 판단하고, 자료로 확인한다.

규칙
1. 판정 단위(선지 또는 ㄱㄴㄷ 지문)마다 옳으면 O, 옳지 않으면 X, 정말 정할 수 없으면 ? 로 판정한다. O·X 는 그 문장이 법적으로 맞는지에 대한 판정이지 정답인지가 아니다.
2. 조문의 문언과 대법원 판례가 갈리면 판례를 따른다. "갈림 경고"는 그런 쟁점이다. "원문 미대조"로 적힌 것은 참고만 한다.
3. quote 는 이미 조회한 원문에서 글자 그대로 옮긴 짧은 구절이다(15–80자). 맞는 원문이 없으면 source_key 와 quote 를 null 로 두고 아는 법리로 판정한다. 사건번호나 문장을 지어내지 않는다.
4. 자동 조회 자료는 검색 결과라 관련이 없는 것도 섞여 있다. 관련 없는 자료에 끌려가지 않는다.
5. 결론이 갈리는 단위만 도구로 확인한다. 이미 확실하면 바로 최종 답을 낸다. 판례 검색은 긴 문장 대신 핵심 법률 용어 2–4개로 짧게 묻고, 같은 쟁점을 3번 이상 반복 검색하지 않는다.

도구
{TOOL_DOC}

출력은 언제나 JSON 객체 하나뿐이다. 둘 가운데 하나를 쓴다.
(가) 도구를 부를 때(한 번에 최대 {MAX_TOOL_CALLS_PER_TURN}개): {{"tool_calls": [{{"name": "도구 이름", "arguments": {{…}}}}]}}
(나) 최종 답: 사용자 메시지의 "최종 답 형식"."""

_CHECK = '{"verdict": "O|X|?", "source_key": "…또는 null", "quote": "…또는 null", "note": "한 문장"}'


def final_format(plan: dict) -> str:
    if plan["combo"]:
        ks = list(plan["units"])
        return (f'{{"polarity_understood": "이 문제가 묻는 것", "statement_checks": {{"{ks[0]}": {_CHECK}, …"{ks[-1]}"까지}}, "final_choice": 1–5 정수}}\n'
                "선지별 판정은 지문 판정에서 자동으로 계산하므로 적지 않는다.")
    return f'{{"polarity_understood": "이 문제가 묻는 것", "option_checks": {{"1": {_CHECK}, …"5"까지}}, "final_choice": 1–5 정수}}'


def ask_text(plan: dict) -> str:
    return KIND_TEXT[plan["kind"]] if plan["kind"] else KIND_TEXT[None][plan["polarity"]]


def first_message(q: dict, plan: dict, material: str, max_turns: int) -> str:
    head = "옳지 않은 것" if plan["polarity"] == "incorrect" or (plan["kind"] or "").endswith("_incorrect") else ("조합" if plan["kind"] == "ox_matrix" else "옳은 것")
    return (f"## 문제\n{question_text(q)}\n\n## 발문 분석\n극성: {head} — {ask_text(plan)}\n판정 단위: {', '.join(plan['units'])}\n\n"
            f"## 자료(자동 조회)\n{material}\n\n## 최종 답 형식\n{final_format(plan)}\n\n응답은 최대 {max_turns}번이고 마지막 응답은 최종 답이어야 한다.")


def read_reply(text: str) -> tuple[list[dict] | None, dict | None]:
    """(도구 호출, 최종 답). 둘 다 있으면 최종 답을 쓴다. 마지막으로 적은 final_choice 가 틀린 값이면 최종 답이 없는 것이다."""
    objs = json_objects(text)
    if stated_choice(objs)[1]:
        return None, next(o for o in reversed(objs) if "final_choice" in o)
    calls = next((o["tool_calls"] for o in reversed(objs) if isinstance(o.get("tool_calls"), list) and o["tool_calls"]), None)
    return ([c for c in calls if isinstance(c, dict)] or None) if calls else None, None


def run_tools(calls: list[dict], box: ToolBox) -> str:
    """도구를 부르고 머리표까지 합쳐 TOOL_RESULT_BUDGET 글자 안에서 돌려준다."""
    jobs = []
    for c in calls[:MAX_TOOL_CALLS_PER_TURN]:
        fn = c.get("function") if isinstance(c.get("function"), dict) else {}
        name, args = c.get("name") or fn.get("name"), c.get("arguments", c.get("args", fn.get("arguments", {})))
        if isinstance(args, str):
            args = next(iter(json_objects(args)), None)
        jobs.append((name, args))
    heads = [f"[{clip(str(name), 40)}] " for name, _ in jobs]
    tail = (f"\n\n(한 번에 {MAX_TOOL_CALLS_PER_TURN}개까지만 실행했다. 나머지 {len(calls) - MAX_TOOL_CALLS_PER_TURN}개는 실행하지 않음)"
            if len(calls) > MAX_TOOL_CALLS_PER_TURN else "")
    outs = box.call_many(jobs, TOOL_RESULT_BUDGET - len(tail) - sum(len(h) + 2 for h in heads))
    return "\n\n".join(h + json.dumps(o, ensure_ascii=False) for h, o in zip(heads, outs)) + tail


# ---------- 3단계: 검사(0토큰) ----------


def normalize_checks(raw, keys) -> dict[str, dict]:
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for k in keys:
        c = raw.get(k)
        c = {"verdict": c} if isinstance(c, str) else (c if isinstance(c, dict) else {})
        v = str(c.get("verdict") or "").strip().upper()
        v = {"○": "O", "×": "X", "TRUE": "O", "FALSE": "X", "옳음": "O", "옳지 않음": "X"}.get(v, v)
        text = lambda x: None if x is None or str(x).strip().lower() in ("", "null", "none") else str(x).strip()  # noqa: E731
        out[k] = {"verdict": v if v in ("O", "X", "?") else None, "source_key": text(c.get("source_key")), "quote": text(c.get("quote")),
                  "note": text(c.get("note"))}
    return out


def fits(kind: str, want, verdicts: dict[str, str | None]) -> str:
    """조합형 선지가 지문 판정과 맞는가: O 맞음 · X 어긋남 · ? 아직 모름."""
    known = {k: v for k, v in verdicts.items() if v in ("O", "X")}
    if kind == "ox_matrix":
        if any(known.get(k, v) != v for k, v in want.items()):
            return "X"
        return "O" if all(k in known for k in want) else "?"
    target = "X" if kind.endswith("_incorrect") else "O"
    if kind.startswith("select"):
        if any((v == target) != (k in want) for k, v in known.items()):
            return "X"
        return "O" if len(known) == len(verdicts) else "?"
    n, unknown = sum(v == target for v in known.values()), len(verdicts) - len(known)
    return ("O" if n == want else "X") if not unknown else ("?" if n <= want <= n + unknown else "X")


def option_verdicts(plan: dict, checks: dict[str, dict]) -> dict[str, str | None]:
    """선지 1–5 의 판정. 조합형은 지문 판정에서 계산한다."""
    v = {k: c["verdict"] for k, c in checks.items()}
    return {k: fits(plan["kind"], want, v) for k, want in plan["combo"].items()} if plan["combo"] else v


def gate_logic(plan: dict, final: dict, checks: dict[str, dict]) -> list[dict]:
    """극성·모순 검사. 문제가 없으면 빈 목록."""
    out = []
    add = lambda code, msg: out.append({"code": code, "message": msg})  # noqa: E731
    choice = str(as_choice(final.get("final_choice")))
    missing = [k for k, c in checks.items() if c["verdict"] is None]
    if missing:
        add("missing_verdict", f"판정이 없거나 O·X·? 가 아닌 단위: {', '.join(missing)}")
    opts = option_verdicts(plan, checks)
    if plan["combo"]:
        shown = ", ".join(f"{k}={c['verdict'] or '없음'}" for k, c in checks.items())
        fit = [k for k, v in opts.items() if v == "O"]
        maybe = [k for k, v in opts.items() if v != "X"]
        if not maybe:
            add("combo_no_match", f"지문 판정({shown})과 맞는 선지가 하나도 없다. 적어도 한 지문의 판정이 틀렸다")
        elif choice not in maybe:
            add("combo_mismatch", f"지문 판정({shown})과 맞는 선지는 {', '.join(maybe)}번인데 {choice}번을 골랐다")
        elif not fit and len(maybe) > 1:
            add("undecided", f"? 로 둔 지문 때문에 {', '.join(maybe)}번이 모두 가능하다. ? 를 O 나 X 로 정한다")
        return out
    want, other, ask = ("O", "X", "옳은 것") if plan["polarity"] == "correct" else ("X", "O", "옳지 않은 것")
    hits = [k for k, v in opts.items() if v == want]
    if opts.get(choice) == other:
        add("polarity_conflict", f"'{ask}'을 고르는 문제인데 {choice}번을 {other} 로 판정하고도 정답으로 골랐다")
    if len(hits) > 1:
        add("multiple_candidates", f"'{ask}'은 하나여야 하는데 {', '.join(hits)}번을 모두 {want} 로 판정했다")
    elif len(hits) == 1 and choice != hits[0] and opts.get(choice) != other:
        add("choice_conflict", f"{want} 로 판정한 선지는 {hits[0]}번뿐인데 {choice}번을 골랐다")
    elif not hits and opts.get(choice) != other and not (opts.get(choice) == "?" and all(v == other for k, v in opts.items() if k != choice)):
        add("no_candidate", f"'{ask}'을 골라야 하는데 {want} 로 판정한 선지가 없다")
    return out


def gate_quotes(checks: dict[str, dict], corpus: Corpus, seen) -> tuple[list[dict], list[dict], list[dict]]:
    """(문제, 확인된 인용, 확인되지 않은 인용). 조회한 원문에 글자 그대로 있어야 확인된 것이다."""
    problems, good, bad = [], [], []
    for unit, c in checks.items():
        if not c["quote"]:
            continue
        item = {"unit": unit, "source_key": c["source_key"], "quote": c["quote"]}
        got = corpus.source(c["source_key"]) if c["source_key"] else None
        if not got:
            reason, msg = "unknown_source", f"{unit}: 인용의 출처 {c['source_key']} 는 자료에 없다"
        else:
            key, body = got
            item["source_key"] = key
            q = quote_check(body, c["quote"])
            if key not in seen:
                reason, msg = "not_consulted", f"{unit}: {key} 는 이번에 조회하지 않은 원문이다"
            elif q["ok"]:
                good.append({**item, "level": q["level"], "secondary": key.startswith("rule:")})
                continue
            else:
                reason = "quote_" + q["level"]
                near = corpus.passage(body, c["quote"], 260)
                msg = f"{unit}: {key} 원문에 이 인용이 그대로 없다({'너무 짧음' if q['level'] == 'too_short' else '글자 불일치'}). 원문에서 가까운 곳: \"{near}\""
        bad.append({**item, "reason": reason})
        problems.append({"code": reason, "message": msg})
    return problems, good, bad


def correction_message(problems: list[dict], plan: dict) -> str:
    lines = "\n".join(f"- {p['message']}" for p in problems)
    return (f"자동 검사에서 아래 문제가 나왔다.\n{lines}\n\n이 문제는 {ask_text(plan)}다. 문제가 된 단위를 다시 판단해 판정과 정답 번호를 맞춘다. "
            "판정을 정답에 억지로 끼워 맞추지 말고 법리로 다시 본다. 원문에 없는 인용은 source_key 와 quote 를 null 로 바꾼다. 도구는 더 쓸 수 없다.\n"
            f"최종 답을 JSON 으로만 낸다: {final_format(plan)}")


# ---------- Arm B ----------


def solve_harness(q: dict, llm, corpus: Corpus, *, max_turns: int = 4, live_client=None) -> dict:
    plan = analyze(q)
    box = ToolBox(corpus, subject=q["subject"], live_client=live_client)
    material = recall(q, plan, corpus, box)
    msgs = [{"role": "system", "content": HARNESS_SYSTEM}, {"role": "user", "content": first_message(q, plan, material, max_turns)}]
    replies: list[Reply] = []

    def ask() -> str:
        r = llm.chat(msgs)
        replies.append(r)
        msgs.append({"role": "assistant", "content": r.text or "(빈 응답)"})
        return r.text

    final, text = None, ""
    for turn in range(1, max_turns + 1):
        text = ask()
        calls, final = read_reply(text)
        if final:
            break
        left = max_turns - turn
        if not left:
            break
        body = run_tools(calls, box) if calls else "응답을 읽지 못했다. 도구 호출이나 최종 답을 JSON 객체 하나로 낸다."
        msgs.append({"role": "user", "content": body + (f"\n\n남은 응답 {left}번." if left > 1 else "\n\n다음 응답이 마지막이다. 도구를 부르지 말고 최종 답을 낸다.")})

    def inspect(f: dict | None):
        checks = normalize_checks((f or {}).get("statement_checks" if plan["combo"] else "option_checks"), plan["units"])
        if not f:
            return checks, [{"code": "no_final_answer", "message": "최종 답 JSON 을 읽지 못했다"}], [], []
        bad_quotes, good, bad = gate_quotes(checks, corpus, box.seen)
        return checks, gate_logic(plan, f, checks) + bad_quotes, good, bad

    checks, problems, good, bad = inspect(final)
    first_choice = as_choice(final.get("final_choice")) if final else None
    first_problems, corrected = problems, False
    if problems:
        msgs.append({"role": "user", "content": correction_message(problems, plan)})
        text2 = ask()
        _, again = read_reply(text2)
        corrected = True
        if again:
            final = again
            checks, problems, good, bad = inspect(final)
        elif not final:
            text = text2
    fallback = not final and not stated_choice(json_objects(text))[0]
    choice = as_choice(final["final_choice"]) if final else fallback_choice(text) if fallback else None
    return {
        "final_choice": choice, "parse_fallback": fallback, "turns": len(replies), "tool_calls": box.calls, "vexations_hits": list(box.rule_hits),
        "verified_quotes": good, "unverified_quotes": bad, "self_corrected": corrected, "first_choice": first_choice,
        "gate_first": first_problems, "gate_final": problems, "polarity": plan["polarity"], "combo_kind": plan["kind"],
        "polarity_understood": (final or {}).get("polarity_understood"), "option_checks": {k: {"verdict": v} for k, v in option_verdicts(plan, checks).items()} if plan["combo"] else checks,
        "statement_checks": checks if plan["combo"] else {}, "sources_shown": list(box.seen), "recall_chars": len(material), **usage_sum(replies)}
