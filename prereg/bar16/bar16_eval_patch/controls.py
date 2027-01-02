"""대조군 B(같은 예산 단독)와 C(한 번 검색해 넣는 RAG). 도구 루프도 인용 검사도 없다. 정답을 읽지 않는다.

공평성 규칙
  - 문항마다 쓸 수 있는 출력 토큰의 합이 하네스의 상한과 같다. 상한은 하네스의 프로필에서 셈하며 여기서 고르지 않는다.
  - 읽을 수 없는 응답을 몇 번까지 다시 묻는가도 하네스와 같다. 도구를 한 번도 부르지 않은 하네스는 루프 네 번과 교정 한 번, 길이 상한 뒤의
    재질문 한 번까지 답을 낼 기회가 있다(harness_v03.solve_harness_v03). 대조군도 같은 차례로 여섯 번까지다.
  - 다시 묻는 말에는 답의 내용에 관한 힌트가 없다.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace

from oyer_harness.common import sha256_text, statements
from oyer_harness.harness import BASE_SYSTEM, fallback_choice, question_text, read_reply, stated_choice, usage_sum
from oyer_harness.harness_v03 import BASE_TURNS
from oyer_harness.llm import LLMError, json_objects
from oyer_harness.profile import Phase, Profile
from oyer_harness.tools import clip

# harness_v03.solve_harness_v03 의 ask() 가 보내는 글과 글자까지 같다(시험이 대조한다)
LENGTH_RETRY = "응답이 길이 상한에 걸려 잘렸다. 풀이 글을 쓰지 말고 JSON 객체 하나만 바로 낸다."
FORMAT_RETRY = '최종 답 JSON 을 읽지 못했다. 최종 답의 꼴: {"final_choice": 1부터 5까지의 정수, "brief_reason": "두 문장 이내"}'
RAG_NOTE = "\n'자료'는 검색기가 자동으로 찾은 조문과 판례다. 문제와 관련 있는 것만 근거로 쓰고, 맞는 자료가 없으면 아는 법리로 판단한다."


@dataclass(frozen=True)
class Budget:
    """문항 하나에 쓸 수 있는 출력 토큰. main + retry + floor × (다시 묻기 − 1) = total.

    첫 응답이 main 을 다 써도 첫 재질문에 retry, 그 뒤의 재질문마다 floor 가 남는다. 덜 썼으면 재질문마다 retry 까지 준다.
    """

    total: int
    main: int
    retry: int
    floor: int
    format_retries: int
    length_retries: int
    harness_calls: int

    @property
    def retries(self) -> int:
        return self.format_retries + self.length_retries

    def phases(self, extra_body: dict) -> dict[str, Phase]:
        return {"main": Phase(self.main, extra_body), "retry": Phase(self.retry, extra_body)}

    def grant(self, spent: int, left: int) -> int:
        """이미 spent 를 썼고 이번까지 left 번을 더 물을 수 있을 때 이번에 줄 토큰."""
        return min(self.retry, self.total - spent - (left - 1) * self.floor)


def harness_ceiling(profile: Profile) -> tuple[int, int]:
    """(하네스가 한 문항에 부를 수 있는 최대 횟수, 그때 요청하는 max_tokens 의 합).

    도구 루프는 max_turns 번이고 마지막은 final 단계다. 교정은 도구를 허용하면 두 번, 아니면 한 번이다. 길이 상한 뒤의 재질문은 문항마다 한 번이다.
    """
    p = {k: v.max_tokens for k, v in profile.phases.items()}
    fixes = 2 if profile.correction_tool_calls else 1
    again = int(profile.on_length_stop == "ask_json_only_once")
    return profile.max_turns + fixes + again, (profile.max_turns - 1) * p["tool"] + p["final"] + fixes * p["correction"] + again * max(p.values())


def control_budget(profile: Profile) -> Budget:
    calls, total = harness_ceiling(profile)
    # 도구를 쓰지 않은 하네스는 루프를 min(BASE_TURNS, max_turns) 번 돌고 교정을 한 번 한다. 첫 응답을 빼면 다시 묻기는 루프의 횟수와 같다
    formats, lengths = min(BASE_TURNS, profile.max_turns), int(profile.on_length_stop == "ask_json_only_once")
    retry = profile.phases["final"].max_tokens
    floor = retry // 4
    main = total - retry - (formats + lengths - 1) * floor
    if main < retry:
        raise ValueError("하네스의 상한이 너무 작아 대조군의 첫 응답에 남는 토큰이 없다")
    return Budget(total, main, retry, floor, formats, lengths, calls)


# ---------- C 의 검색 ----------


@dataclass(frozen=True)
class RagSpec:
    """C 가 넣는 자료의 규칙. 값은 제16회 문항을 보기 전에 정했고 문항에 맞춰 고치지 않는다."""

    k_cases: int = 20
    k_statutes: int = 10
    per_query: int = 5
    case_chars: int = 1500
    statute_chars: int = 500
    total_chars: int = 18000  # 제14회 하네스가 문항마다 실제로 본 자료의 평균이 18,157자였다. k 는 제15회 문항에서 이 길이가 차도록 정했다(정답은 보지 않았다)
    rrf_k: int = 60


def rag_queries(q: dict) -> list[str]:
    """문제 전체 하나와, 상자의 지문(없으면 선지) 하나씩."""
    return list(dict.fromkeys([question_text(q), *(statements(q["stem"]) or q["options"]).values()]))


def _fuse(lists: list[list[tuple[str, object]]], k: int) -> list[tuple[str, object]]:
    """순위 역수 합(RRF). 글은 가장 높은 순위로 찾은 질의의 것을 쓴다. 동점은 먼저 나온 차례다."""
    score, best = {}, {}
    for rows in lists:
        for rank, (key, item) in enumerate(rows, 1):
            score[key] = score.get(key, 0.0) + 1 / (k + rank)
            if key not in best or rank < best[key][0]:
                best[key] = (rank, item)
    return [(key, best[key][1]) for key in sorted(score, key=lambda x: -score[x])]


def rag_material(q: dict, lib, spec: RagSpec = RagSpec()) -> dict:
    """검색은 여기서 한 번뿐이다. 하네스와 같은 Library(색인·벡터·부호기·시점 상한)를 쓴다."""
    queries = rag_queries(q)
    cases = _fuse([[(x["source_key"], x) for x in lib.search(s, budget=spec.per_query * spec.case_chars, limit=spec.per_query, tail=(0, 0), excerpt="holdings_even")["results"]]
                   for s in queries], spec.rrf_k)[:spec.k_cases]
    laws = _fuse([[(f"statute:{r['law']}:{r['article']}", r) for _, r in lib.search_statutes(s, limit=spec.per_query, subject=q["subject"])] for s in queries], spec.rrf_k)[:spec.k_statutes]
    blocks = [(key, f"[{key}] {clip(r['body'], spec.statute_chars)}") for key, r in laws]
    blocks += [(key, clip(f"[{key}] " + re.sub(r"^\[\d+\]\s*", "", x["text"]), spec.case_chars)) for key, x in cases]
    text, shown = "", []
    for key, block in blocks:
        joined = f"{text}\n\n{block}" if text else block
        if len(joined) <= spec.total_chars:
            text = joined
            shown.append(key)
    return {"text": text or "(찾은 자료가 없다)", "sources": shown, "queries": len(queries), "sha256": sha256_text(text)}


# ---------- 풀이 ----------


def first_messages(q: dict, material: str | None = None) -> list[dict]:
    """B 의 첫 요청은 v1.0.1 의 단독 풀이(solve_baseline)와 글자까지 같다."""
    if material is None:
        return [{"role": "system", "content": BASE_SYSTEM}, {"role": "user", "content": question_text(q)}]
    return [{"role": "system", "content": BASE_SYSTEM + RAG_NOTE}, {"role": "user", "content": f"## 문제\n{question_text(q)}\n\n## 자료\n{material}"}]


def solve_control(q: dict, llm, budget: Budget, *, material: dict | None = None) -> dict:
    """도중에 LLMError 가 나면 그때까지 받은 응답과 사용량을 예외의 partial 에 담아 다시 던진다."""
    msgs = first_messages(q, material["text"] if material else None)
    replies, granted, spent = [], [], 0
    asked = {"length": 0, "format": 0}

    def send(phase: str, cap: int) -> str:
        nonlocal spent
        phases = getattr(llm, "phases", None)
        if isinstance(phases, dict):  # 이번 응답의 상한을 서버에 그대로 보낸다
            llm.phases = {**phases, phase: replace(phases[phase], max_tokens=cap)}
        r = llm.chat(msgs, phase=phase)
        replies.append(r)
        granted.append(cap)
        spent += r.completion_tokens or cap  # 서버가 사용량을 주지 않으면 다 쓴 것으로 센다
        msgs.append({"role": "assistant", "content": r.text or "(빈 응답)"})
        return r.text

    def record() -> dict:
        used = [r.completion_tokens for r in replies]
        return {"turns": len(replies), "budget": {"total": budget.total, "granted": granted, "used": used, "within": spent <= budget.total and all(u <= g for u, g in zip(used, granted))}, **usage_sum(replies)}

    try:
        text = send("main", budget.main)
        while read_reply(text)[1] is None:
            left = budget.retries - sum(asked.values())
            if replies[-1].finish_reason == "length" and asked["length"] < budget.length_retries:
                kind, ask = "length", LENGTH_RETRY
            elif asked["format"] < budget.format_retries:
                kind, ask = "format", FORMAT_RETRY
            else:
                break
            if (cap := budget.grant(spent, left)) < 1:  # 서버가 상한을 어겨 남은 것이 없다
                break
            asked[kind] += 1
            msgs.append({"role": "user", "content": ask})
            text = send("retry", cap)
    except LLMError as e:
        e.partial = record()
        raise
    stated, choice = stated_choice(json_objects(text))
    out = {"final_choice": choice if stated else fallback_choice(text), "parse_fallback": not stated, "length_retry": bool(asked["length"]), "format_retries": asked["format"], **record()}
    if material:
        out["rag"] = {k: material[k] for k in ("sources", "queries", "sha256")} | {"chars": len(material["text"])}
    return out


def control_spec(budget: Budget, arm: str, rag: RagSpec) -> dict:
    """실행 기록에 남길 규칙. 지시문은 해시로 적는다."""
    texts = [BASE_SYSTEM, LENGTH_RETRY, FORMAT_RETRY] + ([RAG_NOTE] if arm == "C" else [])
    return {"budget": asdict(budget), "control_prompt_sha256": sha256_text("\0".join(texts)), "rag": asdict(rag) if arm == "C" else None}
