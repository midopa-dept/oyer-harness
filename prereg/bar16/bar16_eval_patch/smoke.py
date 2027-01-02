"""다섯 군의 배선 시험. 제15회 다섯 문항과 가짜 모델만 쓴다. 망도 정답 파일도 열지 않는다. 점수는 뜻이 없다.

A·C 의 벡터 검색은 진짜 색인과 진짜 벡터 저장소를 열되 질의 벡터만 가짜다. 부호기와 서버가 도는지는 실제 스모크에서 따로 본다.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import pathlib
import re
import sys
import tempfile

from oyer_harness import run_ab
from oyer_harness.common import in_time, load_questions, write_text
from oyer_harness.corpus import ro
from oyer_harness.library import Library
from oyer_harness.llm import MockClient
from oyer_harness.profile import load_exam
from oyer_harness.vectors import Encoder, index_spec, l2_normalize

from . import results, runner, scoring
from .controls import control_budget
from .preflight import profile_of

PICKS = (("public", (1, 2)), ("criminal", (1, 2)), ("civil", (1,)))
_LOG: list[str] | None = None
_HOOKED = False


def _hook(event: str, args) -> None:
    if _LOG is None:
        return
    if event in ("open", "sqlite3.connect") and args and isinstance(args[0], (str, bytes)):
        name = args[0].decode("utf-8", "replace") if isinstance(args[0], bytes) else args[0]
        if re.search(r"answer|정답", name.rsplit("/", 1)[-1], re.I):
            _LOG.append(f"정답 파일 열기: {name.rsplit('/', 1)[-1]}")
    elif event in ("socket.connect", "socket.getaddrinfo", "urllib.Request"):
        _LOG.append(f"망 사용: {event}")


@contextlib.contextmanager
def watched():
    """이 안에서 정답 파일을 열거나 망을 쓰면 목록에 남는다."""
    global _LOG, _HOOKED
    if not _HOOKED:
        sys.addaudithook(_hook)
        _HOOKED = True
    _LOG = seen = []
    try:
        yield seen
    finally:
        _LOG = None


class StubEncoder(Encoder):
    """색인이 말하는 모델 이름을 달고 글의 해시로 벡터를 만든다. 뜻은 없다."""

    takes_batch = False

    def __init__(self, index, dim: int = 1024):
        with contextlib.closing(ro(index)) as db:
            spec = index_spec(db)
        self.name, self.revision, self.pooling, self.query_prompt, self.dim, self.max_tokens = spec["model"], spec["revision"], spec["pooling"], spec["prompt"], dim, 512

    def encode(self, texts, kind="passage"):
        import numpy as np
        rows = [np.frombuffer(hashlib.shake_256(t.encode()).digest(self.dim), dtype=np.uint8).astype(np.float32) - 127.5 for t in texts]
        return l2_normalize(np.stack(rows))


def fake_answers(questions: list[dict]) -> dict:
    """정답 파일을 열지 않으려고 문항 글의 해시로 지어낸 답."""
    return {(q["subject"], q["q_num"]): {int(hashlib.sha256(("smoke" + q["stem"]).encode()).hexdigest(), 16) % 5 + 1} for q in questions}


class CountingMock(MockClient):
    """진짜 서버처럼 응답마다 사용량을 알려 주는 모의 모델. 상한 검사가 그 기록을 요구한다."""

    def chat(self, messages, phase=None):
        r = super().chat(messages, phase)
        return dataclasses.replace(r, usage={"prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens})


NEED = {"q_num", "arm", "attempt", "exam", "subject", "model", "at", "status", "final_choice", "parse_fallback", "turns", "prompt_tokens", "completion_tokens", "finish_reasons", "responses", "wall_s"}


def run(data: pathlib.Path, index: pathlib.Path, vectors: pathlib.Path | None, out: pathlib.Path, log=print) -> dict:
    """{검사 이름: 통과}. 결과와 보고서는 out 에 둔다."""
    reg, exam = runner.registration(), load_exam("bar15")
    ok, arms, questions = {}, {a: {} for a in reg["arms"]}, []
    quiet = lambda s: None  # noqa: E731
    with watched() as seen:
        files = {s: [q for q in load_questions(data / f"bar15_{s}_questions.jsonl") if q["q_num"] in ids] for s, ids in PICKS}
        questions = [q for qs in files.values() for q in qs]
        dense = Library(index, vectors=vectors, encoder=StubEncoder(index), cutoff=exam.cutoff, law_as_of=exam.law_as_of, retrieval="adaptive", excerpt="holdings_even") if vectors else None
        plain = Library(index, cutoff=exam.cutoff, law_as_of=exam.law_as_of, retrieval="lexical")
        try:
            for arm, spec in reg["arms"].items():
                profile = profile_of(spec["profile"])
                lib = plain if spec["config"]["retrieval"] == "lexical" or not dense else dense
                for s, qs in files.items():
                    d = out / arm / s
                    d.mkdir(parents=True)
                    if spec["runner"] == "controls":
                        rc = runner.run(qs, arm=arm, llm=CountingMock(), lib=lib, budget=control_budget(profile), out_dir=d, log=quiet)
                        rows = run_ab.read_rows(d / runner.rows_name(arm))
                    else:
                        if profile.policy != spec["config"]["policy"]:
                            profile = dataclasses.replace(profile, policy=spec["config"]["policy"], reasoning_budget_tokens=1536 if spec["config"]["policy"] == "guided" else None)
                        rc = run_ab.run(qs, llm=CountingMock(), corpus=lib, out_dir=d, arms="B", profile=profile, harness_mode="v03", log=quiet)
                        rows = run_ab.read_rows(d / "arm_b.jsonl")
                    ok[f"{arm} 종료 코드"] = ok.get(f"{arm} 종료 코드", True) and rc == 0
                    arms[arm] |= {(r["subject"], r["q_num"]): r for r in rows}
                log(f"{arm}: {len(arms[arm])}문항")
            sources = {x for r in arms["C"].values() for x in r["rag"]["sources"] if x.startswith("precedent:")}
            ok["C 자료의 선고일이 모두 상한 앞"] = bool(sources) and all(in_time(plain.precedent(x.partition(":")[2])["decided_on"], exam.cutoff) for x in sources)
        finally:
            plain.close()
            if dense:
                dense.close()
    ok["정답 파일을 열지 않고 망도 쓰지 않음"] = not seen
    ok["군마다 다섯 문항"] = all(len(r) == 5 for r in arms.values())
    ok["결과 줄의 칸"] = all(NEED <= set(r) and r["status"] == "ok" for rows in arms.values() for r in rows.values())
    ok["대조군 예산"] = all(r["budget"]["within"] and sum(r["budget"]["used"]) == r["completion_tokens"] for a in "BC" for r in arms[a].values())
    ok["C 자료의 글자 상한"] = all(0 < r["rag"]["chars"] <= 18000 for r in arms["C"].values())
    ok["대조군은 도구를 쓰지 않음"] = all("tool_calls" not in r for a in "BC" for r in arms[a].values())
    subjects = {(q["subject"], q["q_num"]): q for q in questions}
    ok["응답마다의 출력 토큰이 등록한 상한 안"] = not any(results.limit_problem(a, list(rows.values()), reg) for a, rows in arms.items())
    made = scoring.score(subjects, fake_answers(questions), arms, primary=reg["primary"], secondary=reg["secondary"], registered=False)
    ok["짝지은 표의 합"] = all(v["both"] + v["gained"] + v["regressed"] + v["neither"] == 5 for f in ("primary", "secondary") for v in made[f].values())
    ok["주 비교 둘의 Holm 보정"] = len(made["primary"]) == 2 and all(v["p_holm"] >= v["p"] for v in made["primary"].values())
    ok["모의 결과에는 확증 판정이 없음"] = not made["confirmatory"] and all(v["reject"] is None for v in made["primary"].values())
    write_text(out / "score.md", scoring.markdown(made | {"mock": True}, "배선 시험"))
    return {"checks": ok, "violations": seen, "vector_store_opened": bool(vectors), "retrieved_chars_c": [r["rag"]["chars"] for r in arms["C"].values()]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bar16.py smoke", description=__doc__, allow_abbrev=False)
    ap.add_argument("--data", type=pathlib.Path, required=True, help="bar15_{public,criminal,civil}_questions.jsonl 이 든 폴더")
    ap.add_argument("--index", type=pathlib.Path, required=True, help="제15회 색인")
    ap.add_argument("--vectors", type=pathlib.Path, help="벡터 저장소. 빼면 A·C 도 단어 검색으로 배선만 본다")
    ap.add_argument("--json", type=pathlib.Path)
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as t:
        r = run(a.data, a.index, a.vectors, pathlib.Path(t))
    for k, v in r["checks"].items():
        print(f"{'통과' if v else '실패'}  {k}")
    if a.json:
        write_text(a.json, json.dumps(r, ensure_ascii=False, indent=1) + "\n")
    return 0 if all(r["checks"].values()) else 1
