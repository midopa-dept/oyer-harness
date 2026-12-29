"""v0.2 요청 본문의 황금 파일. 합성 문항 5개를 실행기로 끝까지 돌려 A·B 가 보낸 본문을 글자 그대로 적는다.

자료·문항·번호는 모두 지어낸 것이다. 다시 쓸 때(뜻을 바꾸기로 정했을 때만): python -I -B tests/golden_v02.py --write
"""

import contextlib
import io
import json
import pathlib
import sys
import tempfile
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from oyer_harness import corpus as corpus_mod  # noqa: E402
from oyer_harness import run_ab  # noqa: E402

GOLDEN = HERE / "golden" / "v02_requests.json"
ORCHARD = "과수원 사용권의 양도에는 토지 소유자의 묵시적 동의로도 충분하다고 보아야 한다"
WELL = "우물 공동 사용자는 특약이 없는 한 두레박을 새로 만들 의무를 부담하지 아니한다"

STATUTES = [
    ("민법", "제454조", 45400, "과수원", "제454조(과수원) ①과수원 사용권의 양도는 토지 소유자의 동의가 있어야 효력이 있다.\n②전항의 동의는 구두로 할 수 있다."),
    ("민법", "제455조", 45500, "우물", "제455조(우물) 우물의 공동 사용자는 균등한 비율로 우물을 수선할 의무를 부담한다. <개정 2019. 3. 5.>"),
    ("민법", "제456조", 45600, "등대", "제456조(등대) 등대 관리자는 야간에 등불을 켤 의무가 있다."),
    ("상법", "제901조", 90100, "나룻배", "제901조(나룻배) 나룻배 운송인은 승객의 짐이 멸실된 때 손해를 배상할 책임이 있다."),
]
PRECEDENTS = [
    ("2011다90002", "2011-06-23", "과수원 사용권 양도에 묵시적 동의로 충분한지 여부(적극)", f"{ORCHARD}."),
    ("2021다90003", "2021-05-06", "우물 공동 사용자의 두레박 제작 의무 유무(소극)", f"{WELL}."),
    ("2026다90005", "2026-02-03", "우물 공동 사용자의 두레박 제작 의무 유무(적극)", "우물 공동 사용자는 두레박을 새로 만들 의무가 있다."),
]
RULES = [
    ("T-R1", 1, "민법 제454조", "과수원 사용권 양도에 필요한 동의의 방식", "서면 동의가 있어야 한다", "묵시적 동의로도 충분하다", "2011다90002", "2011-06-23", ORCHARD),
    ("T-R2", 0, "민법 제455조", "우물 수선 의무와 두레박 제작 의무의 관계", "수선 의무에는 두레박 제작이 든다", "수선 의무에는 두레박 제작이 들지 않는다", "2021다90003", "2021-05-06", None),
]


# 낱말 무게가 갈림 경고의 문턱을 넘게 하는 채움 줄
STATUTES += [("상법", f"제{800 + i}조", 80000 + 100 * i, "채움", f"제{800 + i}조(채움) 채움 규정 {i}호의 내용이다.") for i in range(60)]
RULES += [(f"T-F{i}", 0, f"상법 제{800 + i}조", f"채움 물음 {i}", "채움 하나", "채움 둘", None, None, None) for i in range(60)]


def make_db(path: pathlib.Path) -> pathlib.Path:
    db = corpus_mod.new_db(path)
    with db:
        corpus_mod.insert_statutes(db, [{"law": law, "article": art, "sort": n, "title": t, "body": body, "effective_on": "2020-01-01", "last_amended": None,
                                         "timing": "check" if art == "제456조" else "ok", "source": "toy"} for law, art, n, t, body in STATUTES], tier=1)
        for no, day, issue, holding in PRECEDENTS:
            corpus_mod.insert_precedent(db, {"case_no": no, "case_name": "모의", "court": "대법원", "decided_on": day, "holdings": issue, "summary": holding, "ref_articles": None,
                                             "ref_cases": None, "body": f"【판시사항】\n{issue}\n\n【판결요지】\n{holding}\n\n【이유】\n상고이유를 본다. {holding} 상고를 기각한다.", "source": "toy"}, tier=2)
        for rid, checked, prov, question, a, b, no, day, quote in RULES:
            row = {"rule_id": rid, "kind": "split", "domain": "민사법", "provision": prov, "question": question, "text_reading": "읽기 A", "precedent_reading": "읽기 B", "case_no": no,
                   "readings": json.dumps([{"name": "읽기 A", "claim": a}, {"name": "읽기 B", "claim": b}], ensure_ascii=False), "decided_on": day, "quote": quote,
                   "quote_checked": checked, "source": "toy"}
            cur = db.execute(f"INSERT INTO formal_rules({', '.join(row)}) VALUES({','.join('?' * len(row))})", tuple(row.values()))
            db.execute("INSERT INTO rule_articles VALUES(?,?,?)", (cur.lastrowid, *prov.split()))
    corpus_mod.finish_db(db)
    db.close()
    return path


def _q(n, stem, options, polarity, **kw):
    return {"q_num": n, "exam": "모의", "subject": "민사법", "sub_area": "민법", "stem": stem, "options": dict(zip("12345", options)), "polarity": polarity,
            "cited_statutes": [], "cited_cases": [], **kw}


BOX = ("\n[보기]\nㄱ. 과수원 사용권의 양도에는 언제나 서면 동의가 필요하다.\nㄴ. 우물의 공동 사용자는 우물을 수선할 의무가 있다.\nㄷ. 등대 관리자는 야간에 등불을 켤 의무가 있다.\n[/보기]")
QUESTIONS = [
    _q(1, "과수원 사용권의 양도에 관한 설명 중 옳지 않은 것은? (다툼이 있는 경우 판례에 의함)",
       ["과수원 사용권의 양도에는 토지 소유자의 동의가 필요하다.", "과수원 사용권 양도의 동의는 구두로 할 수 있다.", "과수원 사용권 양도의 동의는 묵시적으로도 할 수 있다.",
        "과수원 사용권 양도의 동의는 반드시 서면으로 하여야 한다.", "민법 제454조는 과수원에 적용된다."], "incorrect"),
    _q(2, "우물의 공동 사용에 관한 설명 중 옳은 것은?",
       ["우물 공동 사용자는 두레박을 새로 만들 의무가 있다.", "우물 공동 사용자는 우물을 수선할 의무가 있다.", "우물은 한 사람만 쓸 수 있다.", "우물 수선 비용은 국가가 부담한다.", "우물 사용권은 등기하여야 한다."],
       "correct", cited_cases=["2021다90003"]),
    _q(3, "다음 설명 중 옳은 것을 모두 고른 것은?" + BOX, ["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"], "combo"),
    _q(4, "다음 설명 중 옳은 것(○)과 옳지 않은 것(×)을 올바르게 조합한 것은?" + BOX,
       ["ㄱ(○), ㄴ(○), ㄷ(○)", "ㄱ(×), ㄴ(○), ㄷ(○)", "ㄱ(×), ㄴ(×), ㄷ(○)", "ㄱ(○), ㄴ(×), ㄷ(×)", "ㄱ(×), ㄴ(×), ㄷ(×)"], "combo"),
    _q(5, "나룻배 운송인의 책임에 관한 설명 중 옳지 않은 것의 개수는?" + BOX, ["0개", "1개", "2개", "3개", "4개"], "combo"),
]


def _checks(verdicts: str, keys="12345", **quotes) -> dict:
    return {k: {"verdict": v, "source_key": None, "quote": None, "note": "모의", **quotes.get("u" + k, {})} for k, v in zip(keys, verdicts)}


def _calls(*jobs) -> dict:
    return {"tool_calls": [{"name": n, "arguments": a} for n, a in jobs]}


BASE = {"final_choice": 1, "brief_reason": "모의"}
REPLIES = [  # 문항마다 A 하나, 이어서 B 의 차례
    BASE,
    _calls(("statute_lookup", {"law_name": "민법", "article": "제454조"}), ("precedent_search", {"query": "과수원 사용권 묵시적 동의"}), ("vexations_check", {"query": "민법 제454조 과수원 동의"})),
    {"option_checks": _checks("OOOXO", u4={"source_key": "precedent:2011다90002", "quote": "과수원 사용권의 양도에는 서면 동의가 필요 없다"}), "final_choice": 4},
    {"option_checks": _checks("OOOXO", u4={"source_key": "precedent:2011다90002", "quote": ORCHARD}), "final_choice": 4},
    BASE,
    {"option_checks": _checks("XOXXX"), "final_choice": 2},
    BASE,
    "생각을 더 해 보겠습니다.",
    _calls(("precedent_search", {"case_no": "2026다90005"}), ("precedent_search", {"case_no": "2099다1"}), ("statute_search", {"query": "우물 수선 의무", "limit": 2})),
    {"statement_checks": _checks("?OO", "ㄱㄴㄷ"), "final_choice": 4},
    {"statement_checks": _checks("XOO", "ㄱㄴㄷ"), "final_choice": 4},
    BASE,
    _calls(("read_source", {"source_key": "precedent:2021다90003", "max_chars": 200}), ("없는도구", {})),
    _calls(("read_source", {"source_key": "precedent:2021다90003", "offset": 60}), ("verify_quote", {"source_key": "precedent:2021다90003", "quote": WELL})),
    _calls(("statute_lookup", {"law_name": "상법", "article": "901"}), ("statute_lookup", {"law_name": "민법", "article": "제456조"})),
    _calls(("statute_search", {"query": "등대 등불"})),
    {"statement_checks": _checks("XOO", "ㄱㄴㄷ", uㄴ={"source_key": "statute:민법:제455조", "quote": "균등한 비율로 우물을 수선할 의무를 부담한다"}), "final_choice": 2},
    BASE,
    {"statement_checks": _checks("XOO", "ㄱㄴㄷ"), "final_choice": 3},
    {"statement_checks": _checks("XOO", "ㄱㄴㄷ"), "final_choice": 2},
]


class Recorder:
    """보낸 본문을 적고 정해 둔 응답을 차례로 돌려주는 가짜 서버."""

    def __init__(self, replies):
        self.replies, self.bodies = list(replies), []

    def __call__(self, req, timeout=None):
        self.bodies.append(req.data.decode("utf-8"))
        r = self.replies.pop(0)
        text = r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}, ensure_ascii=False).encode())


def record(tmp: pathlib.Path, *extra: str) -> list[str]:
    """실행기를 끝까지 돌려 보낸 본문을 차례로 돌려준다."""
    q = tmp / "q.jsonl"
    q.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in QUESTIONS), encoding="utf-8")
    rec = Recorder(REPLIES)
    with mock.patch("urllib.request.urlopen", rec), contextlib.redirect_stdout(io.StringIO()) as log:
        rc = run_ab.main(["--questions", str(q), "--db", str(make_db(tmp / "golden.db")), "--out-dir", str(tmp / "run"), *extra])
    if rc or rec.replies:
        raise RuntimeError(f"황금 파일 실행이 끝까지 가지 않았다: rc {rc}, 남은 응답 {len(rec.replies)}\n{log.getvalue()}")
    return rec.bodies


def dump(bodies: list[str]) -> str:
    return json.dumps({"note": "합성 문항 5개로 v0.2 실행기가 보낸 요청 본문(A·B 차례)", "bodies": bodies}, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        got = dump(record(pathlib.Path(d)))
    if "--write" in sys.argv:
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(got, encoding="utf-8")
    print("같음" if GOLDEN.read_text(encoding="utf-8") == got else "다름", len(json.loads(got)["bodies"]))
