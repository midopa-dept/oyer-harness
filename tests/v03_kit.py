"""v0.3 시험이 함께 쓰는 자료 한 벌: 합성 아카이브, option_c 색인, 벡터, 기존 자료 DB, 문항. 한 프로세스에서 회차마다 한 번만 만든다."""

import atexit
import json
import pathlib
import shutil
import sqlite3
import sys
import tempfile
import types

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE.parent / "src"), str(HERE)) if p not in sys.path]

import golden_v02  # noqa: E402
import v03_fixture as fx  # noqa: E402
from test_v03_search import HashEncoder  # noqa: E402

from oyer_harness import corpus as corpus_mod  # noqa: E402
from oyer_harness import indexer as bi  # noqa: E402
from oyer_harness import library as lb  # noqa: E402
from oyer_harness import profile as pf  # noqa: E402
from oyer_harness import vectors as vec  # noqa: E402

_KEEP = tempfile.TemporaryDirectory()
atexit.register(_KEEP.cleanup)
_MADE: dict = {}
ONLY_BASE = "2013다90009"
SWAN = "백조 배의 선장은 승객에게 구명조끼를 나누어 줄 의무를 부담한다"
RULES = [  # (번호, 대조함, 조문, 물음, 문언, 판례, 사건, 선고일, 판결 문장)
    ("K-R1", 1, "민법 제454조", "보리밭 사용권 양도에 필요한 동의의 방식", "보리밭 사용권 양도에는 서면 동의가 있어야 한다", "보리밭 사용권 양도에는 묵시적 동의로도 충분하다", "2011다90002", "2011-06-23", fx.NEW_RULE),
    ("K-R2", 0, "민법 제455조", "물레방아 공동 사용자의 수로 정비 의무와 수문 신설", "물레방아 공동 사용자는 수문을 새로 만들어야 한다", "물레방아 공동 사용자는 수문을 새로 만들지 않아도 된다", "2021다90003", "2021-05-06", None),
    ("K-R3", 1, "상법 제901조", "보리밭 사용권 양도와 나룻배 운송인의 동의 방식", "보리밭 사용권 양도에는 나룻배 운송인의 서면 동의가 있어야 한다", "보리밭 사용권 양도에는 나룻배 운송인의 묵시적 동의로도 충분하다", "2011다90002", "2011-06-23", fx.NEW_RULE),
]


def base_db(path: pathlib.Path) -> pathlib.Path:
    """v0.2 자료 DB 에 판례 둘(기존 DB 에만 있는 것, 아카이브가 상한 뒤로 아는 것)과 형식규칙을 더한다."""
    golden_v02.make_db(path)
    db = sqlite3.connect(path)
    with db:
        for no, day, text in ((ONLY_BASE, "2013-03-03", SWAN), ("2025다90007", "2025-12-04", "쌍둥이 등대는 하나만 켠다")):
            corpus_mod.insert_precedent(db, {"case_no": no, "case_name": "모의", "court": "대법원", "decided_on": day, "holdings": "백조 배의 쟁점", "summary": text, "ref_articles": None, "ref_cases": None,
                                             "body": f"【판시사항】\n백조 배의 쟁점\n\n【판결요지】\n{text}.\n\n【이유】\n상고를 기각한다.", "source": "toy"}, tier=2)
        for rid, checked, prov, question, a, b, no, day, quote in RULES:
            row = {"rule_id": rid, "kind": "split", "domain": "민사법", "provision": prov, "question": question, "text_reading": "읽기 A", "precedent_reading": "읽기 B", "case_no": no,
                   "readings": json.dumps([{"name": "읽기 A", "claim": a}, {"name": "읽기 B", "claim": b}], ensure_ascii=False), "decided_on": day, "quote": quote, "quote_checked": checked, "source": "toy"}
            cur = db.execute(f"INSERT INTO formal_rules({', '.join(row)}) VALUES({','.join('?' * len(row))})", tuple(row.values()))
            db.execute("INSERT INTO rule_articles VALUES(?,?,?)", (cur.lastrowid, *prov.split()))
    corpus_mod.finish_db(db)
    db.close()
    return path


def _make(exam: str) -> pathlib.Path:
    if exam not in _MADE:
        d = pathlib.Path(_KEEP.name) / exam
        d.mkdir()
        e = pf.load_exam(exam)
        fx.archive_at(d / "a.db")
        bi.build(d / "a.db", d / "i.db", cutoff=e.cutoff, law_as_of=e.law_as_of, use_kiwi=False, workers=1, embed=fx.SPEC, log=lambda s: None)
        vec.build_vectors(d / "i.db", d / "v", HashEncoder(), log=lambda s: None)
        base_db(d / "b.db")
        _MADE[exam] = d
    return _MADE[exam]


def kit(tmp: pathlib.Path, exam: str = "bar15") -> types.SimpleNamespace:
    """tmp 아래에 사본을 두고 경로를 돌려준다."""
    d = pathlib.Path(tmp) / f"kit-{exam}"
    shutil.copytree(_make(exam), d)
    return types.SimpleNamespace(archive=d / "a.db", index=d / "i.db", vectors=d / "v", base=d / "b.db", exam=pf.load_exam(exam))


def library(k, **kw) -> lb.Library:
    args = {"base": k.base, "archive": k.archive, "vectors": k.vectors, "encoder": HashEncoder(), "cutoff": k.exam.cutoff, "law_as_of": k.exam.law_as_of} | kw
    if args.get("retrieval") == "lexical":
        args |= {"vectors": None, "encoder": None}
    return lb.Library(k.index, **args)


BOX = "\n[보기]\nㄱ. 보리밭 사용권의 양도에는 언제나 밭 주인의 서면 동의가 필요하다.\nㄴ. 물레방아의 공동 사용자는 특약이 없으면 수문을 새로 만들 의무가 없다.\nㄷ. 염전 임차인은 소금 창고의 지붕을 보수할 의무를 부담하지 아니한다.\n[/보기]"
Q_SINGLE = golden_v02._q(1, "보리밭 사용권에 관한 설명 중 옳지 않은 것은? (다툼이 있는 경우 판례에 의함)",
                         ["보리밭 사용권의 양도에는 밭 주인의 동의가 필요하다.", "보리밭 사용권 양도의 동의는 묵시적으로도 할 수 있다.", "보리 수확물은 경작자에게 속한다.",
                          "보리밭 사용권 양도에는 언제나 서면 동의가 필요하다.", "민법 제454조는 보리밭에 적용된다."], "incorrect")
Q_COMBO = golden_v02._q(2, "다음 설명 중 옳은 것(○)과 옳지 않은 것(×)을 올바르게 조합한 것은?" + BOX,
                        ["ㄱ(○), ㄴ(○), ㄷ(○)", "ㄱ(×), ㄴ(○), ㄷ(○)", "ㄱ(×), ㄴ(×), ㄷ(○)", "ㄱ(○), ㄴ(×), ㄷ(×)", "ㄱ(×), ㄴ(×), ㄷ(×)"], "combo")


def write_questions(path: pathlib.Path, *qs) -> pathlib.Path:
    path.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs or (Q_SINGLE, Q_COMBO)), encoding="utf-8")
    return path
