"""색인 빌더의 시험. 망·모델 없음. 합성 판결의 번호와 법리는 지어낸 것이다(평가 문항과 무관)."""

import contextlib
import hashlib
import io
import json
import os
import pathlib
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import v03_mutate as mu  # noqa: E402
from v03_fixture import AS_OF, CUTOFF, DISSENT, FULL, NEW_RULE, OLD_RULE, PROXY, REV, SPEC, cc, sc  # noqa: E402

from oyer_harness import archive as ar  # noqa: E402
from oyer_harness import indexer as bi  # noqa: E402
from oyer_harness import textindex as ix  # noqa: E402
from oyer_harness.common import find_cases  # noqa: E402

quiet = lambda s: None  # noqa: E731


DECISIONS = [
    sc("2001다90001", "2001-03-15", issues="[1] 보리밭 사용권 양도에 서면 동의가 필요한지 여부(적극)", holdings=f"[1] {OLD_RULE}.", arts="[1] 민법 제454조", why=f"1. 상고이유를 본다.\n{OLD_RULE}고 할 것이다."),
    sc("2011다90002", "2011-06-23", eb=True, issues="[1] 보리밭 사용권 양도에 묵시적 동의로 충분한지 여부(적극)\n[2] 보리 수확물의 귀속",
       holdings=f"[1] [다수의견] {NEW_RULE}.\n[대법관 갑의 반대의견] {DISSENT}.\n[2] 보리 수확물은 경작자에게 속한다.", arts="[1] 민법 제454조 / [2] 민법 제455조",
       cases="[1] 대법원 2001. 3. 15. 선고 2001다90001 판결(공2001상, 11)(변경)",
       why=f"1. 상고이유를 본다.\n{NEW_RULE}고 할 것이다. 이와 달리 판시한 대법원 2001. 3. 15. 선고 2001다90001 판결 등은 이 판결의 견해에 배치되는 범위에서 변경하기로 한다.\n"
           f"그러므로 상고를 기각하기로 하여 주문과 같이 판결한다. 이 판결에는 대법관 갑의 반대의견이 있는 외에는 관여 법관의 의견이 일치되었다.\n2. 대법관 갑의 반대의견은 다음과 같다.\n{DISSENT}.\n대법원장 을(재판장) 대법관 갑"),
    sc("2021다90003", "2021-05-06", issues="[1] 물레방아 공동 사용자의 수로 정비 의무(소극)", holdings="[1] 물레방아 공동 사용자는 특약이 없으면 수문을 새로 만들 의무가 없다.", arts="[1] 민법 제454조, 제455조",
       cases="[1] 대법원 2011. 6. 23. 선고 2011다90002 전원합의체 판결(공2011하, 22)", why=f"1. 상고이유를 본다.\n{PROXY} 그러나 수문을 새로 만들 의무까지 있다고 볼 수는 없다."),
    sc("2012다90004", "2012-02-09", issues="[1] 누에고치 저장고의 온도 유지 의무(적극)", holdings="[1] 누에고치 저장고의 관리자는 온도를 유지할 의무가 있다.", arts="[1] 민법 제454조", why="누에고치 저장고에 관한 이유이다."),
    sc("2025다90006", "2025-12-31", issues="[1] 연말 선고의 경계", holdings="[1] 섣달그믐에 선고된 판결도 자료에 든다.", arts="[1] 민법 제454조", why="섣달그믐의 이유이다."),
    sc("2026다90005", "2026-01-01", eb=True, issues="[1] 물레방아 수문 신설 의무(적극)", holdings="[1] 물레방아 공동 사용자는 수문을 새로 만들 의무가 있다.", arts="[1] 민법 제454조",
       cases="[1] 대법원 2012. 2. 9. 선고 2012다90004 판결(공2012상, 33), 대법원 2021. 5. 6. 선고 2021다90003 판결(공2021하, 44)(변경)",
       why="1. 새해 첫날의 이유이다. 이와 달리 판시한 대법원 2021. 5. 6. 선고 2021다90003 판결 등은 이 판결의 견해에 배치되는 범위에서 변경하기로 한다."),
    sc("2025다90007", "2025-12-04", issues="[1] 두 날짜로 실린 사건", holdings="[1] 쌍둥이 등대는 하나만 켠다.", arts="[1] 민법 제454조", why="쌍둥이 등대의 이유이다."),
    sc("2025다90007", "2026-04-16", issues="[1] 두 날짜로 실린 사건", holdings="[1] 쌍둥이 등대는 하나만 켠다.", arts="[1] 민법 제454조", why="쌍둥이 등대의 이유이다. 끝."),
    *(sc(f"{1997 + i}다9100{i}", f"{1998 + i}-05-01", issues=f"[1] 옛 소송법 조문의 쟁점 {i}", holdings=f"[1] 등대 불빛의 기판력에 관한 옛 판시 {i}.", arts=f"[1] {FULL}", why="옛 이유이다.") for i in range(3)),
    sc("2003다91009", "2003-05-01", issues="[1] 표지가 잇는 판결", holdings="[1] 등대 불빛의 기판력을 다시 본다.", arts="[1] 민사소송법 제216조",
       cases="".join(f"대법원 {1998 + i}. 5. 1. 선고 {1997 + i}다9100{i} 판결(공{1998 + i}상, {i + 1}), " for i in range(3)) + "대법원 2003. 1. 1. 선고 2002다98888 판결(공2003상, 9)", why="이유이다."),
    sc("2004다91010", "2004-05-01", issues="[1] 게재를 알리는 판결", holdings="[1] 등대지기의 휴식 시간.", arts="[1] 근로기준법 제50조", cases="[1] 대법원 2003. 5. 1. 선고 2003다91009 판결(공2003상, 5)", why="이유이다."),
    cc("2015헌바9001", "2015-06-25", issues="1. 연날리기 금지조항이 놀이의 자유를 침해하는지 여부(소극)2. 연줄 길이 제한조항이 명확성원칙에 위배되는지 여부(적극)",
       holdings="1. 연날리기 금지조항은 놀이의 자유를 침해하지 아니한다.2. 연줄 길이 제한조항은 명확하지 않다.재판관 김하나, 재판관 이두리의 반대의견연날리기 금지조항은 놀이의 자유를 침해하는 꼭두각시 조항이다.",
       arts="헌법 제10조", target="민법 제455조",
       body="【주 문】연날리기 금지조항은 헌법에 위반되지 아니한다.【이 유】1. 사건개요는 생략한다. 연날리기 금지조항은 놀이의 자유를 침해하지 아니한다." + "연은 바람을 타고 난다. " * 40
            + "결론은 주문과 같고, 재판관 김하나, 재판관 이두리의 반대의견이 있는 외에는 관여 재판관의 일치된 의견에 의한 것이다.5. 재판관 김하나, 재판관 이두리의 반대의견우리는 연날리기 금지조항이 놀이의 자유를 침해하는 꼭두각시 조항이라고 본다."),
    cc("2016헌바9002", "2016-06-30", body="【주 문】기각한다.【이 유】의견이 갈렸으나 제목이 없다. 재판관 한 명의 의견이 있는 외에는 관여 재판관의 의견이 일치되었다." + "허수아비가 들판을 지킨다고 믿는 견해가 이어진다. " * 12, disposition="기각"),
    cc("2016헌마9003", "2016-07-05", issues="지정재판부의 쟁점", holdings="지정재판부의 요지이다.", body="【주 문】각하한다.【이 유】지정재판부의 이유.", panel="지정재판부", disposition="각하"),
    cc("2017헌마9004", "2017-06-29", body="【주 문】이 사건 심판청구를 각하한다.【이 유】부적법하다.", disposition="각하"),
    cc("2017헌사9005", "2017-06-29", body="【주 문】신청을 기각한다.【이 유】가처분의 이유.", disposition="기각"),
]


def make_archive(path: pathlib.Path) -> None:
    db = ar.open_archive(path)
    with db:
        for i, name in enumerate(("민법", "민사소송법", "근로기준법", "대한민국헌법"), 1):
            db.execute("INSERT INTO statutes(statute_id, name, kind) VALUES(?,?,'법률')", (i, name))
        db.execute("INSERT INTO statute_names(alias_key, statute_id) VALUES('헌법', 4)")
        for sid, art, n, body, a, b in ((1, "제454조", 45400, "제454조(보리밭) 지금 문언", "2013-07-01", "2026-03-17"), (1, "제454조", 45400, "제454조(보리밭) 앞으로의 문언", "2026-03-17", None),
                                        (1, "제455조", 45500, "제455조(물레방아) 앞으로의 문언", "2026-03-17", None), (1, "제456조", 45600, "제456조(당일) 그날 시행", AS_OF, None),
                                        (1, "제457조", 45700, "제457조(폐지) 그날 끝난 문언", "2000-01-01", AS_OF), (2, "제216조", 21600, "제216조(기판력) 문언", "2002-07-01", None)):
            db.execute("INSERT INTO statute_versions(statute_id, article, sort, title, body, body_sha256, effective_from, effective_to, raw_sha256) VALUES(?,?,?,?,?,?,?,?,'r')",
                       (sid, art, n, re.search(r"\((.*?)\)", body)[1], body, hashlib.sha256(body.encode()).hexdigest(), a, b))
        names = ar.law_names(db)
        for i, rec in enumerate(DECISIONS, 1):
            rec = dict(rec)
            prov = "hf_parquet" if rec["court"] == ar.CC else "legacy_parsed"
            ar.put_decision(db, rec, raw_sha256=str(i), fetched_at="t", names=names, provenance=prov)
        ar.mark_gazette(db)
        src = ar.source_id(db, "law.go.kr/prec-list")
        for seq, no, day in (("777", "2014다99998", "2014-04-10"), ("778", "2026다99997", "2026-02-10"), ("779", "2012다90004", "2012-02-09"), ("780", "2011다90002", "2011-06-23")):
            db.execute("INSERT INTO catalog VALUES(?,?,?,?,?,?,?,?,?,NULL)", (src, seq, no, "목록의 판결", ar.SC, day, 3, "t", "t"))
        for rid, no in (("r1", "2011다90002"), ("r2", "2026다90005")):
            db.execute("INSERT INTO formal_rules(rule_id, kind, domain, statute_key, question, readings_json, case_no, source) VALUES(?,'k','d','민법 제456조','쟁점','[]',?,'s')", (rid, no))
    db.close()
    con = sqlite3.connect(path)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.execute("PRAGMA journal_mode=DELETE")
    con.close()


MERGED = [sc("2014다96001, 2014다96002", "2014-05-08", issues="[1] 묶인 사건의 쟁점", holdings="[1] 묶인 허수아비는 함께 선다.", arts="[1] 민법 제454조", why="묶인 사건의 이유이다."),
          sc("2014다96002", "2026-02-12", issues="[1] 묶인 사건의 뒤 판결", holdings="[1] 묶인 허수아비는 따로 선다.", arts="[1] 민법 제454조", why="뒤 판결의 이유이다.")]


def add_decisions(path: pathlib.Path, *recs, sql=()) -> None:
    """이미 만든 합성 아카이브에 판결을 더하고 sql 을 돌린 뒤 WAL 을 합친다."""
    db = ar.open_archive(path)
    with db:
        for i, rec in enumerate(recs):
            ar.put_decision(db, rec, raw_sha256=f"more-{i}", fetched_at="t", names=ar.law_names(db), provenance="legacy_parsed")
        for q, *a in sql:
            db.execute(q, a)
    db.close()
    with contextlib.closing(sqlite3.connect(path)) as con:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.execute("PRAGMA journal_mode=DELETE")


class Base(unittest.TestCase):
    """시험마다 새로 짓는다(변이가 빌드에 먹히게). 아카이브는 한 번만 만든다."""

    _arc: bytes | None = None

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = pathlib.Path(tmp.name)
        self.arc = self.d / "legal_archive.db"
        if Base._arc is None:
            make_archive(self.arc)
            Base._arc = self.arc.read_bytes()
        self.arc.write_bytes(Base._arc)

    def build(self, name="i.db", **kw):
        kw = {"cutoff": CUTOFF, "law_as_of": AS_OF, "curation": "option_b", "use_kiwi": False, "workers": 1, "embed": SPEC, "log": quiet} | kw
        return bi.build(self.arc, self.d / name, **kw)

    def q(self, sql, *a, db="i.db"):
        con = sqlite3.connect(self.d / db)
        try:
            return con.execute(sql, a).fetchall()
        finally:
            con.close()


class TimeTest(Base):
    def test_cutoff_is_half_open(self):
        r = self.build()
        nos = {x for x, in self.q("SELECT case_no FROM precedents")}
        self.assertIn("2025다90006", nos)
        self.assertNotIn("2026다90005", nos)
        self.assertEqual((r["decided_on_or_after_cutoff"], r["decided_on_max"]), (0, "2025-12-31"))

    def test_next_exam_sees_it(self):
        self.build(cutoff="2027-01-01", law_as_of="2027-01-12")
        self.assertEqual(self.q("SELECT overruled_by FROM precedents WHERE case_no='2021다90003'"), [("2026다90005",)])
        self.assertEqual(self.q("SELECT body FROM statutes WHERE statute_key='민법 제454조'"), [("제454조(보리밭) 앞으로의 문언",)])

    def test_nothing_late_leaks_sideways(self):
        """상한 뒤 판결이 준 게재 표시·변경·피인용·규칙·목록이 하나도 남지 않는다."""
        self.build()
        self.assertEqual(self.q("SELECT overruled_by FROM precedents WHERE case_no='2021다90003'"), [(None,)])
        self.assertEqual(self.q("SELECT count(*) FROM precedents WHERE case_no='2012다90004'"), [(0,)])  # 게재를 알려 준 것은 2026년 판결뿐이다
        self.assertEqual(self.q("SELECT cited_by, in_archive, source_seq FROM known_absent WHERE case_no='2012다90004'"), [(0, 1, "779")])
        self.assertEqual(self.q("SELECT rule_id FROM formal_rules"), [("r1",)])
        with contextlib.closing(sqlite3.connect(self.d / "i.db")) as con:
            dump = "\n".join(con.iterdump())
        for late in ("2026다90005", "2026다99997", "새해 첫날", "2025다90007", "쌍둥이 등대"):
            self.assertNotIn(late, dump)

    def test_numbers_of_the_cutoff_year(self):
        """상한이 1월 1일이면 그해의 사건번호는 상한 앞에 선고될 수 없다. 인용으로만 아는 것도 남기지 않는다."""
        add_decisions(self.arc, sc("2022다96010", "2022-03-10", issues="[1] 번호를 잘못 적은 판결", holdings="[1] 솟대의 높이는 정하지 않는다.", arts="[1] 민법 제454조",
                                   why="대법원 2021. 3. 4. 선고 2026다96011 판결과 대법원 2021. 3. 4. 선고 2020다96012 판결의 취지를 본다."))
        self.build()
        got = {c for c, in self.q("SELECT case_no FROM known_absent")}
        self.assertIn("2020다96012", got)
        self.assertNotIn("2026다96011", got)

    def test_notes_and_proxies_of_a_twice_dated_case(self):
        """두 날짜로 실린 사건은 조문의 부기로도, 옮겨 적은 문장으로도 드러나지 않는다."""
        text = "등대가 둘이면 하나만 켜고 나머지 하나는 꺼 두어야 한다고 보아야 할 것이다(대법원 2025. 12. 4. 선고 2025다90007 판결 참조)."
        add_decisions(self.arc, sc("2025다96020", "2025-12-20", issues="[1] 등대를 옮겨 적은 판결", holdings="[1] 솟대는 하나만 세운다.", arts="[1] 민법 제454조", why=f"1. 상고이유를 본다.\n{text} {PROXY}"),
                      sql=[("UPDATE statute_versions SET body='제454조(보리밭) 지금 문언 [헌법불합치, 2025다90007, 2025. 12. 4., 제454조는 헌법에 합치되지 아니한다.]' WHERE article='제454조' AND effective_to IS NOT NULL",)])
        with contextlib.closing(sqlite3.connect(self.arc)) as con:  # 아카이브에는 둘 다 있다
            self.assertEqual({c for c, in con.execute("SELECT dst_case_no FROM citation_contexts x JOIN decisions d ON d.decision_id=x.src_id WHERE d.case_no='2025다96020'")}, {"2025다90007", "2015다99999"})
        r = self.build(curation="option_c")
        self.assertEqual(self.q("SELECT body FROM statutes WHERE statute_key='민법 제454조'"), [("제454조(보리밭) 지금 문언",)])
        self.assertEqual(r["statutes"]["late_notes_removed"], 1)
        got = self.q("SELECT DISTINCT x.dst_case, p.case_no FROM proxy_holdings x JOIN precedents p ON p.id=x.src WHERE p.case_no='2025다96020'")
        self.assertEqual(got, [("2015다99999", "2025다96020")])

    def test_lineage_waits_for_its_day(self):
        """법령 기준일에 아직 시행되지 않은 조문 이동은 그 회차의 색인에 없다."""
        add_decisions(self.arc, sql=[("INSERT INTO article_lineage(statute_id, article, valid_until, new_statute_id, new_article, basis, verified) VALUES(1,'제454조','2026-06-30',2,'제216조','시험',1)",)])
        moved = "SELECT count(*) FROM statute_precedent_map WHERE statute_key='구 민법 제454조'"
        self.build()
        self.assertEqual(self.q(moved), [(0,)])
        self.assertGreater(self.q("SELECT count(*) FROM statute_precedent_map WHERE statute_key='민법 제454조'")[0][0], 0)
        self.build("n.db", cutoff="2027-01-01", law_as_of="2027-01-12")
        self.assertGreater(self.q(moved, db="n.db")[0][0], 0)

    def test_statutes_as_of(self):
        r = self.build()
        self.assertEqual(self.q("SELECT statute_key, body FROM statutes ORDER BY id"), [("민법 제454조", "제454조(보리밭) 지금 문언"), ("민법 제456조", "제456조(당일) 그날 시행"), ("민사소송법 제216조", "제216조(기판력) 문언")])
        self.assertEqual(self.q("SELECT statute_key, reason, next_from FROM statute_gaps ORDER BY 1"), [("민법 제455조", "시행 전 문언뿐", "2026-03-17"), ("민법 제457조", "구간을 모름", None)])
        self.assertTrue(any("싣지 않았다" in w for w in r["warnings"]))
        self.assertEqual(json.loads(dict(self.q("SELECT key, value FROM meta"))["statute_warning"])["missing_articles"], 2)

    def test_final_check_refuses_a_bad_file(self):
        """고르는 단계가 틀려도 마지막 검사가 파일을 남기지 않는다."""
        with mock.patch.object(bi, "in_time", lambda day, cutoff: True), self.assertRaises(RuntimeError):
            self.build()
        self.assertEqual([p.name for p in self.d.iterdir()], ["legal_archive.db"])


class CurationTest(Base):
    def test_option_b(self):
        r = self.build()
        nos = {x for x, in self.q("SELECT case_no FROM precedents")}
        self.assertEqual(nos, {"2001다90001", "2011다90002", "2021다90003", "2025다90006", "1997다91000", "1998다91001", "1999다91002", "2003다91009", "2015헌바9001", "2016헌바9002"})
        self.assertEqual(r["selected"], {"공보": 5, "전원합의체": 1, "최근 요지": 2, "헌재 요지": 1, "헌재 전원": 1})
        self.assertEqual(json.loads(dict(self.q("SELECT key, value FROM meta"))["curation_profile"])["name"], "option_b")

    def test_no_case_numbers_in_code(self):
        """선별과 순위 코드에 사건번호나 문항이 적혀 있지 않다."""
        for m in (bi, ar, ix):
            code = re.sub(r'"""[\s\S]*?"""|#.*', "", pathlib.Path(m.__file__).read_text(encoding="utf-8"))
            self.assertEqual(find_cases(code), [], m.__name__)


class StructureTest(Base):
    def test_opinions_and_weights(self):
        self.build()
        got = dict(((k, o), (l, w)) for k, o, l, w in self.q("SELECT c.kind, c.opinion_type, c.is_law, c.rank_weight FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE p.case_no='2011다90002'"))
        self.assertEqual(got["holding", "반대의견"], (0, 0.3))
        self.assertEqual(got["reasoning", "반대의견"], (0, 0.3))
        self.assertEqual(got["holding", "다수의견"], (1, 1.0))
        for text, in self.q("SELECT substr(p.body, c.start+1, c.stop-c.start) FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE c.is_law=1 AND c.kind<>'issue'"):
            self.assertNotIn("허수아비 논증", text)
            self.assertNotIn("꼭두각시", text)
        con = sqlite3.connect(self.d / "i.db")
        with self.assertRaises(sqlite3.IntegrityError):  # 반대의견을 법으로 적을 수 없다
            con.execute("UPDATE chunks SET is_law=1 WHERE opinion_type='반대의견'")
        con.close()

    def test_flat_constitutional_court(self):
        self.build()
        self.assertEqual(self.q("SELECT i.item_no, i.polarity, i.opinion_type, i.holding FROM issue_units i JOIN precedents p ON p.id=i.prec_id WHERE p.case_no='2015헌바9001' ORDER BY i.id"),
                         [(1, "소극", "법정의견", "연날리기 금지조항은 놀이의 자유를 침해하지 아니한다."), (2, "적극", "법정의견", "연줄 길이 제한조항은 명확하지 않다."),
                          (2, None, "반대의견", "재판관 김하나, 재판관 이두리의 반대의견연날리기 금지조항은 놀이의 자유를 침해하는 꼭두각시 조항이다.")])
        self.assertEqual({o for o, in self.q("SELECT opinion_type FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE p.case_no='2015헌바9001' AND kind='reasoning'")}, {"법정의견", "반대의견"})
        self.assertEqual(self.q("SELECT via FROM statute_precedent_map m JOIN precedents p ON p.id=m.prec_id WHERE statute_key='민법 제455조' AND p.case_no='2015헌바9001'"), [("심판대상조문",)] * 2)
        self.assertEqual(self.q("SELECT count(*) FROM statute_precedent_map WHERE statute_key='대한민국헌법 제10조'"), [(2,)])

    def test_untitled_dissent_is_not_law(self):
        self.build()
        rows = self.q("SELECT c.opinion_type, c.is_law, substr(p.body, c.start+1, c.stop-c.start) FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE p.case_no='2016헌바9002' AND kind='reasoning'")
        self.assertTrue(any(o == bi.UNSPLIT and not law for o, law, _ in rows))
        self.assertTrue(all(not law for _, law, t in rows if "허수아비가" in t))

    def test_flat_change_of_precedent(self):
        """심판대상을 직권으로 바꾼다는 말은 선례 변경이 아니다."""
        no = "(헌재 2003. 5. 15. 2002헌마90001)"
        for text, want in ((f"종전의 견해를 판시한 헌재 결정{no}은 이 결정 취지와 저촉되는 범위 안에서 변경하기로 한다.", ["2002헌마90001"]),
                           (f"피청구인과 심판대상을 확정하여 판단하여야 한다{no}, 이와 같은 견해에 따라 이 사건 심판대상을 제12조로 직권 변경한다.", [])):
            self.assertEqual(bi.flat_changed(text, None, [("법정의견", "법정의견", 0, len(text))], set()), want)

    def test_self_declared_dissent(self):
        body = "이상과 같은 이유로 나는 다수의견에 반대하는 것이다."
        self.assertEqual(bi.not_law(ix.Chunk("이유", "법정의견", "법정의견", 0, 0, len(body)), body).opinion, bi.UNSPLIT)
        body = "반대의견은 다수의견에 배치되지만 받아들이지 아니한다."
        self.assertEqual(bi.not_law(ix.Chunk("이유", "법정의견", "법정의견", 0, 0, len(body)), body).opinion, "법정의견")

    def test_statute_map_order(self):
        """변경한 판결이 앞, 변경된 판결이 맨 뒤, 나머지는 점수 순. 반대의견 항목은 없다."""
        self.build()
        rows = self.q("SELECT p.case_no, m.score, i.opinion_type FROM statute_precedent_map m JOIN precedents p ON p.id=m.prec_id JOIN issue_units i ON i.id=m.issue_id WHERE statute_key='민법 제454조' ORDER BY rank")
        self.assertEqual([r[0] for r in rows], ["2011다90002", "2025다90006", "2021다90003", "2001다90001"])
        self.assertEqual({r[2] for r in rows} - set(bi.MAIN), set())
        self.assertEqual(rows[0][1], 3 + 1.5 + 0.2 * 1 + 2)
        self.assertEqual(rows[2][1], 1.5 + 0 + 1)

    def test_map_order_rule(self):
        """점수가 낮아도 변경한 판결이 먼저, 점수가 높아도 변경된 판결이 마지막이다. 같은 점수면 늦은 판결이 먼저다."""
        row = lambda i, score, day="2010-01-01", **k: {"issue_id": i, "score": score, "day": day, "overruled": False, "overruler": False, **k}  # noqa: E731
        rows = [row(1, 9.0, overruled=True), row(2, 5.0), row(3, 2.0, overruler=True), row(4, 5.0, "2012-01-01")]
        self.assertEqual([r["issue_id"] for r in sorted(rows, key=bi.map_order)], [3, 4, 2, 1])

    def test_old_numbers(self):
        """전부개정 전 번호는 '구 …' 열쇠에, 판결문이 적은 대응은 지금 조문에 옛번호로 걸린다. 지금 조문과 섞이지 않는다."""
        r = self.build()
        self.assertEqual(r["full_revision_laws"], 1)
        self.assertEqual({v for v, in self.q("SELECT via FROM statute_precedent_map WHERE statute_key='민사소송법 제216조'")}, {"참조조문", "옛번호"})
        self.assertEqual(self.q("SELECT count(*) FROM statute_precedent_map WHERE statute_key='구 민사소송법 제202조'"), [(3,)])
        self.assertEqual(self.q("SELECT count(*) FROM statute_precedent_map WHERE statute_key='민사소송법 제202조'"), [(0,)])

    def test_lineage_table(self):
        x = bi.Lineage([], ar.LawNames(["민법"]), [("검찰청법", "제4조", "2026-10-01", "공소청법", "제4조")])
        self.assertEqual(x.keys("검찰청법", "제4조", None, "2020-01-01"), [("구 검찰청법 제4조", False), ("공소청법 제4조", True)])
        self.assertEqual(x.keys("검찰청법", "제4조", None, "2027-01-01"), [("검찰청법 제4조", False)])

    def test_proxies_and_absent(self):
        self.build()
        got = self.q("SELECT x.dst_case, p.case_no, substr(p.body, x.start+1, x.stop-x.start) FROM proxy_holdings x JOIN precedents p ON p.id=x.src")
        self.assertEqual([g[:2] for g in got], [("2015다99999", "2021다90003")])
        self.assertIn("균등하게 부담한다", got[0][2])
        absent = {r[0]: r[1:] for r in self.q("SELECT case_no, source_seq, cited_by, in_archive FROM known_absent")}
        self.assertEqual(absent["2014다99998"], ("777", 0, 0))
        self.assertEqual(absent["2015다99999"], (None, 1, 0))
        self.assertEqual(absent["2017헌마9004"], (None, 0, 1))
        self.assertNotIn("2011다90002", absent)
        self.assertEqual(self.q("SELECT case_no FROM absent_articles WHERE statute_key='민법 제454조'"), [("2012다90004",)])

    def test_views(self):
        self.build()
        for v in ("coverage_by_year", "coverage_absent_by_year", "coverage_statute_gap", "missing_cited_top", "coverage_audit"):
            self.q(f"SELECT * FROM {v}")
        audit = self.q("SELECT kind, what FROM coverage_audit")
        self.assertIn(("statute_zero_with_rule", "민법 제456조"), audit)
        self.assertIn(("opinion_unsplit", "2016헌바9002"), audit)
        self.assertIn(("statute_no_text_asof", "민법"), audit)

    def test_header_and_chunks_match_v03a(self):
        """머리글과 자르는 자리가 v0.3a 와 글자까지 같다(그래서 옛 벡터를 쓸 수 있다)."""
        self.build()
        body, = self.q("SELECT body FROM precedents WHERE case_no='2011다90002'")[0]
        rows = self.q("SELECT c.header, c.start, c.stop, c.embed_key FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE p.case_no='2011다90002' ORDER BY c.id")
        self.assertEqual([r[1:3] for r in rows], [(c.start, c.stop) for c in ix.chunk(body, True)])
        self.assertEqual(rows[0][0], "[2011다90002 · 2011-06-23 · 전원합의체 · 다수의견 · 판시사항 1/1 · 민법 제454조, 제455조]" if "다수의견" in rows[0][0] else "[2011다90002 · 2011-06-23 · 전원합의체 · 법정의견 · 판시사항 1/1 · 민법 제454조, 제455조]")
        want = "|".join([SPEC["model"], REV, "cls", "", "1800", (rows[0][0] + "\n" + body[rows[0][1]:rows[0][2]])[:1800]])
        self.assertEqual(rows[0][3], hashlib.sha256(want.encode()).hexdigest())


class BuildTest(Base):
    def test_deterministic(self):
        a, b = self.build("a.db"), self.build("b.db")
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertEqual((self.d / "a.db").read_bytes(), (self.d / "b.db").read_bytes())

    def test_deterministic_with_kiwi_and_pool(self):
        """형태소 분석기를 쓰고 일꾼 수가 달라도 같은 바이트."""
        a = self.build("a.db", use_kiwi=True, workers=1)
        with mock.patch.object(bi, "POOL_MIN", 0):
            b = self.build("b.db", use_kiwi=True, workers=2)
        self.assertTrue(a["tokenizer"].startswith("kiwipiepy"))
        self.assertEqual(a["sha256"], b["sha256"])

    def test_deterministic_across_processes(self):
        """집합의 순서는 해시 시드(실행)마다 다르다. 띄어쓰기만 다른 법 이름이 여럿인 자료를 시드가 다른 프로세스에서 지어도 같은 바이트."""
        laws = [n for i in range(8) for n in (f"보리밭 {'가나다라마바사아'[i]}호 관리법", f"보리밭{'가나다라마바사아'[i]}호관리법", f"보리밭 {'가나다라마바사아'[i]}호관리법")]
        rec = sc("2021다95001", "2021-05-07", issues="[1] 이름이 겹치는 법", holdings="[1] 이름이 겹쳐도 하나로 찾는다.", arts="[1] " + ", ".join(f"{n} 제1조" for n in laws), why="이유이다.")
        db = ar.open_archive(self.arc)
        with db:
            ar.put_decision(db, rec, raw_sha256="z", fetched_at="t", names=ar.law_names(db), provenance="legacy_parsed")
        db.close()
        con = sqlite3.connect(self.arc)
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.execute("PRAGMA journal_mode=DELETE")
        con.close()
        code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from oyer_harness import indexer as bi; "
                "print(bi.build(sys.argv[2], sys.argv[3], cutoff=sys.argv[4], law_as_of=sys.argv[5], curation='option_b', use_kiwi=False, workers=1, embed=json.loads(sys.argv[6]), log=lambda *a: None)['sha256'])")
        got = []
        for seed in ("1", "2", "3"):
            r = subprocess.run([sys.executable, "-B", "-c", code, str(pathlib.Path(bi.__file__).parents[1]), str(self.arc), str(self.d / f"s{seed}.db"), CUTOFF, AS_OF, json.dumps(SPEC)],
                               capture_output=True, text=True, timeout=120, cwd=self.d, env={**os.environ, "PYTHONHASHSEED": seed})
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            got.append(r.stdout.strip().splitlines()[-1])
        self.assertEqual(len(self.q("SELECT 1 FROM law_aliases WHERE alias_key LIKE '보리밭%'", db="s1.db")), 8)
        self.assertEqual(len(set(got)), 1, got)

    def test_alias_choice(self):
        """붙여 쓰면 같은 이름 가운데 조문이 실린 것, 많이 걸린 것, 이름순. 넣는 순서와 상관없다."""
        laws = ["나무 법", "나무법", "‘나무 법’", "돌 법", "돌법", "물 법", "물법", "·"]
        for order in (laws, laws[::-1]):
            t = bi.law_alias_table(order, {"나무법"}, {"나무 법": 9, "돌법": 3, "돌 법": 2}, {})
            self.assertEqual(t, {"나무법": "나무법", "돌법": "돌법", "물법": "물 법"} | {k: v for k, v in t.items() if k not in ("나무법", "돌법", "물법")})
            self.assertNotIn("", t)

    def test_public_clean_archive(self):
        with contextlib.closing(sqlite3.connect(self.arc)) as db, db:
            for name in ("fetch_queue", "catalog", "formal_rules"):
                db.execute(f"DROP TABLE {name}")
        before = self.arc.read_bytes()
        self.build(curation="option_c")
        self.assertEqual(self.q("SELECT count(*) FROM formal_rules"), [(0,)])
        self.assertTrue(self.q("SELECT 1 FROM precedents LIMIT 1"))
        self.assertTrue(self.q("SELECT 1 FROM statutes LIMIT 1"))
        self.assertEqual(self.arc.read_bytes(), before)

    def test_archive_is_untouched(self):
        self.build()
        self.assertEqual(self.arc.read_bytes(), Base._arc)
        self.assertEqual(sorted(p.name for p in self.d.iterdir()), ["i.db", "legal_archive.db"])

    def test_changed_archive_is_refused(self):
        real = bi.fill_fts

        def tamper(*a, **k):
            with open(self.arc, "ab") as f:
                f.write(b"\0")
            return real(*a, **k)
        with mock.patch.object(bi, "fill_fts", tamper), self.assertRaises(bi.BuildError):
            self.build()
        self.assertFalse((self.d / "i.db").exists())

    def test_wal_and_bad_arguments(self):
        (self.d / "legal_archive.db-wal").write_bytes(b"x")
        with self.assertRaises(bi.BuildError):
            self.build()
        (self.d / "legal_archive.db-wal").write_bytes(b"")
        for kw in ({"cutoff": "2026-1-1"}, {"law_as_of": "내일"}, {"curation": "x"}):
            with self.assertRaises(bi.BuildError):
                self.build(**kw)
        with self.assertRaises(bi.BuildError):
            self.build("legal_archive.db")

    def test_meta(self):
        r = self.build()
        m = dict(self.q("SELECT key, value FROM meta"))
        self.assertEqual((m["cutoff"], m["law_as_of"], m["archive_sha256"]), (CUTOFF, AS_OF, hashlib.sha256(Base._arc).hexdigest()))
        self.assertTrue({"curation_profile", "tokenizer_version", "builder_version", "embed_spec"} <= m.keys())
        self.assertNotIn(str(self.d), json.dumps(m))
        self.assertEqual(r["archive_sha256"], m["archive_sha256"])

    def test_command(self):
        """회차 이름 하나로 짓는다. 상한과 법령 기준일은 프로필에서 온다."""
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(bi.main(["--archive", str(self.arc), "--exam", "bar15", "--out", str(self.d / "i.db"), "--no-kiwi"]), 0)
            self.assertEqual(bi.main(["--archive", str(self.arc), "--exam", "bar99", "--out", str(self.d / "j.db"), "--no-kiwi"]), 2)
            self.assertEqual(bi.main(["--archive", str(self.d / "없음.db"), "--exam", "bar15", "--out", str(self.d / "j.db"), "--no-kiwi"]), 2)
        self.assertEqual((json.loads(out.getvalue())["cutoff"], (self.d / "j.db").exists()), (CUTOFF, False))


MUTANTS = [
    ("cutoff 당일을 넣음", lambda: mu.both(mock.patch.object(bi, "in_time", lambda day, cutoff: day <= cutoff), mock.patch.object(bi, "check", lambda *a: None)), ["TimeTest.test_cutoff_is_half_open"]),
    ("마지막 검사 없음", lambda: mock.patch.object(bi, "check", lambda *a: None), ["TimeTest.test_final_check_refuses_a_bad_file"]),
    ("시행 전 문언", lambda: mu.both(mock.patch.object(bi, "in_force", lambda a, b, day: b is None or day < b), mock.patch.object(bi, "check", lambda *a: None)), ["TimeTest.test_statutes_as_of"]),
    ("끝난 문언", lambda: mock.patch.object(bi, "in_force", lambda a, b, day: a <= day), ["TimeTest.test_statutes_as_of"]),
    ("아카이브의 게재 칸을 그대로 씀", lambda: mu.source(bi, "load_heads", "if in_time(day, cutoff):\n            for m", "if True:\n            for m"), ["TimeTest.test_nothing_late_leaks_sideways"]),
    ("두 날짜로 실린 사건", lambda: mock.patch.object(bi, "late_numbers", lambda *a: set()), ["TimeTest.test_nothing_late_leaks_sideways"]),
    ("상한 해의 번호", lambda: mu.source(bi, "put_absent", "c[:4] >= cutoff[:4]", "c[:4] > cutoff[:4]"), ["TimeTest.test_numbers_of_the_cutoff_year"]),
    ("두 날짜 사건의 부기", lambda: mu.source(bi, "put_statutes", ", blocked=late", ""), ["TimeTest.test_notes_and_proxies_of_a_twice_dated_case"]),
    ("두 날짜 사건의 재인용", lambda: mu.source(bi, "build", " and c not in twice", ""), ["TimeTest.test_notes_and_proxies_of_a_twice_dated_case"]),
    ("시행 전 조문 이동", lambda: mu.source(bi, "build", "l.valid_until<=?", "?<>''"), ["TimeTest.test_lineage_waits_for_its_day"]),
    ("상한 뒤 규칙", lambda: mock.patch.object(bi, "names_late_case", lambda *a: False), ["TimeTest.test_nothing_late_leaks_sideways"]),
    ("상한 뒤 목록", lambda: mu.both(mu.source(bi, "put_absent", "if not in_time(day, cutoff):", "if False:"), mock.patch.object(bi, "check", lambda *a: None)), ["TimeTest.test_nothing_late_leaks_sideways"]),
    ("지정재판부 거르개", lambda: mu.source(bi, "keep", 'd["panel"] == "지정재판부"', "False"), ["CurationTest.test_option_b"]),
    ("요지 없는 각하 거르개", lambda: mu.source(bi, "keep", 'd["dismissed"] or', "False or"), ["CurationTest.test_option_b"]),
    ("헌재 의견 제목", lambda: mock.patch.object(bi, "FLAT_HEAD_RE", re.compile(r"(?!x)x(?P<label>)")), ["StructureTest.test_flat_constitutional_court"]),
    ("맺음말 뒤의 글", lambda: mock.patch.object(bi, "tail_after_closing", lambda *a: None), ["StructureTest.test_untitled_dissent_is_not_law"]),
    ("스스로 반대한다는 글", lambda: mock.patch.object(bi, "SELF_DISSENT_RE", re.compile(r"(?!x)x")), ["StructureTest.test_self_declared_dissent"]),
    ("변경된 판결 뒤로", lambda: mu.swap(bi, "map_order", lambda f: lambda r: f({**r, "overruled": False})), ["StructureTest.test_statute_map_order"]),
    ("지도 점수", lambda: mock.patch.object(bi, "map_score", lambda *a: 1.0), ["StructureTest.test_statute_map_order"]),
    ("변경한 판결 앞으로", lambda: mu.swap(bi, "map_order", lambda f: lambda r: f({**r, "overruler": False})), ["StructureTest.test_map_order_rule"]),
    ("심판대상 변경 거르개", lambda: mock.patch.object(bi, "changes_precedent", lambda t: True), ["StructureTest.test_flat_change_of_precedent"]),
    ("옛 조문 번호", lambda: mock.patch.object(bi.Lineage, "is_old", lambda *a: False), ["StructureTest.test_old_numbers"]),
    ("embed_key 의 커밋", lambda: mock.patch.object(bi, "EMBED_FIELDS", ("model", "pooling", "prompt", "max_chars")), ["StructureTest.test_header_and_chunks_match_v03a"]),
    ("결정론(시각)", lambda: mu.swap(bi, "canon_json", lambda f: lambda x: f(x) if not isinstance(x, dict) or "name" not in x else f({**x, "at": __import__("time").time_ns()})), ["BuildTest.test_deterministic"]),
    ("결정론(집합 순서)", lambda: mu.source(bi, "law_alias_table", "sorted(ok_laws, key=lambda x: (x not in with_text, -n_law.get(x, 0), x), reverse=True)", "list(ok_laws)"), ["BuildTest.test_alias_choice"]),
    ("빌드 중 바뀐 아카이브", lambda: mu.swap(bi, "sha256_file", lambda f: lambda p: "x"), ["BuildTest.test_changed_archive_is_refused"]),
    ("의견 무게", lambda: mock.patch.object(bi, "WEIGHTS", dict.fromkeys(bi.WEIGHTS, 1.0)), ["StructureTest.test_opinions_and_weights"]),
]


class MutationTest(unittest.TestCase):
    def test_each_guard_is_load_bearing(self):
        mu.check(self, __name__, MUTANTS)


if __name__ == "__main__":
    unittest.main()
