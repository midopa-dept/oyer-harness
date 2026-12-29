"""정본 아카이브의 시험. 판결·결정 글은 지어낸 것이다. 망 없음."""

import contextlib
import io
import json
import pathlib
import re
import sqlite3
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import v03_fixture as fx  # noqa: E402

from oyer_harness import archive as ar  # noqa: E402
from oyer_harness import corpus  # noqa: E402
from oyer_harness.common import sha256_file  # noqa: E402

QUIET = lambda s: None  # noqa: E731


def legacy_row(no, day, **kw):
    body = kw.pop("body", f"# 모의 [대법원 {day}. 선고 {no} 판결]\n출처: x\n\n【전문】\n\n【주 문】\n상고를 기각한다.\n【이 유】\n{no} 이유의 글이다.\n")
    return {"case_no": no, "case_name": "모의", "court": "대법원", "decided_on": day, "holdings": "모의 쟁점(적극)", "summary": "모의 요지", "ref_articles": "민법 제750조", "ref_cases": None,
            "body": body, "source": f"https://www.law.go.kr/LSW/precInfoP.do?precSeq={kw.pop('seq')}&mode=0", **kw}


class TempCase(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = pathlib.Path(t.name)
        self.arc = self.tmp / "legal_archive.db"

    def q(self, sql, *a):
        with contextlib.closing(sqlite3.connect(self.arc)) as db:
            return db.execute(sql, a).fetchall()

    def fresh(self):
        if not self.arc.exists():
            ar.open_archive(self.arc).close()


class SchemaTest(TempCase):
    def test_raw_is_append_only(self):
        self.fresh()
        db = ar.open_archive(self.arc)
        with db:
            sha, new = ar.store_raw(db, "law.go.kr/prec", "1", b"<a/>", fetched_at="t")
            self.assertEqual((new, ar.store_raw(db, "law.go.kr/prec", "1", b"<a/>", fetched_at="t2")), (True, (sha, False)))
            self.assertTrue(ar.store_raw(db, "law.go.kr/prec", "1", b"<b/>", fetched_at="t3")[1])  # 다시 받은 글이 다르면 새 줄
        self.assertEqual((ar.load_raw(db, "law.go.kr/prec", "1"), sha), (b"<b/>", ar.hashlib.sha256(b"<a/>").hexdigest()))
        for sql in ("UPDATE raw_documents SET fetched_at='x'", "UPDATE raw_documents SET raw_zlib=x'00' WHERE raw_id=1", "DELETE FROM raw_documents", "DELETE FROM raw_documents WHERE raw_id=1"):
            with self.assertRaisesRegex(sqlite3.DatabaseError, "않는다"):
                db.execute(sql)
        self.assertEqual(db.execute("SELECT count(*), min(fetched_at) FROM raw_documents").fetchone(), (2, "t"))
        for bad in (dict(provenance="guess"), dict(raw=b"")):
            with self.assertRaises((ar.ArchiveError, sqlite3.IntegrityError)):
                ar.store_raw(db, "law.go.kr/prec", "9", bad.pop("raw", b"<c/>"), fetched_at="t", **bad)
        with self.assertRaisesRegex(ar.ArchiveError, "인증값"):
            ar.store_raw(db, "law.go.kr/prec", "9", b"<a>/DRF/x?OC=" + b"someone&amp;ID=1</a>", fetched_at="t")
        for reason in ("eval-2026", "bar15 item", "오답 보강"):  # 문항에서 나온 까닭은 대기열에 적을 수 없다
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("INSERT INTO fetch_queue(source_id, source_seq, lane, reason, priority) VALUES(1,'1','x',?,1)", (reason,))
        db.close()

    def test_refuses_other_databases(self):
        p = self.tmp / "legal_sensory.db"
        corpus.new_db(p).close()
        before = sha256_file(p)
        self.assertRaises(ar.ArchiveError, ar.open_archive, p)
        self.assertEqual(sha256_file(p), before)

    def test_verify_and_commands(self):
        fx.archive_at(self.arc)
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ar.main(["verify", "--archive", str(self.arc)]), 0)
            self.assertEqual(ar.main(["verify", "--archive", str(self.tmp / "없음.db")]), 2)
        self.assertEqual(json.loads(out.getvalue())["problems"], [])
        with contextlib.closing(sqlite3.connect(self.arc)) as db, db:
            db.execute("UPDATE decision_opinions SET stop=stop+100000")
        self.assertFalse(ar.verify(self.arc)["ok"])


class StructureTest(TempCase):
    def test_merged_numbers_do_not_make_phantoms(self):
        got = [c for c, *_ in ar.cases_in("대법원 2011. 4. 14. 선고 2010도16448,2010전도153 판결, 대법원 2012. 1. 1. 선고 2011다1, 2 판결")]
        self.assertEqual(got, ["2010도16448", "2011다1", "2011다2"])

    def test_article_refs(self):
        names = ar.LawNames(["민법", "국세기본법", "국세기본법 시행령"])
        refs = ar.article_refs("[1] 구 국세기본법(2002. 12. 18. 법률 제6782호로 개정되기 전의 것) 제35조 제1항, 제36조, 같은법 시행령 제18조 [2] 민법 제750조, 부칙 제3조", names)
        self.assertEqual([r[:4] for r in refs], [(1, "국세기본법", "제35조", "2002-12-18"), (1, "국세기본법", "제36조", "2002-12-18"), (1, "국세기본법 시행령", "제18조", "2002-12-18"), (2, "민법", "제750조", None)])

    def test_put_decision_ranks_sources(self):
        """HF → 옛 DB → 공식 응답 순으로만 바뀐다. 번호 표기가 달라도 같은 날 같은 사건이면 한 줄이다."""
        self.fresh()
        db = ar.open_archive(self.arc)
        rec = lambda body, no="2020다1,2020다2": {**ar.norm_sc(legacy_row(no, "2021-01-01", seq="1")), "body": body}  # noqa: E731
        put = lambda r, sha, prov: ar.put_decision(db, r, raw_sha256=sha, fetched_at="t", names=ar.LawNames(()), provenance=prov)  # noqa: E731
        with db:
            did, how = put(rec("HF 글"), "a", "hf_parquet")
            self.assertEqual((how, put(rec("HF 글"), "a", "hf_parquet")), ("new", (did, "same")))
            self.assertEqual(put(rec("옛 글"), "b", "legacy_parsed"), (did, "replaced"))
            self.assertEqual(put(rec("HF 글"), "a", "hf_parquet"), (did, "kept"))
            self.assertEqual(put(rec("공식 글", "2020다1,2(병합)"), "c", "api_response"), (did, "replaced"))
            self.assertEqual(put(rec("옛 글", "2020다1,2(병합)"), "b", "legacy_parsed"), (did, "kept"))
        self.assertEqual(db.execute("SELECT count(*), body FROM decisions").fetchone(), (1, "공식 글"))
        db.close()

    def test_disposition(self):
        for text, want in (("【주 문】\n심판청구를 각하한다.\n【이 유】\n위헌", "각하"), ("주 문\n1. 제1조는 헌법에 합치되지 아니한다.\n이 유\n", "헌법불합치"),
                           ("【주 문】 제1조는 헌법에 위반되지 아니한다.【이 유】", "합헌"), ("【주 문】 제1조는 헌법에 위반된다. 나머지 청구를 기각한다.【이 유】", "위헌·기각"), ("글", None)):
            self.assertEqual(ar.cc_disposition(text), want)


class HfTest(TempCase):
    def setUp(self):
        super().setUp()
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("pyarrow 가 없다(선택 의존성 index)")

    def official(self):
        """공식본이 이미 있는 판결 둘."""
        db = ar.open_archive(self.arc)
        with db:
            for no, day, seq in (("2010다100", "2012-01-12", "501"), ("2011도9253,2011전도152", "2011-10-13", "601")):
                sha, _ = ar.store_raw(db, "legacy/sc_bulk", seq, f"원문 {seq}".encode(), fetched_at="t", provenance="legacy_parsed")
                ar.put_decision(db, ar.norm_sc(legacy_row(no, day, seq=seq)), raw_sha256=sha, fetched_at="t", names=ar.LawNames(()), provenance="legacy_parsed")
        db.close()

    def sets(self, prec, detc):
        import pyarrow as pa
        import pyarrow.parquet as pq
        out = []
        for code, rows in (("hf/prec", prec), ("hf/detc", detc)):
            (self.tmp / code.replace("/", "_")).mkdir(exist_ok=True)
            p = self.tmp / code.replace("/", "_") / "a.parquet"
            pq.write_table(pa.Table.from_pylist(rows), p)
            out.append((code, code.replace("/", "_"), "2026-10-11T00:00:00+09:00", {"a.parquet": sha256_file(p)}))
        return tuple(out)

    @staticmethod
    def prec(seq, no, day, court="대법원", text="【주 문】\n상고를 기각한다.\n【이 유】\n이유의 글이다."):
        return {"판례정보일련번호": seq, "사건명": "모의", "사건번호": no, "선고일자": day, "선고": "선고", "법원명": court, "사건종류명": "민사", "판결유형": "판결", "판시사항": "[1] 쟁점(적극)", "판결요지": "[1] 요지",
                "참조조문": "[1] 민법 제750조", "참조판례": None, "전문": text, "데이터출처명": "대법원"}

    @staticmethod
    def detc(seq, no, day, panel="전원재판부", text="【주 문】 기각한다. 【이 유】 재판관 갑의 반대의견 글이다."):
        return {"헌재결정례ID": seq, "헌재결정례본문": f"헌재결정례일련번호: {seq}\n종국일자: {day}\n사건번호: {no}\n사건명: 모의\n재판부구분: {panel}\n판시사항: 여부(소극)\n결정요지: 요지\n전문: {text}\n참조조문: 헌법 제10조"}

    def test_ingest(self):
        self.official()
        sets = self.sets([self.prec(501, "2010다100", 20120112, text="HF 글이 공식본을 밀어내면 안 된다"), self.prec(801, "2015다801", 20160114), self.prec(802, "2016나1", 20160115, court="서울고등법원"),
                          self.prec(803, "2015다803", 0), self.prec(804, "2011도9253,2011전도152", 20111013)],
                         [self.detc(901, "2014헌마901", "20160225"), self.detc(902, "2014헌마902", "20160301", "지정재판부"), self.detc(903, "2014헌마903", "", "")])
        run = lambda path=self.arc, **k: ar.ingest_hf(path, sets, root=self.tmp, workers=1, log=QUIET, **k)  # noqa: E731
        got = run()
        self.assertEqual({k: got["counts"].get(k, 0) for k in ("sc_rows_read", "sc_raw", "sc_decisions_new", "sc_official_kept", "sc_same_day_kept", "cc_raw", "cc_decisions_new")},
                         {"sc_rows_read": 4, "sc_raw": 4, "sc_decisions_new": 1, "sc_official_kept": 1, "sc_same_day_kept": 1, "cc_raw": 3, "cc_decisions_new": 2})
        self.assertEqual(sum(got["raw_only"].values()), 2)
        self.assertIn("2010다100 이유의 글", self.q("SELECT body FROM decisions WHERE case_no='2010다100'")[0][0])
        self.assertFalse(self.q("SELECT 1 FROM raw_documents WHERE source_seq='802'"))  # 하급심은 싣지 않는다
        self.assertEqual(self.q("SELECT count(*) FROM decision_opinions JOIN decisions USING(decision_id) WHERE case_no='2014헌마901'"), [(0,)])  # 줄바꿈 없는 글에서 의견을 지어내지 않는다
        self.assertEqual(self.q("SELECT panel FROM decisions WHERE case_no='2014헌마902'"), [("지정재판부",)])
        self.assertEqual({p for (p,) in self.q("SELECT DISTINCT provenance FROM raw_documents JOIN sources USING(source_id) WHERE code LIKE 'hf/%'")}, {"hf_parquet"})
        self.assertTrue(ar.verify(self.arc)["ok"])
        sha = sha256_file(self.arc)
        self.assertEqual((run()["wrote"], sha256_file(self.arc)), (0, sha))

    def test_wrong_file_is_refused(self):
        self.fresh()
        row = self.prec(1, "2015다1", 20160114)
        good = self.sets([row], [self.detc(1, "2014헌마1", "20160225")])
        bad = ((good[0][0], good[0][1], good[0][2], {"a.parquet": "0" * 64}), good[1])
        self.assertRaisesRegex(ar.ArchiveError, "SHA-256", ar.ingest_hf, self.arc, bad, root=self.tmp, workers=1, log=QUIET)
        row["판례내용"] = row.pop("전문")  # 칸 이름이 다르면 조용히 0건을 싣지 않고 멈춘다
        self.assertRaisesRegex(ar.ArchiveError, "칸이 없다", ar.ingest_hf, self.arc, self.sets([row], [self.detc(1, "2014헌마1", "20160225")]), root=self.tmp, workers=1, log=QUIET)
        self.assertEqual(self.q("SELECT (SELECT count(*) FROM raw_documents), (SELECT count(*) FROM fetch_runs)"), [(0, 0)])


if __name__ == "__main__":
    unittest.main()
