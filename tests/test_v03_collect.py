"""수집기의 시험. 가짜 법령정보센터만 부른다. 판결·법령은 지어낸 것이다."""

import collections
import contextlib
import io
import json
import pathlib
import sqlite3
import sys
import tempfile
import unittest
import urllib.parse
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import mock_law as ml  # noqa: E402
import v03_mutate as mu  # noqa: E402
from mock_law import OC, MockLaw, cc, http_error, law, sc  # noqa: E402

from oyer_harness import archive as ar  # noqa: E402
from oyer_harness import collect as co  # noqa: E402
from oyer_harness import lawapi  # noqa: E402
from oyer_harness import profile as pf  # noqa: E402

# 2026-10-29·11-26 은 목요일, 11-24 는 화요일, 11-25 는 수요일, 11-27 은 금요일
PLENARY = [cc(1, "2026-11-26"), cc(2, "2026-10-29", "바"), cc(3, "2026-11-24", "가"), cc(4, "2026-11-25", "나"), cc(5, "2026-11-27", "다"), cc(6, "2025-12-02", "라"), cc(7, "2025-12-18")]
PANELS = [cc(11, "2026-11-24", panel="430202"), cc(12, "2026-11-25", panel="430202"), cc(13, "2026-11-27", "바", panel="430202"), cc(14, "2025-12-02", "아", panel="430202")]
SPREAD = [sc(i, f"2026-{1 + i % 12:02d}-{1 + i % 28:02d}") for i in range(1, 251)]
SECRETS = co.secrets_of(OC)


def no_network(*a, **k):
    raise AssertionError("시험이 망을 쓰려 했다")


class Base(unittest.TestCase):
    exam = "bar16"

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = pathlib.Path(t.name)
        self.arc = self.tmp / "legal_archive.db"
        p = mock.patch("urllib.request.urlopen", no_network)
        p.start()
        self.addCleanup(p.stop)

    def q(self, sql, *a):
        with contextlib.closing(sqlite3.connect(self.arc)) as db:
            return db.execute(sql, a).fetchall()

    def go(self, server, *argv, exam=None):
        """main 을 통째로. (종료 코드, 보고). 전역 인자(--max-calls 등)는 argv 의 앞에 준다. 인증값이 출력에 나오면 실패다."""
        if not self.arc.exists():
            ar.open_archive(self.arc).close()
        client = co.XmlClient(OC, opener=server, sleep=lambda s: None)
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = co.main(["--archive", str(self.arc), "--exam", exam or self.exam, *argv], client=client)
        for s in (OC, urllib.parse.quote(OC)):
            self.assertNotIn(s, out.getvalue() + err.getvalue())
        self.err = err.getvalue()
        return code, json.loads(out.getvalue()) if out.getvalue() else {}

    def listed(self, sv, *courts):
        for c in courts or ("sc", "cc"):
            self.assertEqual(self.go(sv, "catalog", "--court", c, "--year-from", "2025")[0], 0)


class CatalogTest(Base):
    def test_lists_only_and_latest_year_first(self):
        sv = MockLaw(prec=[sc(i, f"20{25 + i % 2}-0{1 + i % 9}-1{i % 9}") for i in range(1, 251)], detc=PLENARY + PANELS)
        code, out = self.go(sv, "catalog", "--court", "sc", "--year-from", "2025")
        self.assertEqual((code, out["complete"], out["counts"]["catalog_new"], sv.count("prec"), sv.count("prec-list")), (0, True, 250, 0, 4))
        self.assertEqual(self.go(sv, "catalog", "--court", "cc", "--year-from", "2025")[1]["counts"]["catalog_new"], 11)
        self.assertEqual((self.q("SELECT count(*) FROM decisions"), sv.count("detc")), ([(0,)], 0))
        self.assertEqual(self.q("SELECT weekday, case_name FROM catalog WHERE case_no='2026헌마1'"), [(3, "모의 1")])
        self.assertEqual(sv.calls[0][1]["prncYd"], "20260101~20261231")
        n = len(sv.calls)
        self.listed(sv)
        self.assertEqual(len(sv.calls), n)  # 같은 날 다시 돌리면 부르지 않는다

    def test_open_slice_is_listed_again_later(self):
        """끝나지 않은 해의 목록은 다음 날 다시 부른다. 지난해 것은 끝난 뒤 30일이 지나 받았으면 그대로 둔다."""
        f = co.list_is_final
        with mock.patch.object(co, "today", lambda: "2027-03-01"):
            self.assertEqual([f(1, "2026-12-24T00:20:00+09:00", "2026-12-31"), f(1, "2027-01-15T00:20:00+09:00", "2026-12-31"), f(1, "2027-02-05T00:20:00+09:00", "2026-12-31"),
                              f(1, "2027-03-01T00:20:00+09:00", "2027-12-31"), f(0, "2027-03-01T00:20:00+09:00", "2020-12-31"), f(1, None, "2020-12-31")], [False, False, True, True, False, False])

    def test_max_calls_and_resume(self):
        """5콜에서 정확히 멈추고(재시도도 한 콜이다), 이어서 돌리면 빠짐도 겹침도 없다."""
        rows = [sc(i, f"2026-{1 + i % 12:02d}-{1 + i % 28:02d}") for i in range(1, 1151)]
        sv = MockLaw(prec=rows, fault=lambda kind, q, n: http_error(500) if n in (3, 4) else None)
        codes = []
        while not codes or codes[-1] == 3 and len(codes) < 6:
            code, out = self.go(sv, "--max-calls", "5", "catalog", "--court", "sc", "--year-from", "2026")
            codes.append(code)
            self.assertEqual(out["stopped"], "max_calls" if code else None)
            self.assertLessEqual(out["calls"], 5)
        pages = collections.Counter(q["page"] for i, (_, q) in enumerate(sv.calls, 1) if i not in (3, 4))
        self.assertEqual((codes, len(pages), max(pages.values())), ([3, 3, 0], 12, 1))
        self.assertEqual(self.q("SELECT count(*), count(DISTINCT source_seq) FROM catalog"), [(1150, 1150)])
        self.assertEqual(self.q("SELECT sum(calls), max(call_budget) FROM fetch_runs"), [(len(sv.calls), 5)])

    def test_day_budget_counts_every_run(self):
        sv = MockLaw(prec=[sc(i, "2026-05-01") for i in range(1, 1000)])
        run = lambda: self.go(sv, "--max-calls", "3", "--day-budget", "5", "catalog", "--court", "sc", "--year-from", "2026")  # noqa: E731
        self.assertEqual([(c, o["calls"]) for c, o in (run(), run(), run())], [(3, 3), (3, 2), (3, 0)])
        self.assertEqual(len(sv.calls), 5)

    def test_deep_404_splits_and_throttle_stops(self):
        """둘째 쪽부터 404 면 날짜로 나눠 다 받고, 목록 404 가 잇따르면 막힌 것으로 보고 멈춘다."""
        wide = lambda q: q["prncYd"] == "20260101~20261231"  # noqa: E731
        sv = MockLaw(prec=SPREAD, fault=lambda kind, q, n: http_error(404) if wide(q) and int(q["page"]) > 1 else None)
        code, out = self.go(sv, "catalog", "--court", "sc", "--year-from", "2026")
        self.assertEqual((code, out["complete"], out["counts"].get("errors", 0), out["counts"]["list_404"]), (0, True, 0, 1))  # 나눠서 다 받았으면 오류가 아니다
        self.assertEqual((out["counts"]["slices_split"], self.q("SELECT count(*) FROM catalog")), (1, [(250,)]))
        self.assertEqual(self.q("SELECT total, listed, complete FROM catalog_slices WHERE date_from='2026-01-01' AND date_to='2026-12-31'"), [(250, 250, 1)])
        sv = MockLaw(detc=PLENARY, fault=lambda *a: http_error(404))
        code, out = self.go(sv, "catalog", "--court", "cc", "--year-from", "2020")
        self.assertEqual((code, out["stopped"], len(sv.calls)), (3, "list_404", 2))

    def test_failed_split_is_an_error(self):
        """나눈 한쪽이 끝내 안 되면 오류로 남고, 다시 돌리면 그 자리부터 잇는다."""
        wide = lambda q: q["prncYd"] == "20260101~20261231"  # noqa: E731
        late = lambda q: q["prncYd"].endswith("~20261231") and not wide(q)  # noqa: E731
        sv = MockLaw(prec=SPREAD, fault=lambda kind, q, n: http_error(404) if wide(q) and int(q["page"]) > 1 else http_error(400) if late(q) else None)
        code, out = self.go(sv, "catalog", "--court", "sc", "--year-from", "2026")
        self.assertEqual((code, out["stopped"], out["complete"], out["counts"]["errors"]), (3, "errors", False, 2))
        self.assertEqual(self.q("SELECT complete FROM catalog_slices WHERE date_from='2026-01-01' AND date_to='2026-12-31'"), [(0,)])
        sv.fault = lambda kind, q, n: http_error(404) if wide(q) and int(q["page"]) > 1 else None
        self.assertEqual((self.go(sv, "catalog", "--court", "sc", "--year-from", "2026")[0], self.q("SELECT count(*) FROM catalog")), (0, [(250,)]))

    def test_resumed_half_may_split_again(self):
        """나눈 쪽을 첫 쪽만 받고 멈췄다가 이으면 깊은 404 가 성공 없이 두 번 이어진다. 막힌 것이 아니므로 또 나눈다."""
        rows = [sc(i, f"2026-{7 + i % 6:02d}-{1 + i % 28:02d}") for i in range(1, 251)]
        long = lambda q: int(q["prncYd"][9:13] + q["prncYd"][13:15]) - int(q["prncYd"][:6]) >= 5  # noqa: E731
        sv = MockLaw(prec=rows, fault=lambda kind, q, n: http_error(404) if long(q) and int(q["page"]) > 1 else None)
        self.assertEqual(self.go(sv, "--max-calls", "4", "catalog", "--court", "sc", "--year-from", "2026")[1]["stopped"], "max_calls")
        self.assertEqual(self.q("SELECT count(*) FROM catalog_slices WHERE listed=100 AND complete=0"), [(2,)])  # 한 해와 그 뒤쪽 반
        code, out = self.go(sv, "catalog", "--court", "sc", "--year-from", "2026")
        self.assertEqual((code, out["complete"], self.q("SELECT count(*) FROM catalog")), (0, True, [(250,)]))

    def test_changed_total_restarts(self):
        rows = [sc(i, "2026-05-01") for i in range(1, 251)]
        self.go(MockLaw(prec=rows), "--max-calls", "2", "catalog", "--court", "sc", "--year-from", "2026")
        out = self.go(MockLaw(prec=[sc(9999, "2026-06-01"), *rows]), "catalog", "--court", "sc", "--year-from", "2026")[1]  # 새 판결이 맨 앞에 끼어 쪽이 밀렸다
        self.assertEqual((out["counts"]["slices_restarted"], self.q("SELECT count(*) FROM catalog")), (1, [(251,)]))


class CutoffTest(Base):
    exam = "bar15"

    def test_half_open_cutoff(self):
        """선고일 < cutoff. 상한 당일은 목록에도 없고, 목록은 맞는데 본문의 날짜가 상한 뒤면 원문도 담지 않는다."""
        rows = [sc(1, "2025-12-30"), sc(2, "2025-12-31"), sc(3, "2026-01-01"), sc(4, "2025-12-01", detail_day="2026-01-01")]
        sv = MockLaw(prec=rows, detc=[cc(5, "2025-12-18"), cc(6, "2026-01-29")], ignore_days=True)
        self.listed(sv)
        self.assertEqual(sv.calls[0][1]["prncYd"], "20250101~20251231")
        self.assertEqual(self.q("SELECT source_seq FROM catalog ORDER BY 1"), [("1",), ("2",), ("4",), ("5",)])
        self.assertEqual(self.go(None, "plan")[1]["plan"], {"inserted": 3, "sc_recent": 3})
        self.assertEqual((self.go(sv, "fetch", "--court", "sc")[0], self.go(sv, "fetch", "--court", "cc", "--select", "plenary")[0]), (0, 0))
        self.assertEqual(self.q("SELECT case_no FROM decisions ORDER BY decision_date"), [("2025헌마5",), ("2025다1",), ("2025다2",)])
        self.assertEqual(self.q("SELECT status, raw_sha256 FROM fetch_queue WHERE source_seq='4'"), [("rejected", None)])
        self.assertEqual(self.q("SELECT count(*) FROM raw_documents JOIN sources USING(source_id) WHERE code='law.go.kr/prec'"), [(2,)])

    def test_boundary_days(self):
        f = co.collectable
        self.assertEqual([f("2025-12-31", "2026-01-01"), f("2026-01-01", "2026-01-01"), f("2025-02-30", "2026-01-01"), f(None, "2026-01-01")], [True, False, False, False])
        self.assertEqual([co.recent_from(x) for x in ("2026-01-01", "2027-01-01", "2028-01-01")], ["2025-01-01", "2026-01-01", "2026-01-01"])

    def test_bad_arguments(self):
        for argv in (("--exam", "bar99", "plan"), ("--exam", "bar15", "--max-calls", "-1", "plan")):
            with contextlib.redirect_stderr(io.StringIO()):
                ar.open_archive(self.arc).close()
                self.assertEqual(co.main(["--archive", str(self.arc), *argv]), 2)
        with contextlib.redirect_stderr(io.StringIO()), mock.patch.dict("os.environ", {lawapi.OC_ENV: ""}):
            self.assertEqual(co.main(["--archive", str(self.arc), "--exam", "bar15", "laws"]), 2)  # 열쇠가 없으면 망을 쓰기 전에 멈춘다
            self.assertEqual(co.main(["--archive", str(self.tmp / "none.db"), "--exam", "bar15", "plan"]), 2)


class FetchTest(Base):
    def plenary(self, sv, *extra, before=()):
        return self.go(sv, *before, "fetch", "--court", "cc", "--select", "plenary", *extra)

    def test_plenary_rule(self):
        """목요일과 헌가·헌나·헌다·헌라만 최신부터 고르고, 화·수·금의 지정재판부 결정은 부르지 않는다."""
        sv = MockLaw(detc=PLENARY + PANELS)
        self.listed(sv, "cc")
        self.assertEqual(self.plenary(sv)[0], 0)
        self.assertEqual([q["ID"] for k, q in sv.calls if k == "detc"], ["5", "1", "4", "3", "2", "7", "6"])
        self.assertEqual(self.q("SELECT count(*), count(in_reporter) FROM decisions WHERE panel='전원재판부'"), [(7, 0)])
        n = len(sv.calls)
        self.assertEqual((self.plenary(sv)[0], len(sv.calls)), (0, n))

    def test_since_and_max_calls_resume(self):
        rows = [cc(i, "2026-11-26") for i in range(100, 112)] + [cc(5, "2026-10-29")]
        sv = MockLaw(detc=rows)
        self.listed(sv, "cc")
        self.assertEqual([(c, o["calls"]) for c, o in (self.plenary(sv, "--since", "2026-11-01", before=("--max-calls", "5")) for _ in range(3))], [(3, 5), (3, 5), (0, 2)])
        got = collections.Counter(q["ID"] for k, q in sv.calls if k == "detc")
        self.assertEqual((len(got), max(got.values()), "5" in got, self.q("SELECT count(*) FROM decisions")), (12, 1, False, [(12,)]))

    def test_burst_is_not_absence(self):
        """404 가 몰리면 멈추고, 그 건들은 횟수를 되돌려 다음 실행이 다시 받는다. 흩어진 404 는 끝난 것으로 적는다."""
        rows = [cc(i, "2026-11-26") for i in range(100, 130)]
        self.listed(MockLaw(detc=rows), "cc")
        sv = MockLaw(detc=rows, fault=lambda k, q, n: http_error(404) if 110 <= int(q.get("ID", 0)) < 120 else None)
        code, out = self.plenary(sv)
        self.assertEqual((code, out["stopped"], self.q("SELECT count(*), max(tries), min(burst_404) FROM fetch_queue WHERE status='retry'")), (3, "not_found_burst", [(5, 0, 1)]))
        self.assertEqual((self.plenary(MockLaw(detc=rows))[0], self.q("SELECT count(*) FROM decisions")), (0, [(30,)]))
        self.arc = self.tmp / "one.db"
        self.listed(MockLaw(detc=rows), "cc")
        sv = MockLaw(detc=rows, fault=lambda k, q, n: http_error(404) if q.get("ID") == "105" else None)
        self.assertEqual((self.plenary(sv)[0], self.plenary(sv)[1]["calls"], self.plenary(sv, "--retry-404")[1]["calls"]), (0, 0, 1))

    def test_errors_stop_and_auth(self):
        rows = [cc(i, "2026-11-26") for i in range(100, 120)]
        self.listed(MockLaw(detc=rows), "cc")
        code, out = self.plenary(MockLaw(detc=rows, fault=lambda *a: http_error(429)))
        self.assertEqual((code, out["stopped"], out["calls"], out["counts"]["retry"]), (3, "errors", 5, 5))
        for bad in (http_error(403), "<x>사용자 정보 검증에 실패하였습니다</x>".encode()):
            code, out = self.plenary(MockLaw(detc=rows, fault=lambda *a, b=bad: b))
            self.assertEqual((code, out["calls"], out["stopped"][:4]), (1, 1, "auth"))
        code, out = self.plenary(MockLaw(detc=rows, fault=lambda k, q, n: http_error(429) if n == 1 else None))
        self.assertEqual((code, out["stopped"], out["counts"]["stored"]), (3, "errors", 19))  # 한 건이라도 남았으면 다 끝났다고 하지 않는다
        self.assertEqual(self.plenary(MockLaw(detc=rows))[0], 0)

    def test_atomic_item(self):
        """정규화 도중에 죽으면 원문·상태도 남지 않는다. 다음 실행이 처음부터 다시 받는다."""
        self.listed(MockLaw(detc=PLENARY[:1]), "cc")
        before = self.q("SELECT count(*) FROM raw_documents")
        with mock.patch.object(ar, "put_decision", side_effect=RuntimeError("x")), self.assertRaises(RuntimeError):
            self.plenary(MockLaw(detc=PLENARY[:1]))
        self.assertEqual((self.q("SELECT count(*) FROM raw_documents"), self.q("SELECT count(*) FROM fetch_queue")), (before, [(0,)]))
        self.assertEqual(self.plenary(MockLaw(detc=PLENARY[:1]))[1]["counts"]["stored"], 1)

    def test_unreadable_reply_is_kept_as_raw(self):
        sv = MockLaw(detc=[cc(1, "2026-11-26", body="", holding="")])
        self.listed(sv, "cc")
        self.plenary(sv)
        self.assertEqual((self.q("SELECT status, raw_sha256 IS NOT NULL FROM fetch_queue"), self.q("SELECT count(*) FROM decisions")), ([("rejected", 1)], [(0,)]))

    def test_rule_check_stops(self):
        sv = MockLaw(detc=[cc(i, "2026-11-26", panel="430202") for i in range(100, 145)])
        self.listed(sv, "cc")
        code, out = self.plenary(sv)
        self.assertEqual((code, out["stopped"], out["calls"]), (3, "plenary_rule_low", co.RULE_SAMPLE))
        self.assertEqual(self.plenary(sv, "--no-rule-check")[0], 0)

    def test_secret_never_stays(self):
        """목록의 인증 주소와 본문에 섞인 인증값이 원문·판결·대기열 어디에도 남지 않는다."""
        sv = MockLaw(detc=[cc(1, "2026-11-26", body=f"【주 문】<br/>각하한다.<br/>【이 유】<br/>{OC} 와 {'OC'}={OC}&x 글이다.")])
        self.listed(sv, "cc")
        code, out = self.plenary(sv)
        self.assertEqual((code, out["clean"], out["counts"]["stored"]), (0, True, 1))
        blobs = [ar.zlib.decompress(b) for (b,) in self.q("SELECT raw_zlib FROM raw_documents")]
        self.assertGreaterEqual(len(blobs), 2)
        for s in SECRETS:
            self.assertFalse([1 for b in blobs if s in b])
            self.assertNotIn(s, self.arc.read_bytes())
        self.assertFalse([1 for b in blobs if "상세링크".encode() in b])

    def test_leak_is_reported(self):
        """가리기가 듣지 않으면 끝의 검사가 잡고 종료 코드 1 이다."""
        sv = MockLaw(detc=[cc(1, "2026-11-26", body=f"【주 문】<br/>각하한다.<br/>【이 유】<br/>{OC} 글이다.")])
        self.listed(sv, "cc")
        with mock.patch.object(ar, "scrub", lambda raw, secrets=(): raw):
            code, out = self.plenary(sv)
        self.assertEqual((code, out["clean"], self.q("SELECT stopped_reason FROM fetch_runs ORDER BY run_id DESC LIMIT 1")), (1, False, [("leak",)]))

    def test_one_collector_at_a_time(self):
        ar.open_archive(self.arc).close()
        with co.locked(self.arc):
            self.assertEqual(self.go(MockLaw(), "plan")[0], 2)
        self.assertIn("다른 수집기", self.err)


class QueueTest(Base):
    def test_plan_and_fetch(self):
        """순서: 최근 → 미보유 전합 → (2회 이상 인용 ↔ 정해진 연도 역순). 가진 것은 넣지 않고, 두 번 짜도 같고, 번호 검색을 하지 않는다."""
        ar.open_archive(self.arc).close()
        with contextlib.closing(ar.open_archive(self.arc)) as db, db:
            for i, refs in enumerate(("대법원 2005. 1. 1. 선고 2004다7 판결, 대법원 2006. 1. 1. 선고 2005다8 전원합의체 판결", "대법원 2005. 1. 1. 선고 2004다7 판결"), 1):
                rec = {"court": ar.SC, "case_no": f"2020다{i}", "case_name": "모의", "decision_date": "2020-01-02", "decision_type": "판결", "panel": "소부", "is_en_banc": 0, "disposition": None, "issues": None,
                       "holdings": None, "referenced_articles": None, "referenced_cases": refs, "target_articles": None, "body": "【전문】\n글", "source_url": "x"}
                ar.put_decision(db, rec, raw_sha256=str(i), fetched_at="t", names=ar.LawNames(()), provenance="legacy_parsed")
        rows = [sc(31, "2026-03-01"), sc(32, "2026-05-01"), sc(41, "2019-05-01"), sc(42, "2010-05-01"), sc(43, "2009-05-01"), sc(51, "2005-01-01", "2004다7"), sc(52, "2006-01-01", "2005다8"), sc(61, "2020-01-02", "2020다1")]
        sv = MockLaw(prec=rows)
        self.go(sv, "catalog", "--court", "sc")
        n = len(sv.calls)
        self.assertEqual(self.go(None, "plan")[1]["plan"], {"inserted": 6, "sc_cited2": 1, "sc_en_banc": 1, "sc_recent": 2, "sc_year": 2})
        self.assertEqual(self.go(None, "plan")[1]["plan"]["inserted"], 0)
        self.assertEqual(self.go(sv, "--max-calls", "3", "fetch", "--court", "sc")[0], 3)
        self.assertEqual(self.go(sv, "fetch", "--court", "sc")[0], 0)
        self.assertEqual([(k, q["ID"]) for k, q in sv.calls[n:]], [("prec", x) for x in ("32", "31", "52", "51", "41", "42")])
        self.assertEqual(self.q("SELECT count(*) FROM decisions"), [(8,)])


LAWS = [law("검찰청법", "001", (10, "2020-02-04", "연혁", "일부개정", {"제1조": "목적", "제4조": "옛 글"}), (12, "2022-09-10", "연혁", "일부개정", {"제1조": "목적", "제4조": "고친 글"}), (13, "2026-10-02", "연혁", "타법폐지", {"제1조": "목적"})),
        law("공소청법", "002", (21, "2026-10-02", "현행", "제정", {"제1조": "공소청"})),
        law("건축법", "003", (31, "2025-06-01", "연혁", "일부개정", {"제11조": "하나", "제12조": "그대로"}), (32, "2026-03-01", "연혁", "일부개정", {"제11조": "둘", "제12조": "그대로"}),
            (33, "2026-08-01", "현행", "일부개정", {"제11조": "셋", "제12조": "그대로"}), (34, "2027-06-01", "시행예정", "일부개정", {"제11조": "넷", "제12조": "그대로"})),
        law("건축법 시행령", "004", (41, "2026-08-01", "현행", "일부개정", {"제1조": "다른 법"}), kind="대통령령")]


class StatuteTest(Base):
    def asof(self, name, art, day):
        with contextlib.closing(ar.ro(self.arc)) as db:
            got = ar.asof_statute(db, name, art, day)
            return got and (got[0].split(") ")[-1], *got[1:])

    def test_versions_by_day(self):
        """날마다 시행 중이던 글 하나. 받지 않은 판의 구간은 비우고(그 앞뒤가 같은 조는 잇는다), 폐지일·시행 예정일부터는 말하지 않는다."""
        sv = MockLaw(laws=LAWS)
        names = ("laws", "--laws", "검찰청법", "공소청법", "건축법", "--as-of", "2026-01-06", "2027-01-12")
        code, out = self.go(sv, *names)
        self.assertEqual((code, {k: v["status"] for k, v in out["laws"].items()}), (0, {"공소청법": "stored", "건축법": "stored", "검찰청법": "stored"}))
        self.assertEqual({(q["target"], q["MST"], q["efYd"]) for k, q in sv.calls if k == "law"}, {("eflaw", "12", "20220910"), ("eflaw", "21", "20261002"), ("eflaw", "31", "20250601"), ("eflaw", "33", "20260801")})
        self.assertEqual(self.asof("검찰청법", "제4조", "2026-01-06"), ("고친 글", "2022-09-10", "2026-10-02"))
        self.assertEqual((self.asof("검찰청법", "제4조", "2026-10-02"), self.asof("검찰청법", "제4조", "2020-06-01")), (None, None))
        self.assertEqual(self.q("SELECT repealed_on FROM statutes WHERE law_id='001'"), [("2026-10-02",)])
        self.assertEqual((self.asof("공소청법", "제1조", "2026-10-01"), self.asof("공소청법", "제1조", "2027-01-12")[0]), (None, "공소청"))
        self.assertEqual(self.asof("건축법", "제11조", "2026-01-06"), ("하나", "2025-06-01", "2026-03-01"))
        self.assertIsNone(self.asof("건축법", "제11조", "2026-04-01"))  # 32번 판을 받지 않았다. 모르는 것을 메우지 않는다
        self.assertEqual(self.asof("건축법", "제11조", "2027-01-12"), ("셋", "2026-08-01", "2027-06-01"))
        self.assertEqual(self.asof("건축법", "제12조", "2026-04-01")[0], "그대로")
        n = len(sv.calls)
        self.assertEqual((self.go(sv, *names)[0], len(sv.calls)), (0, n))
        self.go(sv, "laws", "--laws", "건축법", "--as-of", "2026-04-01")  # 사이의 판은 본문 1콜로 채운다
        self.assertEqual((len(sv.calls), self.asof("건축법", "제11조", "2026-04-01")), (n + 1, ("둘", "2026-03-01", "2026-08-01")))

    def test_wrong_or_missing_law_is_not_stored(self):
        sv = MockLaw(laws=LAWS)
        code, out = self.go(sv, "laws", "--laws", "없는법", "건축법 시행령")
        self.assertEqual((code, out["laws"]["없는법"]["status"], out["laws"]["건축법 시행령"]["status"]), (0, "not_found", "stored"))
        real = sv._law
        sv._law = lambda q: real({**q, "MST": "21", "efYd": "20261002"})  # 엉뚱한 법이 온다
        out = self.go(sv, "laws", "--laws", "건축법")[1]
        self.assertEqual((out["laws"]["건축법"]["status"], self.q("SELECT count(*) FROM statute_versions JOIN statutes USING(statute_id) WHERE name='건축법'")), ("partial", [(0,)]))
        sv._law = lambda q: "<Law>일치하는 법령이 없습니다.</Law>"
        self.assertIn("본문이 없다고 답함", self.go(sv, "laws", "--laws", "공소청법")[1]["laws"]["공소청법"]["missing"][0])

    def test_long_law_list_is_not_cut_silently(self):
        """판이 1,000개를 넘으면 열 쪽에서 멈추고, 모자란 수를 보고에 적는다. 딱 맞으면 적지 않는다."""
        for n, short in ((1001, ["법령 목록 '판많은법': 1000/1001"]), (1000, [])):
            many = law("판많은법", "009", *((1000 + i, f"{1000 + i}-01-01", "연혁" if i < n - 1 else "현행", "일부개정", {"제1조": "글"}) for i in range(n)))
            sv = MockLaw(laws=[many])
            out = self.go(sv, "laws", "--laws", "판많은법", "--as-of", "2026-01-06", "--refresh")[1]
            self.assertEqual((sv.count("law-list"), out["list_shorter_than_total"], out["counts"].get("law_lists_short", 0)), (10, short, len(short)))

    def test_error_is_not_done(self):
        """한 법이라도 오류로 남으면 다 끝났다고 적지 않는다."""
        sv = MockLaw(laws=LAWS, fault=lambda k, q, n: http_error(400) if n == 1 else None)
        code, out = self.go(sv, "laws", "--laws", "건축법", "공소청법")
        self.assertEqual((code, out["stopped"], out["laws"]["건축법"]["status"], out["laws"]["공소청법"]["status"]), (3, "errors", "error", "stored"))

    def test_policy_groups_and_days(self):
        """시점은 회차의 법령 기준일을 넘지 않는다. 기본 묶음에 기본 6법이 있다."""
        b15, b16 = pf.load_exam("bar15"), pf.load_exam("bar16")
        self.assertEqual({tuple(d) for _, d in co.law_specs(["core", "urgent", "p1_civil"], b15)}, {("2026-01-06",)})
        self.assertEqual({tuple(d) for _, d in co.law_specs(["urgent"], b16)}, {("2026-01-06", "2027-01-12")})
        core = {s["name"] for s, _ in co.law_specs(["core"], b16)}
        self.assertLessEqual({"대한민국헌법", "민법", "상법", "민사소송법", "형법", "형사소송법", "행정소송법"}, core)
        every = [s["name"] for g in co.policy()["statutes"]["groups"].values() for s in g]
        self.assertEqual(len(every), len(set(every)))
        self.assertRaises(ValueError, co.law_specs, ["none"], b16)


class SocketTest(Base):
    def test_over_real_http(self):
        """진짜 HTTP 로 목록 → 대기열 → 본문."""
        with ml.serve({}, MockLaw(prec=[sc(1, "2026-01-02"), sc(2, "2026-02-02")])) as (base, seen):
            to = ml.through(base, lawapi.BASE)
            self.assertEqual([self.go(to, *x)[0] for x in (("catalog", "--court", "sc", "--year-from", "2026"), ("plan",), ("fetch", "--court", "sc"))], [0, 0, 0])
        self.assertEqual((self.q("SELECT case_no FROM decisions ORDER BY 1"), len(seen)), ([("2026다1",), ("2026다2",)], 3))


class MutationTest(unittest.TestCase):
    def test_each_guard_is_load_bearing(self):
        src = mu.source
        mu.check(self, __name__, [
            ("상한 당일을 받는다", lambda: src(co, "collectable", "in_time(day, cutoff)", "day <= cutoff"), ["CutoffTest.test_half_open_cutoff", "CutoffTest.test_boundary_days"]),
            ("본문의 날짜를 다시 보지 않는다", lambda: src(co.Run, "fetch_one", "if rec and not collectable(rec[\"decision_date\"], self.cutoff):", "if False:"), ["CutoffTest.test_half_open_cutoff"]),
            ("404 가 몰려도 간다", lambda: mock.patch.object(co.Run, "burst", lambda *a: None), ["FetchTest.test_burst_is_not_absence"]),
            ("막힌 404 를 횟수에 넣는다", lambda: src(co.Run, "burst", "tries=?, burst_404", "tries=?+1, burst_404"), ["FetchTest.test_burst_is_not_absence"]),
            ("호출 예산을 세지 않는다", lambda: mock.patch.object(co.XmlClient, "_before_call", lambda self: None), ["CatalogTest.test_max_calls_and_resume", "CatalogTest.test_day_budget_counts_every_run"]),
            ("오늘의 다른 실행을 세지 않는다", lambda: src(co.Run, "__init__", "day_budget - used", "day_budget"), ["CatalogTest.test_day_budget_counts_every_run"]),
            ("인증값을 가리지 않는다", lambda: mock.patch.object(ar, "scrub", lambda raw, secrets=(): raw), ["FetchTest.test_secret_never_stays"]),
            ("남은 인증값을 보고하지 않는다", lambda: mock.patch.object(co.Run, "leaks", lambda self: []), ["FetchTest.test_leak_is_reported"]),
            ("원문을 따로 커밋한다", lambda: src(co.Run, "store", "return ar.store_raw(", "r = ar.store_raw(", "run_id=self.run_id)[0]", "run_id=self.run_id)[0]\n    self.db.commit()\n    return r"), ["FetchTest.test_atomic_item"]),
            ("오류가 남아도 끝났다고 한다", lambda: src(co, "collect", 'stopped = "errors" if run.n["errors"] else None', "stopped = None"), ["StatuteTest.test_error_is_not_done", "FetchTest.test_errors_stop_and_auth"]),
            ("다른 법의 글을 받는다", lambda: src(co.Run, "_law_body", 'if doc["law_id"] not in (None, law_id) or not any(same_name(doc["name"], x) for x in (r["name"], spec["name"])):', "if False:"), ["StatuteTest.test_wrong_or_missing_law_is_not_stored"]),
            ("나눠 받은 404 를 오류로 센다", lambda: src(co.Run, "list_slice", "if deep and self._halves(", 'if deep and not self.failed(e, "") and self._halves('), ["CatalogTest.test_deep_404_splits_and_throttle_stops"]),
            ("깊은 404 두 번이면 막힌 것으로 본다", lambda: src(co.Run, "list_slice", "page > 1 and a < b", "page > 1 and a < b and not self.lists_404"), ["CatalogTest.test_resumed_half_may_split_again"]),
            ("잘린 법령 목록을 적지 않는다", lambda: src(co.Run, "law_list", "len(out) < int(total)", "False"), ["StatuteTest.test_long_law_list_is_not_cut_silently"]),
            ("잠그지 않는다", lambda: mock.patch.object(co, "locked", lambda p: contextlib.nullcontext()), ["FetchTest.test_one_collector_at_a_time"]),
        ])


if __name__ == "__main__":
    unittest.main()
