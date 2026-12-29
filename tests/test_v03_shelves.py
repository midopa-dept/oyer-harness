"""두 선반 색인(option_c)과 두 단 검색의 시험. 합성 아카이브와 해시 부호기만 쓴다."""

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

import v03_fixture as fx  # noqa: E402
import v03_mutate as mu  # noqa: E402
from test_v03_search import HashEncoder  # noqa: E402

from oyer_harness import indexer as bi  # noqa: E402
from oyer_harness import search as se  # noqa: E402
from oyer_harness import vectors as vec  # noqa: E402

quiet = lambda s: None  # noqa: E731
SECOND = {f"{2005 + i}다9300{i}" for i in range(5)}


class ShelfBase(unittest.TestCase):
    """시험마다 새로 짓는다(변이가 빌드에 먹히게)."""

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = pathlib.Path(t.name)
        self.arc = fx.archive_at(self.d / "a.db")

    def build(self, name="i.db", **kw):
        return bi.build(self.arc, self.d / name, **{"cutoff": fx.CUTOFF, "law_as_of": fx.AS_OF, "use_kiwi": False, "workers": 1, "embed": fx.SPEC, "log": quiet} | kw)

    def q(self, sql, *a, db="i.db"):
        con = sqlite3.connect(self.d / db)
        try:
            return con.execute(sql, a).fetchall()
        finally:
            con.close()

    def engine(self, dense=True, **kw):
        if not (self.d / "i.db").exists():
            self.build()
        if dense:
            vec.build_vectors(self.d / "i.db", self.d / "v", HashEncoder(), log=quiet)
            kw |= {"encoder": HashEncoder(), "vector_dir": self.d / "v"}
        e = se.SearchEngineV2(self.d / "i.db", archive_db=self.arc, **kw)
        self.addCleanup(e.close)
        return e


class CurationTest(ShelfBase):
    def test_shelves(self):
        """판결요지만 있는 대법원 판결은 빠지고, 판시사항과 요지가 다 있으면 둘째 선반이다. 게재를 확인하면 본선반이다."""
        r = self.build()
        shelf = dict(self.q("SELECT case_no, shelf FROM precedents"))
        self.assertTrue({"2006다93010", "2022다93011"}.isdisjoint(shelf))  # 요지만 있다(최근 것도)
        self.assertEqual({c for c in SECOND if shelf.get(c) == 2}, SECOND)
        for c in ("2007다93012", "2003다91009", "2011다90002", "2021다90003", "2015헌바9001"):  # 공보(판시사항만), 공보, 전합, 최근, 헌재
            self.assertEqual(shelf[c], 1, c)
        self.assertEqual(r["shelves"], {"1": sum(v == 1 for v in shelf.values()), "2": sum(v == 2 for v in shelf.values())})
        self.assertEqual({x for x, in self.q("SELECT case_no FROM known_absent WHERE in_archive=1")} & {"2006다93010", "2022다93011"}, {"2006다93010", "2022다93011"})  # 번호로는 읽을 수 있다

    def test_second_shelf_holds_only_the_summary(self):
        self.build()
        self.assertEqual({k for k, in self.q("SELECT DISTINCT kind FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE shelf=2")}, {"issue", "holding"})
        self.assertEqual({k for k, in self.q("SELECT DISTINCT kind FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE shelf=1")}, {"issue", "holding", "reasoning"})
        self.assertEqual(self.q("SELECT count(*) FROM statute_precedent_map m JOIN precedents p ON p.id=m.prec_id WHERE shelf=2"), [(0,)])
        self.assertEqual(self.q("SELECT count(*) FROM proxy_holdings m JOIN precedents p ON p.id=m.src WHERE shelf=2"), [(0,)])
        body, = self.q("SELECT body FROM precedents WHERE case_no='2005다93000'")[0]
        self.assertIn("둘째 선반의 이유 0", body)  # 본문은 있으므로 원문 읽기와 인용 검사는 된다

    def test_one_range_per_shelf(self):
        self.build()
        edge = int(dict(self.q("SELECT key, value FROM meta"))["shelf2_first_chunk"])
        self.assertEqual(self.q("SELECT max(c.id) FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE shelf=1"), [(edge - 1,)])
        self.assertEqual(self.q("SELECT min(c.id) FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE shelf=2"), [(edge,)])
        self.assertEqual(self.q("SELECT max(id) FROM precedents WHERE shelf=1")[0][0] + 1, self.q("SELECT min(id) FROM precedents WHERE shelf=2")[0][0])
        self.assertEqual(dict(self.q("SELECT key, value FROM meta"))["builder_version"], "v0.3c-1")

    def test_time_limit(self):
        self.build()
        days = dict(self.q("SELECT case_no, decided_on FROM precedents"))
        self.assertEqual(days["2025다90006"], "2025-12-31")
        self.assertNotIn("2026다90005", days)
        body, = self.q("SELECT body FROM statutes WHERE statute_key='상법 제901조'")[0]
        self.assertNotIn("2024헌바77", body)  # 상한 뒤 결정의 부기는 지운다
        self.assertIn("2020헌바1", self.q("SELECT body FROM statutes WHERE statute_key='민사소송법 제216조'")[0][0])
        self.build("n.db", cutoff="2027-01-01", law_as_of="2027-01-12")
        self.assertIn("2026다90005", {c for c, in self.q("SELECT case_no FROM precedents", db="n.db")})

    def test_same_file_with_any_hash_seed(self):
        code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from oyer_harness import indexer as bi; "
                "print(bi.build(sys.argv[2], sys.argv[3], cutoff=sys.argv[4], law_as_of=sys.argv[5], use_kiwi=sys.argv[7]=='1', workers=1, embed=json.loads(sys.argv[6]), log=lambda *a: None)['sha256'])")
        for kiwi in "01":
            got = []
            for seed in ("1", "20261223"):
                r = subprocess.run([sys.executable, "-B", "-c", code, str(HERE.parent / "src"), str(self.arc), str(self.d / f"s{seed}.db"), fx.CUTOFF, fx.AS_OF, json.dumps(fx.SPEC), kiwi],
                                   capture_output=True, text=True, timeout=120, cwd=self.d, env={**os.environ, "PYTHONHASHSEED": seed})
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
                got.append(r.stdout.strip().splitlines()[-1])
            self.assertEqual(*got)

    def test_final_check_refuses_mixed_shelves(self):
        real = bi.curate
        with mock.patch.object(bi, "curate", lambda *a: (lambda c, w, d: (c[::-1], w, d))(*real(*a))), self.assertRaises(RuntimeError):
            self.build()
        self.assertFalse((self.d / "i.db").exists())


class TwoTierTest(ShelfBase):
    def test_second_shelf_never_takes_an_excerpt_seat(self):
        """가장 잘 맞는 판결이 둘째 선반이어도 발췌 자리에는 오르지 않고 제목 줄에 최대 셋이다. 사건번호를 적어도 같다."""
        for e in (self.engine(), self.engine(dense=False)):
            top = 0
            for q in (*fx.QUERIES, "물레방아 바퀴 도색의 비용", "2005다93000 물레방아 바퀴"):
                for how in se.EXCERPTS:
                    r = e.search_precedents(q, budget=9000, excerpt=how)
                    shelf = {x["case_no"]: self.shelf(x["case_no"]) for x in r["results"]}
                    self.assertEqual(set(shelf.values()) - {1}, set(), (q, shelf))
                    n = sum(h["shelf"] == 2 for h in r["headlines"])
                    self.assertLessEqual(n, 3)
                    top = max(top, n)
                    self.assertLessEqual(len(r["headlines"]) - n, 7)
            self.assertEqual(top, 3)
            r = e.search_precedents("2005다93000 물레방아 바퀴", budget=3000)
            self.assertEqual(next(h for h in r["headlines"] if h["shelf"] == 2)["case_no"], "2005다93000")
            self.assertIn("게재 미확인", r["text"])

    def shelf(self, no):
        return self.q("SELECT shelf FROM precedents WHERE case_no=?", no)[0][0]

    def test_turning_the_second_shelf_off(self):
        e = self.engine(shelf2_tail=0)
        r = e.search_precedents("물레방아 바퀴 교체 비용", budget=9000)
        self.assertEqual([h["shelf"] for h in r["headlines"]], [1] * 10)
        on = self.engine().search_precedents("물레방아 바퀴 교체 비용", budget=9000)
        self.assertEqual([x["case_no"] for x in r["results"]], [x["case_no"] for x in on["results"]])
        self.assertEqual([h["case_no"] for h in on["headlines"] if h["shelf"] == 1], [h["case_no"] for h in r["headlines"]][:7])
        self.assertEqual(sum(h["shelf"] == 2 for h in self.engine(shelf2_vector_mode="binary").search_precedents("물레방아 바퀴 교체 비용", budget=9000)["headlines"]), 3)

    def test_never_over_budget(self):
        e = self.engine()
        for budget in (120, 600, 1500, 2250, 9000):
            for how in se.EXCERPTS:
                for q in (*fx.QUERIES, "염전 연날리기 썰매 보리밭 물레방아 방앗간 나룻배의 수선 비용과 차임 감액 및 무단 전대의 효력에 관한 판례"):
                    r = e.search_precedents(q, budget=budget, excerpt=how)
                    self.assertLessEqual(len(r["text"]), budget, (budget, how, q))
                    self.assertTrue(all(x["excerpts"] and all(p["text"] for p in x["excerpts"]) for x in r["results"]))
                    self.assertTrue(all(len(h["line"]) <= se.LINE_MAX for h in r["headlines"]))
                    self.assertLessEqual(sum(len(h["line"]) + 1 for h in r["headlines"]), min(900, 0.4 * budget))
                    if budget >= 2250 and q != "2011다90002":
                        self.assertEqual(len(r["results"]), 5, (budget, how, q))
                    for x in r["results"]:
                        self.assertIn(x["text"], r["text"])

    def test_excerpts_are_verbatim(self):
        e = self.engine()
        for how in se.EXCERPTS:
            r = e.search_precedents("염전 수문의 고장을 알고도 고치지 아니한 임대인에 대한 차임 감액", budget=1200, excerpt=how)
            self.assertIn("2023다94001", [x["case_no"] for x in r["results"]])
            for x in r["results"]:
                body, = self.q("SELECT body FROM precedents WHERE case_no=?", x["case_no"])[0]
                for p in x["excerpts"]:
                    self.assertEqual(p["text"], body[p["start"]:p["stop"]])
                    self.assertIn(p["text"], x["text"])

    def test_modes(self):
        e = self.engine()
        kinds = lambda how: [[p["kind"] for p in x["excerpts"]] for x in e.search_precedents("염전 임차인의 지붕 보수 의무", budget=6000, excerpt=how)["results"]]  # noqa: E731
        self.assertTrue(all(k in (["holding", "reasoning"], ["issue", "reasoning"]) for k in kinds("balanced")))
        self.assertTrue(all(k in (["holding"], ["issue"], ["reasoning"]) for k in kinds("holdings_even")))
        self.assertIn(["holding"], kinds("holdings_even"))
        self.assertTrue(all(len(k) == 1 for k in kinds("best_chunk_even")))
        with self.assertRaises(ValueError):
            e.search_precedents("염전", budget=900, excerpt="없는방식")

    def test_shown_chunks_are_not_repeated(self):
        """이미 보인 청크만 남은 판결은 제목 줄로 내려가고 다음 순위가 올라온다. 같은 판결의 다른 청크는 다시 발췌한다."""
        e = self.engine(dense=False)
        q = "염전 임차인의 지붕 보수 의무"
        a = e.search_precedents(q, budget=6000)
        ids = lambda r: {p["chunk"] for x in r["results"] for p in x["excerpts"]}  # noqa: E731
        b = e.search_precedents(q, budget=6000, shown=ids(a))
        self.assertTrue(ids(b))
        self.assertTrue(ids(a).isdisjoint(ids(b)))
        first = a["results"][0]["case_no"]
        self.assertEqual(first, "2023다94001")
        self.assertNotIn(first, [x["case_no"] for x in b["results"]])
        self.assertEqual(b["headlines"][0]["case_no"], first)
        c = e.search_precedents("염전 소금 수확량을 속인 임차인에 대한 해지", budget=6000, shown=ids(a))
        x = next(x for x in c["results"] if x["case_no"] == first)
        self.assertTrue({p["chunk"] for p in x["excerpts"]}.isdisjoint(ids(a)))
        self.assertIn("[3]", x["text"])

    def test_nothing_left_to_excerpt(self):
        """발췌할 판결이 하나도 없어도 세 방식이 모두 빈 결과를 돌려준다: 모두 이미 보였거나, 맞는 판결이 없다."""
        for e in (self.engine(), self.engine(dense=False)):
            every = frozenset(range(1, e.n_docs + 1))
            for how in se.EXCERPTS:
                for q, shown, limit in (("염전 임차인의 지붕 보수 의무", every, 5), ("염전 임차인의 지붕 보수 의무", every, 1), ("쀍쀍쀍", every, 5)):
                    with self.subTest(how=how, q=q):
                        r = e.search_precedents(q, budget=2250, excerpt=how, shown=shown, limit=limit)
                        self.assertEqual(r["results"], [])
                        self.assertTrue(0 < len(r["text"]) <= 2250)

    def test_issue_line_matches_the_excerpt(self):
        """쟁점 줄은 발췌한 요지와 같은 번호의 물음이다. 다른 항목의 극성을 붙이면 판시를 거꾸로 읽게 된다."""
        r = self.engine(dense=False).search_precedents("염전 수문 고장 차임 감액", budget=6000)
        x = r["results"][0]
        self.assertRegex(x["text"], r"쟁점: 염전 수문 고장과 차임 감액 청구\(적극\)\n\[판결요지 2/3\] \[2\]")

    def test_adaptive_rank_of_the_main_shelf_ignores_the_second(self):
        """둘째 선반은 본선반의 후보 자리(청크 200·판결 100·벡터 400)를 차지하지 않는다."""
        e = self.engine()
        with mock.patch.object(se, "CHUNK_POOL", 6), mock.patch.object(se, "DENSE_K", 6):
            got = [e.rows[x["prec_id"]]["shelf"] for x in e.rank("물레방아 바퀴 도색의 비용")]
            self.assertTrue(got and set(got) == {1})
            self.assertEqual({e.rows[x["prec_id"]]["shelf"] for x in e.rank("물레방아 바퀴 도색의 비용", shelf=2)}, {2})

    def test_wrong_vectors_are_refused(self):
        self.engine()
        for name, bad in (("revision", "f" * 40), ("name", "mock/other"), ("pooling", "last")):
            enc = HashEncoder()
            setattr(enc, name, bad)
            with self.subTest(name), self.assertRaises(vec.IndexMismatch):
                se.SearchEngineV2(self.d / "i.db", encoder=enc, vector_dir=self.d / "v")

    def test_statute_search(self):
        e = self.engine(dense=False)
        self.assertEqual(e.statute_search("물레방아 수로 정비")[0]["statute_key"], "민법 제455조")
        self.assertEqual(e.statute_search("제343조가 정한 준용", law="민법")[0]["statute_key"], "민법 제343조")
        self.assertEqual(e.statute_search("민법 제321조에 대하여")[0]["statute_key"], "민법 제321조")
        self.assertEqual({r["statute_key"].split()[0] for r in e.statute_search("짐의 멸실과 유치권", law="상법")}, {"상법"})
        self.assertNotIn("민법 제458조", [r["statute_key"] for r in e.statute_search("앞으로 시행될 문언", limit=20)])

    def test_no_case_numbers_in_code(self):
        from oyer_harness.common import find_cases
        code = re.sub(r'"""[\s\S]*?"""|#.*', "", pathlib.Path(se.__file__).read_text(encoding="utf-8"))
        self.assertEqual(find_cases(code), [])


E = se.SearchEngineV2
MUTANTS = [
    ("요지만 있는 판결을 실음", lambda: mu.source(bi, "keep", 'if d["has_holdings"] and d["has_issues"]:', 'if d["has_holdings"]:'), ["CurationTest.test_shelves"]),
    ("옛 편집 요지를 본선반에", lambda: mu.source(bi, "keep", '("편집 요지", 2)', '("편집 요지", 1)'), ["CurationTest.test_shelves", "TwoTierTest.test_second_shelf_never_takes_an_excerpt_seat"]),
    ("게재를 확인하지 않음", lambda: mu.source(bi, "keep", 'if d["gazette"] and', "if False and"), ["CurationTest.test_shelves"]),
    ("둘째 선반의 이유 청크", lambda: mu.both(mu.source(bi, "build", 'if KIND[c.kind] != "reasoning"', "if True"), mock.patch.object(bi, "check", lambda *a: None)), ["CurationTest.test_second_shelf_holds_only_the_summary"]),
    ("선반 순서", lambda: mu.both(mu.source(bi, "curate", '(d["shelf"], d["day"]', '(d["day"]'), mock.patch.object(bi, "check", lambda *a: None)), ["CurationTest.test_one_range_per_shelf"]),
    ("선반 검사", lambda: mock.patch.object(bi, "check", lambda *a: None), ["CurationTest.test_final_check_refuses_mixed_shelves"]),
    ("상한 당일을 넣음", lambda: mu.both(mock.patch.object(bi, "in_time", lambda day, cutoff: day <= cutoff), mock.patch.object(bi, "check", lambda *a: None)), ["CurationTest.test_time_limit"]),
    ("발췌 순위를 두 선반에서", lambda: mu.both(mu.source(E, "lexical_rank", "(1, self.edge - 1)", "(1, 1 << 60)", "(1, self.issue_edge - 1)", "(1, 1 << 60)"), mock.patch.object(E, "_ok", lambda self, *a: None)),
     ["TwoTierTest.test_second_shelf_never_takes_an_excerpt_seat", "TwoTierTest.test_adaptive_rank_of_the_main_shelf_ignores_the_second"]),
    ("적힌 번호는 선반을 안 가림", lambda: mu.source(E, "rank", 'self.rows[r[0]]["shelf"] == shelf', "True"), ["TwoTierTest.test_second_shelf_never_takes_an_excerpt_seat"]),
    ("이미 보인 청크", lambda: mu.source(E, "search_precedents", "if i not in shown", "if True"), ["TwoTierTest.test_shown_chunks_are_not_repeated"]),
    ("보인 청크 대신 보인 판결", lambda: mu.source(E, "search_precedents", "if i not in shown", "if self.owner[i - 1] not in {self.owner[j - 1] for j in shown}"), ["TwoTierTest.test_shown_chunks_are_not_repeated"]),
    ("예산", lambda: mu.source(E, "search_precedents", "[int(room * x) for x in w]", "[2 * room for x in w]", "len(text) > budget", "False"), ["TwoTierTest.test_never_over_budget"]),
    ("발췌할 판결이 없을 때의 몫", lambda: mu.source(E, "search_precedents", "([1 / n] * n if n else [])", "[1 / n] * n"), ["TwoTierTest.test_nothing_left_to_excerpt"]),
    ("쟁점 번호", lambda: mu.source(E, "issue_of", 'int(no[1])', '1'), ["TwoTierTest.test_issue_line_matches_the_excerpt"]),
]


class MutationTest(unittest.TestCase):
    def test_each_guard_is_load_bearing(self):
        mu.check(self, __name__, MUTANTS)


if __name__ == "__main__":
    unittest.main()
