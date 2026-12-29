"""본문이 보인 범위와 선반 사이의 격리. 아카이브부터 벡터까지 합성 자료만 쓴다."""

import contextlib
import io
import shutil
import sqlite3
import unittest
from unittest import mock

import v03_fixture as fx
import v03_mutate as mu
from test_v03_harness import V3Base
from test_v03_library import RunBase

from oyer_harness import cli, common, indexer as bi, library as lb, search
from oyer_harness import harness_v03 as h

QUERY = "물레방아 바퀴 교체"


class PreviewTest(V3Base):
    def test_marked(self):
        lib = self.lib(retrieval="lexical")
        box = self.box(lib)
        result = lib.search("염전 임차인 수문 지붕", budget=700)
        box.take(result)
        self.assertLessEqual(len(result["text"]), 700)
        self.assertIn("(앞 줄임)… ", result["text"])
        self.assertIn(" …(잘림)", result["text"])
        full, part = result["results"][0]["excerpts"]
        self.assertTrue(full["full"])
        self.assertFalse(part["full"])
        self.assertEqual(box.chunks, {full["chunk"]})
        self.assertTrue(part["text"].endswith("."))
        self.assertIn(part["chunk"], [e["chunk"] for x in lib.search("염전 임차인 수문 지붕", budget=6000, shown=box.chunks)["results"] for e in x["excerpts"]])

    def test_preview(self):
        lib = self.lib(retrieval="lexical", shelf2_preview=True)
        before = lib.search(QUERY, budget=2400)
        self.assertEqual(len(before["results"]), 5)
        self.assertNotIn("[게재 미확인]", before["text"])
        box = self.box(lib)
        text = self.one(box, "precedent_search", query=QUERY, room=2400)
        self.assertTrue(text.startswith("\n".join(x["text"] for x in before["results"][:4])))
        self.assertLessEqual(len(text), 2400)
        self.assertIn("[게재 미확인]", text)
        top = next(x for x in before["headlines"] if x["shelf"] == 2)
        self.assertIn("[5] " + top["source_key"], text)
        self.assertIn(top["source_key"], box.seen)
        self.assertNotIn(before["results"][4]["source_key"], box.seen)
        self.assertNotIn("[게재 미확인]", lib.search(QUERY, tool=True, budget=2400, shown=box.chunks, ranges=box.ranges)["text"])
        self.assertNotIn("[게재 미확인]", lib.search(QUERY, tool=True, budget=45)["text"])
        self.assertIn("[게재 미확인]", lib.search("누에고치", budget=2000, tool=True)["text"])

    def test_coverage(self):
        lib = self.lib(retrieval="lexical", shelf2_preview=True)
        for second, fifth, want in ((0.55, 0.55, True), (0.54, 0.20, False), (0.55, 0.56, False)):
            def cover(p, q):
                return second if lib.engine.rows[p]["shelf"] == 2 else fifth
            with mock.patch.object(lib.engine, "query_cover", cover):
                got = lib.search(QUERY, budget=2400, tool=True)
                self.assertEqual("[게재 미확인]" in got["text"], want)
                if want:
                    e, = got["results"][4]["excerpts"]
                    self.assertTrue(e["is_law"] and e["text"].endswith("."))
                    self.assertLessEqual(len(e["text"]), 220)

    def test_unseen_majority_only(self):
        lib = self.lib(retrieval="lexical", shelf2_preview=True)
        pid = lib.engine.rank(QUERY, mode="lexical", shelf=2)[0]["prec_id"]
        i, a, b = lib.db.execute("SELECT id,start,stop FROM chunks WHERE kind='holding' AND prec_id=?", (pid,)).fetchone()
        for kw in ({"shown": {i}}, {"ranges": {(i, a, b)}}):
            self.assertNotIn("[게재 미확인]", lib.search(QUERY, budget=2400, tool=True, **kw)["text"])
        path = self.d / "other.db"
        shutil.copyfile(self.k.index, path)
        with contextlib.closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE chunks SET is_law=0,opinion_type='반대의견' WHERE id=?", (i,))
        self.k.index = path
        other = self.lib(retrieval="lexical", shelf2_preview=True)
        self.assertNotIn("[게재 미확인]", other.search(QUERY, budget=2400, tool=True)["text"])


class ShelfTest(V3Base):
    def build(self):
        side = self.d / "third.db"
        bi.build_shelf3(self.k.archive, self.k.exam.cutoff, side)
        return side

    def test_isolation(self):
        before = common.sha256_file(self.k.index)
        old = self.lib()
        side = self.build()
        self.assertEqual(before, common.sha256_file(self.k.index))
        with self.assertRaises(bi.BuildError):
            bi.build_shelf3(self.k.archive, self.k.exam.cutoff, self.k.index)
        new = self.lib(shelf3_index=side)
        for q in (QUERY, "손해배상 임차인 멸실", "수선비용 물레방아 소음"):
            a, b = old.engine, new.engine
            self.assertEqual(a.n_docs, b.n_docs)
            self.assertEqual(a.query_terms(q), b.query_terms(q))
            for term in a.tok(q):
                self.assertEqual(a.df(term), b.df(term))
            for method in ("lexical_rank", "dense_rank", "rank"):
                lhs = getattr(a, method)(q)[:5]
                self.assertEqual(len(lhs), 5)
                self.assertEqual(lhs, getattr(b, method)(q)[:5])
            self.assertEqual(old.search(q, budget=2500), new.search(q, budget=2500))
            got = new.search(q, budget=2500, tool=True)
            self.assertEqual(old.search(q, budget=2500)["results"], [x for x in got["results"] if x.get("shelf") != 3])

    def test_tool_only(self):
        lib = self.lib(shelf3_index=self.build(), archive=None, base=None, retrieval="lexical", shelf2_preview=True)
        plain = self.lib(archive=None, base=None, retrieval="lexical")
        plan = {"units": {"1": QUERY, "2": "소음"}, "cases": [], "refs": [], "combo": {}}
        with mock.patch.object(lb.Library, "_extra", side_effect=AssertionError):
            self.assertEqual(h.recall_v03({}, plan, self.box(lib)), h.recall_v03({}, plan, self.box(plain)))
            self.assertEqual(lib.search("소음", budget=900), plain.search("소음", budget=900))
        box = self.box(lib)
        text = self.one(box, "precedent_search", query="소음")
        self.assertEqual(text.count("[본문 색인]"), 1)
        key, = box.seen
        self.assertIn(key, text)
        self.assertTrue(all(i < 0 for i in box.chunks))
        self.assertIn(text.splitlines()[-1], box.source(key)[1])
        self.assertIsNone(self.box(lib).source(key))
        self.assertIn(key, self.one(box, "read_source", source_key=key))

    def test_weak_only(self):
        lib = self.lib(shelf3_index=self.build(), retrieval="lexical")
        for cover, want in ((0.45, False), (0.449, True)):
            with mock.patch.object(lib.engine, "query_cover", return_value=cover), mock.patch.object(lib, "_extra", wraps=lib._extra) as extra:
                got = lib.search("물레방아 소음", budget=2500, tool=True)
                self.assertEqual(extra.call_args.kwargs["strict_cover"], not want)
                self.assertEqual(got["text"].count("[본문 색인]"), int(want))
                self.assertLessEqual(len(got["text"]), 2500)
        self.assertNotIn("[본문 색인]", lib.search("소음", budget=10, tool=True)["text"])

    def test_boundary(self):
        side = self.build()
        with contextlib.closing(sqlite3.connect(side)) as db, db:
            db.execute("UPDATE meta SET value='2027-01-01'")
        with self.assertRaises(lb.LibraryError):
            self.lib(shelf3_index=side)
        with contextlib.closing(sqlite3.connect(side)) as db, db:
            db.execute("UPDATE meta SET value=?", (self.k.exam.cutoff,))
            db.execute("UPDATE cases SET day=?", (self.k.exam.cutoff,))
        with self.assertRaises(lb.LibraryError):
            self.lib(shelf3_index=side)

    def test_selection(self):
        def row(no, day="2010-01-01", why="짧은 이유이다.", **kw):
            return fx.sc(no, day, why=why, issues=None, arts=None, holdings=kw.get("holding"))

        long = "조개잡이 어업권을 보호한다. " * 100
        rows = [row("2010다88001", why=long), row("2009다88002", "2009-12-31", why=long),
                row("2010다88003"), row("2010다88004", why="심리불속행으로 상고를 기각한다.", holding="기각한다."),
                row("2010다88005,88006", holding="별칭이다."), row("2010다88006", holding="중복이다."),
                row("2026다88007", "2026-01-01", why=long), row("2010다88008"), row("2010다88009"),
                row("2010다88010", holding="권한을 확인한다."), row("2010다88011,88012", holding="시점이 불명확하다."),
                row("2010다88012", "2026-01-01", why=long)]
        self.k.archive = fx.make_archive(self.d / "small.db", decisions=rows)
        with contextlib.closing(sqlite3.connect(self.k.archive)) as db, db:
            db.executemany("INSERT INTO citation_edges(src_id,dst_case_no,edge_type,basis) VALUES(?,?,?,'본문')",
                           [(1, "2010다88008", "cites"), (7, "2010다88009", "cites"), (7, "2010다88010", "modifies")])
        with contextlib.closing(sqlite3.connect(self.build())) as db:
            cases = dict(db.execute("SELECT case_no,overruled_before_cutoff FROM cases"))
            self.assertEqual(len(cases), 4)
            self.assertTrue({"2010다88001", "2010다88008", "2010다88010"} <= cases.keys())
            self.assertEqual(cases["2010다88010"], "[]")
            self.assertEqual(sum("88006" in no for no in cases), 1)

    def test_authority(self):
        with contextlib.closing(sqlite3.connect(self.k.archive)) as db, db:
            db.execute("""INSERT INTO citation_edges(src_id,dst_case_no,edge_type,basis)
                          SELECT decision_id,'2006다93010','modifies','본문' FROM decisions WHERE case_no='2011다90002'""")
        side = self.build()
        lib = self.lib(shelf3_index=side, archive=None, retrieval="lexical")
        box = self.box(lib)
        text = self.one(box, "precedent_search", query="소음")
        self.assertIn("판례변경됨: 2011다90002", text)
        key, = box.seen
        flags = h.gate_authority([{"unit": "1", "source_key": key, "quote": text.splitlines()[-1]}], box, show=False)
        self.assertEqual(flags[0]["code"], "overruled_source")
        other = self.d / "corrupt.db"
        shutil.copyfile(side, other)
        with contextlib.closing(sqlite3.connect(other)) as db, db:
            db.execute("UPDATE sentences SET opinion='반대의견'")
        bad = self.lib(shelf3_index=other, retrieval="lexical")
        self.assertNotIn("[본문 색인]", bad.search("소음", tool=True, budget=800)["text"])


class CommandTest(RunBase):
    def test_cli(self):
        archive = cli.Places(self.d).archive
        archive.parent.mkdir()
        shutil.copyfile(self.k.archive, archive)
        side = self.d / "third.db"
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(cli, "step_index", side_effect=AssertionError):
            self.assertEqual(cli.main(["index", "--data-root", str(self.d), "--build-shelf3", "--out-shelf3", str(side)]), 0)
        self.assertFalse(cli.Places(self.d).index(self.k.exam).exists())
        args = self.adaptive("--harness-mode", "v03", "--profile", "qwen4", "--shelf3-index", side)
        self.assertEqual(self.main("--mock", *args), 0, self.log)
        self.assertEqual(self.config()["shelf3_sha256"], common.sha256_file(side))


class MutationTest(unittest.TestCase):
    def test_guards(self):
        engine = search.SearchEngineV2
        cases = [
            (h.ToolBoxV3, "take", ' if e.get("full", True)', "", "PreviewTest.test_marked"),
            (engine, "_fill", 'a == x["start"] and b == x["stop"]', "True", "PreviewTest.test_marked"),
            (engine, "_marked_window", '"(앞 줄임)… "', '""', "PreviewTest.test_marked"),
            (engine, "_marked_window", '" …(잘림)"', '""', "PreviewTest.test_marked"),
            (engine, "_preview", "cover < 0.55", "False", "PreviewTest.test_coverage"),
            (engine, "_preview", "cover < self.query_cover(fifth, query)", "False", "PreviewTest.test_coverage"),
            (engine, "_preview", "i in shown", "False", "PreviewTest.test_unseen_majority_only"),
            (engine, "_preview", "for j, s, e in ranges", "for j, s, e in ()", "PreviewTest.test_unseen_majority_only"),
            (engine, "_preview", " AND is_law=1", "", " or op not in bi.MAIN", "", "PreviewTest.test_unseen_majority_only"),
            (engine, "search_precedents", "if shelf2_preview and second", "if second", "PreviewTest.test_preview"),
            (engine, "search_precedents", "lines[4:]", "lines[3:]", "PreviewTest.test_preview"),
            (engine, "search_precedents", "< 0.45", "<= 0.45", "ShelfTest.test_weak_only"),
            (engine, "search_precedents", "not items or self.query_cover", "bool(items) and self.query_cover", "ShelfTest.test_tool_only"),
            (lb.Library, "search", "if tool:", "if True:", "ShelfTest.test_tool_only"),
            (lb.Library, "for_question", "view = copy.copy(self)", "view = self", "ShelfTest.test_tool_only"),
            (lb.Library, "__init__", 'get("cutoff") != cutoff', 'get("cutoff") != cutoff and False', "ShelfTest.test_boundary"),
            (lb.Library, "__init__", "WHERE day>=?", "WHERE day>?", "ShelfTest.test_boundary"),
            (lb.Library, "_extra", " AND s.opinion IN ('법정의견','다수의견')", "", "ShelfTest.test_authority"),
            (lb.Library, "_extra", 'json.loads(r["overruled_before_cutoff"])', "[]", "ShelfTest.test_authority"),
            (bi, "_shelf3_cases", "nos & main", "False", "ShelfTest.test_selection"),
            (bi, "_shelf3_cases", 'd["day"] >= "2010-01-01"', "True", "ShelfTest.test_selection"),
            (bi, "_shelf3_cases", "len(body) >= 1200", "True", "ShelfTest.test_selection"),
            (bi, "_shelf3_cases", '"심리불속행" in compact', "False", "ShelfTest.test_selection"),
            (bi, "_shelf3_cases", " or nos & cited", "", "ShelfTest.test_selection"),
            (bi, "_shelf3_cases", "load_heads(src, cutoff)", 'load_heads(src, "2099-01-01")', "ShelfTest.test_selection"),
            (lb.Library, "__init__", "self._tok3 = ix.Tokenizer(use_kiwi=False)", "self._tok3 = ix.Tokenizer(use_kiwi=False)\n            self.engine.n_docs += 1", "ShelfTest.test_isolation"),
            (cli, "cmd_index", "if a.build_shelf3 or a.out_shelf3:", "if False:", "CommandTest.test_cli"),
        ]
        mu.check(self, __name__, [(row[2], lambda row=row: mu.source(*row[:-1]), [row[-1]]) for row in cases])
