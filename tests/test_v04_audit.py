"""감사 회귀 시험. 합성 지문과 임시 색인만 쓴다."""

import pathlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from unittest import mock

import v03_kit as kt
import v03_mutate as mu
from test_v03_harness import V3Base, call, combo, table
from test_v03_library import RunBase

from oyer_harness import common, corpus, donate, indexer, run_ab, search
from oyer_harness import harness_v03 as h


class StemTest(unittest.TestCase):
    def test_select_before_pair(self):
        for wording in ("만으로 바르게 짝지은", "만으로 바르게 연결한", "만으로 올바르게 묶은", "을 모두 고르되 바르게 연결한"):
            for word, kind, pick in (("옳지 않은", "select_incorrect", 1), ("옳은", "select_correct", 3)):
                stem = f"다음 <보기> 중 {word} 것{wording} 것은?"
                self.assertEqual(common.classify_ask(stem + kt.BOX), ("combo", kind))
                plan = h.read_plan(table(stem, ("ㄱ", "ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ", "ㄱ, ㄷ")))
                self.assertEqual((plan["polarity"], plan["kind"]), ("combo", kind))
                self.assertEqual(h.pick_option(plan, combo("XOO", 1)["statement_checks"]), pick)
        matrix = "옳은 것(○)과 옳지 않은 것(×)을 모두 고른 것은?" + kt.BOX
        self.assertEqual(common.classify_ask(matrix), ("combo", "ox_matrix"))
        self.assertEqual(common.classify_ask("다음 중 바르게 연결한 것은?"), ("combo", "ox_matrix"))

    def test_quoted_question(self):
        stem = "옳지 않은 설명은?"
        for left, right in ('""', "“”", "‘’", "「」", "''"):
            for suffix in ("", " 그 근거를 대시오."):
                quoted = f"갑은 {left}이 경우 계약의 효력은 어떻게 되는가?{suffix}{right}라고 물었다."
                self.assertEqual(common.ask_sentence(stem + "\n" + quoted), stem)
                with self.assertRaises(ValueError):
                    common.ask_sentence(quoted)
            self.assertEqual(common.ask_sentence(stem + "\n계약의 효력은?" + right), stem)
        self.assertEqual(common.classify_ask("갑이 “틀린 경우는? 설명하라.”라고 말했다. 옳은 것은?"), ("correct", None))

    def test_boxes(self):
        stem = "가장 적절한 것은?"
        for title in ("보기", "보 기", "자료", "사례"):
            for left, right in ("<>", "〈〉", "[]"):
                for pad in ("", " "):
                    tag = left + pad + title + pad + right
                    box = tag + "\n옳지 않은 설명은?"
                    self.assertEqual(common.ask_sentence(stem + "\n" + box), stem, tag)
                    closed = box + "\n" + left + "/" + title + right
                    self.assertEqual(common.ask_sentence(closed + "\n" + stem), stem)
                    self.assertEqual(common.ask_sentence(stem + "\n" + tag + " 틀린 것은?"), stem)
                    with self.assertRaises(ValueError):
                        common.ask_sentence(closed)
        self.assertEqual(common.ask_sentence(stem + "\n ㄱ. 틀린 것은?\nㄴ. 옳은 것은?"), stem)
        self.assertEqual(common.ask_sentence("다음 〈보기〉 중 옳은 것은?"), "다음 〈보기〉 중 옳은 것은?")

    def test_evaluation_negation(self):
        for phrase in ("옳지 아니한", "타당하지 않은", "타당하지 아니한", "적절하지 않은", "적절하지 아니한",
                       "부합하지 않는", "부합하지 아니하는", "맞지 않는", "맞지 아니하는"):
            for text in (phrase, phrase.replace(" ", "")):
                self.assertEqual(common.classify_ask(text + " 경우는?"), ("incorrect", None), text)
                self.assertEqual(common.classify_ask(text + " 것만으로 바르게 짝지은 것은?" + kt.BOX), ("combo", "select_incorrect"))
        self.assertEqual(common.classify_ask("다음과 같은 근거로 벌하지 아니하는 경우는?"), ("correct", None))


class ToolTest(V3Base):
    def test_new_ranges(self):
        lib = self.lib(retrieval="lexical")
        key = "precedent:2023다94001"

        def result(query, **kw):
            start = int(query)
            excerpt = {"chunk": 1, "start": start, "stop": start + 30, "full": False}
            return {"query": query, "route": None, "text": "일부", "results": [{"source_key": key, "excerpts": [excerpt]}], "proxy_holdings": []}

        requests = [call(("precedent_search", {"query": str(n)})) for n in (0, 30, 60, 90)]
        with mock.patch.object(lib, "search", side_effect=result), mock.patch.object(h, "recall_v03", return_value=""):
            r, s = self.solve(*requests, combo("XOO", 2), lib=lib)
        self.assertEqual((r["turns"], s.phases), (5, ["tool"] * 4 + ["final"]))
        box = self.box(lib)
        box.take(result("0"))
        before = box.progress()
        box.take(result("0"))
        self.assertEqual(box.progress(), before)
        box.take(result("30"))
        self.assertGreater(box.progress(), before)
        self.assertFalse(box.chunks)

    def test_unique_tail(self):
        a, b, c = [("statute_search", {"query": q}) for q in ("가나다", "라마바", "사아자")]
        for jobs, dropped in (((a, a, b, b), 0), ((a, a, b, c, c), 1)):
            box = self.box()
            text = h.run_tools_v03(call(*jobs)["tool_calls"], box, 2)
            self.assertEqual([x["args"] for x in box.calls], [a[1], b[1]])
            if dropped:
                self.assertIn("나머지 1개는 실행하지 않음", text)
            else:
                self.assertNotIn("까지만 실행했다", text)

    def test_successor_keeps_fifth(self):
        engine = self.lib(retrieval="lexical").engine
        query = "물레방아 바퀴 교체"
        first = engine.rank(query, mode="lexical")[:3]
        second = engine.rank(query, mode="lexical", shelf=2)
        old = next(i for i, row in engine.rows.items() if row["case_no"] == "2001다90001")
        with mock.patch.object(engine, "rank", side_effect=[first + [{"prec_id": old}], second]), mock.patch.object(engine, "query_cover", return_value=1.0):
            got = engine.search_precedents(query, budget=4000, shelf2_preview=True)
        self.assertEqual(got["results"][3]["case_no"], "2001다90001")
        self.assertEqual(got["results"][4].get("changes"), "precedent:2001다90001")
        self.assertEqual(got["results"][4]["case_no"], "2011다90002")
        self.assertNotIn("[게재 미확인]", got["text"])

    def test_preview_warning(self):
        engine = self.lib(retrieval="lexical").engine
        query = "물레방아 바퀴 교체"
        pid = engine.rank(query, mode="lexical", shelf=2)[0]["prec_id"]
        successor = next(i for i, row in engine.rows.items() if row["case_no"] == "2011다90002")
        engine.rows[pid] = dict(engine.rows[pid]) | {"overruled_by": "2011다90002"}
        engine.changed_by[pid] = [successor]
        item = engine.search_precedents(query, budget=4000, shelf2_preview=True)["results"][4]
        self.assertEqual(item["shelf"], 2)
        self.assertEqual(item.get("warning"), engine.warning(pid))
        self.assertEqual(item.get("overruled_by"), ["2011다90002"])
        self.assertIn(engine.warning(pid) + " 바꾼 판결을 먼저 읽는다", item["text"])


class MaterialTest(RunBase):
    def args(self):
        return self.adaptive("--harness-mode", "v03", "--profile", "qwen4", "--mock")

    def test_path_before_stat(self):
        bad = self.d / "sealed" / "missing.db"
        original = pathlib.Path.is_file

        def checked(path):
            self.assertNotEqual(path, bad)
            return original(path)

        with mock.patch.object(pathlib.Path, "is_file", checked):
            for arm in ("A", "B"):
                self.assertEqual(self.main(*self.args(), "--arm", arm, "--shelf3-index", bad), 2)
                self.assertIn("읽지 않는 경로", self.log)
        self.assertFalse(self.out.exists())

    def test_resume(self):
        side = self.d / "side.db"
        indexer.build_shelf3(self.k.archive, self.k.exam.cutoff, side)
        args = self.args()
        self.assertEqual(self.main(*args, "--arm", "A"), 0, self.log)
        self.assertIn("shelf3_sha256", run_ab.MATERIAL_SHA)
        self.assertIsNone(self.config()["shelf3_sha256"])
        self.assertEqual(self.main(*args, "--resume", "--arm", "B", "--shelf3-index", side), 0, self.log)
        self.assertEqual(self.config()["shelf3_sha256"], common.sha256_file(side))
        self.assertEqual(self.main(*args, "--resume", "--arm", "A"), 0, self.log)
        self.assertEqual(self.main(*args, "--resume", "--arm", "B"), 2)
        self.assertIn("shelf3_sha256", self.log)
        self.out = self.d / "only_a"
        self.assertEqual(self.main(*args, "--arm", "A", "--shelf3-index", side), 0, self.log)
        self.assertIsNone(self.config()["shelf3_sha256"])

    def test_donate_fields(self):
        flags = {"evidence_gate": "zero_tool", "auto_borrowed": True, "shelf2_preview": False, "shelf3_sha256": "ab" * 32}
        with mock.patch.object(donate, "load_run", return_value=([{"q_num": 1, "arm": "B", "status": "ok"}], {**flags, "shelf3_index": "hidden.db"})):
            head, _, _ = donate.run_bundle(self.d, None)
        self.assertEqual(head["config"], flags)

    def test_clean_before_link(self):
        side = self.d / "side.db"
        with closing(sqlite3.connect(self.k.archive)) as db, db:
            db.execute("UPDATE decisions SET body=body || ' DRF/' WHERE case_no='2006다93010'")
        with self.assertRaisesRegex(RuntimeError, "인증 주소"):
            indexer.build_shelf3(self.k.archive, self.k.exam.cutoff, side)
        self.assertFalse(side.exists())

    def test_address_by_chance_in_the_index(self):
        """검색 색인의 번호 묶음에 같은 네 바이트가 우연히 있으면 지나가고, 글에 있거나 주소가 온전하면 막는다."""
        for ok, where, value in ((True, "f_data(id, block)", b"\x01DRF/\x02"), (False, "f_data(id, block)", b"\x01DRF/lawService.do"), (False, "t(id, x)", "글 DRF/ 끝"), (False, "t(id, x)", b"\x01DRF/\x02"),
                                 (False, "g_content(id, c0)", "글 DRF/ 끝"), (False, "t(id, x)", "sealed/a"), (True, "t(id, x)", "DRF 와 /")):
            with tempfile.TemporaryDirectory() as t:
                path = pathlib.Path(t) / "a.db"
                with closing(sqlite3.connect(path)) as db, db:
                    db.executescript("CREATE TABLE t(id INTEGER PRIMARY KEY, x); CREATE VIRTUAL TABLE f USING fts5(b, content=''); CREATE VIRTUAL TABLE g USING fts5(b);")
                    db.execute(f"INSERT INTO {where} VALUES(99, ?)", (value,))
                with self.subTest(where=where, value=value):
                    if ok:
                        corpus.assert_clean(path)
                    else:
                        self.assertRaises(RuntimeError, corpus.assert_clean, path)


    def test_words_split_between_pages(self):
        """긴 글이 두 페이지에 끊겨 담겨 파일에 이어진 바이트로 없어도, 칸을 읽어 찾는다."""
        secret = "fake-credential-value"
        for word in ("http://www.law.go.kr/DRF/lawService.do", "sealed/exam", secret):
            split = 0
            for lead in range(2350, 2420):
                with tempfile.TemporaryDirectory() as t:
                    path = pathlib.Path(t) / "a.db"
                    with closing(sqlite3.connect(path)) as db:
                        db.execute("PRAGMA page_size=4096")
                        db.execute("CREATE TABLE note(text TEXT)")
                        db.execute("INSERT INTO note VALUES(?)", ((("x" * lead) + word).ljust(6500, "y"),))
                        db.commit()
                        db.execute("VACUUM")
                    raw = path.read_bytes()
                    split += not any(x in raw for x in (b"DRF/law", b"sealed/", secret.encode()))
                    with self.subTest(word=word, lead=lead):
                        self.assertRaises(RuntimeError, corpus.assert_clean, path, secret)
            self.assertGreater(split, 0, word)

    def test_every_column_and_table_is_read(self):
        with tempfile.TemporaryDirectory() as t:
            for k, sql in enumerate(('CREATE TABLE "a ""b"(x, "c ""d")', "CREATE TABLE z(x, y)")):
                path = pathlib.Path(t) / f"{k}.db"
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute("CREATE TABLE empty(q)")
                    db.execute(sql)
                    name = '"a ""b"' if k == 0 else "z"
                    db.execute(f"INSERT INTO {name} VALUES(NULL, 1)")
                corpus.assert_clean(path)
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute(f"INSERT INTO {name} VALUES(NULL, 'DRF/')")
                self.assertRaises(RuntimeError, corpus.assert_clean, path)


class MutationTest(unittest.TestCase):
    def test_guards(self):
        engine = search.SearchEngineV2
        cases = [
            (common, "classify_ask", r"(?:올?바르게\s*)?", "", "StemTest.test_select_before_pair"),
            (common, "classify_ask", r"\(○\).*\(×\)", r"바르게\s*(연결|짝)|\(○\).*\(×\)", "StemTest.test_select_before_pair"),
            (common, "classify_ask", r"\(○\).*\(×\)", "누락", "StemTest.test_select_before_pair"),
            (common, "ask_sentence", 'if "?" in m[0]', 'if False', "StemTest.test_quoted_question"),
            (common, "ask_sentence", """(?!["”’」'])""", "", "StemTest.test_quoted_question"),
            (common, "ask_sentence", r'_BOX_RE.sub("\n", stem_text)', "stem_text", "StemTest.test_boxes"),
            (common, "ask_sentence", "{_BOX_OPEN}", "누락", "StemTest.test_boxes"),
            (common, "ask_sentence", "[ㄱ-ㅎ]", "누락", "StemTest.test_boxes"),
            (common, "classify_ask", "옳|타당하|적절하", "옳", "StemTest.test_evaluation_negation"),
            (common, "classify_ask", "않은|아니한", "않은", "StemTest.test_evaluation_negation"),
            (common, "classify_ask", "부합하|맞", "누락", "StemTest.test_evaluation_negation"),
            (common, "classify_ask", "부합하|맞", "부합하|맞|벌하", "StemTest.test_evaluation_negation"),
            (h.ToolBoxV3, "progress", " + len(self.ranges)", "", "ToolTest.test_new_ranges"),
            (h, "run_tools_v03", "len(unique)", "len(calls)", "ToolTest.test_unique_tail"),
            (engine, "search_precedents", ' and (len(items) < 5 or "changes" not in items[4])', "", "ToolTest.test_successor_keeps_fifth"),
            (engine, "_preview", "if warn:", "if False:", "ToolTest.test_preview_warning"),
            (engine, "_preview", " 바꾼 판결을 먼저 읽는다", "", "ToolTest.test_preview_warning"),
            (engine, "_preview", "self.changed_by.get(pid, ())", "()", "ToolTest.test_preview_warning"),
            (run_ab, "main", "check_path(a.shelf3_index)", "a.shelf3_index", "MaterialTest.test_path_before_stat"),
            (run_ab, "main", "except ForbiddenPath as e:", "except ValueError as e:", "MaterialTest.test_path_before_stat"),
            (run_ab, "start", "k in MATERIAL_SHA and", 'k in MATERIAL_SHA and k != "shelf3_sha256" and', "MaterialTest.test_resume"),
            (run_ab, "open_material", 'sha["shelf3_sha256"] = sha256_file(side)', "pass", "MaterialTest.test_resume"),
            (indexer, "build_shelf3", "assert_clean(path)", "pass", "MaterialTest.test_clean_before_link"),
            (corpus, "assert_clean", 'address + b"law": address, ', "", "MaterialTest.test_address_by_chance_in_the_index"),
            (corpus, "assert_clean", 'address + b"law": address', "address: address", "MaterialTest.test_address_by_chance_in_the_index"),
            (corpus, "assert_clean", "found |= set(_written(path, list(names)))", "pass", "MaterialTest.test_words_split_between_pages"),
            (corpus, "assert_clean", "_written(path, list(names))", "_written(path, [address])", "MaterialTest.test_words_split_between_pages"),
            (corpus, "_written", '("data", "idx", "docsize")', '("data", "idx", "docsize", "content")', "MaterialTest.test_address_by_chance_in_the_index"),
        ]
        mutants = [(row[2], lambda row=row: mu.source(*row[:4]), [row[4]]) for row in cases]
        mutants.append(("보조 색인 해시를 이어 채우지 않는다", lambda: mock.patch.object(
            run_ab, "MATERIAL_SHA", tuple(k for k in run_ab.MATERIAL_SHA if k != "shelf3_sha256")), ["MaterialTest.test_resume"]))
        for key in ("evidence_gate", "auto_borrowed", "shelf2_preview", "shelf3_sha256"):
            mutants.append((key, lambda key=key: mock.patch.object(donate, "CONFIG_KEYS", tuple(k for k in donate.CONFIG_KEYS if k != key)),
                            ["MaterialTest.test_donate_fields"]))
        mu.check(self, __name__, mutants)
