"""Library(새 색인·아카이브·기존 DB 를 한 얼굴로)와 run_ab 플래그의 시험. 망·모델 없음."""

import contextlib
import io
import json
import pathlib
import sqlite3
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import test_golden_v02  # noqa: E402
import test_v03_index as ti  # noqa: E402
import v03_fixture as fx  # noqa: E402
import v03_kit as kt  # noqa: E402
import v03_mutate as mu  # noqa: E402
from test_v03_search import HashEncoder  # noqa: E402

from oyer_harness import archive, harness, run_ab, tools  # noqa: E402
from oyer_harness import library as lb  # noqa: E402
from oyer_harness import vectors as vec  # noqa: E402


class LibBase(unittest.TestCase):
    exam = "bar15"

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = pathlib.Path(t.name)
        self.k = kt.kit(self.d, self.exam)

    def lib(self, **kw):
        lib = kt.library(self.k, **kw)
        self.addCleanup(lib.close)
        return lib


class LibraryTest(LibBase):
    def test_statute_order(self):
        lib = self.lib()
        r = lib.statute("민법", "제454조")
        self.assertIn("보리밭 사용권의 양도는 밭 주인의 동의가 있어야", r["body"])  # 색인의 문언이 기존 DB 의 과수원 조문보다 먼저다
        self.assertEqual((r["origin"], r["timing"]), ("index", "ok"))
        old = lib.statute("상법", "제805조")
        self.assertEqual((old["origin"], old["timing"]), ("base", "base"))
        self.assertEqual(tools.ToolBox(lib).statute_lookup("상법", "제805조")["caution"], tools.TIMING_NOTE["base"])
        self.assertIsNone(lib.statute("민법", "제458조"))  # 아직 시행되지 않은 문언
        self.assertIsNone(self.lib(base=None).statute("상법", "제805조"))
        self.assertEqual([n["article"] for n in lib.neighbors(lib.statute("민법", "제455조"))], ["제454조", "제456조"])
        self.assertEqual([(n["article"], n["origin"]) for n in lib.neighbors(lib.statute("상법", "제859조"))], [("제858조", "base"), ("제901조", "index")])
        self.assertEqual(lib.source("statute:헌법:제10조"), None)
        self.assertEqual(lib.source("statute:민법:454")[0], "statute:민법:제454조")

    def test_statute_search(self):
        for base in (self.k.base, None):
            rows = self.lib(base=base).search_statutes("물레방아 공동 사용자 수로 정비", limit=3) if base is None else self.lib(base=base).search_statutes("공동 사용자 균등한 비율", limit=3)
            self.assertEqual((rows[0][1]["law"], rows[0][1]["article"], rows[0][1]["origin"]), ("민법", "제455조", "index"))
            self.assertIn("물레방아", rows[0][1]["body"])  # 기존 DB 로 찾아도 글은 색인의 문언이다
            self.assertGreater(rows[0][0], 5)
        self.assertEqual(self.lib(base=None).search_statutes("존재하지않는낱말"), [])
        self.assertEqual({r["law"] for _, r in self.lib(base=None).search_statutes("물레방아 나룻배 운송인", law="상법")}, {"상법"})

    def test_precedent_order(self):
        lib = self.lib()
        self.assertEqual([lib.precedent(c)["status"] for c in ("2011다90002", "2006다93010", kt.ONLY_BASE)], ["index", "archive", "base"])
        self.assertIn("과수원", lib.base.precedent("2011다90002")["body"])
        self.assertIn("보리밭", lib.precedent("2011다90002")["body"])
        self.assertIsNone(self.lib(archive=None).precedent("2006다93010"))
        self.assertIn(fx.NEW_RULE, lib.precedent("2011다90002")["summary"])

    def test_late_and_unknown_look_the_same(self):
        """상한 뒤 판결(2026-01-01)은 어디에 있든 없는 번호와 같다. 아카이브가 상한 뒤 날짜로도 아는 번호도 같다."""
        lib = self.lib()
        for c in ("2026다90005", "2025다90007", "2099다1"):
            self.assertIsNone(lib.precedent(c), c)
            self.assertIsNone(lib.source(f"precedent:{c}"), c)
        box = tools.ToolBox(lib)
        self.assertEqual(box.precedent_search(case_no="2026다90005"), box.precedent_search(case_no="2099다1"))
        self.assertEqual(lib.precedent("2025다90006")["decided_on"], "2025-12-31")

    def test_merged_case_with_a_late_number(self):
        """묶인 번호 하나가 상한 뒤 날짜로도 있으면 나머지 번호로 물어도 아카이브와 기존 DB 어디서도 내지 않는다."""
        ti.add_decisions(self.k.archive, *ti.MERGED)
        con = sqlite3.connect(self.k.base)
        with contextlib.closing(con), con:
            con.execute("UPDATE precedents SET case_no='2014다96001, 2014다96002' WHERE case_no=?", (kt.ONLY_BASE,))
        lib = self.lib()
        for no in ("2014다96001", "2014다96002"):
            self.assertIsNotNone(lib.base.precedent(no))
            self.assertIsNone(lib.precedent(no), no)

    def test_undated_ruling_is_never_served(self):
        con = sqlite3.connect(self.k.base)
        with contextlib.closing(con), con:
            con.execute("UPDATE precedents SET decided_on='' WHERE case_no=?", (kt.ONLY_BASE,))
        with contextlib.closing(tools.Corpus(self.k.base)) as c:
            self.assertIsNone(c.precedent(kt.ONLY_BASE))

    def test_archive_quote_passes_the_gate(self):
        lib = self.lib()
        checks = harness.normalize_checks({"1": {"verdict": "O", "source_key": "precedent:2006다93010", "quote": "물레방아 요지만 있는 옛 판결의 글이다"}}, ["1"])
        problems, good, bad = harness.gate_quotes(checks, lib, {"precedent:2006다93010": None})
        self.assertEqual((problems, len(good), bad), ([], 1, []))

    def test_search_in_the_old_shape(self):
        for how in ("lexical", "adaptive"):
            lib = self.lib(retrieval=how)
            rows = lib.search_precedents_with_cover("보리밭 사용권 양도 묵시적 동의", limit=3, min_cover=0.2)
            order = [x["case_no"] for x in lib.search("보리밭 사용권 양도 묵시적 동의", limit=6, budget=6 * lb.ITEM_CHARS, tail=(0, 0))["results"]]
            got = [r["case_no"] for *_, r in rows]
            self.assertEqual(got, [c for c in order if c in got])
            self.assertIn("2011다90002", got[:2])
            for score, cover, r in rows:
                self.assertTrue(all(line in r["body"] for line in r["summary"].split("\n")))
                self.assertTrue(0 < cover <= 1.001)
                self.assertGreater(score, harness.MIN_SCORE)
            old = next(r for *_, r in rows if r["case_no"] == "2001다90001")
            self.assertIn("판례변경됨: 2011다90002", old["case_name"])
        self.assertEqual(lib.search_precedents_with_cover("  "), [])
        text = str(lib.search_precedents_with_cover("보리밭 반대의견 일신전속 허수아비", limit=5))
        self.assertNotIn(fx.DISSENT, "".join(r["summary"] for *_, r in lib.search_precedents_with_cover("보리밭 반대의견 일신전속 허수아비", limit=5)))
        self.assertTrue(text)

    def test_dissent(self):
        lib = self.lib()
        self.assertEqual(lib.dissent_of("2011다90002", fx.DISSENT), "반대의견")
        self.assertIsNone(lib.dissent_of("2011다90002", fx.NEW_RULE))
        self.assertIsNone(lib.dissent_of("2011다90002", "원문에 없는 문장을 그럴듯하게 적었다"))
        with mock.patch.object(lib, "precedent", lambda c, f=lib.precedent: {**f(c), "status": "archive"}):  # 아카이브에서 읽은 판결은 그 자리에서 나눈다
            self.assertEqual(lib.dissent_of("2011다90002", fx.DISSENT), "반대의견")
            self.assertIsNone(lib.dissent_of("2011다90002", fx.NEW_RULE))

    def test_quote_across_a_border(self):
        """다수의견에서 시작해 반대의견으로 넘어가는 인용은 걸친 의견의 이름을 댄다. 맨 앞 의견의 이름이 아니다."""
        lib = self.lib()
        body = "가나다라 다수의견의 앞 문장이다. 별개의견의 문장이다. 다수의견의 뒤 문장이다. 반대의견의 문장이다."
        at = lambda s: (body.index(s), body.index(s) + len(s))  # noqa: E731
        spans = [(*at("별개의견의 문장이다."), "별개의견"), (*at("반대의견의 문장이다."), "반대의견")]
        with mock.patch.object(lib, "precedent", lambda c: {"body": body}), mock.patch.object(lib, "not_law_spans", lambda c: spans):
            self.assertEqual(lib.dissent_of("x", "다수의견의 뒤 문장이다. 반대의견의 문장이다."), "반대의견")
            self.assertEqual(lib.dissent_of("x", "별개의견의 문장이다. 다수의견의 뒤 문장이다."), "별개의견")
            self.assertIsNone(lib.dissent_of("x", "다수의견의 뒤 문장이다."))

    def test_case_number_of_another_shape(self):
        """사건번호의 꼴이 아닌 번호도 그대로 찾는다."""
        lib = self.lib(retrieval="lexical")
        q = "보리밭 사용권 양도 묵시적 동의"
        want = [r["case_no"] for *_, r in lib.search_precedents_with_cover(q)]
        with mock.patch.object(lb, "case_list", lambda s: []):
            self.assertEqual([r["case_no"] for *_, r in lib.search_precedents_with_cover(q)], want)
        self.assertTrue(want)

    def test_rules_live_in_the_old_db(self):
        lib = self.lib()
        rows = lib.match_rules("보리밭 사용권 양도에 필요한 동의의 방식", {("민법", "제454조"): 1.0})
        self.assertEqual(rows[0][1]["rule_id"], "K-R1")
        self.assertEqual(lib.rule_articles(rows[0][1]), {("민법", "제454조")})
        self.assertTrue(lib.source("rule:K-R1"))
        bare = self.lib(base=None)
        self.assertEqual((bare.match_rules("보리밭"), bare.rule("K-R1"), bare.source("rule:K-R1")), ([], None, None))

    def test_mismatch_never_starts(self):
        class Other(HashEncoder):
            revision = "f" * 40

        late = self.d / "late.db"
        late.write_bytes(self.k.base.read_bytes())
        with contextlib.closing(sqlite3.connect(late)) as db, db:
            db.execute("INSERT OR REPLACE INTO meta VALUES('exam_cutoff','2027-01-01')")
        for name, kw in {"상한": {"cutoff": "2027-01-01"}, "기준일": {"law_as_of": "2026-01-07"}, "부호기": {"encoder": Other()}, "벡터 없음": {"vectors": None}, "부호기 없음": {"encoder": None},
                         "빈 벡터 폴더": {"vectors": self.d / "none"}, "늦은 기존 DB": {"base": late}, "아카이브가 아님": {"archive": self.k.base}, "모르는 방식": {"retrieval": "dense"}}.items():
            with self.subTest(name), self.assertRaises(lb.LibraryError):
                self.lib(**kw)
        with self.assertRaises(lb.LibraryError):
            lb.Library(self.k.base, cutoff=fx.CUTOFF, law_as_of=fx.AS_OF, retrieval="lexical")


class HandleTest(LibBase):
    def test_every_connection_is_closed_after_an_error(self):
        """열다가 실패해도 연결을 남기지 않는다."""
        empty, bare = self.d / "empty.db", self.d / "bare.db"
        empty.write_bytes(b"")
        bare.write_bytes(self.k.index.read_bytes())
        with contextlib.closing(sqlite3.connect(bare)) as db, db:
            db.execute("DELETE FROM meta WHERE key='embed_spec'")
        late = {"cutoff": "2027-01-01"}
        cases = {
            "부호기": lambda: vec.load_encoder(bare, self.d), "벡터 만들기": lambda: vec.build_vectors(bare, self.k.vectors, HashEncoder(), log=lambda s: None),
            "저장소의 차원": lambda: vec.VectorStore(self.k.vectors, fx.SPEC, dim=7), "저장소를 만들며": lambda: vec.VectorStore(self.k.vectors, fx.SPEC, dim=7, create=True),
            "청크 표 없음": lambda: vec.Dense(empty, mock.Mock(), verify=False), "기존 DB 아님": lambda: lb.Library(self.k.index, base=empty, retrieval="lexical", cutoff=fx.CUTOFF, law_as_of=fx.AS_OF),
            "자료 DB 의 상한": lambda: tools.Corpus(self.k.base, **late), "자료 DB 아님": lambda: tools.Corpus(empty), "곁 DB 아님": lambda: tools.Corpus(self.k.base, live_path=empty),
            "아카이브 검증": lambda: archive.verify(empty), "아카이브 현황": lambda: archive.status(empty)}
        real = sqlite3.connect
        for name, run in cases.items():
            made = []
            with self.subTest(name), mock.patch("sqlite3.connect", lambda *a, **kw: made.append(real(*a, **kw)) or made[-1]):
                with self.assertRaises((ValueError, RuntimeError, KeyError, TypeError, sqlite3.DatabaseError)):
                    run()
                self.assertTrue(made)
                for c in made:
                    with self.assertRaisesRegex(sqlite3.ProgrammingError, "closed"):
                        c.execute("SELECT 1")


class RunBase(LibBase):
    """실행기를 망 없이 돌린다. 부호기는 해시 부호기로 갈아 끼운다."""

    def setUp(self):
        super().setUp()
        self.q = kt.write_questions(self.d / "q.jsonl")
        self.out = self.d / "run"
        p = mock.patch.object(run_ab, "open_encoder", lambda index, model: HashEncoder())
        p.start()
        self.addCleanup(p.stop)

    def main(self, *extra, base=True):
        args = ["--questions", str(self.q), "--out-dir", str(self.out), "--exam", self.exam, *(("--db", str(self.k.base)) if base else ()), *map(str, extra)]
        with contextlib.redirect_stdout(io.StringIO()) as s, contextlib.redirect_stderr(s):
            try:
                return run_ab.main(args)
            finally:
                self.log = s.getvalue()

    def index(self, *more):
        return ("--index", self.k.index, "--archive", self.k.archive, *more)

    def adaptive(self, *more):
        return self.index("--retrieval", "adaptive", "--vectors", self.k.vectors, "--encoder", self.d, *more)

    def rows(self, arm="b"):
        return run_ab.read_rows(self.out / f"arm_{arm}.jsonl")

    def config(self):
        return json.loads((self.out / "run_config.json").read_text(encoding="utf-8"))


class RunTest(RunBase):
    def test_v02_combinations(self):
        for name, extra in {"기존 DB": (), "색인·어휘": self.index(), "색인·적응형": self.adaptive()}.items():
            with self.subTest(name):
                self.out = self.d / f"run-{len(extra)}"
                self.assertEqual(self.main("--mock", *extra), 0, self.log)
                for r in self.rows():
                    self.assertEqual((r["status"], r["attempt"]), ("ok", 1))
                    self.assertTrue(r["tool_calls"])
                    for c in r["tool_calls"]:
                        self.assertRegex(c["sha256"], r"^[0-9a-f]{64}$")
                        self.assertTrue(0 < len(c["head"]) <= 200)
                c = self.config()
                self.assertEqual((c["exam"], c["harness_mode"], c["retrieval"]), ("bar15", "v02", "adaptive" if "adaptive" in extra else "lexical"))
                self.assertEqual([bool(c[k]) for k in run_ab.MATERIAL_SHA], [True, bool(extra), "adaptive" in extra, bool(extra), False])
                self.assertEqual(self.main("--mock", *extra), 2)
                self.assertEqual(self.main("--mock", "--resume", *extra), 0)

    def test_index_without_the_old_db(self):
        with mock.patch.object(run_ab, "default_path", lambda *p: self.d.joinpath("no", *p)):
            self.assertEqual(self.main("--mock", *self.index(), base=False), 0, self.log)
            self.assertIsNone(self.config()["db_sha256"])
            self.out = self.d / "run2"
            self.assertEqual(self.main("--mock", base=False), 2)  # 색인도 DB 도 없으면 시작하지 않는다
        self.assertFalse(self.out.exists())

    def test_refusals(self):
        """맞지 않는 인자와 자료는 2 로 끝나고 결과 폴더도 만들지 않는다."""
        late = self.d / "late.db"
        late.write_bytes(self.k.base.read_bytes())
        with contextlib.closing(sqlite3.connect(late)) as db, db:
            db.execute("INSERT OR REPLACE INTO meta VALUES('exam_cutoff','2027-01-01')")
        bar15 = kt.write_questions(self.d / "q14.jsonl", {**kt.Q_SINGLE, "exam": "제14회 변호사시험"})
        cases = {"모르는 회차": ("--exam", "bar99"), "모르는 프로필": ("--profile", "none"), "적응형인데 색인 없음": ("--retrieval", "adaptive"), "적응형인데 벡터 없음": self.index("--retrieval", "adaptive"),
                 "v03 인데 프로필 없음": self.adaptive("--harness-mode", "v03"), "v03 인데 색인 없음": ("--harness-mode", "v03", "--profile", "deepseek"),
                 "v03 인데 어휘": self.index("--harness-mode", "v03", "--profile", "deepseek"), "어휘에 벡터": self.index("--vectors", self.k.vectors), "색인 없는 아카이브": ("--archive", self.k.archive),
                 "실시간과 색인": self.index("--allow-live-law-api"), "프로필과 모델": ("--profile", "deepseek", "--model", "x"), "DB 가 회차보다 늦음": ("--db", late), "DB 가 회차보다 이름": ("--exam", "bar16"),
                 "색인이 다른 회차": self.index("--exam", "bar16"), "없는 파일": ("--index", self.d / "none.db"), "빈 벡터": (*self.adaptive(), "--vectors", self.d / "none"), "문항의 회차": ("--questions", bar15)}
        for name, extra in cases.items():
            with self.subTest(name):
                self.assertEqual(self.main("--mock", *extra), 2)
                self.assertTrue(self.log.strip())
                self.assertFalse(self.out.exists())

    def test_material_shas_fill_in_later(self):
        self.assertEqual(self.main("--mock", "--arm", "A", *self.index()), 0)
        self.assertIsNone(self.config()["index_sha256"])
        self.assertEqual(self.main("--mock", "--resume", *self.index()), 0, self.log)
        self.assertTrue(self.config()["index_sha256"])
        self.assertEqual(self.main("--mock", "--resume", "--arm", "A"), 0, self.log)  # A 는 자료를 쓰지 않는다

    def test_resume_never_mixes_materials(self):
        """B 를 푼 뒤에는 자료를 빼거나, 바꾸거나, 새로 더해서 이어 갈 수 없다."""
        full = self.index()
        self.assertEqual(self.main("--mock", "--arm", "B", "--limit", "1", *full), 0, self.log)
        for name, extra, want in (("색인·아카이브 빠짐", (), ["archive_sha256", "index_sha256"]), ("아카이브 빠짐", ("--index", self.k.index), ["archive_sha256"])):
            with self.subTest(name):
                self.assertEqual(self.main("--mock", "--resume", "--arm", "B", *extra), 2)
                self.assertIn(str(want), self.log)
        with mock.patch.object(run_ab, "default_path", lambda *p: self.d.joinpath("no", *p)):
            self.assertEqual(self.main("--mock", "--resume", "--arm", "B", *full, base=False), 2)
            self.assertIn("['db_sha256']", self.log)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.main("--mock", "--resume", "--arm", "B", *full), 0, self.log)
        self.out = self.d / "run2"
        self.assertEqual(self.main("--mock", "--arm", "B", "--limit", "1", "--index", self.k.index), 0, self.log)
        self.assertEqual(self.main("--mock", "--resume", "--arm", "B", *full), 2)  # 아카이브 없이 푼 문항 뒤에 아카이브를 더한다
        self.assertIn("['archive_sha256']", self.log)

    def test_profile_in_v02(self):
        self.assertEqual(self.main("--mock", "--profile", "qwen4"), 0, self.log)
        c = self.config()
        self.assertEqual((c["profile"], c["max_tokens"], c["max_turns"]), ("qwen4", 16384, 4))
        self.assertRegex(c["profile_sha256"], r"^[0-9a-f]{64}$")

    def test_transient_errors_get_one_more_try(self):
        fine = json.dumps({"choices": [{"message": {"content": '{"final_choice": 4}'}}]}).encode()
        down = lambda: urllib.error.URLError("down")  # noqa: E731
        for replies, want in (([down(), down(), down(), fine, fine], [(1, 1, "error"), (2, 1, "ok"), (1, 2, "ok")]),
                              ([down(), down(), down(), fine, down(), down(), down()], [(1, 1, "error"), (2, 1, "ok"), (1, 2, "error")])):
            self.out = self.d / f"run-{len(replies)}"
            queue = list(replies)

            def opener(req, timeout=None):
                r = queue.pop(0)
                if isinstance(r, Exception):
                    raise r
                return io.BytesIO(r)

            with mock.patch("urllib.request.urlopen", opener), mock.patch("oyer_harness.llm.RETRY_WAIT", (0, 0)):
                self.assertEqual(self.main("--arm", "A"), 0, self.log)
            self.assertEqual([(r["q_num"], r["attempt"], r["status"]) for r in self.rows("a")], want)
            self.assertEqual(queue, [])


class Bar16Test(RunBase):
    """코드는 그대로 두고 색인과 --exam 만 바꾼다."""

    exam = "bar16"

    def test_2026_rulings_are_served(self):
        lib = self.lib()
        self.assertEqual(lib.precedent("2026다90005")["decided_on"], "2026-01-01")
        self.assertIn("2026다90005", str(lib.search("물레방아 공동 사용자가 수문을 새로 만들 의무", budget=3000)["results"]))
        self.assertIn("동의 없이 양도할 수 있다", lib.statute("민법", "제454조")["body"])  # 2026-03-17 시행 문언
        self.assertEqual(self.main("--mock", *self.adaptive()), 0, self.log)
        self.assertEqual(self.config()["exam_cutoff"], "2027-01-01")


class GoldenFlagsTest(test_golden_v02.GoldenTest):
    def test_request_bodies(self):
        self.check("--exam", "bar15", "--harness-mode", "v02", "--retrieval", "lexical")


class MutantTest(unittest.TestCase):
    def test_mutants(self):
        T = "LibraryTest."
        mu.check(self, __name__, [
            ("상한 뒤 번호를 기존 DB 에서 낸다", lambda: mu.swap(lb.Library, "_hidden", lambda f: lambda s, no: False), [T + "test_late_and_unknown_look_the_same"]),
            ("기존 DB 의 문언을 먼저 낸다", lambda: mu.source(lb.Library, "statute", "if r:\n", "if r and not self.base:\n"), [T + "test_statute_order"]),
            ("시행일 주의를 붙이지 않는다", lambda: mu.source(lb.Library, "_from_base", 'else "base"', 'else "ok"'), [T + "test_statute_order"]),
            ("색인의 회차를 보지 않는다", lambda: mu.source(lb.Library, "__init__", "if have != want:", "if False:"), [T + "test_mismatch_never_starts"]),
            ("벡터 없이 어휘로 내려간다", lambda: mu.source(lb.Library, "__init__", 'if retrieval == "adaptive" and (vectors is None or encoder is None):', "if False:"), [T + "test_mismatch_never_starts"]),
            ("DB 상한이 회차보다 늦어도 연다(색인)", lambda: mu.source(lb.Library, "__init__", "if made > cutoff:", "if False:"), [T + "test_mismatch_never_starts"]),
            ("DB 상한이 회차와 달라도 연다(v02)", lambda: mu.source(run_ab, "open_material", "if made != exam.cutoff:", "if made < exam.cutoff:"), ["RunTest.test_refusals"]),
            ("의견을 가리지 않고 싣는다", lambda: mu.source(lb.Library, "search_precedents_with_cover", ' if e["is_law"]', ""), [T + "test_search_in_the_old_shape"]),
            ("자료 DB 를 닫지 않는다", lambda: mu.source(tools.Corpus, "__init__", "self.close()", "pass"), ["HandleTest.test_every_connection_is_closed_after_an_error"]),
            ("저장소를 닫지 않는다", lambda: mu.source(vec.VectorStore, "__init__", "self.db.close()", "pass"), ["HandleTest.test_every_connection_is_closed_after_an_error"]),
            ("묶인 번호를 보지 않는다", lambda: mu.source(lb.Library, "_hidden", "m.case_no=a.case_no", "m.case_no=a.case_no AND m.case_no=n.case_no"), [T + "test_merged_case_with_a_late_number"]),
            ("빈 선고일을 낸다", lambda: mu.source(tools.Corpus, "precedent", 'in_time(r["decided_on"], self.cutoff) and ', ""), [T + "test_undated_ruling_is_never_served"]),
            ("인용의 시작한 자리만 본다", lambda: mu.source(lb.Library, "dissent_of", "a < e and s < b", "a <= s < b"), [T + "test_quote_across_a_border"]),
            ("자료를 빼고 이어 간다", lambda: mu.source(run_ab, "start", "old.get(k) is None and not solved", "None in (old.get(k), config[k])"), ["RunTest.test_resume_never_mixes_materials"]),
            ("자료를 더해 이어 간다", lambda: mu.source(run_ab, "start", " and not solved", ""), ["RunTest.test_resume_never_mixes_materials"]),
            ("반대의견 자리를 모른다", lambda: mu.swap(lb.Library, "not_law_spans", lambda f: lambda s, c: []), [T + "test_dissent"]),
            ("다시 풀지 않는다", lambda: mu.source(run_ab, "run", "if attempt == 1 and", "if attempt == 0 and"), ["RunTest.test_transient_errors_get_one_more_try"]),
            ("v02 요청에 회차를 적는다", lambda: mu.swap(harness, "HARNESS_SYSTEM", lambda s: s + " "), ["GoldenFlagsTest.test_request_bodies"]),
        ])


if __name__ == "__main__":
    unittest.main()
