import ast
import contextlib
import dataclasses
import io
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from kit import ROOT, Script, final, kt

from bar16_eval_patch import controls as ct
from bar16_eval_patch import convert, preflight, runner
from oyer_harness import harness, harness_v03, llm, run_ab
from oyer_harness.common import in_time
from oyer_harness.profile import load_profile

CLASSIC = load_profile("qwen4_35b_classic")
BUDGET = ct.control_budget(CLASSIC)
Q = kt.Q_SINGLE


class Case(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = pathlib.Path(t.name)

    def lib(self, **kw):
        lib = kt.library(kt.kit(self.d), base=None, **kw)
        self.addCleanup(lib.close)
        return lib


class BudgetParity(Case):
    def test_shipped_profile(self):
        self.assertEqual(ct.harness_ceiling(CLASSIC), (8, 65536))
        self.assertEqual((BUDGET.main, BUDGET.retry, BUDGET.floor, BUDGET.format_retries, BUDGET.length_retries), (49152, 8192, 2048, 4, 1))
        self.assertEqual(BUDGET.main + BUDGET.retry + 4 * BUDGET.floor, BUDGET.total)

    def test_uneven_phases_and_no_retry(self):
        ph = {k: dataclasses.replace(CLASSIC.phases[k], max_tokens=n) for k, n in (("tool", 100), ("final", 300), ("correction", 200))}
        p = dataclasses.replace(CLASSIC, phases=ph, max_turns=3)
        self.assertEqual(ct.harness_ceiling(p), (6, 2 * 100 + 300 + 2 * 200 + 300))
        self.assertEqual(ct.harness_ceiling(dataclasses.replace(p, on_length_stop="none", correction_tool_calls=0)), (4, 2 * 100 + 300 + 200))

    def test_harness_really_spends_up_to_the_ceiling(self):
        """진짜 하네스를 끝까지 몰아 본다: 새 원문을 찾는 도구 다섯 턴, 길이 상한 하나, 교정 두 번."""
        call = lambda *a: json.dumps({"tool_calls": [{"name": n, "arguments": x} for n, x in a]}, ensure_ascii=False)  # noqa: E731
        bad = json.dumps({"final_choice": 3, "option_checks": {str(i): "O" for i in range(1, 6)}})
        client = Script(("끝없는 풀이", "length", 8192), *[call(("precedent_search", {"query": w}), ("statute_lookup", {"law_name": law, "article": art}))
                                                      for w, law, art in (("보리밭 사용권 양도", "민법", "제454조"), ("물레방아 수문", "민법", "제455조"), ("염전 소금 창고 지붕", "상법", "제901조"), ("나룻배 운송인", "민법", "제456조"))],
                        bad, call(("precedent_search", {"query": "등대 쌍둥이"})), bad)
        with patch.object(harness_v03.ToolBoxV3, "stop_tools", False), patch.object(harness_v03.ToolBoxV3, "progress", side_effect=range(100)):
            harness_v03.solve_harness_v03(Q, client, self.lib(), CLASSIC)
        calls, tokens = ct.harness_ceiling(CLASSIC)
        self.assertEqual((len(client.phases), client.steps), (calls, []))
        self.assertEqual(sum(CLASSIC.phases[p].max_tokens for p in client.phases), tokens)

    def test_overrun_is_recorded(self):
        got = ct.solve_control(Q, Script((final(), "stop", BUDGET.main + 1)), BUDGET)
        self.assertFalse(got["budget"]["within"])


class FormatRetry(Case):
    def test_b_starts_exactly_like_the_shipped_baseline(self):
        ours, theirs = Script(final()), Script(final())
        ct.solve_control(Q, ours, BUDGET)
        harness.solve_baseline(Q, theirs)
        self.assertEqual(ours.seen, theirs.seen)

    def test_length_text_is_the_harness_text(self):
        source = pathlib.Path(harness_v03.__file__).read_text(encoding="utf-8")
        self.assertEqual(source.count(f'"{ct.LENGTH_RETRY}"'), 1)

    def test_table(self):
        cut, junk = ("풀이만 길다", "length", 100), ("모르겠다", "stop", 10)
        for steps, asks, choice, fallback in (
            ([final(2)], [], 2, False),
            ([cut, final(4)], [ct.LENGTH_RETRY], 4, False),
            ([junk, final(1)], [ct.FORMAT_RETRY], 1, False),
            ([cut, junk, final(5)], [ct.LENGTH_RETRY, ct.FORMAT_RETRY], 5, False),
            ([junk, cut, final(5)], [ct.FORMAT_RETRY, ct.LENGTH_RETRY], 5, False),
            ([cut, cut, junk, junk, junk, junk], [ct.LENGTH_RETRY] + [ct.FORMAT_RETRY] * 4, None, True),
            ([junk] * 4 + ["정답은 3번"], [ct.FORMAT_RETRY] * 4, 3, True),
            (["정답은 3번", final(2)], [ct.FORMAT_RETRY], 2, False),
            ([(final(2), "length", 100)], [], 2, False),
            (['{"final_choice": 9}', final(3)], [ct.FORMAT_RETRY], 3, False),
        ):
            with self.subTest(steps=steps):
                s = Script(*steps)
                got = ct.solve_control(Q, s, BUDGET)
                self.assertEqual((got["final_choice"], got["parse_fallback"], s.steps), (choice, fallback, []))
                self.assertEqual([m["content"] for m in s.seen[-1] if m["role"] == "user"][1:], asks)
                self.assertEqual(s.phases, ["main"] + ["retry"] * len(asks))
                self.assertTrue(got["budget"]["within"])
                self.assertLessEqual(sum(got["budget"]["used"]), BUDGET.total)

    def test_wire(self):
        final_phase = CLASSIC.phases["final"]
        client = llm.ChatClient("http://127.0.0.1:9/v1", "m", temperature=0.0, seed=0, phases=BUDGET.phases(final_phase.extra_body))
        reply = lambda t, why: {"choices": [{"message": {"content": t}, "finish_reason": why}], "usage": {"prompt_tokens": 1, "completion_tokens": 7}}  # noqa: E731
        with patch.object(client, "_post", side_effect=[reply("길다", "length"), reply(final(), "stop")]) as post:
            got = ct.solve_control(Q, client, BUDGET)
        bodies = [c.args[0] for c in post.call_args_list]
        self.assertEqual([b["max_tokens"] for b in bodies], [49152, 8192])
        self.assertTrue(all(b["temperature"] == 0.0 and b["seed"] == 0 and "tools" not in b for b in bodies))
        self.assertEqual((got["completion_tokens"], got["budget"]["used"]), (14, [7, 7]))

    def test_every_retry_is_paid_for_even_after_the_longest_first_answer(self):
        """첫 응답이 49,152토큰을 다 써도 다섯 번의 다시 묻기가 모두 남고, 서버에 보내는 상한의 합이 예산을 넘지 않는다."""
        client = llm.ChatClient("http://127.0.0.1:9/v1", "m", temperature=0.0, seed=0, phases=BUDGET.phases({}))
        sent = []

        def full(body):
            sent.append(body["max_tokens"])
            return {"choices": [{"message": {"content": "끝없는 풀이"}, "finish_reason": "length"}], "usage": {"prompt_tokens": 1, "completion_tokens": body["max_tokens"]}}
        with patch.object(client, "_post", side_effect=full):
            for _ in range(2):  # 앞 문항에서 줄어든 상한이 다음 문항에 남지 않는다
                sent.clear()
                got = ct.solve_control(Q, client, BUDGET)
                self.assertEqual(sent, [49152, 8192, 2048, 2048, 2048, 2048])
                self.assertEqual((sum(sent), got["budget"]["within"], got["final_choice"]), (BUDGET.total, True, None))

    def test_silent_or_disobedient_server(self):
        """사용량을 알려 주지 않으면 다 쓴 것으로 세고, 상한을 어겨 남은 것이 없으면 더 묻지 않는다."""
        got = ct.solve_control(Q, Script(*[("모르겠다", "stop", 0)] * 5), BUDGET)
        self.assertEqual(got["budget"]["granted"], [49152, 8192, 2048, 2048, 2048])
        got = ct.solve_control(Q, Script(("모르겠다", "stop", BUDGET.total)), BUDGET)
        self.assertEqual((got["turns"], got["budget"]["within"]), (1, False))


class Rag(Case):
    def test_retrieval_happens_once_and_before_the_first_answer(self):
        for how in ("adaptive", "lexical"):
            with self.subTest(how=how):
                lib = kt.library(kt.kit(self.d / how), base=None, retrieval=how) if (self.d / how).mkdir() is None else None
                self.addCleanup(lib.close)
                client = Script("모르겠다", final())
                with patch.object(lib, "search", wraps=lib.search) as search:
                    m = ct.rag_material(Q, lib)
                    n = search.call_count
                    got = ct.solve_control(Q, client, BUDGET, material=m)
                    self.assertEqual((n, search.call_count), (len(ct.rag_queries(Q)), n))
                self.assertEqual(client.seen[0][1]["content"].count(m["text"]), 1)
                self.assertTrue(client.seen[0][0]["content"].startswith(harness.BASE_SYSTEM))
                self.assertNotIn("tool_calls", client.seen[0][0]["content"])
                self.assertEqual(got["rag"]["sources"], m["sources"])
                self.assertTrue(any(s.startswith("precedent:") for s in m["sources"]) and any(s.startswith("statute:") for s in m["sources"]))

    def test_limits_time_and_order(self):
        lib = self.lib()
        a, b = ct.rag_material(kt.Q_COMBO, lib), ct.rag_material(kt.Q_COMBO, lib)
        self.assertEqual(a, b)
        for s in a["sources"]:
            if s.startswith("precedent:"):
                self.assertTrue(in_time(lib.precedent(s.partition(":")[2])["decided_on"], lib.cutoff))
        tight = ct.rag_material(kt.Q_COMBO, lib, ct.RagSpec(k_cases=1, k_statutes=1, total_chars=700))
        self.assertLessEqual(len(tight["text"]), 700)
        self.assertLessEqual(len(tight["sources"]), 2)
        short = ct.rag_material(kt.Q_COMBO, lib, ct.RagSpec(total_chars=400))
        self.assertTrue(0 < len(short["text"]) <= 400 and len(short["sources"]) < len(a["sources"]))

    def test_queries(self):
        self.assertEqual(ct.rag_queries(Q), [harness.question_text(Q), *Q["options"].values()])
        self.assertEqual(len(ct.rag_queries(kt.Q_COMBO)), 4)

    def test_fusion(self):
        got = ct._fuse([[("a", "a1"), ("b", "b1")], [("b", "b2"), ("c", "c2")]], 60)
        self.assertEqual(got, [("b", "b2"), ("a", "a1"), ("c", "c2")])


class Runner(Case):
    def setUp(self):
        super().setUp()
        self.k = kt.kit(self.d)
        self.q = kt.write_questions(self.d / "q.jsonl")

    def main(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), patch.object(runner, "load_encoder", lambda *a, **k: kt.HashEncoder()):
            rc = runner.main(["--exam", "bar15", "--questions", str(self.q), "--out-dir", str(self.d / "out"), "--mock", *map(str, args)])
        self.log = out.getvalue()
        return rc

    def c_args(self):
        return "--arm", "C", "--index", self.k.index, "--vectors", self.k.vectors, "--encoder", self.d

    def rows(self, arm):
        return run_ab.read_rows(self.d / "out" / runner.rows_name(arm))

    def test_b_and_resume(self):
        self.assertEqual(self.main("--arm", "B"), 0, self.log)
        self.assertEqual([(r["q_num"], r["arm"], r["status"]) for r in self.rows("B")], [(1, "CTRL_B", "ok"), (2, "CTRL_B", "ok")])
        self.assertEqual(self.main("--arm", "B"), 2)
        self.assertEqual(self.main("--arm", "B", "--resume"), 0, self.log)
        self.assertEqual(len(self.rows("B")), 2)
        self.assertEqual(self.main("--arm", "B", "--resume", "--timeout", "5"), 2)
        self.assertIn("timeout", self.log)

    def test_c_records_material(self):
        self.assertEqual(self.main(*self.c_args()), 0, self.log)
        c = json.loads((self.d / "out" / "run_config.json").read_text(encoding="utf-8"))
        self.assertTrue(c["index_sha256"] and c["vectors_sha256"] and c["rag"]["k_cases"] == 20 and c["mock"])
        self.assertTrue(all(r["rag"]["sources"] for r in self.rows("C")))

    def test_refusals(self):
        self.q = kt.write_questions(self.d / "q15.jsonl", {**Q, "exam": "제15회 변호사시험"})
        for args, said in ((("--arm", "B", "--index", self.k.index), "자료를 쓰지 않는다"), (("--arm", "C"), "--index"), (("--arm", "C", "--index", self.k.index), "adaptive"),
                           (("--arm", "B", "--exam", "bar16"), "제15회"), (("--arm", "B", "--ids", "99"), "없는 문항")):
            self.assertEqual(self.main(*args), 2, args)
            self.assertIn(said, self.log)
            self.assertFalse((self.d / "out").exists())

    def test_bar16_needs_the_registered_index_and_vectors(self):
        self.q = kt.write_questions(self.d / "q16.jsonl", {**Q, "exam": "제16회 변호사시험"})
        self.assertEqual(self.main(*self.c_args(), "--exam", "bar16"), 2)
        self.assertIn("등록한 것과 다르다", self.log)
        self.assertEqual(self.main("--arm", "C", "--index", self.k.index, "--retrieval", "lexical", "--exam", "bar16"), 2)
        self.assertIn("adaptive 로만", self.log)

    def test_answer_field_is_refused(self):
        self.q = self.d / "leak.jsonl"
        self.q.write_text(json.dumps({**Q, "answer": 4}, ensure_ascii=False) + "\n", encoding="utf-8")
        self.assertEqual(self.main("--arm", "B"), 2)
        self.assertIn("허용하지 않은 칸: ['answer']", self.log)

    def go(self, *steps, n=2):
        d = self.d / "direct"
        d.mkdir(exist_ok=True)
        qs = [{**Q, "q_num": i + 1} for i in range(n)]
        return runner.run(qs, arm="B", llm=Script(*steps), lib=None, budget=BUDGET, out_dir=d, log=lambda s: None), run_ab.read_rows(d / runner.rows_name("B"))

    def test_transient_error_is_retried_once_at_the_end(self):
        rc, rows = self.go(llm.LLMTransient("끊김"), final(1), final(2))
        self.assertEqual((rc, [(r["q_num"], r["attempt"], r["status"]) for r in rows]), (0, [(1, 1, "error"), (2, 1, "ok"), (1, 2, "ok")]))

    def test_second_transient_failure_is_final(self):
        rc, rows = self.go(llm.LLMTransient("끊김"), final(1), llm.LLMTransient("또 끊김"))
        self.assertEqual((rc, [(r["q_num"], r["attempt"], r["status"]) for r in rows]), (0, [(1, 1, "error"), (2, 1, "ok"), (1, 2, "error")]))

    def test_stops(self):
        self.assertEqual(self.go(*[llm.LLMError("x")] * 3, n=4)[0], 3)
        self.assertEqual(self.go(llm.RateLimitStop("한도"))[0], 42)
        self.assertTrue((self.d / "direct" / "STOP-LIMIT").exists())


class Convert(Case):
    def test_reads_only_the_question_papers(self):
        for s in convert.moj.SUBJECTS:
            (self.d / f"bar16-{s}-mcq.hwp").write_bytes(s.encode())
        made = lambda path, s, exam: [{**Q, "q_num": i + 1, "exam": "제16회 변호사시험"} for i in range(convert.moj.SUBJECTS[s]["count"])]  # noqa: E731
        args = ["--raw-dir", str(self.d), "--out-dir", str(self.d / "data")]
        with patch.object(convert.moj, "build_questions", side_effect=made), patch.object(convert.moj, "build_answers", side_effect=AssertionError("정답을 읽었다")), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(convert.main(args), 0)
            self.assertEqual(convert.main(args), 2)
        self.assertEqual(sorted(p.name for p in (self.d / "data").iterdir()), [f"bar16_{s}_questions.jsonl" for s in ("civil", "criminal", "public")])


class Isolation(unittest.TestCase):
    def test_only_the_scorer_can_read_answers(self):
        for p in (ROOT / "bar16_eval_patch").glob("*.py"):
            names = {a.name for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))) if isinstance(n, ast.ImportFrom) for a in n.names}
            self.assertEqual("load_answers" in names, p.name == "scoring.py", p.name)

    def test_public_files_carry_nothing_private(self):
        """공개 명세의 파일에는 기계 경로, 사설망 주소, 내부 도구 이름, 개인 일정이 없다."""
        for n in preflight.bundle_files(ROOT, True):
            text = (ROOT / n).read_text(encoding="utf-8")
            for bad in ("/Vol" + "umes/", "/Us" + "ers/", "100." + "71.", "192." + "168.", "공부" + " 시간", "study" + " time", "home" + "server.", "task" + "_"):
                self.assertFalse(bad in text, (n, bad))
        names = preflight.bundle_files(ROOT, True)
        self.assertFalse([n for n in names if "REPORT" in n or "evidence" in n])


if __name__ == "__main__":
    unittest.main()
