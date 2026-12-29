"""합성 응답으로 보는 발문·단건 재시도·판정 복원·도구 종료·근거 검사."""

import dataclasses
import io
import json
import unittest
import urllib.error
from unittest import mock

import v03_kit as kt
import v03_mutate as mu
from test_v03_ask import STATUTE, qa
from test_v03_harness import DISSENT, MILL, NEW, OLD, RECORD, Script, V3Base, call, codes, combo, single
from test_v03_library import RunBase

from oyer_harness import ask, common, llm, profile, run_ab
from oyer_harness import harness_v03 as h

ZERO = dataclasses.replace(RECORD, evidence_gate="zero_tool")
EMPTY = call(("statute_search", {"query": "알수없는낱말"}))
FAIL = call(("없는도구", {}))


class ContractTest(RunBase):
    def test_unchanged(self):
        # 변경 전 합성 자료의 지시문·도구 계약과 기본 조회 결과
        schema = {k: [{n: t.__name__ for n, t in a.items()} for a in v] for k, v in h._ARGS.items()}
        values = [h.system_text(n, b) for n in (4, 6) for b in (False, True)] + [
            h._LEDGER_FORM, h.TOOL_DOC_V03, schema, ask.FORMS, *(h.final_format(h.read_plan(q)) for q in (kt.Q_SINGLE, kt.Q_COMBO))]
        self.assertEqual(common.sha256_text(common.canon_json(values)), "30d25f7ffba61fca37d82a9c4f70928d89846b7370ea895a0291829f2a9908cb")
        lib = self.lib(retrieval="lexical", base=None)
        got = lib.search("물레방아 바퀴 교체", budget=2400, tool=True)
        self.assertEqual(common.sha256_text(got["text"]), "87e3b15e935565f4924a3160138491c7ee17db2aa7b6ccdd7750f397f25f4a51")
        text = h.recall_v03(kt.Q_COMBO, h.read_plan(kt.Q_COMBO), h.ToolBoxV3(lib))
        self.assertEqual(common.sha256_text(text), "5fbe95feebd992a48280c905521303add1a8f82ca385a0b9fce936b98af00a1c")

    def test_explicit_base(self):
        with mock.patch.object(run_ab, "default_path", return_value=self.k.base):
            for i, (args, base, want) in enumerate(((self.index(), False, None), (self.index(), True, self.k.base), ((), False, self.k.base))):
                self.out = self.d / f"run{i}"
                self.assertEqual(self.main("--mock", *args, base=base), 0, self.log)
                self.assertEqual(self.config()["db_sha256"], common.sha256_file(want) if want else None)

    def test_defaults(self):
        for name in ("deepseek", "qwen4"):
            self.assertEqual(profile.load_profile(name).evidence_gate, "record")
        self.assertIn("zero_tool", profile.EVIDENCE_GATES)
        args = self.adaptive("--harness-mode", "v03", "--profile", "qwen4")
        self.assertEqual(self.main("--mock", *args, base=False), 0, self.log)
        c = self.config()
        self.assertEqual((c["evidence_gate"], c["auto_borrowed"], c["shelf2_preview"], c["shelf3_sha256"]), ("record", False, False, None))
        self.assertEqual(self.main("--mock", *args, "--resume", "--auto-borrowed", base=False), 2)
        self.out = self.d / "other"
        with mock.patch.object(h, "solve_harness_v03", wraps=h.solve_harness_v03) as solve:
            self.assertEqual(self.main("--mock", *args, "--evidence-gate", "zero_tool", "--auto-borrowed", "--shelf2-preview"), 0, self.log)
            self.assertTrue(solve.call_args.kwargs["auto_borrowed"])
            self.assertEqual(solve.call_args.args[3].evidence_gate, "zero_tool")
            self.assertTrue(solve.call_args.args[2].shelf2_preview)


class ParseTest(unittest.TestCase):
    def test_question(self):
        for word in "경우 사례 설명 입장 견해 내용 죄책 효력 결과 연결 짝 조합 자는 무엇 몇".split():
            self.assertEqual(common.ask_sentence(f"{word}?\n어찌하나?"), f"{word}?")
        self.assertEqual(common.ask_sentence("누구인가?\n<보기>\nㄱ. 옳은 것은?"), "누구인가?")
        self.assertEqual(common.ask_sentence("누구인가?\n[보기]\nㄱ. 옳은 것은?\n[/보기]"), "누구인가?")
        with self.assertRaises(ValueError):
            common.classify_ask("묻지 않았다")
        self.assertEqual(common.classify_ask("다음과 같은 근거로 벌하지 아니하는 경우는?"), ("correct", None))
        for s in ("옳지 않은 경우", "틀린 경우"):
            self.assertEqual(common.classify_ask(s + "는?"), ("incorrect", None))

    def test_groups(self):
        for word in ("묶은", "짝지은", "고른", "연결한"):
            for ask_word, polarity in (("옳은", "correct"), ("옳지 않은", "incorrect")):
                q = f"다음 <보기> 중 {ask_word} 것만으로 {word} 것은?"
                self.assertEqual(common.classify_ask(q + kt.BOX), ("combo", "select_" + polarity))
                self.assertEqual(common.classify_ask(q), (polarity, None))


class RetryTest(unittest.TestCase):
    def client(self, *errors):
        c = llm.ChatClient("mock", "mock", sleep=lambda _: None)
        good = {"choices": [{"message": {"content": "{}"}}]}
        c._post = mock.Mock(side_effect=[*(urllib.error.HTTPError("mock", n, "", {}, io.BytesIO(s.encode())) for n, s in errors), good, good])
        return c

    def test_local(self):
        for s in ("structured_output_failed", "invalid JSON", "duplicate JSON key", "Expecting value"):
            c = self.client((502, s))
            self.assertEqual(c.chat([]).response_format, "text")
            self.assertEqual(c.chat([]).response_format, "json_object")
            self.assertEqual(["response_format" in x.args[0] for x in c._post.call_args_list], [True, False, True])
        c = self.client((503, "other"))
        self.assertEqual(c.chat([]).response_format, "json_object")

    def test_json_object_fallback_is_per_client(self):
        for status in (400, 422):
            client = self.client((status, "response_format not supported"))
            for _ in range(2):
                reply = client.chat([])
                self.assertEqual(reply.response_format, "text")
                self.assertEqual(llm.json_objects(reply.text), [{}])
            self.assertEqual([call.args[0].get("response_format") for call in client._post.call_args_list],
                             [{"type": "json_object"}, None, None])
            self.assertEqual(self.client().chat([]).response_format, "json_object")
            client = self.client((status, "format"), (status, "still invalid"))
            with self.assertRaises(llm.LLMError):
                client.chat([])
            self.assertEqual(client._post.call_count, 2)
            client = self.client((status, "format"))
            client._post.side_effect = [next(client._post.side_effect), {"choices": [{"message": {"content": "not JSON"}}]}]
            self.assertEqual(llm.json_objects(client.chat([]).text), [])

    def test_bounded(self):
        c = self.client(*([(502, "invalid JSON")] * 3))
        with self.assertRaises(llm.LLMTransient):
            c.chat([])
        self.assertEqual(["response_format" in x.args[0] for x in c._post.call_args_list], [True, False, True])
        for n in (401, 403, 418, 429, 502):
            c = self.client((n, "invalid JSON" + (" quota" if n == 502 else "")))
            with self.assertRaises(llm.RateLimitStop if n in (429, 502) else llm.LLMError):
                c.chat([])
            self.assertEqual(c._post.call_count, 1)


class LoopTest(V3Base):
    def test_atomic(self):
        first = combo("OXO", 1)
        r, _ = self.solve(first, combo("XXO", 3))
        self.assertEqual((r["final_choice"], r["flip_rejected"], r["gate_final"]), (3, [], []))
        self.assertEqual(r["statement_checks"]["ㄱ"]["verdict"], "X")
        for second in (combo("XXO", 4), combo("?XO", 3), combo("XXO", 3, uㄱ=DISSENT), combo("XXO", 3, uㄱ={**NEW, "quote": "틀린 인용"})):
            r, _ = self.solve(first, second)
            self.assertEqual(r["final_choice"], 1)
            self.assertTrue(r["flip_rejected"])
        r, _ = self.solve(combo("OOO", 2), combo("XOO", 2))
        self.assertEqual(r["final_choice"], 1)

    def test_batch(self):
        a, b = ("statute_lookup", {"law_name": "민법", "article": "제343조"}), ("statute_search", {"query": "보리밭"})
        box = self.box()
        h.run_tools_v03(call(a, a, b)["tool_calls"], box, 2)
        self.assertEqual([x["name"] for x in box.calls], [a[0], b[0]])
        self.assertEqual(box.executed_ok, 2)
        box = self.box()
        box.call_many([a, a], 10)
        self.assertEqual(box.executed_ok, 1)
        box.call_many([a], 2000)
        self.assertEqual(box.executed_ok, 1)

    def test_stop(self):
        for seq in ([FAIL], [EMPTY, EMPTY], [EMPTY, call(("statute_search", {"query": "다른없는낱말"}))]):
            r, script = self.solve(*seq, combo("XOO", 2))
            self.assertEqual(script.phases, ["tool"] * len(seq) + ["final"])
            self.assertIn("다음 응답이 마지막", script.sent[-1][-1])
            script = Script(*seq, qa(STATUTE))
            ask.solve_ask("민법 제454조의 요건은?", script, self.lib(base=None), max_turns=6, phases=True)
            self.assertEqual(script.phases, ["tool"] * len(seq) + ["final"])
            self.assertIn("다음 응답이 마지막", script.sent[-1][-1])

    def test_continue(self):
        box = self.box()
        key = "statute:민법:제343조"
        box.seen[key] = None
        for offset in (0, 20, 40):
            self.one(box, "read_source", source_key=key, offset=offset)
            self.assertEqual(box.stalled, 0)
        self.one(box, "read_source", source_key=key, offset=40)
        self.assertTrue(box.stop_tools)
        self.one(box, "statute_lookup", law_name="민법", article="제454조")
        self.assertEqual(box.stalled, 0)
        self.one(box, "statute_search", query="알수없는낱말")
        self.assertFalse(box.stop_tools)

    def test_continue_to_limit(self):
        reads = [call(("read_source", {"source_key": "precedent:2023다94001", "offset": n})) for n in (0, 50, 100, 150)]
        r, s = self.solve(*reads, combo("XOO", 2))
        self.assertEqual((r["turns"], s.phases), (5, ["tool"] * 4 + ["final"]))

    def test_zero(self):
        bare = combo("XOO", 2)
        r, s = self.solve(bare, bare, profile=ZERO)
        self.assertEqual((codes(r["gate_first"]), r["gate_final"], s.phases), (["no_evidence"], [], ["tool", "correction"]))
        self.assertEqual(s.sent[-1][-1], h.correction_text(r["gate_first"], h.read_plan(kt.Q_COMBO), ZERO.correction_tool_calls))
        for first in (combo("OOO", 2), combo("XOO", 2, uㄱ=DISSENT), combo("XOO", 2, uㄱ=OLD), combo("XOO", 2, uㄱ={**NEW, "quote": "오류"})):
            r, _ = self.solve(first, bare, profile=ZERO)
            self.assertNotIn("no_evidence", codes(r["gate_first"]))
        for seq in ([EMPTY, bare], [combo("XOO", 2, uㄱ=NEW, uㄴ=MILL, uㄷ=NEW)]):
            r, _ = self.solve(*seq, profile=ZERO)
            self.assertFalse(r["self_corrected"])

    def test_single(self):
        for neg, keys, want in ((False, "2345", True), (False, "1", False), (True, "1234", False), (True, "123", True), (True, "2345", True)):
            q = kt.Q_SINGLE if neg else {**kt.Q_SINGLE, "stem": "옳은 것은?"}
            f = single("XOOOO" if neg else "OXXXX", 1, **{"u" + k: NEW for k in keys})
            r, _ = self.solve(*([f, f] if want else [f]), profile=ZERO, q=q)
            self.assertEqual(r["self_corrected"], want)

    def test_borrow_limits(self):
        box = self.box()
        plan = {"refs": [{"law": "민법", "article": "제321조"}] * 8 + [{"law": "민법", "article": "제343조"}], "units": {}, "cases": [], "combo": {}}
        with mock.patch.object(box, "borrowed", return_value=[("민법", "제321조"), ("민법", "제322조")]) as get:
            text = h.recall_v03({}, plan, box, auto_borrowed=True)
        self.assertEqual(get.call_count, 1)
        self.assertEqual(text.count("준용: "), 1)
        self.assertEqual(list(box.seen), ["statute:민법:제321조", "statute:민법:제322조"])

    def test_borrow(self):
        plan = {"refs": [{"law": "민법", "article": "제343조"}] * 2, "units": {}, "cases": [], "combo": {}}
        self.assertNotIn("준용: ", h.recall_v03({}, plan, self.box()))
        box = self.box()
        text = h.recall_v03({}, plan, box, auto_borrowed=True)
        self.assertEqual(text.count("준용: "), 2)
        self.assertEqual(set(box.seen), {f"statute:민법:제{n}조" for n in (343, 249, 250)})
        with mock.patch.object(h, "RECALL_BUDGET", 130):
            box = self.box()
            self.assertLessEqual(len(h.recall_v03({}, plan, box, auto_borrowed=True)), 130)
            self.assertEqual(list(box.seen), ["statute:민법:제343조"])


class MutationTest(unittest.TestCase):
    def test_guards(self):
        box = h.ToolBoxV3
        cases = [
            (run_ab, "open_material", " and not a.index", "", "ContractTest.test_explicit_base"),
            (profile, "load_profile", 'd["evidence_gate"], phases', '"ask" if path.stem == "deepseek" else d["evidence_gate"], phases', "ContractTest.test_defaults"),
            (run_ab, "main", "if a.evidence_gate:", "if False:", "ContractTest.test_defaults"),
            (common, "ask_sentence", "경우|사례|", "", "ParseTest.test_question"),
            (common, "ask_sentence", "asks[-1].strip()", '""', "ParseTest.test_question"),
            (common, "classify_ask", "만으로", "무조건", "ParseTest.test_groups"),
            (common, "classify_ask", " and statements(stem_text)", "", "ParseTest.test_groups"),
            (llm.ChatClient, "chat", "omit_next = True", "omit_next = False", "RetryTest.test_local"),
            (llm.ChatClient, "chat", 'fmt != "text" and re.search', "re.search", "RetryTest.test_bounded"),
            (llm.ChatClient, "chat", "not 500 <= code < 600", "False", "RetryTest.test_bounded"),
            (llm.ChatClient, "chat", "list(RETRY_WAIT)", "[0] * 3", "RetryTest.test_bounded"),
            (h, "parse_jobs", "if (name, args) not in jobs:", "if True:", "LoopTest.test_batch"),
            (box, "_call", " or key in self._batch", "", "LoopTest.test_batch"),
            (box, "read_source", "if end > offset:", "if False:", "LoopTest.test_continue"),
            (box, "call_many", "self.progress() == before", "False", "LoopTest.test_stop"),
            (ask, "solve_ask", "if box.stop_tools:", "if False:", "LoopTest.test_stop"),
            (h, "recall_v03", 'plan["refs"][:8]', 'plan["refs"]', "LoopTest.test_borrow_limits"),
            (h, "recall_v03", "if auto_borrowed:", "if True:", "LoopTest.test_borrow"),
            (h, "recall_v03", "box.borrowed(r)[:2]", "box.borrowed(r)", "LoopTest.test_borrow"),
            (h, "recall_v03", "key not in box.seen and room_for(len(line) + len(SEP))", "True", "LoopTest.test_borrow"),
        ]
        for old, new, test in [
            ("box.progress() > before", "False", "continue_to_limit"),
            ("if calls and box.stop_tools:", "if False:", "stop"),
            ("restored is None and ", "", "atomic"),
            ("restored is None", "False", "atomic"),
            ('not any(p["code"] != "no_evidence" for p in errors)', "True", "atomic"),
            ('all(c["verdict"] in ("O", "X") for c in raw_new.values())', "True", "atomic"),
            (" and not box.calls", "", "zero"),
            (" and not second and not box.calls", " and not box.calls", "zero"),
            ("not (logic or bad_quotes or authority)", "not (bad_quotes or authority)", "zero"),
            ("not (logic or bad_quotes or authority)", "not (logic or authority)", "zero"),
            ("not (logic or bad_quotes or authority)", "not (logic or bad_quotes)", "zero"),
            ('plan["combo"] or chosen', "chosen", "zero"),
            ("chosen in bare", "False", "single"),
            ("len(bare) >= 2", "len(bare) >= 1", "single"),
            ('plan["polarity"] == "incorrect" and len(bare)', "len(bare)", "single"),
        ]:
            cases.append((h, "solve_harness_v03", old, new, "LoopTest.test_" + test))
        mu.check(self, __name__, [(row[2], lambda row=row: mu.source(*row[:4]), [row[4]]) for row in cases])
