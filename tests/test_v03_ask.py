"""oyer ask 의 시험: 세 모드, 인용 대조와 교정, 판례변경, 모른다고 멈추기, 주소 검사, 단발·일괄·이어 하기. 합성 자료와 정해 둔 응답만 쓴다(망·모델 없음)."""

import contextlib
import http.server
import io
import json
import pathlib
import re
import sys
import tempfile
import unittest
import urllib.request
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

from mock_law import memory_http
import v03_fixture as fx  # noqa: E402
import v03_kit as kt  # noqa: E402
import v03_mutate as mu  # noqa: E402
from test_v03_harness import Script, call  # noqa: E402
from test_v03_library import LibBase  # noqa: E402
from test_v03_search import HashEncoder  # noqa: E402

from oyer_harness import ask, cli, donate, llm  # noqa: E402

FIELD = "보리밭 사용권을 넘기려면 밭 주인의 서면 동의가 필요한가?"
STATUTE = {"source_key": "statute:민법:제454조", "quote": "보리밭 사용권의 양도는 밭 주인의 동의가 있어야 효력이 있다", "relevance": "동의가 요건이라는 조문"}
NEW = {"source_key": "precedent:2011다90002", "quote": fx.NEW_RULE, "relevance": "묵시적 동의로 충분하다는 판례"}
OLD = {"source_key": "precedent:2001다90001", "quote": fx.OLD_RULE, "relevance": "서면 동의가 필요하다는 판례"}
FAKE = {"source_key": "statute:민법:제454조", "quote": "보리밭 사용권은 서면 동의 없이는 결코 넘길 수 없다", "relevance": "지어낸 구절"}
DISSENT = {"source_key": "precedent:2011다90002", "quote": "보리밭 사용권은 양도할 수 없는 일신전속의 권리이므로", "relevance": "양도할 수 없다는 근거"}
READ_OLD = call(("case_text", {"case_no": "2001다90001"}))
DROP = object()


def qa(*cites, **over):
    d = {"conclusion": "묵시적 동의로도 충분하다.", "reasoning": "조문은 동의만 요구한다.", "citations": list(cites), "exceptions_or_caveats": "없음", "confidence": "high"} | over
    return {k: v for k, v in d.items() if v is not DROP}


def study(*cites, **over):
    return qa(*cites, **{"key_issues": ["동의에 방식이 있는가"], "statute_vs_precedent": "조문은 방식을 말하지 않는다.", "check_questions": [{"question": "동의가 없으면?", "answer": "효력이 없다."}]} | over)


def adversarial(*cites, **over):
    return {"plaintiff_view": "동의가 없었다.", "defendant_view": "묵시적 동의가 있었다.", "judge_synthesis": "동의는 양수인이 증명한다.", "citations": list(cites), "exceptions_or_caveats": "없음", "confidence": "medium"} | over


FORMS = {"qa": qa, "study": study, "adversarial": adversarial}


class SolveCase(LibBase):
    def solve(self, *replies, question=FIELD, **kw):
        self.llm = Script(*replies)
        lib = self.lib(**{"base": None} | {k: kw.pop(k) for k in ("base", "retrieval") if k in kw})
        r = ask.solve_ask(question, self.llm, lib, **kw)
        self.assertEqual(self.llm.replies, [], "쓰지 않은 응답이 남았다")
        return r

    def codes(self, r, which="gate_final"):
        return [p["code"] for p in r[which]]

    def said(self, i=-1):
        """i 번째로 보낸 메시지 묶음의 마지막 글."""
        return self.llm.sent[i][-1]


class ModeTest(SolveCase):
    def test_each_mode_answers_with_verified_quotes(self):
        for mode, make in FORMS.items():
            with self.subTest(mode):
                r = self.solve(call(("statute_lookup", {"law_name": "민법", "article": "제454조"})), make(STATUTE, NEW), mode=mode)
                self.assertEqual((r["all_verified"], r["self_corrected"], r["turns"], r["unverified_quotes"]), (True, False, 2, []))
                self.assertEqual([c["source_key"] for c in r["answer"]["citations"]], [STATUTE["source_key"], NEW["source_key"]])
                self.assertEqual(r["answer"]["citations"][1]["title"], "대법원 2011-06-23 선고 2011다90002 모의")
                self.assertEqual(r["answer"]["citations"][1]["url"], "https://www.law.go.kr/x?2011다90002")
                self.assertEqual(set(r["answer"]), {*ask.FIELDS[mode], "citations", "confidence"})
                self.assertIn(ask.FORMS[mode], self.llm.sent[0][1])
                self.assertIn(ask.ROLE[mode], self.llm.sent[0][0])

    def test_required_fields_are_asked_for_once(self):
        for mode, make in FORMS.items():
            for field in (*ask.FIELDS[mode], "confidence"):
                with self.subTest(mode=mode, field=field):
                    r = self.solve(make(STATUTE, **{field: ""}), make(STATUTE), mode=mode)
                    self.assertEqual((self.codes(r, "gate_first"), self.codes(r)), (["missing_field"], []))
                    self.assertIn(field, r["gate_first"][0]["message"])

    def test_the_prompt_names_five_tools_and_the_dates(self):
        self.solve(qa(STATUTE))
        text = self.llm.sent[0][0]
        self.assertEqual(re.findall(r"^- (\w+) \{", text, re.M), list(ask.TOOLS))
        self.assertIn("2026-01-01 앞에 선고된 판례와 2026-01-06 에 시행 중인 조문만", text)
        self.assertNotIn("선지", self.llm.sent[0][1])
        self.assertIn("[질문 1]", self.llm.sent[0][1])

    def test_loose_shapes_are_read(self):
        r = self.solve(study(STATUTE, key_issues="쟁점 하나", check_questions=["질문만 적음"], confidence="높음", conclusion="결론\x1b[31m 빨강"), mode="study")
        self.assertEqual((r["answer"]["key_issues"], r["answer"]["check_questions"]), (["쟁점 하나"], [{"question": "질문만 적음", "answer": ""}]))
        self.assertEqual((r["answer"]["confidence"], r["answer"]["conclusion"]), ("high", "결론[31m 빨강"))  # 화면을 조종하는 글자는 지운다

    def test_turns_are_bounded_and_the_last_one_is_told(self):
        jobs = [call(("precedent_search", {"query": q})) for q in ("보리밭 동의", "물레방아 수문", "염전 지붕")]
        r = self.solve(*jobs, qa(STATUTE))
        self.assertEqual(r["turns"], 4)
        self.assertIn("다음 응답이 마지막이다", self.said())
        r = self.solve(jobs[0], jobs[1], qa(STATUTE), max_turns=2)  # 마지막 응답도 도구 호출이면 교정에서 답을 받는다
        self.assertEqual((self.codes(r, "gate_first"), self.codes(r), len(r["tool_calls"])), (["no_final_answer"], [], 1))
        r = self.solve(("{\"concl", "length"), qa(STATUTE))
        self.assertIn("길이 상한", self.said())

    def test_phases_only_with_a_profile(self):
        self.solve(READ_OLD, qa(FAKE), qa(STATUTE), max_turns=2, phases=True)
        self.assertEqual(self.llm.phases, ["tool", "final", "correction"])
        self.solve(qa(STATUTE))
        self.assertEqual(self.llm.phases, [None])


class ToolTest(SolveCase):
    def box(self):
        return ask.AskBox(self.lib(base=None))

    def test_case_text_reads_by_number(self):
        b = self.box()
        ok, text = b._call("case_text", {"case_no": "2001다90001", "query": "동의"}, 2000)
        self.assertTrue(ok)
        self.assertIn("[⚠️ 판례변경됨: 2011다90002]", text)
        self.assertIn("precedent:2001다90001", b.seen)
        ok, text = b._call("case_text", {"case_no": "2099다1", "query": "보리밭 동의"}, 2000)
        self.assertEqual((ok, text), (False, "자료에 없는 사건번호. 근거로 쓰지 않는다"))  # 다른 판결을 찾아 대신 주지 않는다
        for bad in (None, {}, {"case_no": ""}, {"case_no": 3}, {"case_no": "2001다90001", "x": 1}):
            self.assertFalse(b._call("case_text", bad, 2000)[0], bad)

    def test_other_tools_are_refused(self):
        for name in ("vexations_check", "verify_quote", None, ["x"]):
            ok, text = self.box()._call(name, {"query": "보리밭"}, 2000)
            self.assertFalse(ok)
            self.assertIn("case_text", text)

    def test_a_number_in_the_question_that_is_not_there(self):
        self.solve(qa(STATUTE), question=FIELD + " 대법원 2099다1 판결은 어떤가?")
        self.assertIn("[질문의 사건번호 2099다1] 자료에 없는 사건번호", self.llm.sent[0][1])


class GateTest(SolveCase):
    def test_a_made_up_quote_is_corrected_once(self):
        r = self.solve(qa(STATUTE, FAKE), qa(STATUTE))
        self.assertEqual((r["self_corrected"], r["all_verified"], self.codes(r, "gate_first"), r["turns"]), (True, True, ["quote_mismatch"], 2))
        self.assertIn("원문에서 가까운 곳", self.said())
        self.assertEqual(r["first_answer"]["citations"][1]["quote"], FAKE["quote"])

    def test_a_quote_still_wrong_is_taken_out(self):
        r = self.solve(qa(STATUTE, FAKE), qa(STATUTE, FAKE))
        self.assertEqual((r["all_verified"], r["grounded"], r["turns"]), (False, True, 2))
        self.assertEqual([c["quote"] for c in r["answer"]["citations"]], [STATUTE["quote"]])
        self.assertEqual([(c["quote"], c["reason"]) for c in r["unverified_quotes"]], [(FAKE["quote"], "quote_mismatch")])

    def test_what_was_not_read_cannot_be_cited(self):
        far = {"source_key": "precedent:2023다94001", "quote": fx.LONG[0], "relevance": "읽지 않은 판결"}
        r = self.solve(qa(STATUTE, far), qa(STATUTE), question="민법 제454조의 요건은?")
        self.assertEqual(self.codes(r, "gate_first"), ["not_consulted"])
        r = self.solve(qa(STATUTE, {**STATUTE, "quote": ""}), qa(STATUTE))
        self.assertEqual(self.codes(r, "gate_first"), ["quote_empty"])

    def test_a_case_from_memory_is_caught(self):
        r = self.solve(qa(STATUTE, reasoning="대법원 2017다54321 판결도 같다."), qa(STATUTE))
        self.assertEqual(self.codes(r, "gate_first"), ["unseen_case"])
        r = self.solve(qa(STATUTE, reasoning="질문의 2099다1 판결은 자료에 없다."), question=FIELD + " 2099다1 은?")
        self.assertEqual(self.codes(r), [])

    def stays_unseen(self, r):
        self.assertIn("unseen_case", self.codes(r))
        self.assertFalse(r["all_verified"])

    def test_repeating_a_made_up_case_does_not_make_it_seen(self):
        """교정 문구와 도구의 오류는 모델이 적은 번호를 되읊는다. 그것을 본 번호로 치지 않는다."""
        ghost = "2017다54321"
        stubborn = qa(STATUTE, reasoning=f"대법원 {ghost} 판결도 같다.")
        r = self.solve(stubborn, stubborn)
        self.assertIn(ghost, self.said())  # 되읊기는 한다
        self.stays_unseen(r)
        far = {"source_key": "precedent:2023다94001", "quote": fx.LONG[0], "relevance": "읽지 않은 판결"}
        r = self.solve(qa(STATUTE, far), qa(STATUTE, reasoning="2023다94001 판결도 같다."), question="민법 제454조의 요건은?")
        self.assertEqual(self.codes(r, "gate_first"), ["not_consulted"])
        self.stays_unseen(r)
        for job in (("statute_lookup", {"law_name": ghost, "article": "제1조"}), ("statute_search", {"query": "보리밭", "law_name": ghost}), (f"{ghost} 읽기", {}), ("read_source", {"source_key": f"statute:{ghost}:제1조"}),
                    ("case_text", {"case_no": ghost}), ("precedent_search", {"query": f"보리밭 {ghost}"})):
            with self.subTest(job[0]):
                self.stays_unseen(self.solve(call(job), stubborn, stubborn))

    def test_a_case_the_tools_showed_is_seen(self):
        r = self.solve(call(("case_text", {"case_no": "2023다94001"})), qa(STATUTE, reasoning="2023다94001 판결도 같다."), question="민법 제454조의 요건은?")
        self.assertEqual(self.codes(r), [])
        r = self.solve(call(("case_text", {"case_no": "2015다99999"})), qa(STATUTE, reasoning="2015다99999 판결은 본문이 자료에 없다."), question="민법 제454조의 요건은?")
        self.assertEqual(self.codes(r), [])  # 본문은 없어도 목록과 재인용으로 자료가 보여 준 번호다

    def test_a_ruling_only_in_the_old_database(self):
        swan = {"source_key": f"precedent:{kt.ONLY_BASE}", "quote": kt.SWAN, "relevance": "선장의 의무"}
        r = self.solve(qa(swan), question=f"{kt.ONLY_BASE} 판결에서 선장의 의무는?", base=self.k.base)
        self.assertEqual((self.codes(r), r["answer"]["citations"][0]["title"], r["answer"]["citations"][0]["url"]), ([], f"대법원 2013-03-03 선고 {kt.ONLY_BASE} 모의", None))

    def test_a_dissent_needs_its_name(self):
        r = self.solve(qa(STATUTE, DISSENT), qa(STATUTE, DISSENT))
        self.assertEqual((self.codes(r, "gate_first"), self.codes(r)), (["not_law_source"], ["not_law_source"]))
        self.assertEqual([c["reason"] for c in r["unverified_quotes"]], ["not_law_source"])
        r = self.solve(adversarial(STATUTE, {**DISSENT, "relevance": "원고: 반대의견이 든 논거"}), mode="adversarial")
        self.assertEqual((self.codes(r), r["answer"]["citations"][1]["opinion"]), ([], "반대의견"))

    def test_a_broken_correction_keeps_the_first_answer(self):
        r = self.solve(qa(STATUTE, FAKE), "못 고치겠다")
        self.assertEqual((r["answer"]["conclusion"], self.codes(r), len(r["answer"]["citations"])), ("묵시적 동의로도 충분하다.", ["quote_mismatch"], 1))
        r = self.solve("답", "답", "답", "답", "답")
        self.assertEqual((r["answer"], self.codes(r), r["grounded"], r["abstained"]), (None, ["no_final_answer"], False, False))


class OverruledTest(SolveCase):
    def test_silence_about_the_change_is_corrected(self):
        for mode, make in FORMS.items():
            with self.subTest(mode):
                told = {**OLD, "relevance": "2011다90002 전원합의체 판결로 변경되기 전의 입장"}
                r = self.solve(READ_OLD, make(OLD), make(told, NEW), mode=mode)
                self.assertEqual((self.codes(r, "gate_first"), self.codes(r)), (["overruled_source"], []))
                self.assertIn(fx.NEW_RULE, self.said())  # 바꾼 판결의 요지를 함께 보인다
                self.assertEqual([c["overruled_by"] for c in r["answer"]["citations"]], [["2011다90002"], []])

    def test_still_silent_is_flagged(self):
        r = self.solve(READ_OLD, qa(OLD), qa(OLD))
        self.assertEqual((r["all_verified"], self.codes(r), r["overruled_seen"]), (False, ["overruled_source"], {"precedent:2001다90001": ["2011다90002"]}))

    def test_named_only_in_the_text(self):
        r = self.solve(READ_OLD, qa(STATUTE, reasoning="대법원 2001다90001 판결에 따라 서면 동의가 필요하다."), qa(STATUTE))
        self.assertEqual(self.codes(r, "gate_first"), ["overruled_source"])

    def test_a_dropped_quote_does_not_tell_the_change(self):
        """답에서 빠질 인용의 relevance 에만 적힌 변경 사실은 읽는 사람에게 닿지 않는다."""
        lost = {**NEW, "quote": "보리밭은 아무나 마음대로 넘길 수 있다고 할 것이다", "relevance": "변경된 판례"}
        r = self.solve(READ_OLD, qa(OLD, lost), qa(OLD, lost))
        for which in ("gate_first", "gate_final"):
            self.assertEqual(self.codes(r, which), ["quote_mismatch", "overruled_source"])
        self.assertIn(fx.NEW_RULE, self.said())
        r = self.solve(READ_OLD, qa(STATUTE, {**lost, "relevance": "2001다90001 을 인용한 판결"}), qa(STATUTE))
        self.assertEqual(self.codes(r, "gate_first"), ["quote_mismatch"])  # 답에 남지 않을 옛 판례까지 따지지 않는다

    def test_the_replacing_case_shown_in_the_correction_is_seen(self):
        """바꾼 판결은 교정 때 자료에서 꺼내 보인 것이라 답에 적어도 된다. 함께 되읊은 옛 번호는 아니다."""
        q = "민법 제249조의 요건은?"
        old = "2001다90001 판결에 따른다."
        good = {"source_key": "statute:민법:제249조", "quote": "평온, 공연하게 동산을 양수한 자가 선의이며 과실없이", "relevance": "요건"}
        r = self.solve(qa(good, reasoning=old), qa(good, reasoning="2011다90002 판결이 종전 판례를 변경하였다."), question=q)
        self.assertNotIn("다9000", self.llm.sent[0][1])  # 자동 조회에는 두 판결이 다 없었다
        self.assertEqual((self.codes(r, "gate_first"), self.codes(r)), (["overruled_source", "unseen_case"], []))
        r = self.solve(qa(good, reasoning=old), qa(good, reasoning=old), question=q)
        self.assertEqual(self.codes(r), ["overruled_source", "unseen_case"])  # 교정 문구가 되읊었다고 옛 번호가 본 것이 되지 않는다
        r = self.solve(qa(good, reasoning="2001다90001, 2011다90002 판결 참조."), qa(good), question=q)
        self.assertEqual(self.codes(r, "gate_first"), ["overruled_source", "unseen_case"])
        self.assertIn("2011다90002", r["gate_first"][1]["message"])  # 이번 검사에서 꺼낸 것이 이번 답을 덮어 주지 않는다

    def test_what_counts_as_telling(self):
        a = lambda text, *c: ask.normalize(qa(*(c or [OLD]), reasoning=text), "qa")  # noqa: E731
        for text, ok in (("2001다90001 판결은 전원합의체 판결로 변경되었다.", True), ("대법원 2011. 6. 23. 선고 2011다90002 판결이 종전 입장을 바꾸었다.", True), ("종전 판례를 폐기한 2011다90002 판결에 따른다.", True),
                         ("2001다90001 판결(대법원 2001. 3. 15. 선고)은 그 뒤 변경되었다.", True),
                         ("이 쟁점은 2011다90002 로도 변경되지 않은 부분이다.", True), ("2001다90001 판결은 변경된 적이 없다.", False), ("2001다90001 판결은 변경되지 않았다.", False), ("계약을 변경하였다.", False),
                         ("계약을 변경하였다. 2001다90001 판결을 본다.", False), ("2001다90001, 2011다90002 판결 참조.", False), ("", False)):
            self.assertEqual(ask.tells_change(a(text), "2001다90001", ["2011다90002"]), ok, text)
        self.assertTrue(ask.tells_change(a("", {**OLD, "relevance": "지금은 바뀐 판례"}), "2001다90001", ["2011다90002"]))
        self.assertFalse(ask.tells_change(a("", OLD, {**STATUTE, "relevance": "계약 변경의 요건"}), "2001다90001", ["2011다90002"]))


class UnknownTest(SolveCase):
    def test_saying_unknown_is_accepted(self):
        for mode, make in FORMS.items():
            r = self.solve(make(confidence="low", **{ask.HEAD[mode]: "확인하지 못함. 맞는 판례를 찾지 못했다."}), mode=mode)
            self.assertEqual((r["abstained"], r["grounded"], r["self_corrected"], r["answer"]["confidence"], r["all_verified"]), (True, False, False, "low", False))

    def test_no_source_and_no_admission(self):
        for first in (qa(), qa(confidence="low"), qa(conclusion="확인하지 못함")):  # 말과 확신도가 둘 다 맞아야 한다
            r = self.solve(first, qa())
            self.assertEqual((self.codes(r, "gate_first"), self.codes(r), r["abstained"]), (["no_citations"], ["no_citations"], False))
            self.assertEqual((r["answer"]["confidence"], r["model_confidence"]), ("low", "high"))  # 확인된 인용이 없으면 확신도를 낮춘다

    def test_unknown_is_judged_by_what_the_model_said(self):
        """확신도를 낮춘 뒤의 값이나, 틀린 인용을 달고 적은 '확인하지 못' 은 모른다고 멈춘 것이 아니다."""
        for cites, conf in (((FAKE,), "high"), ((), "high"), ((FAKE,), "low")):
            a = qa(*cites, conclusion="예외는 확인하지 못했으나 동의가 필요하다.", confidence=conf)
            r = self.solve(a, a)
            self.assertEqual((r["abstained"], r["grounded"], r["answer"]["confidence"], r["all_verified"]), (False, False, "low", False), (cites, conf))
            row = {"id": "q1", "question": FIELD, "mode": "qa", "status": "ok", "cutoff": "", "law_as_of": "", **r}
            self.assertIn("확인되지 않은 모델의 말이다", ask.section(row))

    def test_all_quotes_rejected(self):
        r = self.solve(qa(FAKE), qa(FAKE))
        self.assertEqual((r["grounded"], r["answer"]["citations"], r["answer"]["confidence"]), (False, [], "low"))


class AddressTest(unittest.TestCase):
    LOCAL = ("http://localhost:8080/v1", "http://LOCALHOST/v1", "http://127.0.0.1:8080/v1", "http://127.8.8.8", "http://[::1]:8080/v1", *(f"http://{ask.ipaddress.IPv4Address(bytes(octets))}/v1"
             for octets in ((10, 1, 2, 3), (172, 16, 0, 1), (172, 31, 255, 255),
                            (192, 168, 0, 9), (100, 64, 0, 1), (100, 127, 255, 254))))
    PUBLIC = ("http://127.0.0.1.evil.com/v1", "http://localhost.evil.com", "http://evil.com/127.0.0.1", "https://api.example.com/v1", "http://8.8.8.8/v1", "http://172.32.0.1", "http://172.15.255.255", "http://100.63.255.255",
              "http://100.128.0.1", "http://192.169.0.1", "http://11.0.0.1", "http://0.0.0.0:8080", "http://169.254.169.254", "http://2130706433", "http://0x7f.0.0.1", "http://127.1", "http://127.0.0.01", "http://localhost.",
              "http://[::ffff:8.8.8.8]/v1", "http://[2001:db8::1]", "http://[::1%25lo0]/", "http://[fe80::1]", "http://myserver:8080/v1", "http://127.0.0.1。evil.com")
    # § 은 골뱅이다. 공개 게이트가 메일 주소로 읽지 않게 끊어 적는다
    BROKEN = tuple(u.replace("§", chr(64)) for u in ("file:///etc/hosts", "ftp://127.0.0.1", "127.0.0.1:8080/v1", "", "http://", "http://127.0.0.1§evil.com/v1", "http://evil.com§127.0.0.1/v1", "http://user:pw§localhost/v1", "http://127.0.0.1\\§evil.com", "http://127.0.0.1:80\\.evil.com",
              "http://evil.com#§127.0.0.1", "http://evil.com?§127.0.0.1", "http://127.0.0.1#x", "http://127.0.0.1?x=1", "http://127.0.0.1:99999", "http://127.0.0.1:x", "http://[::1", "http://127.0.0.1\t.evil.com", "http://127.0.0.1\n", " http://127.0.0.1"))

    def test_local_only(self):
        for u in self.LOCAL:
            self.assertIsNone(ask.url_problem(u, True), u)
        for u in (*self.PUBLIC, *self.BROKEN):
            self.assertIsNotNone(ask.url_problem(u, True), u)

    def test_without_the_flag_public_servers_are_fine_but_not_odd_urls(self):
        for u in ("https://api.example.com/v1", "http://myserver:8080/v1", *self.LOCAL):
            self.assertIsNone(ask.url_problem(u, False), u)
        for u in self.BROKEN:
            self.assertIsNotNone(ask.url_problem(u, False), u)

    def test_no_proxy_and_no_redirect(self):
        """사설망의 서버가 다른 주소로 넘기거나 환경에 프록시가 있어도 질문이 그리로 가지 않는다."""
        got = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                got.append(self.path)
                self.send_response(int(self.path.split("/")[1]))
                self.send_header("Location", "/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = lambda self: (got.append("GET " + self.path), self.send_error(500))  # noqa: E731

            def log_message(self, *a):
                pass

        with memory_http(H) as base:
            with mock.patch.dict("os.environ", {"http_proxy": "http://127.0.0.1:9", "no_proxy": ""}):
                for code in (301, 302, 303, 307, 308):
                    c = llm.ChatClient(f"{base}/{code}", "m", opener=ask.local_opener(), sleep=lambda s: None)
                    with self.assertRaisesRegex(llm.LLMError, f"HTTP {code}"):
                        c.chat([{"role": "user", "content": "비밀"}])
        self.assertEqual(got, [f"/{code}/chat/completions" for code in (301, 302, 303, 307, 308)])


class CliCase(LibBase):
    def setUp(self):
        super().setUp()
        (self.d / "index").mkdir()
        self.k.index.rename(self.d / "index" / "legal_search_20260101.db")
        (self.d / "archive").mkdir()
        self.k.archive.rename(self.d / "archive" / "legal_archive.db")
        self.k.vectors.rename(self.d / "vectors")

    def go(self, *argv, stdin="", client=None):
        """(종료 코드, 표준 출력, 표준 오류). client 를 주면 그것이 모델이다."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as s:
            s.enter_context(contextlib.redirect_stdout(out))
            s.enter_context(contextlib.redirect_stderr(err))
            s.enter_context(mock.patch.object(sys, "stdin", io.StringIO(stdin)))
            s.enter_context(mock.patch.dict("os.environ", {"OYER_DATA_ROOT": str(self.d)}))
            if client:
                s.enter_context(mock.patch.object(ask, "make_client", lambda a, p: client))
            code = cli.main(["ask", *map(str, argv)])
        return code, out.getvalue(), err.getvalue()

    def battery(self, *rows, name="q.jsonl"):
        p = self.d / name
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return p

    def rows(self, path):
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


Q = "민법 제454조에서 " + FIELD


class CliTest(CliCase):
    def test_mock_end_to_end_in_every_mode(self):
        for mode in ask.MODES:
            with self.subTest(mode):
                code, out, _ = self.go(Q, "--mode", mode, "--mock", "--local-only")
                self.assertEqual(code, 0)
                for k in ask.FIELDS[mode]:
                    self.assertIn(f"## {ask.LABELS[k]}\n", out)
                self.assertEqual(out.rstrip("\n").split("\n")[-1], f"*{ask.DISCLAIMER}*")
                self.assertIn("모의 실행이다", out)
                d = json.loads(self.go(Q, "--mode", mode, "--mock", "--json")[1])
                r = d["rows"][0]
                self.assertEqual((r["status"], r["self_corrected"], r["all_verified"], [p["code"] for p in r["gate_first"]]), ("ok", True, True, ["quote_mismatch"]))
                self.assertEqual([c["name"] for c in r["tool_calls"]], ["statute_lookup", "precedent_search"])
                self.assertEqual((d["disclaimer"], r["cutoff"], r["law_as_of"]), (ask.DISCLAIMER, "2026-01-01", "2026-01-06"))

    def test_mock_admits_when_there_is_no_statute(self):
        import sqlite3
        db = sqlite3.connect(self.d / "index" / "legal_search_20260101.db")
        with contextlib.closing(db), db:
            db.execute("DELETE FROM statutes")
        code, out, _ = self.go("보리밭", "--mock")
        self.assertEqual(code, 0)
        self.assertIn("**확인하지 못함: 원문으로 확인된 근거가 없다.**\n", out)
        self.assertIn("확신도 낮음(확인된 인용이 없어 낮춤)", out)

    def test_ways_to_ask(self):
        for argv, text in (((Q,), ""), (("--question", Q), ""), (("-",), Q + "\n"), (("--question", "-"), Q)):
            r = json.loads(self.go(*argv, "--mock", "--json", stdin=text)[1])["rows"][0]
            self.assertEqual(r["question"], Q)
        for argv in ((), (Q, "--question", Q), ("  ",), ("-",)):
            self.assertEqual(self.go(*argv, "--mock")[0], 2, argv)

    def test_local_only_stops_before_anything_is_read(self):
        for url in ("http://127.0.0.1.evil.com/v1", "http://8.8.8.8/v1", "file:///etc/hosts", "http://127.0.0.1" + "@" + "evil.com/v1"):
            with mock.patch.object(ask, "open_library", side_effect=AssertionError), mock.patch.object(ask, "read_questions", side_effect=AssertionError):
                for more in ((), ("--mock",)):
                    code, out, err = self.go(Q, "--local-only", "--base-url", url, *more)
                    self.assertEqual((code, out), (2, ""), url)
                    self.assertIn("--base-url", err)

    def test_local_only_client_gets_the_closed_opener(self):
        ap = cli.parser()
        with mock.patch.object(ask, "local_opener", return_value="닫힌 문") as o:
            self.assertEqual(ask.make_client(ap.parse_args(["ask", "q", "--local-only"]), None)._open, "닫힌 문")
            ask.make_client(ap.parse_args(["ask", "q"]), None)
        self.assertEqual(o.call_count, 1)

    def test_options_are_not_abbreviated(self):
        with self.assertRaises(SystemExit) as e:
            self.go(Q, "--mock", "--local")
        self.assertEqual(e.exception.code, 2)
        with self.assertRaises(SystemExit):
            self.go(Q, "--mock", "--max-turns", "0")

    def test_dates_come_from_the_index(self):
        code, _, err = self.go(Q, "--mock", "--exam", "bar16")
        self.assertEqual(code, 2)
        self.assertIn("bar16", err)
        code, _, err = self.go(Q, "--mock", "--exam", "bar16", "--index", self.d / "index" / "legal_search_20260101.db")
        self.assertEqual((code, "회차의 2027-01-01 와 다르다" in err), (2, True))
        self.assertEqual(self.go(Q, "--mock", "--exam", "bar15")[0], 0)
        (self.d / "index" / "legal_search_20270101.db").write_text("색인이 아니다", encoding="utf-8")
        code, _, err = self.go(Q, "--mock")  # 상한이 가장 늦은 것을 고른다
        self.assertEqual((code, "legal_search_20270101.db" in err), (2, True))
        self.assertEqual(self.go(Q, "--mock", "--index", self.d / "없음.db")[0], 2)
        self.assertEqual(self.go(Q, "--mock", "--vectors", self.d)[0], 2)

    def test_vectors_with_an_encoder(self):
        with mock.patch.object(ask, "open_encoder", lambda index, model, device: HashEncoder()):
            code, out, _ = self.go(Q, "--mock", "--encoder", self.d)
        self.assertEqual((code, ask.NO_ENCODER in out), (0, False))
        self.assertIn(ask.NO_ENCODER, self.go(Q, "--mock")[1])

    def test_profile_and_turns(self):
        seen = {}

        def solve(q, client, lib, **kw):
            seen.update(kw)
            raise llm.LLMError("그만")

        with mock.patch.object(ask, "solve_ask", solve):
            for argv, want in (((), (4, 6, False)), (("--max-turns", 7), (7, 6, False)), (("--profile", "qwen4"), (5, 4, True)), (("--profile", "qwen4", "--max-turns", 2), (2, 4, True))):
                self.assertEqual(self.go(Q, "--mock", *argv)[0], 1)
                self.assertEqual((seen["max_turns"], seen["calls_per_turn"], seen["phases"]), want)
        self.assertEqual(self.go(Q, "--mock", "--profile", "qwen4", "--model", "x")[0], 2)

    def test_output_warns_about_what_it_shows(self):
        old = Script(READ_OLD, qa(OLD, FAKE), qa(OLD, FAKE))
        code, out, _ = self.go(Q, "--out-md", self.d / "a.md", client=old)
        self.assertEqual(code, 0)
        for w in ("[⚠️ 판례변경됨: 2011다90002]", "주의: 자동 검사를 통과하지 못한 곳이 있다", "## 확인되지 않아 뺀 인용", "조회한 판례 가운데 변경된 것: 2001다90001 → 2011다90002", "교정 1회"):
            self.assertIn(w, out)
        self.assertEqual((self.d / "a.md").read_text(encoding="utf-8"), out)
        self.assertEqual(self.go(Q, "--mock", "--out-md", self.d / "a.md")[0], 2)  # 있는 파일을 덮어쓰지 않는다
        _, out, _ = self.go(Q, client=Script(qa(), qa()))
        self.assertIn("확인되지 않은 모델의 말이다", out)
        _, out, _ = self.go(Q, client=Script(qa(STATUTE, reasoning="민법 제455조도 본다.")))
        self.assertIn("원문을 조회하지 않은 조문: 민법 제455조", out)

    def test_server_trouble(self):
        class Bad:
            model = "bad"

            def __init__(self, e):
                self.e = e

            def chat(self, *a, **k):
                raise self.e

        for e, want in ((llm.LLMError("깨짐"), 1), (llm.LLMFatal("HTTP 401"), 2), (llm.RateLimitStop("HTTP 429"), 42)):
            code, out, err = self.go(Q, client=Bad(e))
            self.assertEqual(code, want)
            self.assertIn(str(e), out + err)


class BatchTest(CliCase):
    A, B = {"id": "a", "question": Q}, {"id": "b", "area": "민법", "question": "물레방아 공동 사용자는 수로를 정비해야 하는가?"}

    def test_batch_and_resume(self):
        qs, out, md = self.battery(self.A, self.B), self.d / "o" / "a.jsonl", self.d / "a.md"

        class Flaky(ask.MockClient):
            def chat(self, messages, phase=None):
                if "물레방아 공동 사용자는 수로" in messages[1]["content"]:
                    raise llm.LLMTransient("끊김")
                return super().chat(messages, phase)

        run = ("--questions-file", qs, "--out-jsonl", out, "--out-md", md, "--mock")
        code, text, err = self.go(*run, client=Flaky())
        self.assertEqual((code, [r["status"] for r in self.rows(out)]), (1, ["ok", "error"]))
        self.assertIn("질문 2개 가운데 1개에 답했다", text)
        self.assertIn("a: 검사 통과", err)
        self.assertTrue(text.rstrip().endswith(f"*{ask.DISCLAIMER}*"))
        self.assertEqual(self.go(*run)[0], 2)  # --resume 없이 덮어쓰지 않는다
        with open(out, "a", encoding="utf-8") as f:
            f.write('{"id": "끊긴 줄')
        code, _, err = self.go(*run, "--resume")
        self.assertEqual((code, [(r["id"], r["status"]) for r in self.rows(out)]), (0, [("a", "ok"), ("b", "error"), ("b", "ok")]))
        self.assertNotIn("a: ", err)  # 답한 질문은 다시 묻지 않는다
        self.assertIn("# b · 민법", md.read_text(encoding="utf-8"))
        self.assertTrue(md.read_text(encoding="utf-8").endswith(f"*{ask.DISCLAIMER}*\n"))
        before = out.read_bytes()
        for more in (("--mode", "study"), ("--max-turns", "3")):  # 다른 설정의 답을 한 파일에 섞지 않는다
            self.assertEqual(self.go(*run, "--resume", *more)[0], 2)
        self.battery({**self.A, "question": "바꾼 질문"}, self.B)
        self.assertEqual(self.go(*run, "--resume")[0], 2)
        self.assertEqual(out.read_bytes(), before)

    def test_rows_do_not_tell_where(self):
        out = self.d / "a.jsonl"
        self.go(Q, "--out-jsonl", out, "--mock")
        self.assertNotIn(str(self.d), out.read_text(encoding="utf-8"))
        self.assertNotIn("8080", json.dumps(self.rows(out)[0]["config"]))
        with self.assertRaises(donate.DonateError):  # 사용자의 질문이 기여물에 섞이지 않는다
            donate.load_run(out)

    def test_only_questions_are_read(self):
        out = ("--out-jsonl", self.d / "a.jsonl", "--mock")
        for bad in ([{**self.A, "answer": "답"}], [self.A, self.A], [], [{"id": "a"}], [{"id": "a", "question": " "}], [{"id": 1, "question": "x"}], ["글"]):
            self.assertEqual(self.go("--questions-file", self.battery(*bad), *out)[0], 2, bad)
        self.assertEqual(self.go("--questions-file", self.battery(self.A, name="answers.jsonl"), *out)[0], 2)
        qs = self.battery(self.A)
        self.assertEqual(self.go("--questions-file", qs, "--mock")[0], 2)
        self.assertEqual(self.go(Q, "--resume", "--mock")[0], 2)
        qs.write_text(json.dumps(self.A), encoding="utf-8")
        self.assertEqual(self.go("--questions-file", qs, "--out-jsonl", qs, "--resume", "--mock")[0], 2)
        self.assertEqual(json.loads(qs.read_text(encoding="utf-8")), self.A)
        self.assertFalse((self.d / "a.jsonl").exists())

    def test_it_stops_when_the_server_keeps_failing(self):
        class Bad:
            model, n, e = "bad", 0, llm.LLMTransient("끊김")

            def chat(self, *a, **k):
                self.n += 1
                raise self.e

        qs = self.battery(*({"id": str(i), "question": Q} for i in range(5)))
        bad = Bad()
        self.assertEqual((self.go("--questions-file", qs, "--out-jsonl", self.d / "a.jsonl", client=bad)[0], bad.n), (3, 3))
        bad.n, bad.e = 0, llm.RateLimitStop("HTTP 429")
        self.assertEqual((self.go("--questions-file", qs, "--out-jsonl", self.d / "b.jsonl", client=bad)[0], bad.n), (42, 1))
        self.assertFalse((self.d / "b.jsonl").exists())


class MutationTest(unittest.TestCase):
    def test_each_guard_is_load_bearing(self):
        G, O, U, A, C, B, M, T = "GateTest.", "OverruledTest.", "UnknownTest.", "AddressTest.", "CliTest.", "BatchTest.", "ModeTest.", "ToolTest."
        solve = lambda *p: mu.source(ask, "solve_ask", *p)  # noqa: E731
        look = lambda *p: mu.source(ask, "inspect", *p)  # noqa: E731
        url = lambda *p: mu.source(ask, "url_problem", *p)  # noqa: E731
        run = lambda *p: mu.source(ask, "cmd", *p)  # noqa: E731
        args = lambda *p: mu.source(ask, "check_args", *p)  # noqa: E731
        mu.check(self, __name__, [
            ("인용을 대조하지 않는다", lambda: look("found, good, bad = gate_quotes(cites, box, box.seen)", 'found, good, bad = [], [{"unit": u, **c, "level": "exact"} for u, c in cites.items()], []'), [G + "test_a_made_up_quote_is_corrected_once", G + "test_a_quote_still_wrong_is_taken_out"]),
            ("조회하지 않은 원문도 받는다", lambda: look("gate_quotes(cites, box, box.seen)", "gate_quotes(cites, box, {c['source_key']: None for c in cites.values()})"), [G + "test_what_was_not_read_cannot_be_cited"]),
            ("빈 구절을 지나친다", lambda: look('if not c["quote"]:', "if False:"), [G + "test_what_was_not_read_cannot_be_cited"]),
            ("교정하지 않는다", lambda: solve("problems, bool(problems)", "problems, False"), [G + "test_a_made_up_quote_is_corrected_once"]),
            ("교정을 되풀이한다", lambda: solve("    if corrected:", "    while problems:"), [G + "test_a_quote_still_wrong_is_taken_out"]),
            ("틀린 인용을 답에 남긴다", lambda: solve('"citations": good,', '"citations": answer["citations"],'), [G + "test_a_quote_still_wrong_is_taken_out"]),
            ("교정이 깨지면 답을 버린다", lambda: solve("        if again:", "        answer = None\n        if again:"), [G + "test_a_broken_correction_keeps_the_first_answer"]),
            ("기억에서 나온 번호를 지나친다", lambda: look("if c not in known]", "if c is None]"), [G + "test_a_case_from_memory_is_caught"]),
            ("질문의 번호를 본 것으로 치지 않는다", lambda: solve("box.shown += [question, material]", "pass"), [G + "test_a_case_from_memory_is_caught"]),
            ("교정 문구를 본 글에 넣는다", lambda: solve('"content": correction(problems, mode)})', '"content": correction(problems, mode)})\n        box.shown.append(correction(problems, mode))'), [G + "test_repeating_a_made_up_case_does_not_make_it_seen"]),
            ("도구의 오류도 본 글에 넣는다", lambda: mu.source(ask.AskBox, "_call", "if ok:", "if True:"), [G + "test_repeating_a_made_up_case_does_not_make_it_seen"]),
            ("도구 이름까지 본 글에 넣는다", lambda: solve("body = run_tools_v03(calls, box, calls_per_turn)", "body = run_tools_v03(calls, box, calls_per_turn)\n            box.shown.append(body)"), [G + "test_repeating_a_made_up_case_does_not_make_it_seen"]),
            ("도구가 보인 글을 적지 않는다", lambda: mu.source(ask.AskBox, "_call", "if ok:", "if False:"), [G + "test_a_case_the_tools_showed_is_seen"]),
            ("목록에만 있는 번호를 적지 않는다", lambda: mu.source(ask.AskBox, "_absent", "super()", "super(AskBox, self)", "if text != UNKNOWN_CASE:", "if False:"), [G + "test_a_case_the_tools_showed_is_seen"]),
            ("바꾼 판결을 본 글에 넣지 않는다", lambda: look("if show:", "if False:"), [O + "test_the_replacing_case_shown_in_the_correction_is_seen"]),
            ("이번에 꺼낸 판결로 이번 답을 덮는다", lambda: look("if c not in known]", 'if c not in find_cases("\\n".join(box.shown))]'), [O + "test_the_replacing_case_shown_in_the_correction_is_seen"]),
            ("빠질 인용의 말도 알린 것으로 친다", lambda: look("tells_change(final,", "tells_change(answer,"), [O + "test_a_dropped_quote_does_not_tell_the_change"]),
            ("빠질 인용이 든 옛 판례를 따진다", lambda: look("find_cases(prose(final))", "find_cases(prose(answer))"), [O + "test_a_dropped_quote_does_not_tell_the_change"]),
            ("낮춘 확신도로 모른다고 본다", lambda: solve('"abstained": abstained,', '"abstained": bool(answer) and not good and not bad and abstains(answer, mode),'), [U + "test_unknown_is_judged_by_what_the_model_said"]),
            ("틀린 인용을 달고도 모른다고 본다", lambda: solve("not good and not bad and", "not good and"), [U + "test_unknown_is_judged_by_what_the_model_said"]),
            ("기존 DB 의 판결에서 죽는다", lambda: mu.source(ask, "describe", 'if r["status"] not in ("index", "archive"):', "if False:"), [G + "test_a_ruling_only_in_the_old_database"]),
            ("반대의견을 판례로 받는다", lambda: look("if op and not _OPINION.search(said):", "if False:"), [G + "test_a_dissent_needs_its_name"]),
            ("이름을 밝힌 반대의견도 막는다", lambda: look(" and not _OPINION.search(said)", ""), [G + "test_a_dissent_needs_its_name"]),
            ("변경된 판례를 그냥 받는다", lambda: look("if not tells_change(", "if False and not tells_change("), [O + "test_silence_about_the_change_is_corrected", O + "test_still_silent_is_flagged"]),
            ("글에만 든 옛 판례를 보지 않는다", lambda: look('named.append(r["case_no"])', "pass"), [O + "test_named_only_in_the_text"]),
            ("바꾼 판결을 보이지 않는다", lambda: look("box, show=show)", "box, show=False)"), [O + "test_silence_about_the_change_is_corrected"]),
            ("'변경' 이면 다 알린 것으로 친다", lambda: mu.source(ask, "tells_change", "(cases & news or cases & olds and not _UNCHANGED.search(s))", "True"), [O + "test_what_counts_as_telling"]),
            ("'변경된 적 없다' 도 알린 것으로 친다", lambda: mu.source(ask, "tells_change", " and not _UNCHANGED.search(s)", ""), [O + "test_what_counts_as_telling"]),
            ("번호만 적어도 알린 것으로 친다", lambda: mu.source(ask, "tells_change", "_CHANGED.search(s) and ", ""), [O + "test_what_counts_as_telling"]),
            ("날짜의 점에서 문장을 끊는다", lambda: mu.source(ask, "tells_change", r"(?<=[가-힣]\.)\s+", r"(?<=\.)\s*"), [O + "test_what_counts_as_telling"]),
            ("인용이 없어도 지나친다", lambda: look("if not cites and not abstains(answer, mode):", "if False:"), [U + "test_no_source_and_no_admission"]),
            ("모른다는 말도 되묻는다", lambda: look(" and not abstains(answer, mode)", ""), [U + "test_saying_unknown_is_accepted"]),
            ("확신도만 낮으면 모른다는 것으로 친다", lambda: mu.source(ask, "abstains", 'and "확인하지못"', 'or "확인하지못"'), [U + "test_no_source_and_no_admission"]),
            ("근거 없는 확신을 그대로 둔다", lambda: solve('(said or "low") if good else "low"', 'said or "low"'), [U + "test_no_source_and_no_admission", U + "test_all_quotes_rejected"]),
            ("빈 칸을 지나친다", lambda: look("if missing := [", "if missing := [] and ["), [M + "test_required_fields_are_asked_for_once"]),
            ("조종하는 글자를 남긴다", lambda: mock.patch.object(ask, "_CONTROL", re.compile("(?!)")), [M + "test_loose_shapes_are_read"]),
            ("마지막 응답을 알리지 않는다", lambda: solve("if left > 1 else", "if left else"), [M + "test_turns_are_bounded_and_the_last_one_is_told"]),
            ("프로필 없이 단계를 보낸다", lambda: solve("phase if phases else None", "phase"), [M + "test_phases_only_with_a_profile"]),
            ("없는 번호를 다른 판결로 대신한다", lambda: mock.patch.object(ask.AskBox, "_call", lambda s, name, args, room: ask.ToolBoxV3._call(s, "precedent_search", args, room)), [T + "test_case_text_reads_by_number"]),
            ("없는 번호를 알리지 않는다", lambda: mu.source(ask, "recall", "[*lost, text]", "[text]"), [T + "test_a_number_in_the_question_that_is_not_there"]),
            ("앞부분만 보고 이 기기라고 한다", lambda: url('host == "localhost"', 'host.startswith(("localhost", "127.0.0.1"))'), [A + "test_local_only", C + "test_local_only_stops_before_anything_is_read"]),
            ("계정이 든 주소를 받는다", lambda: url('"@" in u.netloc or ', ""), [A + "test_local_only"]),
            ("탭과 역빗금을 보지 않는다", lambda: url('if not re.fullmatch(r"[!-~]+", url) or "\\\\" in url:', "if False:"), [A + "test_local_only"]),
            ("구역 이름이 붙은 주소를 받는다", lambda: url(' if "%" not in host else None', ""), [A + "test_local_only"]),
            ("아무 스킴이나 받는다", lambda: url('u.scheme not in ("http", "https") or ', ""), [A + "test_local_only"]),
            ("공인 주소를 받는다", lambda: mock.patch.object(ask, "LOCAL_NETS", (*ask.LOCAL_NETS, ask.ipaddress.ip_network("0.0.0.0/0"))), [A + "test_local_only", C + "test_local_only_stops_before_anything_is_read"]),
            ("CGNAT 를 빠뜨린다", lambda: mock.patch.object(ask, "LOCAL_NETS", ask.LOCAL_NETS[:-1]), [A + "test_local_only"]),
            ("다른 주소로 넘어간다", lambda: mock.patch.object(ask, "_NoRedirect", urllib.request.HTTPRedirectHandler), [A + "test_no_proxy_and_no_redirect"]),
            ("프록시를 탄다", lambda: mu.source(ask, "local_opener", "urllib.request.ProxyHandler({}), ", ""), [A + "test_no_proxy_and_no_redirect"]),
            ("--local-only 인데 열린 문을 쓴다", lambda: mu.source(ask, "make_client", "local_opener() if a.local_only else None", "None"), [C + "test_local_only_client_gets_the_closed_opener"]),
            ("주소를 나중에 본다", lambda: run("check_args(a)", "read_questions(a), check_args(a)"), [C + "test_local_only_stops_before_anything_is_read"]),
            ("고지를 뺀다", lambda: mu.source(ask, "report", ', f"*{DISCLAIMER}*"', ""), [C + "test_mock_end_to_end_in_every_mode", B + "test_batch_and_resume"]),
            ("고지 뒤에 다른 말을 붙인다", lambda: mu.source(ask, "report", '*(f"※ {n}" for n in notices), f"*{DISCLAIMER}*"', 'f"*{DISCLAIMER}*", *(f"※ {n}" for n in notices)'), [C + "test_mock_end_to_end_in_every_mode"]),
            ("회차와 색인을 견주지 않는다", lambda: mu.source(ask, "open_library", "if exam else {k: meta[k]", "if False else {k: meta[k]"), [C + "test_dates_come_from_the_index"]),
            ("가장 이른 색인을 고른다", lambda: mu.source(ask, "find_index", "got[-1]", "got[0]"), [C + "test_dates_come_from_the_index"]),
            ("어휘 검색뿐임을 알리지 않는다", lambda: mu.source(ask, "open_library", "[] if encoder else [NO_ENCODER]", "[]"), [C + "test_vectors_with_an_encoder"]),
            ("있는 파일을 덮어쓴다", lambda: args("if not a.resume and", "if False and"), [C + "test_output_warns_about_what_it_shows", B + "test_batch_and_resume"]),
            ("질문 파일에 답을 쓴다", lambda: args("if len(set(files)) != len(files):", "if False:"), [B + "test_only_questions_are_read"]),
            ("설정이 달라도 잇는다", lambda: mu.source(ask, "finished", 'r.get("config") != config or ', ""), [B + "test_batch_and_resume"]),
            ("질문이 달라도 잇는다", lambda: mu.source(ask, "finished", ' or asked[r["id"]] != r.get("question")', ""), [B + "test_batch_and_resume"]),
            ("답한 질문을 다시 묻는다", lambda: run('if q["id"] in done:', "if False:"), [B + "test_batch_and_resume"]),
            ("실패한 질문을 답한 것으로 친다", lambda: mu.source(ask, "finished", ' if r["status"] == "ok"', ""), [B + "test_batch_and_resume"]),
            ("모범 답안이 든 파일을 읽는다", lambda: mu.source(ask, "load_battery", 'set(q) - {"id", "area", "question"} or ', ""), [B + "test_only_questions_are_read"]),
            ("오류가 이어져도 계속 부른다", lambda: run("if errors >= MAX_CONSECUTIVE_ERRORS:", "if False:"), [B + "test_it_stops_when_the_server_keeps_failing"]),
            ("변경 표지를 보이지 않는다", lambda: mu.source(ask, "section", 'if c["overruled_by"] else ""', 'if False else ""'), [C + "test_output_warns_about_what_it_shows"]),
        ])


if __name__ == "__main__":
    unittest.main()
