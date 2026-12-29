"""v0.3 도구와 풀이 루프의 시험. 합성 자료와 정해 둔 응답만 쓴다(망·모델 없음)."""

import dataclasses
import io
import json
import pathlib
import re
import sqlite3
import sys
import unicodedata
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import v03_fixture as fx  # noqa: E402
import v03_kit as kt  # noqa: E402
import v03_mutate as mu  # noqa: E402
from test_v03_library import LibBase, RunBase  # noqa: E402

from oyer_harness import harness, llm, run_ab, score_ab, tools  # noqa: E402
from oyer_harness import harness_v03 as h3  # noqa: E402
from oyer_harness import library as lb  # noqa: E402
from oyer_harness import profile as pf  # noqa: E402

ASK, RECORD = dataclasses.replace(pf.load_profile("deepseek"), evidence_gate="ask"), pf.load_profile("qwen4")
NEW = {"source_key": "precedent:2011다90002", "quote": fx.NEW_RULE}
OLD = {"source_key": "precedent:2001다90001", "quote": fx.OLD_RULE}
DISSENT = {"source_key": "precedent:2011다90002", "quote": "보리밭 사용권은 양도할 수 없는 일신전속의 권리이므로"}
MILL = {"source_key": "precedent:2021다90003", "quote": "물레방아 공동 사용자는 특약이 없으면 수문을 새로 만들 의무가 없다"}
LAST = "다음 응답이 마지막이다"


class Script:
    """정해 둔 응답을 차례로 돌려주고 받은 메시지와 단계를 적는다. 응답은 글·객체·(글, 끝난 까닭)."""

    model = "script"

    def __init__(self, *replies):
        self.replies, self.sent, self.phases = list(replies), [], []

    def chat(self, messages, phase=None):
        self.sent.append([m["content"] for m in messages])
        self.phases.append(phase)
        r = self.replies.pop(0)
        r, why = r if isinstance(r, tuple) else (r, "stop")
        return llm.Reply(text=r if isinstance(r, str) else json.dumps(r, ensure_ascii=False), prompt_tokens=10, completion_tokens=5, finish_reason=why)


def call(*jobs, ledger=None):
    return {**({"ledger": ledger} if ledger is not None else {}), "tool_calls": [{"name": n, "arguments": a} for n, a in jobs]}


def combo(verdicts, choice, **quotes):
    return {"statement_checks": _checks(verdicts, "ㄱㄴㄷ", **quotes), "final_choice": choice}


def single(verdicts, choice, **quotes):
    return {"option_checks": _checks(verdicts, **quotes), "final_choice": choice}


def _checks(verdicts, keys="12345", **quotes):
    """파이썬은 인자 이름을 NFKC 로 바꾸므로(ㄱ → ᄀ) 열쇠도 같은 꼴로 찾는다."""
    return {k: {"verdict": v, "source_key": None, "quote": None, "note": "모의", **quotes.get(unicodedata.normalize("NFKC", "u" + k), {})} for k, v in zip(keys, verdicts)}


def codes(problems):
    return [p["code"] for p in problems]


class V3Base(LibBase):
    def box(self, lib=None, **kw):
        return h3.ToolBoxV3(lib or self.lib(), subject="민사법", **kw)

    def one(self, box, name, room=2250, **args):
        return box.call_many([(name, args)], room)[0]

    def solve(self, *replies, q=kt.Q_COMBO, profile=RECORD, lib=None, **kw):
        s = Script(*replies)
        r = h3.solve_harness_v03(q, s, lib or self.lib(), profile, **kw)
        self.assertEqual(s.replies, [], "쓰지 않은 응답이 남았다")
        return r, s


class ToolTest(V3Base):
    def test_borrowed_articles_one_step(self):
        box = self.box()
        t = self.one(box, "statute_lookup", law_name="민법", article="343")
        for n in (249, 250, 251, 321):
            self.assertIn(f"준용: [statute:민법:제{n}조] 제{n}조(", t)
            self.assertIn(f"statute:민법:제{n}조", box.seen)
        self.assertIn("준용(번호만): 제333조(순위), 제335조(유치적 효력)", t)
        self.assertNotIn("statute:민법:제333조", box.seen)  # 번호와 제목만 보인 조문은 본 것이 아니다
        self.assertNotIn("statute:민법:제322조", t)  # 준용되는 제321조가 다시 준용하는 조문
        self.assertIn("대표 쟁점: precedent:2019다94002 · 동산질권자의 선의취득(적극)", t)
        self.assertNotIn("precedent:2019다94002", box.seen)

    def test_late_and_unknown_get_the_same_answer(self):
        """상한 당일(2026-01-01) 선고는 어느 도구에도 없고, 그 전날 선고는 있다."""
        box, answers = self.box(), {}
        for c in ("2026다90005", "2099다1"):
            answers[c] = [self.one(box, "precedent_search", case_no=c), self.one(box, "read_source", source_key=f"precedent:{c}")]
        self.assertEqual(answers["2026다90005"], answers["2099다1"])
        self.assertEqual(answers["2099다1"][0], "자료에 없는 사건번호. 근거로 쓰지 않는다")
        text = "".join(self.one(box, n, room=9000, **a) for n, a in (("precedent_search", {"query": "물레방아 수문 신설 의무"}), ("statute_lookup", {"law_name": "민법", "article": "제454조"}),
                                                                     ("vexations_check", {"query": "물레방아 수문"}), ("statute_search", {"query": "물레방아 수문"})))
        self.assertNotIn("2026다90005", text)
        self.assertNotIn("새해 첫날", text)
        self.assertIn("섣달그믐에 선고된", self.one(box, "precedent_search", case_no="2025다90006"))
        self.assertEqual({k for k in box.seen if "2026다" in k}, set())

    def test_dissent_is_labelled_everywhere(self):
        box = self.box()
        for t in (self.one(box, "read_source", source_key="precedent:2011다90002"), self.one(box, "precedent_search", case_no="2011다90002")):
            for m in re.finditer("보리밭 사용권은 양도할 수 없는", t):
                self.assertIn("[반대의견 — 판례 아님]", t[max(0, m.start() - 60):m.start()])
            self.assertIn("[여기까지 반대의견]", t)
        body = box.lib.precedent("2011다90002")["body"]
        inside = body.index("허수아비")  # 반대의견 한가운데부터 읽어도 표지가 붙는다
        self.assertRegex(self.one(box, "read_source", source_key="precedent:2011다90002", offset=inside), r"부터\n\[반대의견 — 판례 아님\] 허수아비")

    def test_overruled_comes_with_warning(self):
        box = self.box()
        t = self.one(box, "precedent_search", query="보리밭 사용권 양도 서면 동의")
        self.assertIn("[⚠️ 판례변경됨: 2011다90002]", t)
        self.assertRegex(t, r"\[\d\] precedent:2011다90002")
        self.assertIn("[⚠️ 판례변경됨: 2011다90002]", self.one(box, "precedent_search", case_no="2001다90001"))

    def test_only_shown_bodies_can_be_cited(self):
        """제목 줄만 본 판결은 인용할 수 없다. 재인용은 옮긴 판결의 열쇠로만 인용한다."""
        lib = self.lib()
        box = self.box(lib)
        got = lib.search("물레방아 바퀴 교체 비용", budget=2250)
        with mock.patch.object(lib, "search", lambda *a, **k: got):
            self.one(box, "precedent_search", query="물레방아 바퀴 교체 비용")
        titled = [x["source_key"] for x in got["headlines"]]
        self.assertTrue(titled)
        self.assertEqual(set(titled) & set(box.seen), set())
        no = next(k for k in titled if lib.precedent(k.split(":")[1])["summary"])
        quote = lib.precedent(no.split(":")[1])["summary"][4:40]
        _, good, bad = harness.gate_quotes({"1": {"quote": quote, "source_key": no}}, box, box.seen)
        self.assertEqual((good, [b["reason"] for b in bad]), ([], ["not_consulted"]))
        box = self.box(lib)
        t = self.one(box, "precedent_search", case_no="2015다99999")
        self.assertIn("재인용(원문 없음)", t)
        self.assertEqual(list(box.seen), ["precedent:2021다90003"])
        for key, want in (("precedent:2021다90003", []), ("precedent:2015다99999", ["unknown_source"])):
            *_, bad = harness.gate_quotes({"1": {"quote": fx.PROXY[:40], "source_key": key}}, box, box.seen)
            self.assertEqual([b["reason"] for b in bad], want)

    def test_shown_chunks_are_not_repeated(self):
        box = self.box()
        a = self.one(box, "precedent_search", query="염전 임차인의 지붕 보수 의무")
        first = set(box.chunks)
        self.assertIn("[1] precedent:2023다94001", a)
        with mock.patch.object(box.lib.engine, "search_precedents", side_effect=box.lib.engine.search_precedents) as m:
            b = self.one(box, "precedent_search", query="염전 임차인 지붕 보수")
        self.assertEqual(m.call_args.kwargs["shown"], first)
        self.assertNotIn(fx.LONG[0] + ".\n", b)

    def test_budget(self):
        jobs = [("precedent_search", {"query": "보리밭 양도 동의"}), ("statute_lookup", {"law_name": "민법", "article": "제343조"}), ("read_source", {"source_key": "precedent:2023다94001"}),
                ("precedent_search", {"query": "물레방아 수문"}), ("vexations_check", {"query": "보리밭 동의"}), ("statute_search", {"query": "물레방아"}), ("없는도구", {})]
        for most in (4, 6):
            for budget in (1200, 3000, 9000):
                box = self.box()
                t = h3.run_tools_v03([{"name": n, "arguments": a} for n, a in jobs], box, most, budget)
                self.assertLessEqual(len(t), budget)
                self.assertEqual([c["name"] for c in sorted(box.calls, key=lambda c: c["name"])], sorted(n for n, _ in jobs[:most]))
                self.assertLess(t.index("[precedent_search]"), t.index("[statute_lookup]"))  # 부른 차례로 보인다
                self.assertIn(f"나머지 {7 - most}개는 실행하지 않음", t)
        for name, args in jobs:
            for room in (60, 200, 500, 1500):
                self.assertLessEqual(len(self.one(self.box(), name, room=room, **args)), room)
        self.assertEqual(h3.TOOL_RESULT_BUDGET_V03, 9000)

    def test_cut_text_continues(self):
        box = self.box()
        body = box.lib.precedent("2023다94001")["body"]
        got, at = "", 0
        for _ in range(20):
            t = self.one(box, "read_source", room=700, source_key="precedent:2023다94001", offset=at)
            head, _, rest = t.partition("\n")
            m = re.search(r"\n\(이어 읽기: offset (\d+)\)$", rest)
            got += rest[:m.start()] if m else rest
            if not m:
                break
            at = int(m[1])
        self.assertEqual(got, body)

    def test_narrow_room_registers_only_what_was_shown(self):
        """어떤 자리에서도 글이 넘치지 않고, 조문은 본문이 실제로 실렸을 때만 본 것이 된다."""
        lib = self.lib()
        body = lambda k: lib.source(k)[1]  # noqa: E731
        for name, args in (("statute_lookup", {"law_name": "민법", "article": "제343조"}), ("statute_search", {"query": "공동 사용자 균등한 비율"}), ("statute_lookup", {"law_name": "민법", "article": "제456조"})):
            widths = {}
            for room in range(0, 700, 7):
                box = self.box(lib)
                t = self.one(box, name, room=room, **args)
                self.assertLessEqual(len(t), room)
                for k in box.seen:
                    text = body(k)
                    self.assertIn(text[:min(h3.BODY_MIN, len(text))].rstrip(), t, (name, room, k))
                widths[room] = len(box.seen)
            self.assertEqual(widths[0], 0)
            self.assertGreater(widths[693], 0)
        box = self.box(lib)
        self.one(box, "statute_lookup", room=40, law_name="민법", article="제343조")
        self.assertFalse(box.seen)
        self.assertIn("준용한다", self.one(box, "statute_lookup", room=2000, law_name="민법", article="제343조"))  # 덜 보인 조회는 다시 부를 수 있다
        self.assertIn("자리가 모자라", self.box(lib).call_many([("statute_search", {"query": "공동 사용자 균등한 비율"})], 45)[0])

    def test_case_text_in_any_room(self):
        """좁은 자리에서도 앞머리가 뒤에서부터 잘리지 않고, 이어 읽을 자리는 보인 글의 바로 뒤다."""
        lib = self.lib()
        for no in ("2023다94001", "2001다90001", "2006다93010"):
            r = lib.precedent(no)
            whole = 0
            for room in range(0, 900, 9):
                box = self.box(lib)
                t = box.case_text(r, "염전 지붕 보수", room)
                head, _, at = t.rpartition("\n(이어 읽기: read_source offset ")
                if not at.endswith(")"):
                    continue
                self.assertLessEqual(len(head), max(0, room - 20), (no, room))
                if box.seen:
                    end = int(at[:-1])
                    self.assertTrue(head.endswith(r["body"][max(0, end - 8):end][-3:]), (no, room, head[-20:], r["body"][end - 12:end + 5]))
                    whole += 1
            self.assertGreater(whole, 20)

    def test_read_source_without_room_can_be_repeated(self):
        box = self.box()
        key = "precedent:2023다94001"
        self.assertIn("자리가 모자라", box._call("read_source", {"source_key": key}, 60)[1])
        self.assertFalse(box.seen)
        self.assertIn("염전", self.one(box, "read_source", source_key=key))
        end = len(box.lib.precedent("2023다94001")["body"])
        self.assertIn("(더 없음)", self.one(box, "read_source", source_key=key, offset=end))
        self.assertIn("이미 했다", self.one(box, "read_source", source_key=key, offset=end))

    def test_bad_calls_are_answers(self):
        box = self.box()
        for name, args in ((["x"], {}), ("verify_quote", {"source_key": "a", "quote": "b"}), ("statute_lookup", {}), ("statute_lookup", None), ("read_source", {"source_key": "x", "offset": "끝"}),
                           ("precedent_search", {}), ("statute_lookup", {"law_name": "없는법", "article": "1"}), ("statute_search", {"query": "x", "law_name": "없는법"}), ("read_source", {"source_key": "??"})):
            self.assertTrue(box.call_many([(name, args)], 900)[0])
            self.assertFalse(box.calls[-1]["ok"], name)
        self.one(box, "statute_search", query="물레방아", limit=3)  # 앞 판의 limit 는 무시한다
        self.assertTrue(box.calls[-1]["ok"])
        self.assertIn("이미 했다", self.one(box, "statute_search", query="물레방아"))

    def test_without_the_old_db(self):
        lib = self.lib(base=None)
        self.assertIn("없는 도구", self.one(self.box(lib), "vexations_check", query="보리밭"))
        self.assertNotIn("vexations_check", h3.system_text(6, False))
        r, s = self.solve(combo("XOO", 2), lib=lib)
        self.assertNotIn("vexations_check", s.sent[0][0])
        self.assertEqual(r["vexations_hits"], [])

    def test_plugin_seam(self):
        class Book:
            prefix = "book"

            def search(self, query, budget):
                return [("book:1쪽", "보리밭에 관한 필기이다. " + query), ("precedent:9", "열쇠를 속인 줄")]

            def source(self, key):
                return "보리밭에 관한 필기이다. 양도에는 동의가 필요하다." if key == "book:1쪽" else None

        box = self.box(sources=[Book()])
        t = self.one(box, "precedent_search", query="보리밭 양도")
        self.assertLessEqual(len(t), 2250)
        public, _, private = t.partition(h3.PLUGIN_HEAD)
        self.assertIn("precedent:2011다90002", public)
        self.assertIn("[book:1쪽]", private)
        self.assertNotIn("열쇠를 속인", t)
        _, good, _ = harness.gate_quotes({"1": {"quote": "양도에는 동의가 필요하다", "source_key": "book:1쪽"}}, box, box.seen)
        self.assertEqual(len(good), 1)
        self.assertNotIn(h3.PLUGIN_HEAD, self.one(self.box(), "precedent_search", query="보리밭 양도"))


def table(ask, options, box=kt.BOX):
    return {**kt.Q_COMBO, "stem": ask + box, "options": dict(zip("12345", options))}


CELLS = ("(ㄱ): 서면, (ㄴ): 7일", "(ㄱ): 구두, (ㄴ): 7일", "(ㄱ): 서면, (ㄴ): 9일", "(ㄱ): 구두, (ㄴ): 9일", "(ㄱ): 묵시, (ㄴ): 7일")
BLANKS = "\n[보기]\n보리밭 사용권 양도의 동의는 (ㄱ)(으)로 하고, 물레방아 수로는 (ㄴ)마다 정비한다.\n[/보기]"
PAIRS = ("보리밭 - 서면 동의", "물레방아 - 수문 신설", "염전 - 지붕 보수", "나룻배 - 구두 계약", "등대 - 휴식 시간")


# 83b6d93 의 식. 발문 가운데의 '조합…않은 것은' 에 걸렸다
OLD_LINK = r"(?:(?:잘못|틀리게|않게|못하게)\s*(?:조합|연결|짝|묶)[^\s?.(（]{0,6}(?:\s*있는)?|(?:조합|연결|짝|묶)[^?.(（]{0,15}?(?:않은|않는|아닌|못한|못된|잘못된|틀린))\s*것(?=[은인이]|을\s*고르)"


class PlanTest(V3Base):
    """표·연결 선지. 문항과 값은 모두 지어낸 것이다."""

    def gate(self, q, verdicts, choice):
        plan = h3.read_plan(q)
        final = single(verdicts, choice)
        return codes(harness.gate_logic(plan, final, harness.normalize_checks(final["option_checks"], plan["units"])))

    def test_table_cells_ask_for_the_right_row(self):
        """맞는 줄 하나를 O 로 두고 고르면 교정하지 않는다. 틀린 줄을 고르면 잡는다."""
        for ask in ("(ㄱ)과 (ㄴ)에 들어갈 말을 올바르게 조합한 것은?", "(ㄱ)과 (ㄴ)을 바르게 연결한 것은?", "(ㄱ)과 (ㄴ)을 바르게 짝지은 것은?"):
            q = table(ask, CELLS, BLANKS)
            plan = h3.read_plan(q)
            self.assertEqual((harness.analyze(q)["polarity"], plan["polarity"], plan["kind"], plan["combo"], plan["units"]), ("combo", "correct", None, {}, q["options"]))
            self.assertEqual(self.gate(q, "XOXXX", 2), [])
            self.assertEqual(self.gate(q, "XOXXX", 3), ["polarity_conflict"])
            self.assertEqual(self.gate(q, "XOXOX", 2), ["multiple_candidates"])
            r, s = self.solve(single("XOXXX", 2), q=q)
            self.assertEqual((r["final_choice"], r["self_corrected"], r["turns"], r["gate_first"]), (2, False, 1, []))
            self.assertIn(h3.LINK_NOTE, s.sent[0][1])

    def test_wrong_pair_is_asked(self):
        for ask in ("다음 중 잘못 연결한 것은?", "다음 중 잘못 짝지어진 것은?", "다음 중 연결이 옳지 않은 것은?", "다음 중 바르게 연결되지 않은 것은?", "다음 중 바르게 짝지은 것이 아닌 것은?"):
            with self.subTest(ask):
                q = table(ask, PAIRS, "")
                self.assertEqual(h3.read_plan(q)["polarity"], "incorrect")
                self.assertEqual((self.gate(q, "OXOOO", 2), self.gate(q, "OXOOO", 1)), ([], ["polarity_conflict"]))

    def test_other_asks_are_left_alone(self):
        """'연결'·'조합'이 다른 뜻으로 나온 발문, 이미 읽히는 조합형, 보통 문항의 계획은 analyze 와 같다."""
        for ask in ("수로를 연결하지 않은 경우에 관한 설명 중 옳은 것은?", "연결재무제표에 관한 설명 중 옳지 않은 것은?", "잘못 연결된 수로에 관한 설명 중 옳은 것은?"):
            q = table(ask, PAIRS, "")
            self.assertEqual(h3.read_plan(q), harness.analyze(q))
        for q in (kt.Q_SINGLE, kt.Q_COMBO, table("조합에 관한 설명 중 옳지 않은 것을 모두 고른 것은?", ("ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"))):
            self.assertEqual(h3.read_plan(q), harness.analyze(q))

    def test_partnership_is_not_a_pair(self):
        """민법상 조합·노동조합·연결재무제표가 나온 보통 발문과, 발문 가운데의 '연결이 바르지 않은 것이' 는 짝을 묻는 말이 아니다."""
        q = table("노동조합에 관한 설명 중 옳지 않은 것은 ×, 옳은 것은 ○로 바르게 짝지은 것은?", ["ㄱ: ×, ㄴ: ○, ㄷ: ○", *(f"ㄱ: {a}, ㄴ: ×, ㄷ: {b}" for a, b in ("○○", "○×", "×○", "××"))])
        plan = h3.read_plan(q)
        self.assertEqual((plan["polarity"], plan["combo"]["1"], "linked" in plan), ("combo", {"ㄱ": "X", "ㄴ": "O", "ㄷ": "O"}, False))
        for ask, polarity in (("조합재산에 속하지 않은 것이 분할 대상이 되는지에 관한 설명 중 옳은 것은?", "correct"), ("수로의 연결이 바르지 않은 것이 있는 경우에 관한 설명 중 옳은 것은?", "correct"),
                              ("재건축조합에 관한 설명 중 옳지 않은 것은?", "incorrect"), ("조합재산으로 옳지 않은 것은?", "incorrect"), ("연결재무제표에 관한 설명으로 옳지 않은 것은?", "incorrect")):
            with self.subTest(ask):
                q = table(ask, PAIRS, "")
                self.assertEqual((h3.read_plan(q), h3.read_plan(q)["polarity"]), (harness.analyze(q), polarity))

    def test_every_wrong_pair_gets_the_note(self):
        """classify_ask 가 이미 incorrect 로 읽은 발문에도 짝 안내가 붙는다."""
        for ask in ("다음 중 연결이 옳지 않은 것은?", "다음 중 짝이 잘못된 것은?", "다음 중 잘못 연결한 것은 어느 것인가?"):
            with self.subTest(ask):
                q = table(ask, PAIRS, "")
                self.assertEqual((h3.read_plan(q)["polarity"], h3.read_plan(q).get("linked")), ("incorrect", True))
                _, s = self.solve(single("OXOOO", 2), q=q)
                self.assertIn(h3.LINK_NOTE, s.sent[0][1])

    def test_unread_groups_keep_the_ask(self):
        """'가. 나. 다.' 처럼 읽지 못한 조합형: 맞는 후보가 O 이고, 어느 글에도 '옳은 것 하나를 고르는 문제' 라고 적지 않는다."""
        box = kt.BOX.replace("ㄱ.", "가.").replace("ㄴ.", "나.").replace("ㄷ.", "다.")
        for ask, options, head in (("다음 중 옳지 않은 것을 모두 고른 것은?", ("가", "나", "가, 나", "나, 다", "가, 나, 다"), "옳지 않은 것 — 옳지 않은 지문만 모두 모은 선지를 고르는 문제"),
                                   ("다음 중 옳지 않은 것은 모두 몇 개인가?", ("1개", "2개", "3개", "4개", "5개"), "옳지 않은 것 — 옳지 않은 지문의 개수를 고르는 문제")):
            with self.subTest(ask):
                q = table(ask, options, box)
                r, s = self.solve(single("OXXXX", 2), single("OXXXX", 1), q=q)
                self.assertEqual((codes(r["gate_first"]), r["final_choice"], r["gate_final"]), (["polarity_conflict"], 1, []))
                self.assertIn(head, s.sent[0][1])
                self.assertIn(h3.GROUP_NOTE, s.sent[0][1])
                self.assertIn(head.split(" — ")[1], s.sent[1][-1])
                for text in (s.sent[0][1], s.sent[1][-1]):
                    self.assertNotIn("옳은 것 하나", text)
                    self.assertNotIn("'옳은 것'", text)
                    self.assertNotIn(h3.LINK_NOTE, text)

    def test_options_are_read_strictly(self):
        select = {"ㄱ, ㄴ": {"ㄱ", "ㄴ"}, "ㄱ·ㄷ": {"ㄱ", "ㄷ"}, "(ㄱ)와 (ㄴ)": {"ㄱ", "ㄴ"}, "ㄴ": {"ㄴ"}, "없음": set(), "해당 없음": set(), "해당하는 것이 없다.": set(),
                  "갑에게 손해배상청구권이 없다": None, "ㄱ, ㄴ, ㄷ 중 옳은 것 없음": None, "옳은 것 없음": None, "": None}
        for option, want in select.items():
            self.assertEqual(h3.table_combo(option, "select_correct"), None if want is None else frozenset(want), option)
        for option, want in {"ㄱ.: ○, ㄴ.: ×": {"ㄱ": "O", "ㄴ": "X"}, "ㄱ. ○, (ㄴ) ×": {"ㄱ": "O", "ㄴ": "X"}, "ㄱ: ○, ㄱ: ×": None, "ㄱ: ○, ㄴ: 없음": None}.items():
            self.assertEqual(h3.table_combo(option, "ox_matrix"), want, option)
        q = table("다음 설명 중 옳은 것을 모두 고른 것은?", ("ㄱ", "ㄴ", "ㄷ", "ㄱ, ㄴ", "ㄱ, ㄴ, ㄷ 중 옳은 것 없음"))
        self.assertEqual(harness.analyze(q)["combo"]["5"], frozenset("ㄱㄴㄷ"))  # 느슨하게 읽으면 뜻이 뒤집힌다
        plan = h3.read_plan(q)
        self.assertEqual((plan["combo"], plan["units"], plan["kind"], plan.get("grouped")), ({}, q["options"], "select_correct", True))

    def test_ox_table_is_a_combo(self):
        rows = ("OOO", "XOO", "XXO", "OXX", "XXX")
        for form in ("{}: {}", "({}): {}", "({}) {}"):
            q = table("조합에 관한 설명 중 옳지 않은 것(×)과 옳은 것(○)을 올바르게 조합한 것은?", [", ".join(form.format(k, "○" if v == "O" else "×") for k, v in zip("ㄱㄴㄷ", row)) for row in rows])
            plan = h3.read_plan(q)
            self.assertEqual((plan["combo"], list(plan["units"])), ({str(i): dict(zip("ㄱㄴㄷ", row)) for i, row in enumerate(rows, 1)}, ["ㄱ", "ㄴ", "ㄷ"]))
            r, s = self.solve(combo("XOO", 1), combo("XOO", 2), q=q)
            self.assertEqual((codes(r["gate_first"]), r["final_choice"]), (["combo_mismatch"], 2))
            self.assertNotIn(h3.LINK_NOTE, s.sent[0][1])
        q["options"]["5"] = "ㄱ: ×, ㄴ: ×, ㄷ: 7일"  # 값이 하나라도 O·X 가 아니면 표로 읽는다
        self.assertEqual((h3.read_plan(q)["combo"], h3.read_plan(q)["polarity"]), ({}, "correct"))
        q["options"]["5"] = "ㄱ: ×, ㄴ: ×"  # 지문이 빠진 줄도 마찬가지다
        self.assertEqual(h3.read_plan(q)["combo"], {})

    def test_none_of_them_is_an_option(self):
        q = table("다음 설명 중 옳은 것을 모두 고른 것은?", ("ㄱ", "ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ", "없음"))
        self.assertEqual((harness.analyze(q)["combo"], h3.read_plan(q)["combo"]["5"]), ({}, frozenset()))
        r, _ = self.solve(combo("XXX", 5), q=q)
        self.assertEqual((r["final_choice"], r["gate_first"]), (5, []))
        r, _ = self.solve(combo("XOO", 2), combo("XOO", 3), q=q)
        self.assertEqual((codes(r["gate_first"]), r["final_choice"]), (["combo_mismatch"], 3))


FILL = "염전의 수문과 물레방아의 수로와 나룻배의 노와 등대의 심지와 벌통의 뚜껑과 돌담의 이끼를 "
END = "보리밭 사용권의 양도에 언제나 서면 동의가 필요하다고 볼 수는 없다."


class HoldingTest(V3Base):
    """자동 자료의 요지는 문장 끝에서 끝난다. 부정하는 서술어가 잘려 나가면 뜻이 뒤집힌다."""

    def cut(self, text, stop=None):
        """text 를 요지 청크로 가진 판결에서, 앞의 stop 자만 담긴 발췌를 싣는다."""
        lib = self.lib()
        head = "【판결요지】\n"
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("CREATE TABLE precedents(id, body); CREATE TABLE chunks(id, prec_id, start, stop);")
        db.execute("INSERT INTO precedents VALUES(1, ?)", (head + text + "\n\n【이유】\n다른 글이다.",))
        db.execute("INSERT INTO chunks VALUES(7, 1, ?, ?)", (len(head), len(head + text)))
        e = {"chunk": 7, "start": len(head), "stop": len(head) + (stop or len(text))}
        with mock.patch.multiple(lib.engine, db=db, issue_of=lambda pid, ts: "보리밭 양도의 쟁점", idf=lambda *a: 1.0, query_terms=lambda u: ({"보리밭": 1, "서면": 1}, None)):
            return h3.holding_text(lib, e, "보리밭 사용권 양도의 서면 동의")

    def test_the_predicate_survives(self):
        for long in ("[1] " + FILL * 9 + END, "[1] 보리밭의 서면 동의에 관하여 " + FILL * 9 + "그 동의가 필요하다고 볼 수는 없다."):  # 350자를 넘는 한 문장. 지문의 낱말이 뒤에 있을 때와 앞에 있을 때
            text, issue, whole = self.cut(long)
            self.assertTrue(text.endswith("필요하다고 볼 수는 없다."), text[-80:])
            self.assertTrue(text.startswith("(앞 줄임)… "))
            self.assertLessEqual(len(text), h3.HOLDING_MAX + len("(앞 줄임)… "))
            self.assertEqual((issue, whole), ("보리밭 양도의 쟁점", False))

    def test_an_excerpt_cut_mid_sentence_is_finished(self):
        text, _, whole = self.cut("[1] " + END, stop=30)
        self.assertEqual((text, whole), ("[1] " + END, True))

    def test_lines_without_a_period_are_ends(self):
        """판시사항과 결정요지: 마침표가 없거나 '음.' 으로 끝나는 줄, 번호가 바로 붙는 항목. 맞는 앞 항목이 남는다."""
        for first in ("[1] 보리밭 양도에 서면 동의가 필요한지 여부(적극)\n", "1. 보리밭 양도에는 서면 동의가 필요함.\n", "1. 보리밭 양도에는 서면 동의가 필요하지 아니한다.", "1. 보리밭 양도에는 서면 동의가 필요하지 아니한 경우. "):
            with self.subTest(first):
                rest = "2. " + FILL * 12
                want = first.strip()
                for stop in (len(want), len(want) - 6):  # 이미 줄 끝에서 끝난 발췌, 조금 모자란 발췌
                    self.assertEqual(self.cut(first + rest, stop=stop), (want + " …(잘림)", None, False))
        first = "[1] 보리밭의 서면 동의\n"  # 줄바꿈까지 담긴 발췌는 다음 줄로 넘어가지 않는다
        self.assertEqual(self.cut(first + "[2] 염전의 지붕\n" + FILL * 12, stop=len(first))[0], "[1] 보리밭의 서면 동의 …(잘림)")

    def test_a_case_ending_is_an_end(self):
        want = "보리밭 양도에 서면 동의가 필요하지 않다고 본 사례."
        self.assertEqual(self.cut(want + " 염전의 소금은 임차인에게 속한다.", stop=len(want))[0], want + " …(잘림)")

    def test_a_long_neighbour_does_not_push_out_the_match(self):
        """마침표 뒤에 빈칸 없이 붙은 글은 엔진의 창이 긴 문장 가운데에서 끝난다. 앞의 맞는 문장을 남기고, 뒤가 맞으면 뒤 문장을 온전히 싣는다."""
        text, issue, whole = self.cut(END + FILL * 9 + "치울 의무는 임차인에게 없다.")
        self.assertEqual((text, issue, whole), (END + " …(잘림)", None, False))
        near = "보리밭 양도의 서면 동의는 "
        near += (FILL * 9)[:320 - len(near)] + "없어도 된다고 볼 수 없다."
        text, issue, _ = self.cut("소금은 염전 임차인에게 속한다고 본다." + near)
        self.assertEqual((text, issue), ("(앞 줄임)… " + near, "보리밭 양도의 쟁점"))

    def test_a_blank_at_the_end_is_not_the_cut(self):
        self.assertEqual(self.cut("가" * 400 + " \n끝이다.", stop=401)[0], "(앞 줄임)… " + "가" * 349 + " …(잘림)")

    def test_near_sentences_are_kept_whole(self):
        other = "염전 임차인은 소금 창고의 지붕을 보수할 의무를 부담하지 아니한다."
        text, issue, whole = self.cut(" ".join([END] + [other] * 12))
        self.assertTrue(text.startswith(END))
        self.assertTrue(text.endswith("아니한다. …(잘림)"), text[-40:])
        self.assertEqual((issue, whole), (None, False))

    def test_only_whole_chunks_count_as_shown(self):
        """일부만 실은 청크는 도구가 다시 보일 수 있어야 한다."""
        plan = h3.read_plan(kt.Q_COMBO)
        box = self.box()
        h3.recall_v03(kt.Q_COMBO, plan, box)
        self.assertTrue(box.chunks)
        real = h3.holding_text
        with mock.patch.object(h3, "holding_text", lambda *a: (*real(*a)[:2], False)):
            box = self.box()
            m = h3.recall_v03(kt.Q_COMBO, plan, box)
        self.assertIn("[precedent:2001다90001]", m)
        self.assertEqual(box.chunks, set())
        self.assertIn("precedent:2001다90001", box.seen)  # 실은 문장은 인용할 수 있다

    def test_same_part_is_not_repeated(self):
        q = {**kt.Q_COMBO, "stem": kt.Q_COMBO["stem"].replace("ㄴ. 물레방아의 공동 사용자는 특약이 없으면 수문을 새로 만들 의무가 없다.", "ㄴ. 보리밭 사용권의 양도에는 언제나 밭 주인의 서면 동의가 필요하다.")}
        real = h3.holding_text
        with mock.patch.object(h3, "holding_text", lambda *a: (*real(*a)[:2], False)):
            m = h3.recall_v03(q, h3.read_plan(q), self.box())
        self.assertEqual(m.count("[precedent:2001다90001]"), 1)
        self.assertIn("precedent:2001다90001 — 다른 묶음에 실은 판결", m)


class PromptTest(V3Base):
    def test_changes_from_v02(self):
        t = h3.system_text(4)
        self.assertNotIn("갈림 경고", t)
        self.assertNotIn("verify_quote", t)
        self.assertIn(h3.TOOL_DOC_V03, t)
        self.assertIn("한 번에 최대 4개", t)
        for s in ("쟁점 끝의 (적극)·(소극)은 법원이 그 물음에 한 답이다", "비슷한 판결로 대신하지 않는다", "준용되는 조문의 요건까지 본다", '"ledger"'):
            self.assertIn(s, t)
        with self.assertRaises(RuntimeError):
            h3._edit("가나다", ("라", "마"))

    def test_strict_door(self):
        """조문이 겹치지 않는 카드(K-R3)와 원문을 대조하지 않은 카드(K-R2)는 자동 자료에 없다. 지문마다 많아야 하나다."""
        for q in (kt.Q_COMBO, kt.Q_SINGLE):
            box = self.box()
            m = h3.recall_v03(q, harness.analyze(q), box)
            self.assertEqual(re.findall(r"참고 쟁점 · rule:(\S+)\]", m), ["K-R1"])
            self.assertEqual(list(box.rule_hits), ["K-R1"])
        loose = [r["rule_id"] for _, r in box.lib.match_rules(harness.analyze(kt.Q_COMBO)["units"]["ㄱ"], subject="민사법", limit=8)]
        self.assertIn("K-R3", loose)  # 문이 없으면 들어왔을 카드다

    def test_material_is_grouped_and_fits(self):
        box = self.box()
        m = h3.recall_v03(kt.Q_COMBO, harness.analyze(kt.Q_COMBO), box)
        self.assertEqual(re.findall(r"^\[지문 (.)\]$", m, re.M), ["ㄱ", "ㄴ", "ㄷ"])
        parts = re.split(r"^\[지문 .\]$", m, flags=re.M)[1:]
        for p, no in zip(parts, ("2001다90001", "2021다90003", "2023다94001")):
            self.assertIn(f"[precedent:{no}]", p)
        self.assertEqual({f"precedent:{c}" for c in re.findall(r"^\[precedent:([^\]]+)\]", m, re.M)}, {k for k in box.seen if k.startswith("precedent:")})
        for cap in (150, 400, 700):
            with mock.patch.object(h3, "RECALL_BUDGET", cap):
                box = self.box()
                self.assertLessEqual(len(h3.recall_v03(kt.Q_COMBO, harness.analyze(kt.Q_COMBO), box)), cap)

    def test_mock_model_end_to_end(self):
        r = h3.solve_harness_v03(kt.Q_SINGLE, llm.MockClient(), self.lib(), ASK)
        self.assertEqual((r["turns"], r["self_corrected"], r["parse_fallback"]), (4, True, False))
        old = harness.solve_harness(kt.Q_SINGLE, llm.MockClient(), self.lib())
        self.assertEqual(set(old) - set(r), set())  # v0.2 의 모든 칸이 있다
        self.assertLessEqual({"ledger", "evidence", "flip_rejected", "authority_flags", "phase_tokens", "routes"}, set(r))


class LoopTest(V3Base):
    WRONG = combo("OOO", 2)  # 판정과 맞는 선지는 1번인데 2번을 골랐다

    def test_flip_needs_a_new_quote(self):
        r, _ = self.solve(self.WRONG, combo("XOO", 2))
        self.assertEqual((r["final_choice"], r["second_choice"], [(x["unit"], x["first"], x["proposed"]) for x in r["flip_rejected"]]), (1, 2, [("ㄱ", "O", "X")]))
        self.assertEqual(r["statement_checks"]["ㄱ"]["verdict"], "O")
        r, _ = self.solve(self.WRONG, combo("XOO", 2, uㄱ=NEW))
        self.assertEqual((r["final_choice"], r["flip_rejected"]), (2, []))
        r, _ = self.solve(combo("OOO", 2, uㄴ=NEW), combo("XOO", 2, uㄱ=NEW))  # 교정 전에 이미 있던 인용이다
        self.assertEqual((r["final_choice"], len(r["flip_rejected"])), (1, 1))
        r, _ = self.solve(self.WRONG, combo("XOO", 2, uㄱ={**NEW, "quote": "원문에 없는 문장을 새 근거라고 적었다"}))
        self.assertEqual((r["final_choice"], len(r["flip_rejected"])), (1, 1))
        r, _ = self.solve(self.WRONG, combo("OOO", 1))  # 판정을 두고 번호만 고친 것은 뒤집기가 아니다
        self.assertEqual((r["final_choice"], r["flip_rejected"]), (1, []))
        r, _ = self.solve(combo("OXO", 3), combo("XXO", 3))  # 되돌린 판정과 맞는 선지가 없으면 온전한 교정안을 쓴다
        self.assertEqual((r["first_choice"], r["final_choice"]), (3, 3))

    def test_fallen_ground_may_flip(self):
        r, s = self.solve(combo("OOO", 1, uㄱ=DISSENT), combo("XOO", 2))
        self.assertEqual((codes(r["gate_first"]), r["final_choice"], r["flip_rejected"]), (["not_law_source"], 2, []))
        self.assertIn("반대의견", s.sent[1][-1])

    def test_dissent_is_not_law(self):
        r, _ = self.solve(combo("XOO", 2, uㄱ=DISSENT), combo("XOO", 2, uㄱ=NEW))
        self.assertEqual((codes(r["gate_first"]), codes(r["gate_final"])), (["not_law_source"], []))
        self.assertEqual([(x["unit"], x["code"], x["opinion"]) for x in r["authority_flags"]], [("ㄱ", "not_law_source", "반대의견")])
        r, _ = self.solve(combo("OOO", 2), combo("XOO", 2, uㄱ=DISSENT))  # 반대의견은 뒤집을 새 인용도 못 된다
        self.assertEqual((r["final_choice"], len(r["flip_rejected"])), (1, 1))
        r, _ = self.solve(combo("XOO", 2, uㄱ=NEW))
        self.assertEqual((r["gate_first"], r["self_corrected"], r["evidence"]["ㄱ"]["quotes"]), ([], False, 1))

    def test_overruled_is_asked_once(self):
        r, s = self.solve(combo("OOO", 1, uㄱ=OLD), combo("OOO", 1, uㄱ=OLD))
        self.assertEqual((codes(r["gate_first"]), codes(r["gate_final"]), r["final_choice"], r["turns"]), (["overruled_source"], [], 1, 2))
        self.assertIn("바꾼 판결 [precedent:2011다90002] 의 요지", s.sent[1][-1])
        self.assertIn(fx.NEW_RULE, s.sent[1][-1])
        self.assertEqual([x["after_correction"] for x in r["authority_flags"]], [False, True])

    def test_last_check_shows_nothing(self):
        """교정 뒤의 검사는 모델에게 보내지 않으므로 바꾼 판결을 본 것으로 적지 않는다."""
        box = self.box()
        good = [{"unit": "ㄱ", **OLD}]
        quiet = h3.gate_authority(good, box, show=False)
        self.assertEqual((codes(quiet), dict(box.seen), box.chunks), (["overruled_source"], {}, set()))
        self.assertIn(fx.NEW_RULE, h3.gate_authority(good, box)[0]["message"])
        self.assertEqual(list(box.seen), ["precedent:2011다90002"])
        look = call(("read_source", {"source_key": "precedent:2001다90001"}))
        with mock.patch.object(h3, "recall_v03", lambda q, plan, box, **kw: ""):  # 자동 자료가 바꾼 판결을 먼저 보이지 않게
            r, _ = self.solve(self.WRONG, look, combo("OOO", 1, uㄱ=OLD))
        self.assertEqual([(x["code"], x["after_correction"]) for x in r["authority_flags"]], [("overruled_source", True)])
        self.assertNotIn("precedent:2011다90002", r["sources_shown"])

    def test_one_tool_turn_in_the_correction(self):
        ask = call(("precedent_search", {"query": "보리밭 묵시적 동의"}))
        r, s = self.solve(self.WRONG, ask, combo("XOO", 2, uㄱ=NEW))
        self.assertEqual((r["final_choice"], len(r["tool_calls"]), s.phases), (2, 1, ["tool", "correction", "correction"]))
        self.assertIn("한 번만 더 쓸 수 있다(최대 2개)", s.sent[1][-1])
        self.assertIn(LAST, s.sent[2][-1])
        r, s = self.solve(self.WRONG, ask, ask)  # 두 번째 도구 호출은 듣지 않고 첫 답을 둔다
        self.assertEqual((r["final_choice"], len(r["tool_calls"]), r["turns"]), (2, 1, 3))
        many = call(*(("precedent_search", {"query": f"보리밭 {w}"}) for w in ("동의", "양도", "주인", "사용권")))
        r, _ = self.solve(self.WRONG, many, combo("OOO", 1))
        self.assertEqual(len(r["tool_calls"]), RECORD.correction_tool_calls)

    def test_no_tools_without_an_answer(self):
        junk = ["생각 중입니다"] * 4
        r, s = self.solve(*junk, call(("statute_search", {"query": "물레방아"})))
        self.assertEqual((codes(r["gate_first"]), r["tool_calls"], r["turns"]), (["no_final_answer"], [], 5))
        self.assertIn("도구는 더 쓸 수 없다", s.sent[4][-1])

    def test_evidence_gate(self):
        bare = combo("XOO", 2, uㄱ=NEW)
        r, s = self.solve(bare)
        self.assertEqual((r["self_corrected"], r["gate_first"]), (False, []))
        self.assertEqual({k: (v["quotes"], v["searched"]) for k, v in r["evidence"].items()}, {"ㄱ": (1, False), "ㄴ": (0, False), "ㄷ": (0, False)})
        r, s = self.solve(bare, bare, profile=ASK)
        self.assertEqual(codes(r["gate_first"]), ["no_evidence"])
        self.assertIn("ㄴ, ㄷ. 이 단위를 검색한다", s.sent[1][-1])
        self.assertEqual((r["final_choice"], r["flip_rejected"]), (2, []))
        look = call(("precedent_search", {"query": "물레방아 수문 의무"}), ("precedent_search", {"query": "염전 임차인 지붕"}))
        r, _ = self.solve(look, bare, profile=ASK)  # 겨냥해 찾았으면 인용이 없어도 된다
        self.assertEqual((r["self_corrected"], r["evidence"]["ㄴ"]), (False, {"quotes": 0, "searched": True}))
        box = self.box()
        box.asked = [("query", "과수원 등대 수문"), ("statute", ("민법", "제454조")), ("case", "2011다90002")]
        self.assertFalse(box.aimed_at("물레방아의 수문을 만든다"))  # 어간 셋 가운데 하나뿐이다
        self.assertTrue(box.aimed_at("민법 제454조는 보리밭에 적용된다"))
        self.assertTrue(box.aimed_at("대법원 2011다90002 판결은 옳다"))

    def turns(self, *replies, profile=ASK, ledger=None):
        profile = dataclasses.replace(profile, evidence_gate="record")
        r, s = self.solve(*replies, combo("XOO", 2), profile=profile)
        notes = [m[-1] for m in s.sent]
        for i, t in enumerate(notes):
            left = len(notes) - i
            if m := re.search(r"남은 응답 (적어도 )?(\d)번", t):
                self.assertTrue(int(m[2]) <= left if m[1] else int(m[2]) == left, (i, t[-60:]))
            self.assertEqual(LAST in t, left == 1 and i > 0, i)
        return r, s

    def test_dynamic_turns(self):
        fresh = [call(("statute_lookup", {"law_name": "민법", "article": f"제{n}조"})) for n in (322, 333, 335, 249, 251)]
        stale = [call(("precedent_search", {"case_no": f"2099다{n}"})) for n in range(5)]
        r, s = self.turns(stale[0])
        self.assertEqual((r["turns"], s.phases), (2, ["tool", "final"]))
        r, s = self.turns(*fresh)
        self.assertEqual((r["turns"], s.phases), (6, ["tool"] * 5 + ["final"]))
        self.assertEqual(self.turns(*fresh[:3], call(("statute_search", {"query": "없는어휘"})))[0]["turns"], 5)  # 넷째 턴에 새 원문이 없었다
        self.assertEqual(self.turns(*fresh[:4], profile=RECORD)[0]["turns"], 5)  # 프로필의 상한
        done = {k: {"verdict": "O", "why": "확인", "source_key": "statute:민법:제454조"} for k in "ㄱㄴㄷ"}
        self.assertEqual(self.turns({**fresh[0], "ledger": done}, *fresh[1:3])[0]["turns"], 4)  # 남은 단위가 없다
        r, s = self.solve(combo("XOO", 2), profile=dataclasses.replace(RECORD, max_turns=1))
        self.assertEqual(s.phases, ["final"])

    def test_ledger_is_only_a_memo(self):
        led = {"ㄱ": {"verdict": "O", "why": "보리밭은\n언제나 서면이다", "source_key": "precedent:2001다90001"}, "ㄴ": "?", "ㅎ": {"verdict": "O"}}
        look = [call(("statute_lookup", {"law_name": "민법", "article": f"제{(322, 333, 335)[n]}조"}), ledger=led if n == 0 else {"ㄷ": {"verdict": "O", "why": 7}}) for n in range(3)]
        r, s = self.solve(*look, combo("XOO", 2), profile=dataclasses.replace(RECORD, max_turns=4))
        self.assertEqual((r["final_choice"], r["self_corrected"], sorted(r["ledger"]), r["ledger_differs"]), (2, False, ["ㄱ", "ㄴ", "ㄷ"], ["ㄱ", "ㄴ"]))
        self.assertIn("지금까지의 장부\nㄱ O — 보리밭은 언제나 서면이다 (precedent:2001다90001)\nㄴ ? — 까닭 없음\nㄷ O — 까닭 없음\n장부에 근거가 있는 지문은", s.sent[3][-1])
        self.assertEqual(sum("지금까지의 장부" in m for m in s.sent[3]), 1)
        for bad in ([], "메모", {"ㄱ": 3}, {"ㄱ": {"verdict": ["O"]}}, None):
            r, _ = self.solve({"ledger": bad, "tool_calls": [{"name": "statute_search", "arguments": {"query": "물레방아"}}]}, combo("XOO", 2))
            self.assertEqual((r["final_choice"], r["ledger"]), (2, {}))
        r, s = self.solve(call(("statute_search", {"query": "물레방아"})), *look[1:], combo("XOO", 2), profile=dataclasses.replace(RECORD, max_turns=4))
        self.assertIn("ㄱ ? — 판단 안 함", s.sent[3][-1])

    def test_no_match_lists_what_lacks_ground(self):
        r, s = self.solve(combo("OXO", 3, uㄴ=MILL), combo("OXO", 3, uㄴ=MILL))
        self.assertEqual(codes(r["gate_first"]), ["combo_no_match"])
        self.assertIn("확인된 근거가 없는 지문: ㄱ, ㄷ", s.sent[1][-1])
        self.assertNotIn("판정이 틀렸다", s.sent[1][-1])

    def test_quote_from_the_archive_passes(self):
        q = {"source_key": "precedent:2006다93010", "quote": "물레방아 요지만 있는 옛 판결의 글이다"}
        r, _ = self.solve(call(("precedent_search", {"case_no": "2006다93010"})), combo("XOO", 2, uㄴ=q))
        self.assertEqual(([g["unit"] for g in r["verified_quotes"]], r["gate_first"]), (["ㄴ"], []))

    def test_length_stop_is_asked_once(self):
        r, s = self.solve(("풀이를 길게 쓰다가", "length"), combo("XOO", 2))
        self.assertEqual((r["final_choice"], r["turns"], r["length_retry"], s.phases), (2, 2, True, ["tool", "tool"]))
        self.assertIn("JSON 객체 하나만", s.sent[1][-1])
        self.assertEqual(r["phase_tokens"]["tool"], {"calls": 2, "prompt_tokens": 20, "completion_tokens": 10, "length_stops": 1})
        cut = ("풀이를 길게 쓰다가", "length")
        r, s = self.solve(cut, cut, combo("XOO", 2))  # 두 번째부터는 보통 턴으로 센다
        self.assertEqual((r["final_choice"], sum("JSON 객체 하나만 바로" in m for m in s.sent[-1])), (2, 1))
        r, s = self.solve(cut, combo("XOO", 2), profile=dataclasses.replace(RECORD, on_length_stop="none"))
        self.assertFalse(r["length_retry"])


class ClientTest(unittest.TestCase):
    def bodies(self, phases):
        sent = []

        def opener(req, timeout):
            sent.append(json.loads(req.data))
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

        c = llm.ChatClient("http://x", "m", opener=opener, max_tokens=11, extra_body={"a": 1}, phases=phases)
        for p in (None, "tool", "final"):
            c.chat([], phase=p)
        return sent

    def test_phase_values_reach_the_body(self):
        sent = self.bodies({"tool": pf.Phase(22, {"b": 2}), "final": pf.Phase(33, {})})
        self.assertEqual([b["max_tokens"] for b in sent], [11, 22, 33])
        self.assertEqual([(b.get("a"), b.get("b")) for b in sent], [(1, None), (None, 2), (None, None)])
        with self.assertRaises(KeyError):
            self.bodies(None)

    def test_probe(self):
        for used, want in (((1500, 4000, 9000), True), ((9000, 9100, 9200), False), ((1500, 4000, 3900), False), ((0, 0, 0), False), ((1500, 5700, 9000), False)):
            seen, left = [], list(used)

            def make(body):
                seen.append(body.get("reasoning_budget_tokens"))
                return mock.Mock(chat=lambda m: llm.Reply(text="{}", completion_tokens=left.pop(0)))

            r = run_ab.probe_reasoning_budget(make, {"reasoning_budget_tokens": 7, "top_k": 1})
            self.assertEqual((r["honored"], seen), (want, [1024, 4096, None]))


class RunV3Test(RunBase):
    def v03(self, *more, profile="deepseek"):
        return self.adaptive("--harness-mode", "v03", "--profile", profile, *more)

    def test_fourth_combination(self):
        self.assertEqual(self.main("--mock", *self.v03("--excerpt-mode", "holdings_even", "--shelf2-tail", "0", "--shelf2-binary")), 0, self.log)
        for r in self.rows():
            self.assertEqual((r["status"], bool(r["tool_calls"]), r["self_corrected"]), ("ok", True, True))
            self.assertTrue(all(re.fullmatch("[0-9a-f]{64}", c["sha256"]) and len(c["head"]) <= 200 for c in r["tool_calls"]))
        c = self.config()
        self.assertEqual((c["harness_mode"], c["retrieval"], c["profile"], c["max_turns"], c["excerpt_mode"], c["shelf2_tail"], c["shelf2_binary"]), ("v03", "adaptive", "deepseek", 6, "holdings_even", 0, True))
        self.assertTrue(all(c[k] for k in (*run_ab.MATERIAL_SHA, "profile_sha256", "exams_sha256") if k != "shelf3_sha256"))
        self.assertIsNone(c["shelf3_sha256"])
        self.assertEqual(self.main("--mock", "--resume", *self.v03(profile="qwen4")), 2)
        self.assertIn("profile_sha256", self.log)

    def test_phase_limits_reach_the_server(self):
        p = json.loads((pf.HERE / "deepseek.json").read_text(encoding="utf-8"))
        p["phases"] = {"tool": {"max_tokens": 101, "extra_body": {"top_k": 1}}, "final": {"max_tokens": 102, "extra_body": {}}, "correction": {"max_tokens": 103, "extra_body": {"top_k": 3}}}
        path = self.d / "p.json"
        path.write_text(json.dumps(p), encoding="utf-8")
        replies, sent = [{"final_choice": 4}, call(("statute_search", {"query": "보리밭"})), single("OOOOO", 4), single("OOOOO", 4)], []

        def opener(req, timeout=None):
            sent.append(json.loads(req.data))
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(replies.pop(0), ensure_ascii=False)}}]}).encode())

        with mock.patch("urllib.request.urlopen", opener):
            self.assertEqual(self.main("--limit", "1", *self.v03(profile=str(path))), 0, self.log)
        self.assertEqual([(b["max_tokens"], b.get("top_k")) for b in sent], [(102, None), (101, 1), (101, 1), (103, 3)])

    def test_private_sources_are_never_passed(self):
        with mock.patch.object(h3, "solve_harness_v03", side_effect=h3.solve_harness_v03) as m:
            self.assertEqual(self.main("--mock", *self.v03()), 0, self.log)
        self.assertEqual(m.call_count, 2)
        for c in m.call_args_list:
            self.assertEqual((len(c.args), c.kwargs), (4, {}))
        self.assertNotIn("sources=", pathlib.Path(run_ab.__file__).read_text(encoding="utf-8"))

    def test_probe_writes_a_file(self):
        used = [1200, 4300, 9000]

        def opener(req, timeout=None):
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{}"}}], "usage": {"completion_tokens": used.pop(0)}}).encode())

        with mock.patch("urllib.request.urlopen", opener):
            self.assertEqual(self.main("--probe-reasoning-budget", "--profile", "qwen4"), 0, self.log)
        r = json.loads((self.out / "reasoning_budget_probe.json").read_text(encoding="utf-8"))
        self.assertEqual((r["honored"], len(r["tries"]), r["max_tokens"]), (True, 3, 16384))
        self.assertEqual(self.main("--probe-reasoning-budget", "--mock"), 2)

    def test_score(self):
        self.assertEqual(self.main("--mock", *self.v03()), 0, self.log)
        qs = {q["q_num"]: q for q in (kt.Q_SINGLE, kt.Q_COMBO)}
        a, b = self.rows("a"), self.rows("b")
        b[0] |= {"final_choice": 4, "second_choice": 3, "verified_quotes": [{"unit": "4"}], "flip_rejected": [{"unit": "4"}]}
        b[1] |= {"final_choice": 1, "second_choice": 2, "flip_rejected": [{"unit": "ㄱ"}, {"unit": "ㄴ"}], "finish_reasons": ["length"]}
        b[1]["phase_tokens"]["tool"]["length_stops"] = 1
        r = score_ab.score(list(qs.values()), {1: 4, 2: 2}, a, b, {"mock": True, "model": "mock"})
        loop = r["arm_b"]["loop"]
        self.assertEqual((loop["evidence"]["with_quote"], loop["evidence"]["without_quote"]), ({"n": 1, "k": 1, "rate": 1.0}, {"n": 1, "k": 0, "rate": 0.0}))
        self.assertEqual(loop["flip_rejected"], {"questions": 2, "units": 3, "saved": 1, "lost": 1})
        self.assertEqual((loop["length_stops"]["questions"]["k"], loop["length_stops"]["by_phase"]["tool"]["k"]), (1, 1))
        md = score_ab.to_markdown(r)
        for s in ("근거 유무별 정답률: 확인된 인용 있음 1/1", "거부한 뒤집기: 2문항 3단위, 거부해서 맞음 1, 거부해서 틀림 1", "출력 상한 도달: 1/2"):
            self.assertIn(s, md)


class Bar16RunTest(RunBase):
    exam = "bar16"

    def test_no_code_change_for_the_next_exam(self):
        self.assertEqual(self.main("--mock", *self.adaptive("--harness-mode", "v03", "--profile", "qwen4")), 0, self.log)
        self.assertEqual([r["status"] for r in self.rows()], ["ok", "ok"])
        self.assertEqual((self.config()["exam"], self.config()["law_as_of"]), ("bar16", "2027-01-12"))
        box = h3.ToolBoxV3(self.lib(), subject="민사법")
        self.assertIn("새해 첫날", box.call_many([("precedent_search", {"case_no": "2026다90005", "query": "새해 첫날의 이유"})], 2000)[0] + box.call_many([("read_source", {"source_key": "precedent:2026다90005"})], 2000)[0])


class MutantTest(unittest.TestCase):
    def test_mutants(self):
        L, T, P, N, H = "LoopTest.", "ToolTest.", "PromptTest.", "PlanTest.", "HoldingTest."
        wrong = lambda pattern: mock.patch.object(h3, "_WRONG_LINK", re.compile(pattern))  # noqa: E731
        ends = lambda gone: mock.patch.object(h3, "_END", re.compile(h3._END.pattern.replace(gone, "")))  # noqa: E731
        plan = lambda *pairs: mu.source(h3, "read_plan", *pairs)  # noqa: E731
        hold = lambda *pairs: mu.source(h3, "holding_text", *pairs)  # noqa: E731
        solve = lambda *pairs: mu.source(h3, "solve_harness_v03", *pairs)  # noqa: E731
        mu.check(self, __name__, [
            ("반대의견 검사를 끈다", lambda: mu.swap(lb.Library, "dissent_of", lambda f: lambda s, c, q: None), [L + "test_dissent_is_not_law"]),
            ("원문 읽기의 의견 표지를 뺀다", lambda: mu.swap(lb.Library, "not_law_spans", lambda f: lambda s, c: []), [T + "test_dissent_is_labelled_everywhere"]),
            ("의견 표지의 글을 비운다", lambda: mu.source(h3, "_label", 'return LABELS.get(op, f"[{op} — 판례 아님]")', 'return ""'), [T + "test_dissent_is_labelled_everywhere"]),
            ("제목 줄도 본 것으로 적는다", lambda: mu.source(h3.ToolBoxV3, "take", 'for x in got["results"]:\n', 'for h in got["headlines"]:\n        self.seen[h["source_key"]] = None\n    for x in got["results"]:\n'), [T + "test_only_shown_bodies_can_be_cited"]),
            ("새 인용 없는 뒤집기를 받는다", lambda: mu.swap(h3, "reject_flips", lambda f: lambda plan, first, checks, *a: (checks, [])), [L + "test_flip_needs_a_new_quote"]),
            ("옛 인용도 새 근거로 친다", lambda: mu.source(h3, "reject_flips", "if ident(g) not in old", ""), [L + "test_flip_needs_a_new_quote"]),
            ("무너진 단위도 거부한다", lambda: mu.source(h3, "reject_flips", " and k not in fallen", ""), [L + "test_fallen_ground_may_flip"]),
            ("교정에서 도구를 주지 않는다", lambda: solve("allowed = profile.correction_tool_calls if final else 0", "allowed = 0"), [L + "test_one_tool_turn_in_the_correction"]),
            ("교정에서 도구를 두 턴 준다", lambda: solve("if calls and allowed:", "while calls and allowed:", "            _, again = read_reply(text2)", "            calls, again = read_reply(text2)"), [L + "test_one_tool_turn_in_the_correction"]),
            ("답이 없는데 도구를 준다", lambda: solve("profile.correction_tool_calls if final else 0", "profile.correction_tool_calls"), [L + "test_no_tools_without_an_answer"]),
            ("새 원문이 없어도 턴을 늘린다", lambda: solve(" and box.progress() > before", ""), [L + "test_dynamic_turns"]),
            ("턴을 늘리지 않는다", lambda: solve("            limit += 1", "            pass"), [L + "test_dynamic_turns"]),
            ("엄한 문: 조문을 보지 않는다", lambda: mu.source(h3, "strict_card", " and box.lib.rule_articles(r) & set(plan_refs)", ' and r["rule_id"] != "K-R1"'), [P + "test_strict_door"]),
            ("엄한 문: 대조를 보지 않는다", lambda: mu.source(h3, "strict_card", 'r["quote_checked"] and ', ""), [P + "test_strict_door"]),
            ("record 인데 교정한다", lambda: solve('if profile.evidence_gate == "ask" else []', ""), [L + "test_evidence_gate"]),
            ("변경된 판례를 끝까지 막는다", lambda: solve('if not (second and x["code"] == "overruled_source")', ""), [L + "test_overruled_is_asked_once"]),
            ("마지막 검사도 본 것으로 적는다", lambda: solve("show=not second", "show=True"), [L + "test_last_check_shows_nothing"]),
            ("못 실은 조문도 본 것으로 적는다", lambda: mock.patch.object(h3, "readable", lambda body, n: True), [T + "test_narrow_room_registers_only_what_was_shown"]),
            ("좁은 자리의 음수 자르기", lambda: mu.source(h3.ToolBoxV3, "case_text", "max(0, room - len(tail) - 6)", "room - len(tail) - 6"), [T + "test_case_text_in_any_room"]),
            ("이름표의 자리를 덜 뺀다", lambda: mu.source(h3.ToolBoxV3, "case_text", "len(tail) - 14", "len(tail) - 10"), [T + "test_case_text_in_any_room"]),
            ("못 실은 원문 읽기를 끝난 것으로 친다", lambda: mu.source(h3.ToolBoxV3, "read_source", "bool(text) or offset >= len(body)", "True"), [T + "test_read_source_without_room_can_be_repeated"]),
            ("장부로 답을 바꾼다", lambda: solve("    problems, good, bad = inspect(final, checks)\n    choice", '    checks = {k: {**c, **({"verdict": ledger[k]["verdict"]} if k in ledger else {})} for k, c in checks.items()}\n    problems, good, bad = inspect(final, checks)\n    choice'), [L + "test_ledger_is_only_a_memo"]),
            ("준용을 두 단계 따라간다", lambda: mu.swap(h3.ToolBoxV3, "borrowed", lambda f: lambda s, r: [x for y in f(s, r) for x in (y, *f(s, s.lib.statute(*y) or {"body": "", "law": "", "article": ""}))]), [T + "test_borrowed_articles_one_step"]),
            ("보인 청크를 엔진에 알리지 않는다", lambda: mu.source(h3.ToolBoxV3, "precedent_search", "shown=frozenset(self.chunks)", "shown=frozenset()"), [T + "test_shown_chunks_are_not_repeated"]),
            ("표 선지의 극성을 조합으로 둔다", lambda: mock.patch.object(h3, "read_plan", harness.analyze), [N + "test_table_cells_ask_for_the_right_row", N + "test_wrong_pair_is_asked", N + "test_ox_table_is_a_combo", N + "test_none_of_them_is_an_option"]),
            ("노동조합을 짝으로 본다", lambda: wrong(OLD_LINK), [N + "test_partnership_is_not_a_pair"]),
            ("발문의 끝에 묶지 않는다", lambda: wrong(h3._WRONG_LINK.pattern.removesuffix("[^것]*$")), [N + "test_partnership_is_not_a_pair"]),
            ("이미 incorrect 인 짝 문항에 안내를 뺀다", lambda: plan('if wrong else plan', 'if wrong and plan["polarity"] == "correct" else plan'), [N + "test_every_wrong_pair_gets_the_note"]),
            ("읽지 못한 조합형을 짝 문항으로 다룬다", lambda: plan('if kind != "ox_matrix":', "if False:"), [N + "test_unread_groups_keep_the_ask"]),
            ("교정 문구에 '옳은 것' 을 남긴다", lambda: solve('if plan.get("grouped"):', "if False:"), [N + "test_unread_groups_keep_the_ask"]),
            ("'없' 만 있으면 빈 조합으로 읽는다", lambda: mock.patch.object(h3, "_NO_PICK", re.compile(".*없.*")), [N + "test_options_are_read_strictly"]),
            ("글자만 모아 조합으로 읽는다", lambda: mock.patch.object(h3, "_PICKS", re.compile(".*[ㄱ-ㅎ].*")), [N + "test_options_are_read_strictly"]),
            ("analyze 가 느슨하게 읽은 조합을 믿는다", lambda: plan('and (not kind.startswith("select") or None not in combo.values())', ""), [N + "test_options_are_read_strictly"]),
            ("머리글의 점을 읽지 못한다", lambda: mock.patch.object(h3, "_OX_CELL", re.compile(h3._OX_CELL.pattern.replace(".．", ""))), [N + "test_options_are_read_strictly"]),
            ("겹친 칸을 덮어쓴다", lambda: mu.source(h3, "table_combo", " and len({m[1] for m in cells}) == len(cells)", ""), [N + "test_options_are_read_strictly"]),
            ("줄 끝을 보지 않는다", lambda: ends("|(?=\\n)"), [H + "test_lines_without_a_period_are_ends"]),
            ("'음.'·'경우.' 를 보지 않는다", lambda: ends("|음|함|임|됨|경우"), [H + "test_lines_without_a_period_are_ends"]),
            ("바로 붙은 번호를 보지 않는다", lambda: ends("|\\d{1,2}[.]\\s"), [H + "test_lines_without_a_period_are_ends"]),
            ("줄바꿈 뒤에서 끝난 발췌를 늘린다", lambda: hold('i if body[i - 1:i] == "\\n" else next', "next"), [H + "test_lines_without_a_period_are_ends"]),
            ("'사례.' 를 두 글자로 센다", lambda: hold("i - 3", "i - 2"), [H + "test_a_case_ending_is_an_end"]),
            ("긴 이웃 문장이 맞는 문장을 밀어낸다", lambda: hold("if whole is None:", "if True:"), [H + "test_a_long_neighbour_does_not_push_out_the_match"]),
            ("맞지 않아도 앞 문장으로 되돌린다", lambda: hold("elif _term_weight(lib, body[a:whole], ts) >= _term_weight(lib, body[tail(whole):b], ts):", "elif True:"), [H + "test_a_long_neighbour_does_not_push_out_the_match"]),
            ("끝의 빈칸에서 자른다", lambda: hold("b - n, b - 1)", "b - n, b)"), [H + "test_a_blank_at_the_end_is_not_the_cut"]),
            ("표 선지를 옳지 않은 것 고르기로 검사한다", lambda: plan('"incorrect" if wrong else "correct", "linked"', '"incorrect", "linked"'), [N + "test_table_cells_ask_for_the_right_row"]),
            ("잘못된 짝을 묻는 발문을 놓친다", lambda: plan("bool(_WRONG_LINK.search(ask_sentence(q[\"stem\"])))", "False"), [N + "test_wrong_pair_is_asked"]),
            ("발문 가운데의 '옳지 않은 것' 에 걸린다", lambda: wrong(OLD_LINK.split("(?=[은인이]")[0]), [N + "test_ox_table_is_a_combo"]),
            ("'잘못 연결된 …' 을 다 잘못된 짝으로 본다", lambda: mock.patch.object(h3, "_WRONG_LINK", re.compile("잘못\\s*연결")), [N + "test_other_asks_are_left_alone"]),
            ("O·X 표를 지문 조합으로 읽지 않는다", lambda: mock.patch.object(h3, "table_combo", lambda option, kind: None), [N + "test_ox_table_is_a_combo", N + "test_none_of_them_is_an_option"]),
            ("빠진 지문을 보지 않는다", lambda: plan("set(c) == set(units)", "set(c) <= set(units)"), [N + "test_ox_table_is_a_combo"]),
            ("짝 안내를 뺀다", lambda: solve('LINK_NOTE if plan.get("linked") else ', ""), [N + "test_table_cells_ask_for_the_right_row"]),
            ("요지를 글자 수로 자른다", lambda: mock.patch.object(h3, "holding_text", lambda lib, e, u: (tools.clip(lib.engine.db.execute("SELECT body FROM precedents").fetchone()[0][e["start"]:e["stop"]], 350), None, False)), [H + "test_the_predicate_survives", H + "test_near_sentences_are_kept_whole"]),
            ("긴 문장의 뒤를 버린다", lambda: hold("                a = tail(a)", "                b = a + n"), [H + "test_the_predicate_survives"]),
            ("끊긴 발췌를 그대로 둔다", lambda: hold('a, b = e["start"], to_end(e["stop"])', 'a, b = e["start"], e["stop"]'), [H + "test_an_excerpt_cut_mid_sentence_is_finished"]),
            ("창의 끝을 문장에 맞추지 않는다", lambda: hold("cut, b = b, to_end(b)", "cut, b = b, b - 9"), [H + "test_near_sentences_are_kept_whole"]),
            ("일부만 실은 청크도 본 것으로 적는다", lambda: mu.source(h3, "recall_v03", "if whole:", "if True:"), [H + "test_only_whole_chunks_count_as_shown"]),
            ("같은 조각을 두 번 싣는다", lambda: mu.source(h3, "recall_v03", ' or (e["chunk"], text) in parts', ""), [H + "test_same_part_is_not_repeated"]),
            ("단계를 요청에 넣지 않는다", lambda: mu.source(llm.ChatClient, "chat", "self.phases[phase] if phase is not None else self", "self"), ["ClientTest.test_phase_values_reach_the_body"]),
        ])


if __name__ == "__main__":
    unittest.main()
