"""넷째 독립 감사(R4)가 재현한 반례의 회귀 시험: B2 글로 말한 답의 어순, B5 서버 실행 인자의 표기."""

import json
import unittest

import test_bar16_audit as r1
import test_bar16_audit_r3 as r3
from kit import Script, answer, final, kt, row

from bar16_eval_patch import preflight, results, scoring
from oyer_harness import harness_v03, run_ab

CALL, KEEP = r3.CALL, "다시 보아도 고칠 것이 없다"
SAID = ("정답은 2번입니다.", "2번이 정답입니다.", "②가 정답이다.", "정답은 ②이다.", "②번이 답", "2가 정답이다", "**2번**이 정답입니다.", "(2)가 정답", "２번이 정답", "❷가 정답", "2️⃣가 정답", "제 답은 두 번째 선지입니다", "두 번째가 정답이다", "둘째 선지가 답이다",
        "이번이 정답입니다", "삼번이 정답입니다", "2번을 정답으로 고칩니다.", "답을 1번에서 2번으로 바꾼다", "답을 1에서 2로 바꾼다", "2번으로 바꿉니다", "2번을 고른다", "2번을 선택합니다", "2번이 맞습니다.", "2번이 옳다", "선지 2가 정답", "2번 선지가 맞다", "결론: 2", "답 → 2", "정답\n\n2번", "정답\n\n**2**",
        "2", "2번", "②", "2입니다.", "검토를 마쳤다. 따라서 2번.", "저는 2번이라고 봅니다", "1번이 아니라 2번이다", "정답은 6번", "6번이 정답", "1번이 정답이라는 답을 유지한다", '{"answer": 2}', '{"brief_reason": "2번이 정답이다"}',
        "The answer is 2.", "2 is the answer.", "Option 2 is correct.", "I choose 2")
SILENT = ("", " \n", "다시 보아도 고칠 것이 없다", "끝없는 풀이", "고치지 않는다", "2번은 옳다. 3번은 판례와 다르다", "1번부터 다시 본다", "제103조 제2항에 따르면 답은 그대로다", "상법 제403조 ③", "판례 2개를 보아도 답은 그대로다", "요건은 2가지이고 답은 그대로다", "2 이상이어야 한다는 답은 그대로다",
          "1. 다시 보았다\n2. 답은 그대로다", "2020다1234 판결을 보아도 답은 그대로다", "앞의 응답을 2개 더 보아도 그대로다", "피고의 답변 2개", "2번은 피고의 답변서를 본다", "2번은 앞의 응답과 같다", "2번은 옳다. 답은 그대로다", CALL, CALL.replace("보리밭", "2번이 정답입니다"), "다시 찾아본다. " + CALL,
          '{"polarity_understood":"옳지 않은 선지 1개를 고르기(오답 찾기)","tool_calls":[]}', '{\n  "option_checks": {\n    "1": {\n    "verdict": "X"\n    }\n  }\n}',  # 앞선 실측에서 나온 답 없는 응답의 꼴
          '{"polarity_understood": "옳지 않은 것 하나를 고르는 문제", "option_checks": {"1": {"verdict": "O", "note": "상법 제406조의2"}, "2": {"verdict": "X"', '{"ledger":{"1":{"verdict":"O","why":"상계 다음날 지체"},"2":{"verdict":"O"}}}')


class B2WordOrderDoesNotMatter(r1.Bundle):
    def corrected(self, *replies):
        """첫 답 1 은 지문 판정(2)과 어긋나 교정을 부른다. replies 는 교정에서 차례로 낸 글이다."""
        lib = kt.library(kt.kit(self.d / str(len(list(self.d.iterdir())))), base=None)
        self.addCleanup(lib.close)
        return harness_v03.solve_harness_v03(kt.Q_SINGLE, Script(answer(1, wrong=2), *replies), lib, r1.CLASSIC)

    def test_every_way_of_saying_an_answer_ends_the_question(self):
        for text in SAID:
            self.assertTrue(results.gives_answer(text), text)
            self.assertIsNone(results.submitted({"responses": [final(1), text]}), text)
            self.assertEqual(results.submitted({"responses": [text, final(1)]}), 1, text)  # 뒤에 바른 답을 내면 그것을 센다
        self.assertTrue(results.gives_answer("2번이 정답입니다. " + CALL))  # 도구 호출의 앞뒤에 답을 적었다

    def test_no_answer_leaves_the_earlier_one(self):
        for text in SILENT:
            self.assertFalse(results.gives_answer(text), text)
            self.assertEqual(results.submitted({"responses": [final(1), text]}), 1, text)

    def test_the_real_harness_with_both_orders(self):
        for text in ("정답은 2번입니다.", "2번이 정답입니다.", "②가 정답이다."):
            o = scoring.outcome(row(1, "공법", 1, "B") | self.corrected(text), {1})
            self.assertEqual((o["strict"], o["system"]), (False, True), text)
        for replies in ((KEEP,), (CALL, KEEP)):
            self.assertTrue(scoring.outcome(row(1, "공법", 1, "B") | self.corrected(*replies), {1})["strict"], replies)

    def test_the_audited_table(self):
        """A 만 6개 맞은 150문항에서 한 문항의 교정만 바꾼다. 글의 어순과 관계없이 Holm p 는 0.0625 여야 한다."""
        self.build()
        for i, (_, en, _) in enumerate(r1.SUBJECTS):
            f = self.d / "A" / en / "rows.jsonl"
            self.put(f, [r if i == 0 and r["q_num"] <= 6 else r | {"final_choice": 2, "responses": [final(2)]} for r in run_ab.read_rows(f)])
        p = self.d / "A" / "public" / "rows.jsonl"
        rows = run_ab.read_rows(p)
        for text, strict, holm, reject in (("정답은 2번입니다.", 6, 0.0625, False), ("2번이 정답입니다.", 6, 0.0625, False), ("②가 정답이다.", 6, 0.0625, False), (KEEP, 7, 0.03125, True)):
            self.put(p, [*rows[:6], rows[6] | self.corrected(text), *rows[7:]])
            (self.d / "sealed.json").unlink(missing_ok=True)
            self.assertEqual((self.seal()[0], self.score()[0]), (0, 0))
            r = json.loads((self.d / "report.json").read_text(encoding="utf-8"))
            self.assertEqual((r["confirmatory"], r["arms"]["A"]["strict"]), (True, strict), text)
            self.assertEqual([(v["p_holm"], v["reject"]) for v in r["primary"].values()], [(holm, reject)] * 2, text)


B, E = "--reasoning-budget", "LLAMA_ARG_THINK_BUDGET"
READ = {f"{B} -1": ["-1"], f"{B}=-1": ["-1"], f'{B}\t"-1"': ["-1"], "-c 81920": [], f"{B} 12288": ["12288"], f"{B}=12288": ["12288"], f"{B}\t12288": ["12288"], f'{B} "12288"': ["12288"], f"{B} '12288'": ["12288"], f'{B}="12288"': ["12288"], f'"{B}" 12288': ["12288"],
        f'"{B}=12288"': ["12288"], f"{B}\n12288": ["12288"], f"{B} \\\n  12288": ["12288"], f"-c 81920 \\\n{B} 12288": ["12288"], f"--reasoning-bud'get' 12288": ["12288"], "--reasoning_budget 12288": ["12288"], f"{E}=12288 llama-server -c 81920": ["12288"],
        f"{B} -1 {B}\t0": ["-1", "0"], f"{B}-message 'reasoning is over' {B} -1": ["-1"], f"{E}_MESSAGE=end {B} -1": ["-1"]}
UNREADABLE = (B, f"{B}=", f"{B} -c 81920", f"{B} many", f"{B} 1.5", f'{B} "12288', f'"{B} 12288"', f"{B}\u00a012288", f"{B}:12288", f"{B} $N", "-c 81920 $OPTS", "-c 81920 `cat opts`", None, 5)


class B5FlagsAreReadAsTheShellReadsThem(r1.World):
    NAME = "35B 서버에 고정된 사고 예산 없음"

    def setUp(self):
        super().setUp()
        self.r, self.kw = self.world()

    def test_reading(self):
        for flags, want in READ.items():
            self.assertEqual(preflight.reasoning_budgets(flags), want, repr(flags))
        for flags in UNREADABLE:
            self.assertIsNone(preflight.reasoning_budgets(flags), repr(flags))

    def test_the_whole_freeze(self):
        """감사처럼 등록값과 서버 기록에 같은 글자를 넣고 동결 점검 전체를 돌린다. 이 항목 하나만 떨어져야 한다."""
        text = self.kw["server"].read_text(encoding="utf-8")
        cases = [(f, w is not None and set(w) <= {"-1"}) for f, w in READ.items()] + [(f, False) for f in UNREADABLE if isinstance(f, str)]
        for flags, ok in cases:
            got = json.loads(text)
            got["servers"]["35b"]["flags"] = self.r["server"]["flags_35b"] = flags
            failed = {n for n, passed, _ in preflight.evidence_problems(self.r, got) if not passed}
            self.assertEqual(failed, set() if ok else {self.NAME}, repr(flags))
        for record, registered in ((f"{B} -1", f"{B} many"), (f"{B} many", f"{B} -1"), (f"{B} -1", f"{B}\t12288"), (f"{B}\t12288", f"{B} -1")):  # 한쪽만 틀려도 떨어진다
            got = json.loads(text)
            got["servers"]["35b"]["flags"], self.r["server"]["flags_35b"] = record, registered
            self.assertIn(self.NAME, {n for n, passed, _ in preflight.evidence_problems(self.r, got) if not passed})
        for flags in (f"-c 81920 {B}\t12288", f'-c 81920 {B} "12288"', f"-c 81920 {B}\t-1"):
            got = json.loads(text)
            got["servers"]["35b"]["flags"] = self.r["server"]["flags_35b"] = flags
            p = self.d / "same.json"
            p.write_text(json.dumps(got), encoding="utf-8")
            self.assertEqual(self.NAME in self.failed(self.r, self.kw | {"server": p}), "12288" in flags, repr(flags))


if __name__ == "__main__":
    unittest.main()
