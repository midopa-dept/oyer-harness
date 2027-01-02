"""셋째 독립 감사(R3)가 재현한 반례의 회귀 시험: B2 규격 밖의 마지막 교정, B4 응답 없는 성공 줄, 보완 B5 사고 예산 확인."""

import copy
import json
import unittest
from unittest.mock import patch

import test_bar16_audit as r1
from kit import Script, answer, final, kt, row

from bar16_eval_patch import results, runner, scoring
from oyer_harness import harness_v03, llm, run_ab

REG, CLASSIC = r1.REG, r1.CLASSIC
CALL = json.dumps({"tool_calls": [{"name": "precedent_search", "arguments": {"query": "보리밭"}}]}, ensure_ascii=False)


class B2TheLastAnswerIsFoundByPosition(r1.Bundle):
    def corrected(self, second):
        """첫 답 1 은 지문 판정(2)과 어긋나 교정을 부른다. second 는 교정에서 낸 글이다."""
        lib = kt.library(kt.kit(self.d / str(len(list(self.d.iterdir())))), base=None)
        self.addCleanup(lib.close)
        return harness_v03.solve_harness_v03(kt.Q_SINGLE, Script(answer(1, wrong=2), second), lib, CLASSIC)

    def test_a_bad_number_in_the_correction_ends_the_question(self):
        for bad in ("6", "0", "-1", "4.0", "false", "null", '"둘"', "[1]", "9" * 5000):
            got = self.corrected('{"final_choice": ' + bad + "}") if len(bad) < 5000 else {"responses": [answer(1), '{"final_choice": ' + bad + "}"], "final_choice": 1}
            self.assertEqual(got["final_choice"], 1, bad)  # 하네스는 앞의 답을 남긴다
            o = scoring.outcome(row(1, "공법", 1, "B") | got, {1})
            self.assertEqual((results.submitted(got), o["format"], o["strict"], o["system"], o["origin"]), (None, "loose", False, True, "loose"), bad)

    def test_which_response_is_the_last_answer(self):
        one = final(1)
        for last, want in (('{"final_choice": 6}', None), ('{"final_choice": 6,}', None), ('{"final_choice": ', None), ('답: {"final_choice": 2}', None), ("정답은 2번", None), ("최종 답: 1번 또는 2번", None), ('{"final_choi\\u0063e": 6}', None),
                           (CALL[:-1] + ', "final_choice": 6}', None), (CALL, 1), (CALL.replace("보리밭", "정답은 2번 final_choice"), 1), ("다시 보아도 고칠 것이 없다", 1), ("끝없는 풀이", 1), ("", 1), (final(2), 2)):
            self.assertEqual(results.submitted({"responses": [one, last]}), want, last)
        self.assertEqual(results.submitted({"responses": ['{"final_choice": 6}', final(2)]}), 2)  # 다시 물어 받은 바른 답은 센다
        self.assertIsNone(results.submitted({"responses": [CALL, "글"]}))

    def test_the_audited_flip_of_both_hypotheses(self):
        """A 만 6개 맞은 상태에서 한 문항의 교정이 6 이다. 전에는 7개가 되어 두 가설을 모두 기각했다."""
        self.build()
        p = self.d / "A" / "public" / "rows.jsonl"
        for i, (_, en, _) in enumerate(r1.SUBJECTS):
            f = self.d / "A" / en / "rows.jsonl"
            self.put(f, [r if i == 0 and r["q_num"] <= 6 else r | {"final_choice": 2, "responses": [final(2)]} for r in run_ab.read_rows(f)])
        rows = run_ab.read_rows(p)
        for n, second in enumerate(('{"final_choice": 6}', final(2))):
            kept = {k: v for k, v in self.corrected(second).items()}
            self.put(p, [*rows[:6], rows[6] | kept, *rows[7:]])
            (self.d / "sealed.json").unlink(missing_ok=True)
            self.assertEqual((self.seal()[0], self.score()[0]), (0, 0))
            r = json.loads((self.d / "report.json").read_text(encoding="utf-8"))
            self.assertEqual((r["confirmatory"], r["arms"]["A"]["strict"]), (True, 6), n)
            self.assertEqual([(v["p_holm"], v["reject"]) for v in r["primary"].values()], [(0.0625, False)] * 2)

    def test_the_last_json_still_counts_for_every_arm(self):
        for tag in ("B", "CTRL_B", "CTRL_C"):
            self.assertTrue(scoring.outcome(row(1, "공법", 3, tag), {3})["strict"])


class B4SuccessNeedsAResponse(r1.Bundle):
    def empty(self, r, **kw):
        out = r | {"turns": 0, "responses": [], "finish_reasons": [], "prompt_tokens": 0, "completion_tokens": 0, "final_choice": None} | kw
        out.pop("usage_raw")
        if "phase_tokens" in out:
            out["phase_tokens"] = {}
        if "budget" in out:
            out["budget"] = {"total": 65536, "granted": [], "used": [], "within": True}
        return out

    def test_the_audited_row_is_refused_in_every_arm(self):
        self.build()
        self.assertEqual(self.seal()[0], 0)
        for arm in REG["arms"]:
            p = self.d / arm / "public" / "rows.jsonl"
            good = p.read_text(encoding="utf-8")
            rows = run_ab.read_rows(p)
            self.put(p, [self.empty(rows[0]), *rows[1:]])
            with patch.object(scoring, "load_answers", side_effect=AssertionError("정답을 열었다")):
                rc, log = self.score()
            self.assertEqual(rc, 2)
            self.assertIn("받은 응답이 하나도 없는데", log)
            (self.d / "sealed.json").replace(self.d / "kept.json")
            self.assertEqual((self.seal()[0], (self.d / "sealed.json").exists()), (2, False))
            (self.d / "kept.json").replace(self.d / "sealed.json")
            p.write_text(good, encoding="utf-8")
        self.assertEqual(self.score()[0], 0)

    def test_the_other_layers_refuse_it_too(self):
        """줄 검사를 거치지 않아도 상한 검사는 떨어뜨리고, 채점은 풀지 않은 문항으로 본다."""
        k = ("공법", 1)
        for arm in REG["arms"]:
            bad = self.empty(row(1, "공법", 1, runner.LABEL.get(arm, "B")))
            for r in (bad, bad | {"usage_raw": []}):
                self.assertIn("사용량 없음", results.limit_problem(arm, [r], REG))
        arms = {a: {k: row(1, "공법", 1, runner.LABEL.get(a, "B"))} for a in "ABC"}
        score = lambda x: scoring.score({k: None}, {k: {1}}, x, primary=REG["primary"], secondary=REG["secondary"], registered=True)  # noqa: E731
        self.assertTrue(score(arms)["confirmatory"])
        r = score(arms | {"A": {k: self.empty(arms["A"][k])}})
        self.assertEqual((r["state"]["A"], r["confirmatory"], r["primary"]["A vs B"]["reject"], r["arms"]["A"]["strict"]), ("partial", False, None, 0))

    def check(self, r):
        files = {"공법": {"sha256": "x", "exam": r1.TITLE, "ids": {1}}}
        results.check_rows("A", "rows.jsonl", [r], {"questions_sha256": "x", "model": "mock"}, files)

    def test_counts_are_whole_numbers(self):
        good = row(1, "공법", 1, "B")
        self.check(good)
        for turns in (True, 1.0, "1", None):
            with self.assertRaises(ValueError, msg=turns):
                self.check(good | {"turns": turns})
        for calls in (True, 1.0, -1):
            self.assertIsNotNone(results.limit_problem("A", [good | {"phase_tokens": {"tool": {"calls": calls, "completion_tokens": 20}}}], REG))
        name, spent = next(iter(good["phase_tokens"].items()))
        other = next(k for k in REG["arms"]["A"]["limits"]["per_response"] if k != name)
        for calls, bad in ((0, False), (-1, True)):  # 합은 맞고 횟수만 음수인 단계
            got = results.limit_problem("A", [good | {"phase_tokens": {name: spent, other: {"calls": calls, "completion_tokens": 0}}}], REG)
            self.assertEqual(got is not None, bad, calls)

    def test_a_failure_before_any_response_is_an_error_row(self):
        failed = {k: v for k, v in row(1, "공법", None, "B").items() if k in ("q_num", "arm", "attempt", "exam", "subject", "model", "final_choice")} | {"status": "error", "error": "끊김"}
        self.check(failed)
        self.assertTrue(results.was_run(failed))
        for change in ({"error": ""}, {"error": None}, {"error": 5}, {"final_choice": 1}):
            with self.assertRaisesRegex(ValueError, "오류 줄이다"):
                self.check(failed | change)
        with self.assertRaisesRegex(ValueError, "오류 줄이다"):
            self.check({k: v for k, v in failed.items() if k != "error"})
        d = self.d / "real"
        d.mkdir()
        lib = kt.library(kt.kit(self.d), base=None)
        self.addCleanup(lib.close)
        run_ab.run([{**kt.Q_SINGLE, "exam": r1.TITLE, "subject": "공법"}], llm=Script(llm.LLMError("끊김")), corpus=lib, out_dir=d, arms="B", profile=CLASSIC, harness_mode="v03", log=lambda s: None)
        real = results.all_rows(d / "arm_b.jsonl")[0]
        self.check(real | {"model": "mock"})


class MinorTheThinkingBudgetNeedsServerEvidence(r1.World):
    NAME = "35B 서버에 고정된 사고 예산 없음"

    def setUp(self):
        super().setUp()
        self.r, self.kw = self.world()

    def passed(self, record):
        p = self.d / "record.json"
        p.write_text(record if isinstance(record, str) else json.dumps(record), encoding="utf-8")
        return self.NAME not in self.failed(self.r, self.kw | {"server": p})

    def test_no_evidence_is_not_a_pass(self):
        good = json.loads(self.kw["server"].read_text(encoding="utf-8"))
        self.assertTrue(self.passed(good))
        for text in ("null", "", "{}", "[]", '{"servers": null}', '{"servers": {"35b": null}}', '{"servers": {"35b": {}}}'):
            self.assertFalse(self.passed(text), text)
        for flags in (None, "", "  ", 5, "-c 81920 --reasoning-budget 12288", "-c 81920 --reasoning-budget=0", "--reasoning-budget -1 --reasoning-budget 12288"):
            changed = copy.deepcopy(good)
            changed["servers"]["35b"]["flags"] = flags
            self.assertFalse(self.passed(changed), flags)
        self.assertIn(self.NAME, self.failed(self.r, self.kw | {"server": None}))

    def test_the_registered_flags_are_still_read(self):
        self.r["server"]["flags_35b"] = "-c 81920 --reasoning-budget 12288"
        self.assertFalse(self.passed(self.kw["server"].read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
