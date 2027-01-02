"""둘째 독립 감사(R2)가 재현한 반례의 회귀 시험: B2 표준 JSON, B4 응답별 상한과 마지막 줄, B5 서버 실측값, 보완 둘."""

import copy
import json
import unittest
from unittest.mock import patch

import test_bar16_audit as r1
from kit import Script, answer, final, kt, row

from bar16_eval_patch import controls as ct
from bar16_eval_patch import preflight, results, runner, scoring
from oyer_harness import harness_v03, llm, run_ab

REG, BUDGET, CLASSIC = r1.REG, r1.BUDGET, r1.CLASSIC
NAN = '{"final_choice": 3, "brief_reason": NaN}'
RAW_NEWLINE = '{"final_choice": 3, "brief_reason": "첫 줄\n둘째 줄"}'


class B2StandardJsonOnly(r1.Temp):
    def test_the_two_cases_of_the_audit(self):
        """풀이는 느슨하게 읽고 한 번에 끝난다. 그래도 엄격 점수에는 들어가지 않는다."""
        for text in (NAN, RAW_NEWLINE):
            r = row(1, "공법", None, "CTRL_B") | ct.solve_control(kt.Q_SINGLE, Script(text), BUDGET)
            self.assertEqual((r["turns"], r["final_choice"], r["parse_fallback"]), (1, 3, False))
            o = scoring.outcome(r, {3})
            self.assertEqual((o["format"], o["strict"], o["system"], o["lenient"], o["origin"]), ("loose", False, True, True, "loose"))

    def test_the_harness_is_held_to_the_same_rule(self):
        lib = kt.library(kt.kit(self.d), base=None)
        self.addCleanup(lib.close)
        good = answer(2)
        for text, want in ((good, True), (good[:-1] + ', "note": NaN}', False), (good[:-1] + ', "note": "가\n나"}', False)):
            r = row(1, "공법", None, "B") | harness_v03.solve_harness_v03(kt.Q_SINGLE, Script(text, text, text), lib, CLASSIC)
            self.assertEqual((r["final_choice"], scoring.outcome(r, {2})["strict"]), (2, want))

    def test_what_counts_as_the_required_json(self):
        good = ('{"final_choice": 3}', ' \r\n\t{"final_choice": 3}\n', '{"final_choice": 3, "brief_reason": "첫 줄\\n둘째 줄", "x": [1.5, null, true]}', '{"brief_reason": "③", "final_choice": 3}')
        bad = (NAN, RAW_NEWLINE, '{"final_choice": 3, "x": Infinity}', '{"final_choice": 3, "x": -Infinity}', '{"final_choice": 3, "x": "탭\t"}', '{"final_choice": 3,}', "{'final_choice': 3}", '{"final_choice": 1, "final_choice": 3}',
               '{"final_choice": 3, "x": {"a": 1, "a": 2}}', '```json\n{"final_choice": 3}\n```', '답은 다음과 같다. {"final_choice": 3}', '{"final_choice": 3} 끝', '{"final_choice": 3}{"final_choice": 3}', '[{"final_choice": 3}]',
               '\u00a0{"final_choice": 3}', '{"final_choice": "③"}', '{"final_choice": "3"}', '{"final_choice": "3번"}', '{"final_choice": 3.0}', '{"final_choice": true}', '{"final_choice": 6}', '{"final_choice": 0}', "정답은 3번", "")
        for texts, want in ((good, 3), (bad, None)):
            for t in texts:
                self.assertEqual(results.submitted({"responses": [t]}), want, t)
                self.assertEqual(scoring.outcome(row(1, "공법", 3, "B", responses=[t]), {3})["strict"], want == 3, t)

    def test_a_loose_last_answer_does_not_revive_an_earlier_one(self):
        r = row(1, "공법", 3, "B", responses=[final(3), RAW_NEWLINE])
        self.assertIsNone(results.submitted(r))
        self.assertFalse(scoring.outcome(r, {3})["strict"])

    def test_loose_answers_leave_the_json_only_comparison_and_are_shown(self):
        k = ("공법", 1)
        arms = {"A": {k: row(1, "공법", 3, "B", responses=[NAN])}, "B": {k: row(1, "공법", 4, "CTRL_B")}, "C": {k: row(1, "공법", 4, "CTRL_C")}}
        r = scoring.score({k: None}, {k: {3}}, arms, primary=REG["primary"], secondary=REG["secondary"])
        v = r["primary"]["A vs B"]
        self.assertEqual((v["gained"], v["both_json_only"]["n"], v["system"]["gained"], r["arms"]["A"]["format"]["loose"]), (0, 0, 1, 1))
        self.assertIn("규격 밖 답", scoring.markdown(r, "시험"))


def spent(arm, used, caps=None, phases=None, **kw):
    """응답마다 used 토큰을 쓴 줄."""
    n = len(used)
    r = row(1, "공법", 1, runner.LABEL.get(arm, "B"), turns=n, completion_tokens=sum(used), usage_raw=[{"completion_tokens": u} for u in used], finish_reasons=["stop"] * n, responses=["글"] * (n - 1) + [final(1)])
    if arm in runner.LABEL:
        r["budget"] = {"total": 65536, "granted": caps, "used": used, "within": True}
    else:
        r["phase_tokens"] = phases or {"tool": {"calls": n, "completion_tokens": sum(used)}}
    return r | kw


class B4EveryResponseHasItsOwnCap(r1.Bundle):
    def fault(self, arm, *a, **kw):
        return results.limit_problem(arm, [spent(arm, *a, **kw)], REG)

    def test_the_registered_caps(self):
        for arm, used, caps in (("B", [20], [49152]), ("B", [20, 8192], [49152, 8192]), ("C", [49152, 8192, 2048, 2048, 2048, 2048], [49152, 8192, 2048, 2048, 2048, 2048]), ("B", [49152, 100, 8192], [49152, 8192, 8192]), ("A", [8192] * 5, None), ("E", [2048] * 5, None)):
            self.assertIsNone(self.fault(arm, used, caps), (arm, used))
        for arm, used, caps in (("A", [20, 9000], None), ("D", [8193], None), ("E", [2049, 5], None), ("B", [20, 9000], [49152, 9000]), ("B", [20, 9000], [49152, 8192]), ("B", [49153], [49152]),
                                ("C", [49152, 8192, 2049], [49152, 8192, 2049]), ("C", [20, 20], [49152, 2048]), ("B", [20, 20], [49152, 9000])):
            self.assertIsNotNone(self.fault(arm, used, caps), (arm, used, caps))

    def test_missing_usage_is_not_zero_usage(self):
        self.assertIn("사용량 없음", self.fault("B", [0, 10], [49152, 8192]))
        for arm, caps in (("A", None), ("B", [49152]), ("C", [49152])):
            for raw in ([], [{}], [None], [{"completion_tokens": None}], [{"completion_tokens": True}], [{"completion_tokens": 20.0}], [{"completion_tokens": 20}] * 2, None):
                self.assertIn("사용량 없음", self.fault(arm, [20], caps, usage_raw=raw), raw)

    def test_harness_phases_are_added_up(self):
        t = lambda c, n: {"calls": c, "completion_tokens": n}  # noqa: E731
        self.assertIsNone(self.fault("A", [10, 20, 30], phases={"tool": t(1, 10), "final": t(1, 20), "correction": t(1, 30)}))
        for phases in ({"tool": t(2, 30)}, {"tool": t(3, 61)}, {"tool": t(1, 20), "final": t(1, 10), "correction": t(1, 30)}, {"tool": t(3, 60), "extra": t(0, 0)}, {}, None):
            r = spent("A", [10, 20, 30]) | {"phase_tokens": phases}
            self.assertIn("응답 하나의 상한", results.limit_problem("A", [r], REG), phases)

    def test_what_the_solvers_really_write_is_accepted(self):
        """진짜 풀이 코드가 남기는 줄은 통과한다. 상한에 꼭 닿은 응답도 마찬가지다."""
        lib = kt.library(kt.kit(self.d), base=None)
        self.addCleanup(lib.close)
        cut = lambda n: ("끝없는 풀이", "length", n)  # noqa: E731
        for steps in ([final(2)], [cut(49152), cut(8192), *[("글", "stop", 2048)] * 4], [("글", "stop", 7), final(2)]):
            for arm in "BC":
                got = ct.solve_control(kt.Q_SINGLE, Script(*steps), BUDGET, material=ct.rag_material(kt.Q_SINGLE, lib) if arm == "C" else None)
                self.assertIsNone(results.limit_problem(arm, [row(1, "공법", None, runner.LABEL[arm]) | got], REG))
        got = harness_v03.solve_harness_v03(kt.Q_SINGLE, Script(cut(8192), *[("글", "stop", 8192)] * 5), lib, CLASSIC)
        self.assertEqual(got["turns"], 6)
        self.assertIsNone(results.limit_problem("A", [row(1, "공법", None, "B") | got], REG))

    def replace_row(self, arm, changed):
        p = self.d / arm / "public" / "rows.jsonl"
        rows = run_ab.read_rows(p)
        self.put(p, [rows[0] | changed, *rows[1:]])

    def refused(self, said):
        with patch.object(scoring, "load_answers", side_effect=AssertionError("정답을 열었다")):
            rc, log = self.score()
        self.assertEqual(rc, 2, log)
        self.assertIn(said, log)

    def test_the_audited_overruns_never_reach_a_verdict(self):
        """감사의 반례: 이대로 봉인하고 채점해 confirmatory=True 가 나왔다."""
        self.build()
        self.replace_row("A", {k: v for k, v in spent("A", [9000]).items() if k != "model"})
        self.replace_row("B", {k: v for k, v in spent("B", [20, 9000], [49152, 9000]).items() if k != "model"})
        rc, log = self.seal()
        self.assertEqual((rc, log.count("등록한 출력 상한을 어겼거나")), (0, 2), log)
        self.refused("A: 등록한 출력 상한을 어겼거나 확인할 수 없는 문항 ['공법:1 응답 하나의 상한']")

    def test_a_last_line_without_a_newline_is_not_ignored(self):
        self.build()
        p = self.d / "C" / "civil" / "rows.jsonl"
        good = p.read_text(encoding="utf-8")
        other = json.dumps(run_ab.read_rows(self.d / "B" / "civil" / "rows.jsonl")[0], ensure_ascii=False)
        for tail, said in ((other, "개행으로 닫히지 않았다"), ('{"q_num": 1', "개행으로 닫히지 않았다"), (" ", "개행으로 닫히지 않았다"), (other + "\n", "이 군의 결과가 아니다"), ("\n", "71번째 줄이"), ('{"q_num": NaN}\n', "71번째 줄이"),
                           ('{"arm": "CTRL_B", "arm": "CTRL_C"}\n', "71번째 줄이")):
            p.write_text(good + tail, encoding="utf-8")
            rc, log = self.seal()
            self.assertEqual((rc, (self.d / "sealed.json").exists()), (2, False), tail)
            self.assertIn(said, log)
            self.refused(said)
        p.write_text("", encoding="utf-8")
        self.assertIn("비었거나", self.seal()[1])
        p.write_text(good, encoding="utf-8")
        self.assertEqual((self.seal()[0], self.score()[0]), (0, 0))


class B5TheServerRecordStandsAlone(r1.World):
    def setUp(self):
        super().setUp()
        self.r, self.kw = self.world()
        self.good = json.loads(self.kw["server"].read_text(encoding="utf-8"))
        self.local = [(n, self.d / f) for n, m in self.r["models"].items() for f in m["files"]]

    def freeze(self, record, gguf=()):
        p = self.d / "record.json"
        p.write_text(record if isinstance(record, str) else json.dumps(record), encoding="utf-8")
        return self.failed(self.r, self.kw | {"server": p, "gguf": gguf})

    def changed(self, change):
        e = copy.deepcopy(self.good)
        change(e)
        return e

    def test_good_local_files_never_repair_the_server_record(self):
        self.assertEqual(self.freeze(self.good, self.local), [])
        for change, want in ((lambda e: e["models"]["35b"][0].update(sha256="0" * 64), ["서버의 모델 35b big-1.gguf"]), (lambda e: e["models"].pop("35b"), ["서버의 모델 35b big-1.gguf", "서버의 모델 35b big-2.gguf"]),
                             (lambda e: e["models"].pop("4b"), ["서버의 모델 4b small.gguf"]), (lambda e: e.update(models=None), ["서버의 모델 35b big-1.gguf", "서버의 모델 35b big-2.gguf", "서버의 모델 4b small.gguf"]),
                             (lambda e: e["models"]["4b"].append({"file": "small.gguf", "sha256": "0" * 64}), ["서버의 모델 4b small.gguf"])):
            for gguf in ((), self.local):
                self.assertEqual(self.freeze(self.changed(change), gguf), want)

    def test_an_empty_record_is_no_record(self):
        everything = {"서버의 모델 35b big-1.gguf", "서버의 모델 35b big-2.gguf", "서버의 모델 4b small.gguf", "서버 35b 문맥", "서버 35b 판·인자·모델", "서버 4b 문맥", "서버 4b 판·인자·모델", "35B 서버에 고정된 사고 예산 없음"}
        for text, shaped in (("null", False), ("[]", False), ("0", False), ("", False), ("{", False), ('{"servers": NaN}', False), ("{}", True), ('{"models": [], "servers": []}', True), ('{"models": {"35b": null, "4b": 1}, "servers": {"35b": null, "4b": 1}}', True)):
            bad = set(self.freeze(text, self.local))
            self.assertLessEqual(everything, bad, text)
            self.assertEqual("서버 기록의 꼴" in bad, not shaped, text)

    def test_local_files_must_agree_too(self):
        (self.d / "small.gguf").write_text("다른 내용", encoding="utf-8")
        self.assertEqual(self.freeze(self.good, self.local), ["이 기계의 모델 4b small.gguf"])
        self.assertEqual(self.freeze(self.good, [("4b", self.d / "big-1.gguf")]), ["이 기계의 모델 4b big-1.gguf"])
        self.assertEqual(self.freeze(self.good, [("9b", self.d / "big-1.gguf")]), ["이 기계의 모델 9b big-1.gguf"])

    def test_both_servers_need_the_registered_context(self):
        """보완 2: 4B 도 35B 와 같은 문맥 최소값을 지켜야 한다."""
        self.assertEqual(REG["server"]["min_context"], {"35b": 81920, "4b": 81920})
        for name in ("35b", "4b"):
            for n, want in ((16384, [f"서버 {name} 문맥"]), (81919, [f"서버 {name} 문맥"]), (True, [f"서버 {name} 문맥"]), (81920, []), (131072, [])):
                self.assertEqual(self.freeze(self.changed(lambda e: e["servers"][name].update(context=n))), want, (name, n))


class M1RepliesBeforeAFailureAreKept(r1.Temp):
    def go(self, *steps):
        self.assertEqual(runner.run([{**kt.Q_SINGLE, "exam": r1.TITLE, "subject": "공법"}], arm="B", llm=Script(*steps), lib=None, budget=BUDGET, out_dir=self.d, log=lambda s: None), 0)
        rows = results.all_rows(self.d / runner.rows_name("B"))
        return rows, scoring.attempts_summary(rows)

    def test_the_case_of_the_audit(self):
        rows, t = self.go(("끝없는 풀이", "length", 49152), llm.LLMTransient("끊김"), (final(2), "stop", 20))
        self.assertEqual((t["attempts"], t["errors"], t["known_completion_tokens"], t["unreadable_replies"], t["errors_without_replies"]), (2, 1, 49172, {"questions": 1, "replies": 1}, 0))
        self.assertEqual((rows[0]["status"], rows[0]["final_choice"], rows[0]["finish_reasons"], rows[0]["budget"]["used"]), ("error", None, ["length"], [49152]))
        self.assertIsNone(results.limit_problem("B", rows, REG))
        self.assertEqual(scoring.outcome(rows[0], {2})["format"], "error")
        rows[0]["budget"]["granted"] = [65536]
        self.assertIn("예산 기록", results.limit_problem("B", rows, REG))  # 실패한 시도의 상한도 본다

    def test_a_failure_before_any_reply(self):
        rows, t = self.go(llm.LLMTransient("끊김"), (final(2), "stop", 20))
        self.assertEqual((t["errors"], t["known_completion_tokens"], rows[0]["turns"], rows[0]["responses"]), (1, 20, 0, []))
        self.assertIsNone(results.limit_problem("B", rows, REG))

    def test_the_harness_side_is_counted_as_unknown(self):
        """v1.0.1 의 run_ab 는 실패한 시도의 앞 응답을 남기지 않는다. 0 으로 꾸미지 않고 따로 센다."""
        lib = kt.library(kt.kit(self.d), base=None)
        self.addCleanup(lib.close)
        out = self.d / "a"
        out.mkdir()
        run_ab.run([{**kt.Q_SINGLE, "q_num": 1}], llm=Script(("끝없는 풀이", "length", 8192), llm.LLMTransient("끊김"), *[answer(2)] * 3), corpus=lib, out_dir=out, arms="B", profile=CLASSIC, harness_mode="v03", log=lambda s: None)
        t = scoring.attempts_summary(results.all_rows(out / "arm_b.jsonl"))
        self.assertEqual((t["attempts"], t["errors"], t["errors_without_replies"]), (2, 1, 1))


if __name__ == "__main__":
    unittest.main()
