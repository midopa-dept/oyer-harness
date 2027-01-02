"""첫 독립 감사가 재현한 반례 다섯(B1–B5)과 보완 둘(M3, M4)의 회귀 시험. 고치기 전의 코드에서는 모두 실패한다."""

import contextlib
import copy
import dataclasses
import io
import itertools
import json
import pathlib
import re
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from kit import ROOT, Script, answer, final, kt, row

from bar16_eval_patch import controls as ct
from bar16_eval_patch import preflight, results, runner, scoring
from oyer_harness import harness_v03, llm, run_ab
from oyer_harness.common import sha256_file
from oyer_harness.guided import Guided
from oyer_harness.harness import read_reply
from oyer_harness.profile import load_profile

REG = runner.registration()
CLASSIC = load_profile("qwen4_35b_classic")
BUDGET = ct.control_budget(CLASSIC)
JUNK, CUT = ("읽을 수 없는 글", "stop", 100), ("끝없는 풀이", "length", 100)
TITLE = "제16회 변호사시험"
SUBJECTS = (("공법", "public", 40), ("형사법", "criminal", 40), ("민사법", "civil", 70))


class Temp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = pathlib.Path(t.name)


class B1FormatOpportunities(Temp):
    """도구를 부르지 않고 읽을 수 없는 응답만 되풀이할 때 A·B·C 가 답을 낼 기회가 같다."""

    def setUp(self):
        super().setUp()
        self.lib = kt.library(kt.kit(self.d), base=None)
        self.addCleanup(self.lib.close)
        self.material = ct.rag_material(kt.Q_SINGLE, self.lib)

    def solve(self, arm, steps):
        """(부른 횟수, 처음 읽힌 응답의 차례, 채택한 답). 답이 나온 뒤에는 같은 답을 되풀이한다."""
        client = Script(*steps, *[answer(2)] * 3)
        if arm in "BC":
            got = ct.solve_control(kt.Q_SINGLE, client, BUDGET, material=self.material if arm == "C" else None)
        elif arm == "A":
            got = harness_v03.solve_harness_v03(kt.Q_SINGLE, client, self.lib, CLASSIC)
        else:
            profile = dataclasses.replace(CLASSIC, policy="guided", reasoning_budget_tokens=1536)
            got = harness_v03.solve_harness_v03(kt.Q_SINGLE, Guided(client, profile, self.lib, kt.Q_SINGLE), self.lib, profile)
        first = next((i for i, t in enumerate(got["responses"], 1) if read_reply(t)[1]), None)
        return len(client.seen), first, got["final_choice"], results.submitted(got)

    def test_the_three_cases_of_the_audit(self):
        for arm in "ABCD":
            with self.subTest(arm=arm):
                self.assertEqual(self.solve(arm, [JUNK] * 5)[0::2], (5, None))
                self.assertEqual(self.solve(arm, [CUT] + [JUNK] * 5)[0::2], (6, None))
                self.assertEqual(self.solve(arm, [JUNK, JUNK])[1:], (3, 2, 2))

    def test_every_order_of_failures(self):
        """잘린 응답과 읽을 수 없는 응답을 어떤 차례로 섞어도, 몇 번째 응답까지 받아 주는가가 같다."""
        for n in range(7):
            for steps in itertools.product((JUNK, CUT), repeat=n):
                a, b, c = (self.solve(arm, steps)[1:] for arm in "ABC")
                self.assertEqual((a, a), (b, c), [s[1] for s in steps])

    def test_a_tool_call_is_not_an_answer_for_the_controls(self):
        call = json.dumps({"tool_calls": [{"name": "precedent_search", "arguments": {"query": "보리밭"}}]}, ensure_ascii=False)
        got = ct.solve_control(kt.Q_SINGLE, Script(call, final(2)), BUDGET)
        self.assertEqual((got["turns"], got["format_retries"], got["final_choice"]), (2, 1, 2))


class B2OnlySubmittedNumbersAreStrict(Temp):
    def harness_row(self):
        """첫 JSON: 선택 1, X 는 3. 교정 JSON: 선택과 X 가 2. 새 인용이 없어 뒤집기가 거부되고 하네스가 3 을 계산한다."""
        lib = kt.library(kt.kit(self.d), base=None)
        self.addCleanup(lib.close)
        got = harness_v03.solve_harness_v03(kt.Q_SINGLE, Script(answer(1, wrong=3), answer(2)), lib, CLASSIC)
        self.assertEqual((got["first_choice"], got["second_choice"], got["final_choice"], got["parse_fallback"]), (1, 2, 3, False))
        return row(1, "공법", 2, "B") | got

    def test_a_computed_number_is_not_a_strict_answer(self):
        r = self.harness_row()
        o = scoring.outcome(r, {3})
        self.assertEqual((o["format"], o["strict"], o["system"], o["lenient"], o["origin"]), ("json", False, True, True, "altered"))
        o = scoring.outcome(r, {2})
        self.assertEqual((o["strict"], o["system"]), (True, False))

    def test_the_json_only_comparison_uses_the_same_number(self):
        ids, r = {("공법", 1): None}, self.harness_row()
        made = scoring.score(ids, {("공법", 1): {3}}, {"A": {("공법", 1): r}, "B": {("공법", 1): row(1, "공법", 4, "CTRL_B")}, "C": {("공법", 1): row(1, "공법", 4, "CTRL_C")}}, primary=REG["primary"], secondary=REG["secondary"])
        v = made["primary"]["A vs B"]
        self.assertEqual((v["gained"], v["both_json_only"]["gained"], v["system"]["gained"], made["arms"]["A"]["origin"]["altered"]), (0, 0, 1, 1))

    def test_prose_and_bad_json_are_never_submitted(self):
        for texts, want in ((["정답은 3번"], None), (['{"final_choice": 9}'], None), ([], None), ([final(3), "고치지 않는다"], 3), ([final(1), final(3)], 3), (['{"final_choice": ' + "9" * 5000 + "}"], None)):
            self.assertEqual(results.submitted({"responses": texts}), want)
        self.assertFalse(scoring.outcome(row(1, "공법", 3, "B", parse_fallback=True), {3})["strict"])  # 하네스가 못 읽었다고 적은 줄은 엄격 점수에 넣지 않는다
        self.assertFalse(scoring.outcome(row(1, "공법", 3, "B", responses=["정답은 3번"]), {3})["strict"])  # 줄이 스스로 JSON 이라고 해도 원응답을 본다


class B3FamilyIsFixed(unittest.TestCase):
    """A 만 6문항을 더 맞힌다. 원래 p 는 0.03125 다."""

    ids = [(s, i) for s, _, n in SUBJECTS for i in range(1, n + 1)]

    def arm(self, tag, right, ids=None):
        return {k: row(k[1], k[0], 1 if k in right else 2, tag) for k in ids or self.ids}

    def score(self, arms, **kw):
        return scoring.score(dict.fromkeys(self.ids), {k: {1} for k in self.ids}, arms, primary=REG["primary"], secondary=REG["secondary"], **{"registered": True} | kw)

    def setUp(self):
        self.a, self.b, self.c = self.arm("B", self.ids[:6]), self.arm("CTRL_B", []), self.arm("CTRL_C", self.ids[:6])

    def test_leaving_an_arm_out_never_helps(self):
        full = self.score({"A": self.a, "B": self.b, "C": self.c})
        v = full["primary"]["A vs B"]
        self.assertEqual((v["p"], v["p_holm"], v["reject"], full["confirmatory"]), (0.03125, 0.0625, False, True))
        for c in ({}, {"C": {}}, {"C": None}):
            r = self.score({"A": self.a, "B": self.b, **c})
            v, w = r["primary"]["A vs B"], r["primary"]["A vs C"]
            self.assertEqual((v["p"], v["p_holm"], v["reject"]), (0.03125, 0.0625, None))
            self.assertEqual((w["status"], w["p"], w["p_holm"], w["reject"]), ("not_run", 1.0, 1.0, None))
            self.assertEqual((r["primary_complete"], r["confirmatory"], r["state"]["C"]), (False, False, "absent"))
            self.assertIn("확증 판정을 내지 않는다", scoring.markdown(r, "시험"))

    def test_nothing_run_is_not_complete(self):
        r = self.score({"A": {}, "B": {}, "C": {}})
        self.assertEqual((r["primary_complete"], r["confirmatory"], len(r["primary"]), len(r["secondary"])), (False, False, 2, 4))

    def test_missing_items_are_wrong_but_withhold_the_verdict(self):
        part = {k: v for k, v in self.b.items() if k != self.ids[0]}
        r = self.score({"A": self.a, "B": part, "C": self.c})
        self.assertEqual((r["arms"]["B"]["n"], r["arms"]["B"]["format"]["missing"], r["state"]["B"], r["primary"]["A vs B"]["reject"]), (150, 1, "partial", None))
        failed = self.b | {self.ids[0]: {"status": "error", "subject": "공법", "q_num": 1}}
        self.assertTrue(self.score({"A": self.a, "B": failed, "C": self.c})["confirmatory"])  # 풀다가 실패한 문항은 실행한 것이다

    def test_deviations_withhold_only_what_they_touch(self):
        arms = {"A": self.a, "B": self.b, "C": self.c, "D": self.a, "E": self.arm("B", [])}
        self.assertFalse(self.score(arms, registered=False)["confirmatory"])
        self.assertFalse(scoring.score(dict.fromkeys(self.ids), {k: {1} for k in self.ids}, arms, primary=REG["primary"], secondary=REG["secondary"])["confirmatory"])  # 확인했다고 적지 않으면 판정이 없다
        self.assertFalse(self.score(arms, deviant={"C"})["confirmatory"])
        r = self.score(arms, deviant={"E"})
        self.assertEqual((r["confirmatory"], r["secondary"]["D vs E"]["reject"], r["secondary"]["A vs D"]["reject"]), (True, None, False))


class Bundle(Temp):
    """다섯 군 150문항의 합성 결과를 만들고 봉인과 채점의 명령을 부른다."""

    def config(self, arm, en, **kw):
        return results.expected_config(arm, REG) | {"questions": f"{en}_q.jsonl", "questions_sha256": sha256_file(self.d / f"{en}_q.jsonl"), "started_at": "2027-01-15T00:00:00"} | kw

    def build(self):
        """다섯 군이 등록한 대로 돈 150문항 결과."""
        self.files, self.sets, self.questions = {}, [], []
        for s, en, n in SUBJECTS:
            q = kt.write_questions(self.d / f"{en}_q.jsonl", *[{**kt.Q_SINGLE, "exam": TITLE, "subject": s, "q_num": i} for i in range(1, n + 1)])
            key = self.d / f"{en}_key.json"
            key.write_text(json.dumps({"exam": f"bar16-{en}", "answers": {str(i): 1 for i in range(1, n + 1)}}), encoding="utf-8")
            self.sets += ["--set", str(q), str(key)]
            self.questions += ["--questions", str(q)]
            for arm in REG["arms"]:
                d = self.d / arm / en
                d.mkdir(parents=True)
                c = self.config(arm, en)
                rows = [row(i, s, 1 if arm == "A" else 2, runner.LABEL.get(arm, "B"), model=c["model"]) for i in range(1, n + 1)]
                self.put(d / "rows.jsonl", rows)
                (d / "run_config.json").write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
                if arm not in runner.LABEL:
                    (d / runner.LAUNCH).write_text(json.dumps(results.expected_launch(arm, REG) | {"started_at": "x"}), encoding="utf-8")
        self.arms = [x for arm in REG["arms"] for x in ("--arm", arm, *(str(self.d / arm / en / "rows.jsonl") for _, en, _ in SUBJECTS))]

    def put(self, path, rows):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def edit(self, arm, name="run_config.json", en="civil", /, **kw):
        p = self.d / arm / en / name
        old = p.read_text(encoding="utf-8")
        p.write_text(json.dumps(json.loads(old) | kw, ensure_ascii=False), encoding="utf-8")
        return p, old

    def call(self, main, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(list(map(str, args)))
        return rc, out.getvalue()

    def score(self, *extra, sealed=True):
        return self.call(scoring.main, *self.sets, *self.arms, "--key", "final", "--out", self.d / "report", *(["--sealed", self.d / "sealed.json"] if sealed else []), *extra)

    def seal(self):
        return self.call(results.main, *self.questions, *self.arms, "--out", self.d / "sealed.json")


class B4OnlyTheRegisteredRunCounts(Bundle):
    def test_registered_runs_pass_from_seal_to_verdict(self):
        self.build()
        rc, log = self.seal()
        self.assertEqual((rc, "다른 점" in log), (0, False), log)
        self.assertEqual(self.seal()[0], 2)
        rc, log = self.score()
        self.assertEqual(rc, 0, log)
        r = json.loads((self.d / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((r["confirmatory"], r["deviations"], r["n"], r["primary"]["A vs B"]["reject"], len(r["bundles"])), (True, [], 150, True, 15))
        self.assertTrue(log.startswith("# 제16회 채점 결과 — 확정 정답"))

    def test_every_recorded_setting_is_compared(self):
        """설정 칸 하나하나를 바꾸고, 빼고, 모르는 칸을 더해 본다."""
        for arm in REG["arms"]:
            good = results.expected_config(arm, REG)
            self.assertIsNone(results.config_problem(arm, [good], REG))
            for k, v in good.items():
                for c in (good | {k: "다른 값" if v != "다른 값" else 0}, {x: y for x, y in good.items() if x != k}):
                    self.assertIn(f"'{k}'", results.config_problem(arm, [good, c], REG))
            self.assertIn("'extra'", results.config_problem(arm, [good | {"extra": None}], REG))
        nested = copy.deepcopy(results.expected_config("C", REG))
        nested["rag"]["k_cases"] = 1
        self.assertIn("'rag'", results.config_problem("C", [nested], REG))
        for arm, change in (("A", {"evidence_gate": "record"}), ("A", {"db_sha256": "0" * 64}), ("D", {"shelf3_sha256": "0" * 64}), ("E", {"shelf2_preview": True}), ("B", {"timeout": 1.0}), ("C", {"timeout": 1.0})):
            self.assertIsNotNone(results.config_problem(arm, [results.expected_config(arm, REG) | change], REG), change)

    def test_a_deviation_stops_before_the_answers_are_opened(self):
        self.build()
        for arm, name, change, said in (("A", "run_config.json", {"evidence_gate": "record"}, "evidence_gate"), ("B", "run_config.json", {"timeout": 1.0}, "timeout"),
                                        ("D", runner.LAUNCH, {"timeout": 600.0}, "실행 기록"), ("D", runner.LAUNCH, {"arm": "A"}, "실행 기록")):
            p, old = self.edit(arm, name, **change)
            with patch.object(scoring, "load_answers", side_effect=AssertionError("정답을 열었다")):
                rc, log = self.score(sealed=False)
            self.assertEqual(rc, 2)
            self.assertIn(said, log)
            p.write_text(old, encoding="utf-8")
        (self.d / "E" / "civil" / runner.LAUNCH).replace(self.d / "moved.json")
        self.assertIn("harness 로 돌린 결과가 아니다", self.score(sealed=False)[1])

    def test_seal_binds_rows_and_settings(self):
        self.build()
        self.assertEqual(self.seal()[0], 0)
        self.assertIn("봉인 목록", self.score(sealed=False)[1])
        p, old = self.edit("E", started_at="나중")
        self.assertIn("바뀐 군: ['E']", self.score()[1])
        p.write_text(old, encoding="utf-8")
        a, d = (self.d / x / "civil" / "rows.jsonl" for x in "AD")
        kept = a.read_text(encoding="utf-8"), d.read_text(encoding="utf-8")
        a.write_text(kept[1], encoding="utf-8")  # A·D·E 의 줄은 이름이 같아 서로 바꿔 끼워도 줄만으로는 모른다
        d.write_text(kept[0], encoding="utf-8")
        self.assertIn("바뀐 군: ['A', 'D']", self.score()[1])
        a.write_text(kept[0], encoding="utf-8")
        d.write_text(kept[1], encoding="utf-8")
        self.arms = self.arms[:-5]
        self.assertIn("빠진 파일이 3개", self.score()[1])

    def test_every_row_is_checked_before_rows_are_collapsed(self):
        self.build()
        p = self.d / "B" / "civil" / "rows.jsonl"
        rows = run_ab.read_rows(p)
        failed = {k: rows[0][k] for k in ("q_num", "arm", "attempt", "exam", "subject", "model")} | {"status": "error", "error": "x", "final_choice": None}
        self.put(p, [failed, *rows])
        self.assertEqual(self.seal()[0], 0)
        for change, said in (({"arm": "CTRL_C"}, "이 군의 결과가 아니다"), ({"exam": "제15회 변호사시험"}, "이 시험의 문항이 아니다"), ({"subject": "공법"}, "실행 때와 다르다"), ({"q_num": 999}, "이 시험의 문항이 아니다"),
                             ({"status": "?"}, "맞지 않는다"), ({"model": "딴 모델"}, "맞지 않는다")):
            self.put(p, [failed | change, *rows])
            self.assertIn(said, self.score()[1])
        for extra, said in ((rows[0], "성공한 답이 두 번"), (rows[1] | {"q_num": 1}, "성공한 답이 두 번")):
            self.put(p, [*rows, extra])
            self.assertIn(said, self.score()[1])
        for change, said in (({"turns": 2}, "응답 수가"), ({"tool_calls": []}, "있을 칸이 아니다"), ({"rag": {}}, "있을 칸이 아니다")):
            self.put(p, [rows[0] | change, *rows[1:]])
            self.assertIn(said, self.score()[1])

    def test_budget_is_recounted(self):
        good = row(1, "공법", 1, "CTRL_B")
        spent = lambda n: {"completion_tokens": n, "usage_raw": [{"completion_tokens": n}], "phase_tokens": {"tool": {"calls": 1, "completion_tokens": n}}}  # noqa: E731
        self.assertIsNone(results.limit_problem("B", [good], REG))
        for b in ({"within": False}, {"total": 131072}, {"used": [21]}, {"granted": [10]}, {"granted": [65536]}):
            self.assertIn("공법:1", results.limit_problem("B", [good | {"budget": good["budget"] | b}], REG), b)
        self.assertIn("공법:1", results.limit_problem("B", [{k: v for k, v in good.items() if k != "budget"}], REG))
        for arm, change in (("A", {"turns": 9}), ("A", spent(65537)), ("A", spent(8193)), ("A", spent(0)), ("A", {"completion_tokens": 21}), ("E", spent(2049))):
            self.assertIsNotNone(results.limit_problem(arm, [row(1, "공법", 1, "B", **change)], REG))
        self.assertIsNotNone(results.limit_problem("C", [row(1, "공법", 1, "CTRL_C", rag={"sources": [], "chars": 18001})], REG))

    def test_the_real_runners_write_the_registered_settings(self):
        """다섯 군을 진짜 실행기로 돌린다. 등록값과 다른 것은 시험용 자료·회차·모의 모델 때문에 다를 수밖에 없는 칸뿐이어야 한다."""
        k, q = kt.kit(self.d), kt.write_questions(self.d / "q.jsonl", {**kt.Q_SINGLE, "exam": "제15회 변호사시험"})
        dense, toy = ["--vectors", k.vectors, "--encoder", self.d], {"exam", "exam_cutoff", "law_as_of", "mock", "model"} | (set() if preflight.filled(REG["code"]["code_sha256"]) else {"code_sha256"})
        p_diff = set() if preflight.filled(REG["code"]["patch_sha256"]) else {"patch_sha256"}
        plan = {"A": (runner.harness_main, ["--index", k.index, *dense, "--archive", k.archive], {"archive_sha256", "index_sha256", "vectors_sha256"}), "B": (runner.main, [], p_diff),
                "C": (runner.main, ["--index", k.index, *dense], {"index_sha256", "vectors_sha256"} | p_diff),
                "D": (runner.harness_main, ["--index", k.index], {"index_sha256", "prompt_sha256"}), "E": (runner.harness_main, ["--index", k.index], {"index_sha256", "prompt_sha256"})}
        with patch.object(run_ab, "open_encoder", lambda *a: kt.HashEncoder()), patch.object(runner, "load_encoder", lambda *a: kt.HashEncoder()):
            for arm, (main, args, differs) in plan.items():
                with self.subTest(arm=arm):
                    d = self.d / "real" / arm
                    rc, log = self.call(main, "--arm", arm, "--mock", "--exam", "bar15", "--questions", q, "--out-dir", d, *args)
                    self.assertEqual(rc, 0, log)
                    config = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
                    self.assertEqual(set(re.findall(r"'(\w+)'", results.config_problem(arm, [config], REG))), differs | toy)
                    if main is runner.harness_main:
                        with patch.object(run_ab, "main", return_value=0) as sent:
                            self.assertEqual(self.call(main, "--arm", arm, "--exam", "bar15", "--questions", q, "--out-dir", self.d / "sent" / arm, *args)[0], 0)
                        line = sent.call_args.args[0]
                        self.assertEqual((line[line.index("--timeout") + 1], line[line.index("--arm") + 1], "--mock" in line), ("1800.0", "B", False))
                        self.assertEqual(json.loads((d / runner.LAUNCH).read_text(encoding="utf-8"))["timeout"], 1800.0)
                        self.assertEqual(self.call(main, "--arm", arm, "--mock", "--exam", "bar15", "--questions", q, "--out-dir", d, *args, "--resume")[0], 0)

    def test_the_launcher_refuses_other_materials(self):
        k, q = kt.kit(self.d), kt.write_questions(self.d / "q.jsonl", {**kt.Q_SINGLE, "exam": TITLE})
        base = ["--questions", q, "--out-dir", self.d / "out", "--index", k.index, "--mock"]
        for args, said in ((["--arm", "D", "--vectors", k.vectors], "쓰지 않는다"), (["--arm", "D", "--archive", k.archive], "쓰지 않는다"), (["--arm", "A"], "있어야 한다"), (["--arm", "D"], "등록한 것과 다르다")):
            rc, log = self.call(runner.harness_main, *base, *args)
            self.assertEqual((rc, (self.d / "out").exists()), (2, False))
            self.assertIn(said, log)


class World(Temp):
    """실물이 모두 있는 작은 동결 묶음."""

    def filled(self, node, sha):
        """감사가 한 대로 빈칸을 시험용 글자로 채운다."""
        if isinstance(node, dict):
            return {("fake.gguf" if k.startswith("[TO ") else k): self.filled(v, sha) for k, v in node.items()}
        return sha if isinstance(node, str) and node.startswith("[TO ") else node

    def world(self):
        """잠글 준비가 다 된 작은 묶음. 모든 해시는 실제 파일에서 잰 값이다."""
        k, r = kt.kit(self.d), self.filled(REG, "f" * 64)
        store = next(k.vectors.iterdir())
        enc, root = self.d / "encoder", self.d / "bundle"
        enc.mkdir()
        for f in r["encoder"]["files"]:
            (enc / f).write_text(f, encoding="utf-8")
            r["encoder"]["files"][f] = sha256_file(enc / f)
        guns = {}
        for name, files in (("35b", ("big-1.gguf", "big-2.gguf")), ("4b", ("small.gguf",))):
            for f in files:
                (self.d / f).write_text(f, encoding="utf-8")
            guns[name] = [self.d / f for f in files]
            r["models"][name]["files"] = {f: sha256_file(self.d / f) for f in files}
        with contextlib.closing(sqlite3.connect(k.index)) as db:
            n = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        r["index"] |= {"sha256": sha256_file(k.index), "bytes": k.index.stat().st_size, "chunks": n}
        r["archive"]["sha256"] = r["arms"]["A"]["config"]["archive_sha256"] = sha256_file(k.archive)
        r["vectors"] = {"store": store.name, "keys_db_sha256": sha256_file(store / "keys.db")}
        r["code"] |= {"code_sha256": run_ab.code_sha(), "patch_sha256": runner.patch_sha(), "commit": "a" * 40}
        r["server"] |= {"engine_and_build": "b1-test", "flags_35b": "-c 81920 --reasoning-budget -1", "flags_4b": "-c 81920"}
        args = [x for name, ps in guns.items() for p in ps for x in ("--gguf", name, str(p))]
        for name, ctx in (("35b", 81920), ("4b", 81920)):
            (self.d / f"{name}.json").write_text(json.dumps({"default_generation_settings": {"n_ctx": ctx}, "build_info": "b1-test", "model_path": f"/srv/{guns[name][0].name}"}), encoding="utf-8")
            args += ["--server", name, str(self.d / f"{name}.json"), r["server"][f"flags_{name}"]]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(preflight.evidence_main([*args, "--out", str(self.d / "server.json")]), 0)
        root.mkdir()
        text = "\n".join([str(v) for _, v in preflight.leaves(r)] + [f"{r['index'][x]:,}" for x in ("bytes", "chunks")] + ["81,920", "1,800"])
        for n in preflight.DOCS:
            (root / n).write_text(text, encoding="utf-8")
        (root / "registration.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        preflight.write_manifests(root)
        return r, {"index": k.index, "vectors": k.vectors, "encoder": enc, "archive": k.archive, "server": self.d / "server.json", "root": root}

    def failed(self, r, kw):
        return [n for n, ok, _ in preflight.checks(r, freeze=True, **kw) if not ok]


class B5FreezeNeedsTheRealThing(World):
    def test_filling_the_blanks_is_not_enough(self):
        """감사의 반례: 빈칸만 글자로 채우고 실물을 하나도 주지 않는다. 전에는 10/10 이었다."""
        r = copy.deepcopy(REG)
        r["vectors"]["keys_db_sha256"] = "아무 글자"
        r["models"]["35b"]["files"] = {"fake.gguf": "아무 글자"}
        r["code"] |= {"code_sha256": run_ab.code_sha(), "patch_sha256": runner.patch_sha(), "commit": "아무 글자"}
        r["server"] |= {"engine_and_build": "아무 글자", "flags_35b": "아무 글자", "flags_4b": "아무 글자"}
        bad = self.failed(r, {})
        for want in ("실물 --index", "실물 --vectors", "실물 --encoder", "실물 --archive", "실물 --server-evidence", "해시와 커밋의 꼴", "서버의 모델 35b fake.gguf", "서버의 모델 4b Qwen3.5-4B-Q4_K_M.gguf"):
            self.assertIn(want, bad)

    def test_a_ready_bundle_passes_and_each_missing_piece_fails(self):
        r, kw = self.world()
        self.assertEqual(self.failed(r, kw), [])
        for k in ("index", "vectors", "encoder", "archive", "server"):
            self.assertTrue(self.failed(r, kw | {k: None}), k)
            self.assertTrue(self.failed(r, kw | {k: self.d / "없는 것"}), k)

    def test_each_real_file_and_value_is_compared(self):
        r, kw = self.world()
        evidence = json.loads(kw["server"].read_text(encoding="utf-8"))

        def with_evidence(change):
            e = copy.deepcopy(evidence)
            change(e)
            p = self.d / "changed.json"
            p.write_text(json.dumps(e), encoding="utf-8")
            return self.failed(r, kw | {"server": p})
        self.assertEqual(with_evidence(lambda e: e["servers"]["35b"].update(context=49152)), ["서버 35b 문맥"])
        self.assertEqual(with_evidence(lambda e: e["servers"]["35b"].update(context=None)), ["서버 35b 문맥"])
        self.assertEqual(with_evidence(lambda e: e["servers"]["4b"].update(build="b2")), ["서버 4b 판·인자·모델"])
        self.assertEqual(with_evidence(lambda e: e["models"]["35b"].pop()), ["서버의 모델 35b big-2.gguf"])
        self.assertEqual(with_evidence(lambda e: e["models"]["4b"][0].update(sha256="0" * 64)), ["서버의 모델 4b small.gguf"])
        self.assertEqual(with_evidence(lambda e: e["models"]["4b"].append({"file": "x", "sha256": "0" * 64})), ["서버의 모델 4b x"])
        for path, value, want in ((("index", "sha256"), "0" * 64, "색인 해시"), (("index", "chunks"), 987654321, "색인의 청크 수"), (("archive", "sha256"), "0" * 64, "판결문 보관본 해시"), (("vectors", "keys_db_sha256"), "0" * 64, "벡터 열쇠 해시"),
                                  (("vectors", "keys_db_sha256"), "가짜", "해시와 커밋의 꼴"), (("code", "commit"), "가짜", "해시와 커밋의 꼴"), (("code", "code_sha256"), "0" * 64, "하네스 코드 해시"), (("code", "patch_sha256"), "0" * 64, "대조군 코드 해시"),
                                  (("server", "flags_35b"), "-c 81920 --reasoning-budget 12288", "35B 서버에 고정된 사고 예산 없음"), (("server", "engine_and_build"), "[TO FILL]", "빈칸 없음")):
            changed = copy.deepcopy(r)
            changed[path[0]][path[1]] = value
            bad = self.failed(changed, kw)
            self.assertIn(want, bad)
            self.assertIn("두 언어판의 값이 등록과 같음", bad) if value != "[TO FILL]" else None
        with contextlib.closing(sqlite3.connect(next(kw["vectors"].iterdir()) / "keys.db")) as db, db:
            db.execute("DELETE FROM keys WHERE embed_key=(SELECT min(embed_key) FROM keys)")
        self.assertIn("벡터 포함 범위", self.failed(r, kw))

    def test_documents_and_manifests_are_read(self):
        r, kw = self.world()
        root = kw["root"]
        en = root / preflight.DOCS[1]
        old = en.read_text(encoding="utf-8")
        en.write_text(old.replace(r["index"]["sha256"], "0" * 64), encoding="utf-8")
        self.assertEqual(self.failed(r, kw), ["두 언어판의 값이 등록과 같음", "명세 SHA256SUMS", "명세 SHA256SUMS.public"])
        en.write_text(old, encoding="utf-8")
        (root / "REPORT_x.md").write_text("안의 글", encoding="utf-8")
        self.assertEqual(self.failed(r, kw), ["명세 SHA256SUMS"])
        preflight.write_manifests(root)
        self.assertEqual(self.failed(r, kw), [])
        self.assertNotIn("REPORT_x.md", (root / preflight.PUBLIC).read_text(encoding="utf-8"))
        with open(root / preflight.PUBLIC, "a", encoding="utf-8") as f:
            f.write(f"{sha256_file(root / 'REPORT_x.md')}  REPORT_x.md\n")
        self.assertEqual(self.failed(r, kw), ["명세 SHA256SUMS", "명세 SHA256SUMS.public"])

    def test_registered_arm_settings_follow_the_code(self):
        for arm, change in (("A", {"max_turns": 4}), ("B", {"timeout": 1.0}), ("C", {"rag": None}), ("E", {"model": "x"})):
            r = copy.deepcopy(REG)
            r["arms"][arm]["config"] |= change
            self.assertEqual(preflight.arm_problems(r), [f"{arm}.{next(iter(change))}"])

    def test_the_command_line_fails_closed(self):
        for args in (["--freeze"], ["--freeze", "--context", "81920"], ["--freeze", "--json", str(ROOT / "evidence" / "x.json")]):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertNotEqual(preflight.main(args), 0)
        self.assertFalse((ROOT / "evidence" / "x.json").exists())


class M3AttemptsAreNotHidden(unittest.TestCase):
    def test_failed_attempts_stay_in_the_count(self):
        ids = {("공법", 1): None, ("공법", 2): None}
        lost = {"q_num": 1, "subject": "공법", "arm": "CTRL_B", "status": "error", "wall_s": 1800.0}
        won = row(1, "공법", 1, "CTRL_B", attempt=2, turns=3, responses=["글", "글", final(1)], finish_reasons=["length", "stop", "stop"])
        last = row(2, "공법", None, "CTRL_B", finish_reasons=["length"], responses=["글"])
        r = scoring.score(ids, dict.fromkeys(ids, {1}), {"B": {("공법", 1): won, ("공법", 2): last}}, primary=REG["primary"], secondary=REG["secondary"], attempts={"B": [lost, won, last]})
        b = r["arms"]["B"]
        self.assertEqual((b["strict"], b["format"]["error"], b["capped"]), (1, 0, {"any_response": 2, "strict_correct": 1, "last_response": 1}))
        t = b["all_attempts"]
        self.assertEqual((t["attempts"], t["errors"], t["questions_with_errors"], t["most_attempts_per_question"], t["unreadable_replies"], t["errors_without_replies"], t["known_wall_s"]),
                         (3, 1, 1, 2, {"questions": 2, "replies": 3}, 1, 1802.0))

    def test_reasks_of_the_harness_are_counted_too(self):
        r = row(1, "공법", 2, "B", turns=3, responses=["글", '{"tool_calls": [{"name": "x", "arguments": {}}]}', final(2)], finish_reasons=["stop"] * 3)
        self.assertEqual(results.unreadable(r), 1)


class M4PublicManifest(unittest.TestCase):
    def test_public_list(self):
        names = preflight.bundle_files(ROOT, True)
        self.assertTrue({"registration.json", "bar16.py", *preflight.DOCS, "bar16_eval_patch/results.py"} <= set(names))
        self.assertFalse([n for n in names if n.startswith(("REPORT_", "evidence/", "SHA256SUMS"))])


if __name__ == "__main__":
    unittest.main()
