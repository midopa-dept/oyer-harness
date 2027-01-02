import contextlib
import io
import json
import math
import pathlib
import re
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from kit import ROOT, kt, row

from bar16_eval_patch import preflight, results, runner, scoring, smoke
from bar16_eval_patch.controls import RagSpec
from oyer_harness import run_ab
from oyer_harness.common import sha256_file
from oyer_harness.library import LibraryError

REG = runner.registration()
SUBJECTS = (("민사법", "civil"), ("공법", "public"), ("형사법", "criminal"))


class Statistics(unittest.TestCase):
    def test_mcnemar(self):
        for b, c, want in ((0, 0, 1.0), (10, 0, 2 / 1024), (1, 1, 1.0), (13, 3, 2 * sum(math.comb(16, i) for i in range(4)) / 2**16)):
            self.assertAlmostEqual(scoring.mcnemar_exact(b, c), want)
            self.assertAlmostEqual(scoring.mcnemar_exact(c, b), want)

    def test_holm(self):
        self.assertEqual(scoring.holm({"a": 0.04, "b": 0.01}), {"b": 0.02, "a": 0.04})
        self.assertEqual(scoring.holm({"a": 0.03, "b": 0.02}), {"b": 0.04, "a": 0.04})
        self.assertEqual(scoring.holm({"a": 0.9, "b": 0.8}), {"b": 1.0, "a": 1.0})

    def test_interval(self):
        lo, hi = scoring.paired_ci(63, 7, 150)
        self.assertTrue(20 < lo < 100 * 56 / 150 < hi < 50)
        self.assertEqual(scoring.paired_ci(0, 0, 150)[0], -scoring.paired_ci(0, 0, 150)[1])


class Marks(unittest.TestCase):
    def test_outcome(self):
        for r, want in ((None, ("missing", False, False)), ({"status": "error"}, ("error", False, False)), (row(1, "공법", 3, "B"), ("json", True, True)),
                        (row(1, "공법", 3, "B", parse_fallback=True, responses=["정답은 3번"]), ("fallback", False, True)), (row(1, "공법", None, "B"), ("unparsed", False, False)), (row(1, "공법", 2, "B"), ("json", False, False))):
            o = scoring.outcome(r, {3})
            self.assertEqual((o["format"], o["strict"], o["lenient"]), want)
        self.assertTrue(scoring.outcome(row(1, "공법", 3, "B", finish_reasons=["length", "stop"]), {3})["capped"])

    def test_pooled_score(self):
        ids = [("공법", i) for i in range(1, 11)] + [("민사법", i) for i in range(1, 11)]
        arm = lambda right, tag: {k: row(k[1], k[0], 1 if k in right else 2, tag) for k in ids}  # noqa: E731
        arms = {"A": arm(ids[:18], "B"), "B": arm(ids[:6], "CTRL_B"), "C": arm(ids[2:18], "CTRL_C")}
        del arms["C"][ids[2]]
        r = scoring.score(dict.fromkeys(ids), {k: {1} for k in ids}, arms, primary=REG["primary"], secondary=REG["secondary"], void={ids[19]}, registered=True)
        p = r["primary"]
        self.assertEqual((p["A vs B"]["gained"], p["A vs B"]["regressed"], p["A vs C"]["gained"]), (12, 0, 3))
        self.assertEqual(p["A vs B"]["p_holm"], 2 * p["A vs B"]["p"])
        self.assertEqual((p["A vs B"]["reject"], p["A vs C"]["reject"], p["A vs B"]["favours"], r["confirmatory"]), (None, None, "A", False))
        self.assertEqual((r["state"], r["arms"]["C"]["format"]["missing"]), ({"A": "complete", "B": "complete", "C": "partial", "D": "absent", "E": "absent"}, 1))
        self.assertEqual([r["arms"][a]["strict"] for a in "ABC"], [19, 7, 16])
        self.assertEqual(sum(v["n"] for v in p["A vs B"]["by_subject"].values()), 20)
        self.assertEqual({k: v["status"] for k, v in r["secondary"].items()}, {"A vs D": "not_run", "C vs B": "partial", "D vs C": "not_run", "D vs E": "not_run"})
        self.assertIn("확증 판정을 내지 않는다", scoring.markdown(r, "시험"))
        arms["C"][ids[2]] = row(ids[2][1], ids[2][0], 1, "CTRL_C")
        r = scoring.score(dict.fromkeys(ids), {k: {1} for k in ids}, arms, primary=REG["primary"], secondary=REG["secondary"], void={ids[19]}, registered=True)
        self.assertEqual((r["confirmatory"], r["primary"]["A vs B"]["reject"], r["primary"]["A vs C"]["reject"]), (True, True, False))


class EndToEnd(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d, self.sets = pathlib.Path(t.name), []
        for s, en in SUBJECTS:
            q = kt.write_questions(self.d / f"{en}_q.jsonl", *[{**kt.Q_SINGLE, "exam": "제16회 변호사시험", "subject": s, "q_num": i} for i in (1, 2)])
            a = self.d / f"{en}_key.json"
            a.write_text(json.dumps({"exam": f"bar16-{en}", "answers": {"1": 1, "2": 2}}), encoding="utf-8")
            self.sets += ["--set", str(q), str(a)]

    def results(self, arm, tag, **config):
        out = []
        for s, en in SUBJECTS:
            d = self.d / arm / en
            d.mkdir(parents=True)
            p = d / "rows.jsonl"
            for i in (1, 2):
                run_ab.append(p, row(i, s, i, tag))
            (d / "run_config.json").write_text(json.dumps({"mock": True, "model": "mock", "questions_sha256": sha256_file(self.d / f"{en}_q.jsonl")} | config), encoding="utf-8")
            out.append(str(p))
        return ["--arm", arm, *out]

    def main(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = scoring.main([*self.sets, "--key", "provisional", "--out", str(self.d / "report"), *args])
        self.log = out.getvalue()
        return rc

    def test_unregistered_runs_need_the_exploratory_flag(self):
        arms = self.results("A", "B") + self.results("B", "CTRL_B")
        self.assertEqual(self.main(*arms), 2)
        self.assertIn("등록한 값과 다르다", self.log)
        self.assertEqual(self.main(*arms, "--exploratory"), 0, self.log)
        r = json.loads((self.d / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((r["mock"], r["n"], r["primary_complete"], len(r["deviations"])), (True, 6, False, 5))
        self.assertTrue(self.log.startswith("# 등록 밖의 채점 결과 — 정답가안(임시)"))

    def test_amendments(self):
        arms = [*self.results("A", "B"), "--exploratory"]
        p = self.d / "change.json"
        p.write_text(json.dumps({"multiple": {"민사법:1": [1, 4]}}), encoding="utf-8")
        self.assertEqual(self.main(*arms, "--amendments", str(p)), 2)
        p.write_text(json.dumps({"source": "공고", "multiple": {"민사법:1": [3, 4]}, "void": ["공법:2"]}), encoding="utf-8")
        self.assertEqual(self.main(*arms, "--amendments", str(p)), 0, self.log)
        self.assertEqual(json.loads((self.d / "report.json").read_text(encoding="utf-8"))["arms"]["A"]["strict"], 5)

    def test_mixed_up_files_are_refused(self):
        self.assertEqual(self.main(*self.results("B", "B"), "--exploratory"), 2)
        self.assertIn("이 군의 결과가 아니다", self.log)
        arms = self.results("A", "B")
        kt.write_questions(self.d / "civil_q.jsonl", *[{**kt.Q_SINGLE, "exam": "제16회 변호사시험", "subject": "민사법", "q_num": i, "stem": "바뀐 문제"} for i in (1, 2)])
        self.assertEqual(self.main(*arms, "--exploratory"), 2)
        self.assertIn("실행 때와 다르다", self.log)


class Preflight(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.k = kt.kit(pathlib.Path(t.name))

    def check(self, **kw):
        return {n: ok for n, ok, _ in preflight.checks(REG, **kw)}

    def test_offline_part_passes_and_context_is_judged(self):
        self.assertEqual([k for k, ok in self.check().items() if not ok], [])
        self.assertEqual([self.check(context=c)["서버 문맥(말로 준 값)"] for c in (49152, 81920)], [False, True])

    def test_missing_vector_is_found_before_the_harness_refuses(self):
        self.assertTrue(self.check(index=self.k.index, vectors=self.k.vectors)["벡터 포함 범위"])
        store = next(self.k.vectors.iterdir()) / "keys.db"
        with contextlib.closing(sqlite3.connect(store)) as db, db:
            db.execute("DELETE FROM keys WHERE embed_key=(SELECT min(embed_key) FROM keys)")
        self.assertFalse(self.check(index=self.k.index, vectors=self.k.vectors)["벡터 포함 범위"])
        with self.assertRaisesRegex(LibraryError, "벡터가 없는 청크가"):
            kt.library(self.k, base=None)

    def test_freeze_refuses_blanks(self):
        got = self.check(freeze=True)
        self.assertEqual(got["빈칸 없음"], not preflight.blanks(REG))
        self.assertEqual(preflight.blanks({"a": {"b": "[TO PIN ON HOMESERVER]"}, "c": 1}), ["a.b"])


class SmokeParts(unittest.TestCase):
    def test_watch_sees_answer_files_and_network(self):
        with tempfile.TemporaryDirectory() as t:
            p = pathlib.Path(t) / "x_answers.json"
            p.write_text("{}", encoding="utf-8")
            with smoke.watched() as seen:
                p.read_text(encoding="utf-8")
                import socket
                with contextlib.closing(socket.socket()) as s, contextlib.suppress(OSError):
                    s.settimeout(0.1)
                    s.connect(("127.0.0.1", 9))
            p.read_text(encoding="utf-8")
        self.assertEqual([x.split(":")[0] for x in seen], ["정답 파일 열기", "망 사용"])


class Documents(unittest.TestCase):
    """사전 등록 문서 둘이 registration.json 과, 그리고 서로 같은 값을 말하는가."""

    def test_values(self):
        docs = {n: (ROOT / n).read_text(encoding="utf-8") for n in ("PREREGISTRATION_BAR16.md", "PREREGISTRATION_BAR16.en.md")}
        want = set(re.findall(r'"([0-9a-f]{64}|[0-9a-f]{40})"', json.dumps(REG)))
        spec = RagSpec()
        self.assertEqual(preflight.doc_problems(REG, docs), [])
        for n, text in docs.items():
            with self.subTest(n):
                self.assertEqual([h for h in want if h not in text], [])
                for v in ("65,536", "49,152", "8,192", "2,048", "1,536", "12,288", f"{spec.total_chars:,}", f"{spec.case_chars:,}", "330,018", "2027-01-12", "2027-01-01"):
                    self.assertIn(v, text)
        ko, en = docs.values()
        shape = lambda s: [len(m) for m in re.findall(r"^(#+) ", s, re.M)]  # noqa: E731
        self.assertEqual(shape(ko), shape(en))
        self.assertEqual(sorted(re.findall(r"[0-9a-f]{40,64}", ko)), sorted(re.findall(r"[0-9a-f]{40,64}", en)))
        self.assertEqual(ko.count("[TO "), en.count("[TO "))


if __name__ == "__main__":
    unittest.main()
