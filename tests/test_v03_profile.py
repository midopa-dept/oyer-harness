"""시점 상한(반열린 구간)과 회차·모델 프로필. 망·모델 없음, 합성 자료만 쓴다."""

import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

from golden_v02 import make_db  # noqa: E402
from oyer_harness import corpus as corpus_mod  # noqa: E402
from oyer_harness import profile, tools  # noqa: E402
from oyer_harness.common import EXAM_CUTOFF, in_time, late_cases, strip_late_notes  # noqa: E402


class Temp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = pathlib.Path(t.name)


class HalfOpenTest(Temp):
    """상한 당일은 빠지고 그 앞날은 남는다."""

    def corpus(self, *, meta=None, **kw):
        path = make_db(self.tmp / f"t{len(list(self.tmp.iterdir()))}.db")
        db = corpus_mod.sqlite3.connect(path)
        with db:
            db.execute("UPDATE precedents SET decided_on='2026-01-01' WHERE case_no='2021다90003'")
            db.execute("UPDATE precedents SET decided_on='2025-12-31' WHERE case_no='2011다90002'")
            if meta:
                db.execute("INSERT INTO meta VALUES('exam_cutoff', ?)", (meta,))
        db.close()
        c = tools.Corpus(path, **kw)
        self.addCleanup(c.close)
        return c

    def test_in_time(self):
        self.assertEqual([in_time(d, "2026-01-01") for d in ("2025-12-31", "2026-01-01", "2026-01-02", "", None)], [True, False, False, False, False])

    def test_old_tools_drop_the_cutoff_day(self):
        c = self.corpus()
        box = tools.ToolBox(c, subject="민사법")
        self.assertIsNotNone(c.precedent("2011다90002"))
        self.assertIsNone(c.precedent("2021다90003"))
        out = json.dumps([box.call("precedent_search", {"query": "우물 공동 사용자 두레박"}), box.call("vexations_check", {"query": "민법 제455조 우물 수선 의무와 두레박 제작"})], ensure_ascii=False)
        self.assertNotIn("2021다90003", out)
        self.assertNotIn("T-R2", out)
        self.assertIn("2011다90002", json.dumps(box.call("precedent_search", {"query": "과수원 사용권 묵시적 동의"}), ensure_ascii=False))

    def test_text_rules(self):
        self.assertEqual(late_cases("2026. 1. 1. 선고 2025다9, 2025. 12. 31. 선고 2025다8"), {"2025다9"})
        body = "제1조(모의) 벌한다."
        self.assertEqual(strip_late_notes(body + "[위헌, 2024헌마7, 2026. 1. 1.]")[0], body)
        self.assertEqual(strip_late_notes(body + "[위헌, 2024헌마7, 2025. 12. 31.]")[1], [])
        self.assertEqual(strip_late_notes(body + "[위헌, 2024헌마7, 2026. 1. 1.]", "2027-01-01")[1], [])

    def test_database_limit(self):
        with self.assertRaises(ValueError):
            self.corpus(cutoff="2027-01-01")  # 상한이 안 적힌 옛 DB 는 제15회 것이다
        c = self.corpus(meta="2027-01-01", cutoff="2027-01-01")
        self.assertEqual(c.db_cutoff, "2027-01-01")
        self.assertIsNotNone(c.precedent("2021다90003"))
        with self.assertRaises(ValueError):
            self.corpus(meta="2027-01-01", cutoff="2027-01-02")
        self.assertIsNone(self.corpus(meta="2027-01-01").precedent("2021다90003"))  # 더 이른 상한으로는 볼 수 있다


class ProfileTest(Temp):
    def write(self, d, name="p.json"):
        p = self.tmp / name
        p.write_text(d if isinstance(d, str) else json.dumps(d), encoding="utf-8")
        return str(p)

    def base(self, name="qwen4"):
        return json.loads((profile.HERE / f"{name}.json").read_text(encoding="utf-8"))

    def test_shipped_profiles(self):
        e15, e16 = profile.load_exam("bar15"), profile.load_exam("bar16")
        self.assertEqual((e15.cutoff, e15.law_as_of, e16.cutoff, e16.law_as_of), ("2026-01-01", "2026-01-06", "2027-01-01", "2027-01-12"))
        self.assertEqual(e15.cutoff, EXAM_CUTOFF)
        d, q = profile.load_profile("deepseek"), profile.load_profile("qwen4")
        self.assertEqual((d.max_turns, d.max_tool_calls_per_turn, d.correction_tool_calls, d.evidence_gate, {p.max_tokens for p in d.phases.values()}), (6, 6, 3, "record", {24000}))
        self.assertEqual((q.max_turns, q.max_tool_calls_per_turn, q.correction_tool_calls, q.evidence_gate, {p.max_tokens for p in q.phases.values()}), (5, 4, 2, "record", {16384}))
        self.assertEqual(set(d.phases), set(profile.PHASES))
        self.assertNotEqual(d.sha256, q.sha256)

    def test_unknown_exam(self):
        for name in ("bar17", "", "exams"):
            with self.assertRaises(profile.ProfileError):
                profile.load_exam(name)
        for bad in ({"cutoff": "2026-01-01"}, {"cutoff": "2026-13-01", "law_as_of": "2026-01-06"}, {"cutoff": "2026-01-01", "law_as_of": "2026-01-06", "note": ""}):
            with self.assertRaises(profile.ProfileError):
                profile.load_exam("x", self.write({"schema": 1, "exams": {"x": bad}}))

    def test_unknown_missing_and_bad_fields(self):
        self.assertEqual(profile.load_profile(self.write(self.base())).max_turns, 5)
        for change in ({"extra": 1}, {"schema": 2}, {"schema": True}, {"model": ""}, {"temperature": "0"}, {"temperature": True}, {"max_turns": 0}, {"max_turns": True}, {"max_turns": "5"}, {"evidence_gate": "warn"},
                       {"on_length_stop": "retry"}, {"correction_tool_calls": -1}, {"phases": {}}, {"phases": []}, {"seed": -1}):
            with self.assertRaises(profile.ProfileError, msg=str(change)):
                profile.load_profile(self.write({**self.base(), **change}))
        for k in self.base():
            d = self.base()
            del d[k]
            with self.assertRaises(profile.ProfileError, msg=k):
                profile.load_profile(self.write(d))
        for text in ("[]", "{", "null"):
            with self.assertRaises(profile.ProfileError):
                profile.load_profile(self.write(text))
        for name in ("nope", "exams", str(self.tmp / "none.json")):
            with self.assertRaises(profile.ProfileError):
                profile.load_profile(name)

    def test_phase_fields(self):
        for bad in ({"max_tokens": 10}, {"max_tokens": 0, "extra_body": {}}, {"max_tokens": 10, "extra_body": {"model": "x"}}, {"max_tokens": 10, "extra_body": {"messages": []}},
                    {"max_tokens": 10, "extra_body": {"max_tokens": 5}}, {"max_tokens": 10, "extra_body": []}, {"max_tokens": 10, "extra_body": {}, "top_p": 1}):
            d = self.base()
            d["phases"]["final"] = bad
            with self.assertRaises(profile.ProfileError, msg=str(bad)):
                profile.load_profile(self.write(d))

    def test_collection_policy_is_shipped(self):
        d = json.loads((profile.HERE.parent / "policy" / "collection.json").read_text(encoding="utf-8"))
        self.assertEqual({"version", "basis", "cc_plenary", "sc_queue", "statutes"}, set(d))


if __name__ == "__main__":
    unittest.main()
