"""망을 쓰지 않는 종합 시험. 실물 자료 시험은 데이터 폴더(OYER_DATA_ROOT 또는 .oyer-data-root)가 없으면 건너뛴다."""

import contextlib
import email.message
import http.client
import io
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from oyer_harness import corpus as corpus_mod  # noqa: E402
from oyer_harness import harness, lawapi, llm, parse_moj_hwp, run_ab, score_ab, tools  # noqa: E402
from oyer_harness.common import (  # noqa: E402
    EXAM_CUTOFF, QUESTION_KEYS, LeakError, case_list, case_pattern, classify_ask, combo_option, find_cases, find_data_root, joined_cases, late_cases, load_questions,
    names_late_case, quote_check, sha256_file, statements, statute_refs, stem, strip_late_notes, terms, textnorm)

ROOT = find_data_root()
RAW = ROOT / "raw" if ROOT else None
DB = ROOT / "corpus" / "legal_sensory.db" if ROOT else None
COUNTS = {"civil": 70, "public": 40, "criminal": 40}
need_raw = unittest.skipUnless(RAW and (RAW / "bar15-civil-mcq.hwp").exists(), "데이터 폴더에 원본 HWP 가 없다")
need_db = unittest.skipUnless(DB and DB.exists(), "데이터 폴더에 자료 DB 가 없다")


def question(stem, options, **kw):
    q = {"q_num": 1, "exam": "모의", "subject": "민사법", "sub_area": "민법", "stem": stem, "options": dict(zip("12345", options)),
         "polarity": classify_ask(stem)[0], "cited_statutes": [], "cited_cases": []}
    return {**q, **kw}


TOY = question("진의 아닌 의사표시에 관한 설명 중 옳지 않은 것은? (다툼이 있는 경우 판례에 의함)",
               ["진의 아닌 의사표시는 원칙적으로 효력이 있다.", "상대방이 진의 아님을 알았을 경우에는 무효이다.", "무효는 선의의 제3자에게 대항하지 못한다.",
                "상대방이 진의 아님을 알 수 있었을 경우에도 언제나 유효하다.", "표의자가 진의 아님을 알고 한 것이어야 한다."])
HEAD = {"exam": TOY["exam"], "subject": TOY["subject"]}  # 결과 행에 적히는 시험·과목
COMBO = question("진의 아닌 의사표시에 관한 설명 중 옳은 것을 모두 고른 것은?\n[보기]\nㄱ. 원칙적으로 효력이 있다.\nㄴ. 언제나 무효이다.\nㄷ. 선의의 제3자에게 대항하지 못한다.\n[/보기]",
                 ["ㄱ", "ㄴ", "ㄱ, ㄷ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"])
ART107 = "제107조(진의 아닌 의사표시)\n①의사표시는 표의자가 진의아님을 알고 한 것이라도 그 효력이 있다. 그러나 상대방이 표의자의 진의아님을 알았거나 이를 알 수 있었을 경우에는 무효로 한다.\n②전항의 의사표시의 무효는 선의의 제삼자에게 대항하지 못한다."


def toy_db(path):
    db = corpus_mod.new_db(path)
    st = {"title": None, "effective_on": "2020-01-01", "last_amended": None, "timing": "ok", "source": "toy"}
    with db:
        corpus_mod.insert_statutes(db, [
            {**st, "law": "민법", "article": "제106조", "sort": 10600, "body": "제106조(사실인 관습) 법령중의 선량한 풍속 기타 사회질서에 관계없는 규정과 다른 관습이 있는 경우"},
            {**st, "law": "민법", "article": "제107조", "sort": 10700, "title": "진의 아닌 의사표시", "body": ART107},
            {**st, "law": "민법", "article": "제108조", "sort": 10800, "body": "제108조(통정한 허위의 의사표시) ①상대방과 통정한 허위의 의사표시는 무효로 한다."}], tier=1)
        for no, day in (("99다1", "2000-01-01"), ("2026다1", "2026-02-01")):
            corpus_mod.insert_precedent(db, {"case_no": no, "case_name": "모의", "court": "대법원", "decided_on": day, "holdings": "비진의 의사표시의 의미",
                                             "summary": "비진의 의사표시에서 진의란 특정한 내용의 의사표시를 하고자 하는 표의자의 생각을 말한다.", "ref_articles": None, "ref_cases": None,
                                             "body": "비진의 의사표시에서 진의란 특정한 내용의 의사표시를 하고자 하는 표의자의 생각을 말한다.", "source": "toy"}, tier=2)
    corpus_mod.finish_db(db)
    db.close()
    return path


class Script:
    """정해 둔 응답을 차례로 돌려주고 받은 메시지를 모두 적는 가짜 모델."""

    model = "script"

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def chat(self, messages):
        self.sent.append(json.loads(json.dumps(messages)))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return llm.Reply(text=r if isinstance(r, str) else json.dumps(r, ensure_ascii=False), prompt_tokens=10, completion_tokens=5)


def checks(verdicts, **quotes):
    return {k: {"verdict": v, "source_key": None, "quote": None, "note": "", **quotes.get("u" + k, {})} for k, v in verdicts.items()}


class TempCase(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = pathlib.Path(t.name)


class CommonTest(unittest.TestCase):
    def test_quote_check(self):
        body = "그 해약금의 기준이 되는 금원은 ‘실제 교부받은 계약금’이 아니라\n ‘약정 계약금’이라고 봄이 타당하다."
        self.assertEqual(quote_check(body, "해약금의 기준이 되는 금원은 ‘실제 교부받은 계약금’이 아니라 ‘약정 계약금’이라고")["level"], "exact")
        got = quote_check(body, "'실제 교부받은 계약금'이 아니라 '약정 계약금'이라고 봄이")
        self.assertEqual((got["ok"], got["level"]), (True, "normalized"))
        self.assertIn("실제 교부받은", body[slice(*got["span"])])
        self.assertEqual(quote_check(body, "실제 교부받은 계약금이 기준이 된다고 봄이")["level"], "mismatch")
        self.assertEqual(quote_check(body, "계약금")["level"], "too_short")
        self.assertEqual(quote_check(body, " ")["level"], "empty")
        self.assertFalse(quote_check("제1조 10일 이내에 제출", "제1조 1일 이내에 제출")["ok"])

    def test_refs_cases_terms(self):
        refs = [(r["law"], r["article"]) for r in statute_refs("｢민법｣ 제107조 제1항과 상법 제542조의8, 같은 법 제398조")]
        self.assertEqual(refs, [("민법", "제107조"), ("상법", "제542조의8"), ("상법", "제398조")])
        self.assertEqual(find_cases("대법원 2014다231378 판결, 78다481 전원합의체"), ["2014다231378", "78다481"])
        self.assertIn("채권양도", terms("채권양도에 관하여 통지하였다면"))
        self.assertEqual(textnorm("‘가’ · 나"), "'가'ㆍ나")

    def test_stem_keeps_nouns_that_end_like_particles(self):
        for noun in ("간접손해", "방해배제", "권리침해", "손해", "피해", "침해", "업무방해", "재판상화해", "상해", "오해", "산업재해", "이해"):
            for suffix in ("", "를", "에", "의"):
                self.assertEqual(stem(noun + suffix), noun)
        self.assertEqual([stem(x) for x in ("취소해", "양도인은", "채권양도를")], ["취소", "양도인", "채권양도"])  # 동사 어미와 앞서 있던 명사는 그대로
        self.assertEqual(set(terms("간접손해의 방해배제와 권리침해")), {"간접손해", "방해배제", "권리침해"})

    def test_ask_and_combo(self):
        self.assertEqual(classify_ask("甲에 관한 설명 중 옳지 않은 것은? (판례에 의함)"), ("incorrect", None))
        self.assertEqual(classify_ask("설명 중 옳은 것은?"), ("correct", None))
        self.assertEqual(classify_ask("옳지 않은 것을 모두 고른 것은?"), ("combo", "select_incorrect"))
        self.assertEqual(classify_ask("옳은 것(○)과 옳지 않은 것(×)을 올바르게 조합한 것은?"), ("combo", "ox_matrix"))
        self.assertEqual(combo_option("ㄱ(○), ㄴ(×)", "ox_matrix"), {"ㄱ": "O", "ㄴ": "X"})
        self.assertEqual(combo_option("ㄱ, ㄷ", "select_correct"), {"ㄱ", "ㄷ"})
        self.assertEqual(list(statements(COMBO["stem"])), ["ㄱ", "ㄴ", "ㄷ"])


@need_raw
class ParseTest(TempCase):
    def test_all_subjects(self):
        for s, n in COUNTS.items():
            with self.subTest(s):
                qs, ans, _ = parse_moj_hwp.parse_subject(RAW, s)
                self.assertEqual([q["q_num"] for q in qs], list(range(1, n + 1)))
                self.assertEqual(list(ans["answers"]), [str(i) for i in range(1, n + 1)])
                for q in qs:
                    self.assertEqual(set(q["options"]), set("12345"))
                    self.assertTrue(all(v.strip() for v in q["options"].values()))
                    self.assertIsNone(re.search(r"[\x00-\x09\x0b-\x1f\x7f-\x9f\ufffd\ue000-\uf8ff]", q["stem"] + "".join(q["options"].values())))
                    plan = harness.analyze(q)
                    if q["polarity"] == "combo":  # 조합형은 모두 기계로 읽혀야 게이트가 돈다
                        self.assertEqual(set(plan["combo"]), set("12345"))
                        self.assertGreaterEqual(len(plan["units"]), 3)
                        used = set().union(*(set(v) for v in plan["combo"].values()))
                        self.assertLessEqual(used, set(plan["units"]))
                for v in ans["answers"].values():
                    self.assertIs(type(v), int)
                    self.assertTrue(1 <= v <= 5)

    def test_hash_seed_bytes(self):
        procs = {}
        for seed in ("0", "42"):
            out = self.tmp / seed
            env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(REPO / "src")}
            procs[seed] = (out, subprocess.Popen([sys.executable, "-B", "-m", "oyer_harness.parse_moj_hwp", "--raw-dir", str(RAW), "--out-dir", str(out)],
                                                 env=env, stdout=subprocess.DEVNULL))
        for _, p in procs.values():
            self.assertEqual(p.wait(120), 0)
        a, b = ({f.name: sha256_file(f) for f in sorted(d.iterdir())} for d, _ in procs.values())
        self.assertEqual(a, b)
        self.assertEqual(len(a), 7)
        saved = {f.name: sha256_file(f) for f in (ROOT / "data").iterdir() if f.name in a}
        self.assertEqual({k: a[k] for k in saved}, saved)


class LeakTest(TempCase):
    def write(self, name, *rows):
        p = self.tmp / name
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return p

    def test_loader_refuses_answers(self):
        self.assertEqual(len(load_questions(self.write("q.jsonl", TOY))), 1)
        with self.assertRaises(LeakError):
            load_questions(self.write("q2.jsonl", {**TOY, "answer": 3}))
        with self.assertRaises(LeakError):
            load_questions(self.write("bar15_civil_answers.json", TOY))

    def test_only_scorer_reads_answers(self):
        for p in sorted((REPO / "src" / "oyer_harness").glob("*.py")):
            if p.name in ("score_ab.py", "parse_moj_hwp.py"):
                continue
            text = p.read_text(encoding="utf-8")
            self.assertNotIn("load_answers", text, p.name)
            self.assertNotIn("_answers", text, p.name)
            self.assertNotIn("score_ab import", text, p.name)

    def test_corpus_refuses_sealed_and_answers(self):
        for bad in ("results/dataset/sealed/v1.jsonl", "Vexations/Dataset/Sealed.lean", "Vexations/Splits/S2A.lean", "Vexations/Splits/RecordsS2.lean",
                    "data/bar15_civil_answers.json", "S2Extra.lean", "S2AA.lean", "S2_1.lean", "s2.md", "s2notes.MD", "RecordsS2Extra.lean", "recordss2_1.md"):
            with self.assertRaises(corpus_mod.ForbiddenPath, msg=bad):
                corpus_mod.check_path(self.tmp / bad)
        for ok in ("Records.lean", "RecordsD.lean", "S1Extra.lean", "Findings2.lean"):
            corpus_mod.check_path(self.tmp / ok)
        for name in ("S2Extra.lean", "RecordsS2Extra.lean", "Plain.lean"):
            (self.tmp / name).write_text("toy", encoding="utf-8")
        ok, skipped = corpus_mod.allowed_files(self.tmp, "*.lean")
        self.assertEqual(([p.name for p in ok], skipped), (["Plain.lean"], ["RecordsS2Extra.lean", "S2Extra.lean"]))

    @need_raw
    def test_questions_have_no_answer_fields(self):
        for s in COUNTS:
            for line in (ROOT / "data" / f"bar15_{s}_questions.jsonl").read_text(encoding="utf-8").splitlines():
                self.assertEqual(set(json.loads(line)), set(QUESTION_KEYS))
                self.assertNotRegex(line, r"정답|answer")

    @need_db
    @need_raw
    def test_database_has_no_exam_text(self):
        raw = DB.read_bytes()
        for pat in (b"sealed/", b"DRF/", b"answers"):
            self.assertNotIn(pat, raw)
        db = corpus_mod.ro(DB)
        self.addCleanup(db.close)
        cols = {r[1] for t in ("statutes", "precedents", "formal_rules") for r in db.execute(f"PRAGMA table_info({t})")}
        self.assertFalse([c for c in cols if "answer" in c])
        for table, col in (("precedents", "body"), ("formal_rules", "readings||coalesce(conditions,'')||coalesce(question,'')")):
            text = textnorm("\n".join(r[0] for r in db.execute(f"SELECT {col} FROM {table}")))
            self.assertNotIn(textnorm("제15회 변호사시험"), text)
            if table == "formal_rules":
                for s in COUNTS:
                    for q in load_questions(ROOT / "data" / f"bar15_{s}_questions.jsonl"):
                        self.assertNotIn(textnorm(q["stem"].split("\n")[0])[:40], text)

    def test_prompts_do_not_change_with_answers(self):
        """풀이 함수는 정답을 받을 길이 없고, 보낸 글에는 문항·자료·규칙만 있다."""
        c = tools.Corpus(toy_db(self.tmp / "t.db"))
        self.addCleanup(c.close)
        fine = {"option_checks": checks(dict(zip("12345", "OOOXO"))), "final_choice": 4}
        m = Script(fine)
        harness.solve_harness(TOY, m, c)
        a = Script({"final_choice": 1})
        harness.solve_baseline(TOY, a)
        for msgs in m.sent + a.sent:
            self.assertNotRegex("\n".join(x["content"] for x in msgs), r"정답\s*(은|:|：)\s*[1-5①-⑤]")


@need_db
class RealCorpusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = tools.Corpus(DB)
        cls.addClassCleanup(cls.c.close)

    def one(self, q, *a):
        return self.c.db.execute(q, a).fetchone()[0]

    def test_counts(self):
        manifest = json.loads(DB.with_name("manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(self.one("SELECT count(*) FROM statutes WHERE tier=1"), manifest["statutes_by_tier"]["1"])  # 자료 폴더의 법령은 늘어날 수 있다
        self.assertGreaterEqual(self.one("SELECT count(*) FROM statutes WHERE tier=1"), 5358)
        self.assertGreaterEqual(self.one("SELECT count(DISTINCT law) FROM statutes WHERE tier=1"), 29)
        self.assertEqual(self.one("SELECT count(*) FROM precedents WHERE tier=2"), 169)
        self.assertGreater(self.one("SELECT count(*) FROM formal_rules WHERE theorems LIKE '%Vexations.%'"), 100)
        self.assertGreater(self.one("SELECT count(*) FROM formal_rules WHERE precedent_reading IS NOT NULL"), 100)
        self.assertEqual(self.one("SELECT count(*) FROM formal_rules WHERE quote<>'' AND quote_checked=0"), 0)
        self.assertEqual(self.one("SELECT count(*) FROM precedents WHERE decided_on>=? OR decided_on IS NULL", EXAM_CUTOFF), 0)
        self.assertEqual(manifest["db_sha256"], sha256_file(DB))

    def test_six_tools(self):
        box = tools.ToolBox(self.c, subject="민사법")
        r = box.call("statute_lookup", {"law_name": "민법", "article": "제107조"})
        self.assertIn("진의아님을 알고 한 것이라도", r["text"])
        self.assertEqual([n["source_key"] for n in r["neighbors"]], ["statute:민법:제106조", "statute:민법:제108조"])
        r = box.call("statute_lookup", {"law_name": "상법", "article": "398"})
        self.assertIn("이사회", r["text"])
        self.assertEqual(box.call("statute_lookup", {"law_name": "민소법", "article": "제216조"})["source_key"], "statute:민사소송법:제216조")
        r = box.call("statute_search", {"query": "신주발행무효의 소 제소기간", "law_name": "상법"})
        self.assertIn("statute:상법:제429조", [x["source_key"] for x in r["results"]])
        r = box.call("precedent_search", {"case_no": "2014다231378"})
        self.assertEqual(r["results"][0]["source_key"], "precedent:2014다231378")
        self.assertTrue(box.call("precedent_search", {"query": "해약금 약정 계약금 해제"})["results"])
        r = box.call("read_source", {"source_key": "precedent:2014다231378", "max_chars": 500})
        self.assertEqual((len(r["text"]), r["next_offset"]), (500, 500))
        r = box.call("vexations_check", {"query": "민법 제565조 계약금 일부만 지급한 경우 해약금 기준"})
        self.assertIn("rule:O-R17", [x["source_key"] for x in r["results"]])
        self.assertIn("약정 계약금", r["results"][0]["text"])
        good = box.call("verify_quote", {"source_key": "precedent:2014다231378", "quote": "'실제 교부받은 계약금'이 아니라 '약정 계약금'이라고 봄이 타당하다"})
        self.assertTrue(good["ok"])
        bad = box.call("verify_quote", {"source_key": "statute:민법:제107조", "quote": "의사표시는 언제나 무효로 한다고 정한다"})
        self.assertFalse(bad["ok"])
        self.assertTrue(all(c["ok"] for c in box.calls))

    def test_tool_errors_are_returned(self):
        box = tools.ToolBox(self.c)
        for name, args in (("nope", {}), ("statute_lookup", {"law_name": "민법"}), ("statute_lookup", {"law_name": "없는법", "article": "제1조"}),
                           ("read_source", {"source_key": "precedent:9999다1"}), ("statute_search", {"query": "x", "limit": "많이"}), ("statute_search", "글")):
            self.assertIn("error", box.call(name, args))
        box.call("vexations_check", {"query": "표현대리"})
        self.assertIn("이미", box.call("vexations_check", {"query": "표현대리"})["error"])

    def test_cutoff(self):
        late = json.loads(self.one("SELECT value FROM meta WHERE key='blocked_cases'"))
        self.assertLessEqual({"2025마9429", "2023다285162", "2025다219693", "2025다211537", "2020헌마956", "2024헌마271", "2023헌가15"}, set(late))
        for c in late:
            for table in corpus_mod.FTS_TABLES:  # 색인에도 남지 않는다
                self.assertEqual(self.one(f"SELECT count(*) FROM {table} WHERE {table} MATCH ?", f'"{c}"'), 0, (table, c))
            self.assertIsNone(self.c.precedent(c))
            self.assertIsNone(self.c.source(f"precedent:{c}"))
        with self.assertRaises(ValueError):
            tools.Corpus(DB, cutoff="2026-06-01")

    def test_late_precedents_do_not_leak_through_rules(self):
        """상한 뒤 판례를 든 규칙은 표에 없고 어느 길로도 나오지 않는다."""
        late = {"2025마9429", "2023다285162", "2025다219693", "2025다211537"}
        rules = ("GR-C1", "O-R28", "FR-25", "EL-D-1", "Vexations.Minbeob.Reserve.Read1114", "Vexations.Minbeob.Reserve.careRule")
        self.assertLessEqual(late, self.c._blocked_cases)
        for rid in rules:
            self.assertIsNone(self.c.rule(rid), rid)
            self.assertIsNone(self.c.source(f"rule:{rid}"), rid)
        served = {r["rule_id"]: tools.rule_text(r) for r in self.c.db.execute("SELECT * FROM formal_rules") if self.c._rule_ok(r)}
        self.assertGreater(len(served), 1500)
        self.assertFalse(set(rules) & set(served))
        self.assertFalse([k for k, text in served.items() if self.c._blocked_re.search(text) or late_cases(text)])
        self.assertEqual(self.one(f"SELECT count(*) FROM formal_rules WHERE rule_id IN ({','.join('?' * len(rules))})", *rules), 0)
        for q in ("민법 제161조 말일 토요일 일요일", "민법 제766조 미성년 성적 침해 시효 정지", "유류분 계속적용 시한 개정법 시행 상속"):
            text = json.dumps(tools.ToolBox(self.c, subject="민사법").call("vexations_check", {"query": q}), ensure_ascii=False)
            self.assertIn("source_key", text)
            self.assertIsNone(self.c._blocked_re.search(text))

    def test_late_rulings_are_not_in_statutes(self):
        for law, art, nos, words in (("공직선거법", "제189조", ("2020헌마956", "2024헌마271"), "제189조 제1항은 헌법에 위반된다"),
                                     ("아동ㆍ청소년의 성보호에 관한 법률", "제18조", ("2023헌가15",), "부분은 헌법에 위반된다")):
            key = f"statute:{law}:{art}"
            box = tools.ToolBox(self.c)
            outs = [harness.run_tools([{"name": "statute_lookup", "arguments": {"law_name": law, "article": art}}], box), self.c.source(key)[1],
                    json.dumps(box.call("statute_search", {"query": "단순위헌 헌법에 위반된다 " + law, "law_name": law, "limit": 8}), ensure_ascii=False)]
            body = self.c.source(key)[1]
            outs += [json.dumps(box.call("read_source", {"source_key": key, "offset": i, "max_chars": 4000}), ensure_ascii=False) for i in range(0, len(body), 4000)]
            for out in outs:
                self.assertFalse([w for w in (*nos, words) if w in out])
            self.assertFalse(box.call("verify_quote", {"source_key": key, "quote": f"단순위헌, {nos[0]}"})["ok"])
        self.assertEqual(self.c._cleaned, {})  # 빌드가 이미 뺐으므로 조회 쪽이 더 뺄 것이 없다
        # 상한 안의 결정 부기와 개정 이력은 그대로다
        self.assertGreater(self.one("SELECT count(*) FROM statutes WHERE body LIKE '%헌법재판소에서%결정된 이 조%'"), 0)
        if self.one("SELECT count(*) FROM statutes WHERE body LIKE '%2018헌바146%'"):  # 결정 부기가 든 스냅샷으로 만든 DB 일 때(조문 API 의 글에는 부기가 없다)
            self.assertIn("2018헌바146", self.c.source("statute:공직선거법:제254조")[1])
            self.assertIn("2022헌마1247", self.c.source("statute:공직선거법:제26조")[1])
            self.assertIn("법률 제21452호에 의하여 2022. 6. 30. 헌법재판소에서 위헌 결정된", self.c.source("statute:헌법재판소법:제68조")[1])

    def test_only_delivered_sources_are_seen(self):
        box = tools.ToolBox(self.c)
        out = harness.run_tools([{"name": "statute_search", "arguments": {"query": q, "limit": 8}}
                                 for q in ("의사표시", "소유권", "주식회사", "주주총회", "소송비용", "손해배상")], box)
        self.assertLessEqual(len(out), harness.TOOL_RESULT_BUDGET)
        self.assertTrue(box.seen)
        self.assertEqual([k for k in box.seen if f'"{k}"' not in out], [])
        self.assertEqual(out.count('"source_key"'), len(box.seen))

    @need_raw
    def test_recall_finds_core_articles(self):
        qs = load_questions(ROOT / "data" / "bar15_civil_questions.jsonl")
        for n, key in ((1, "statute:민법:제126조"), (24, "statute:민법:제450조"), (53, "statute:상법:제429조"), (60, "statute:상법:제724조")):
            box = tools.ToolBox(self.c, subject="민사법")
            text = harness.recall(qs[n - 1], harness.analyze(qs[n - 1]), self.c, box)
            self.assertIn(key, box.seen)
            self.assertLessEqual(len(text), harness.RECALL_BUDGET)
            for k in box.seen:  # 보여 준 것만 조회한 것으로 친다
                if not k.startswith("precedent:"):
                    self.assertIn(k, text)

    @need_raw
    def test_recall_over_civil_questions(self):
        self.check_recall("civil")

    @need_raw
    def test_recall_over_public_questions(self):
        self.check_recall("public")

    @need_raw
    def test_recall_over_criminal_questions(self):
        self.check_recall("criminal")

    def check_recall(self, name):
        """한 과목의 모든 문항: 상한 안, 보여 준 것만 조회로 기록, 막은 사건번호 없음, 미대조 쟁점은 조문·판례 뒤에 둘까지."""
        blocked = ("2025마9429", "2023다285162", "2025다219693", "2025다211537", "2020헌마956", "2024헌마271", "2023헌가15")
        qs = load_questions(ROOT / "data" / f"bar15_{name}_questions.jsonl")
        self.assertEqual(len(qs), COUNTS[name])
        for q in qs:
            with self.subTest(subject=name, q=q["q_num"]):
                box = tools.ToolBox(self.c, subject=q["subject"])
                text = harness.recall(q, harness.analyze(q), self.c, box)
                self.assertLessEqual(len(text), harness.RECALL_BUDGET)
                self.assertEqual([k for k in box.seen if k not in text], [])
                self.assertEqual([r for r in box.rule_hits if f"rule:{r}]" not in text], [])
                self.assertEqual([c for c in blocked if c in text], [])
                self.assertIsNone(self.c._blocked_re.search(text))
                heads = re.findall(r"^\[(갈림 경고|참고 쟁점\(원문 미대조\)|statute|precedent)(?: · rule)?:", text, re.M)
                rank = [{"갈림 경고": 0, "참고 쟁점(원문 미대조)": 2}.get(h, 1) for h in heads]
                self.assertEqual(rank, sorted(rank))
                self.assertTrue(rank.count(0) <= 4 and rank.count(2) <= 2)
                for rid in re.findall(r"^\[갈림 경고 · rule:(.+?)\]", text, re.M):
                    self.assertEqual(self.c.rule(rid)["quote_checked"], 1)
                for rid in re.findall(r"^\[참고 쟁점\(원문 미대조\) · rule:(.+?)\]", text, re.M):
                    self.assertEqual(self.c.rule(rid)["quote_checked"], 0)


class GateTest(TempCase):
    def setUp(self):
        super().setUp()
        self.c = tools.Corpus(toy_db(self.tmp / "t.db"))
        self.addCleanup(self.c.close)

    def codes(self, q, final, key="option_checks"):
        plan = harness.analyze(q)
        return [p["code"] for p in harness.gate_logic(plan, final, harness.normalize_checks(final[key], plan["units"]))]

    def test_polarity(self):
        f = lambda v, n: self.codes(TOY, {"option_checks": checks(dict(zip("12345", v))), "final_choice": n})  # noqa: E731
        self.assertEqual(f("OOOXO", 4), [])
        self.assertEqual(f("OOOXO", 1), ["polarity_conflict"])
        self.assertEqual(f("OXOXO", 4), ["multiple_candidates"])
        self.assertEqual(f("OOOO?", 5), [])
        self.assertEqual(f("OOO??", 5), ["no_candidate"])
        self.assertEqual(f("OOOX?", 5), ["choice_conflict"])
        self.assertEqual(f("OOOX-", 4), ["missing_verdict"])
        q = {**TOY, "stem": TOY["stem"].replace("옳지 않은", "옳은")}
        self.assertEqual(self.codes(q, {"option_checks": checks(dict(zip("12345", "XXXOX"))), "final_choice": 3}), ["polarity_conflict"])

    def test_combo(self):
        f = lambda v, n, q=COMBO: self.codes(q, {"statement_checks": checks(dict(zip("ㄱㄴㄷ", v))), "final_choice": n}, "statement_checks")  # noqa: E731
        self.assertEqual(f("OXO", 3), [])
        self.assertEqual(f("OXO", 1), ["combo_mismatch"])
        self.assertEqual(f("XXX", 1), ["combo_no_match"])
        self.assertEqual(f("OX?", 1), ["undecided"])
        neg = {**COMBO, "stem": COMBO["stem"].replace("옳은 것을", "옳지 않은 것을")}
        self.assertEqual(f("OXO", 2, neg), [])
        ox = question(COMBO["stem"].replace("옳은 것을 모두 고른 것은?", "옳은 것(○)과 옳지 않은 것(×)을 올바르게 조합한 것은?"),
                      ["ㄱ(○), ㄴ(×), ㄷ(○)", "ㄱ(×), ㄴ(×), ㄷ(○)", "ㄱ(○), ㄴ(○), ㄷ(○)", "ㄱ(×), ㄴ(○), ㄷ(×)", "ㄱ(×), ㄴ(×), ㄷ(×)"])
        self.assertEqual(f("OXO", 1, ox), [])
        self.assertEqual(f("OXO", 2, ox), ["combo_mismatch"])

    def test_quotes(self):
        q = lambda key, text: {"source_key": key, "quote": text}  # noqa: E731
        cs = harness.normalize_checks(checks(dict(zip("12345", "OOOXO")), u1=q("statute:민법:제107조", "진의아님을 알고 한 것이라도 그 효력이 있다"),
                                             u2=q("statute:민법:제107조", "상대방이 알았더라도 언제나 유효하다고 본다"), u3=q("statute:민법:제108조", "통정한 허위의 의사표시는 무효로 한다"),
                                             u4=q("precedent:2099다1", "없는 판결의 없는 문장이다")), "12345")
        problems, good, bad = harness.gate_quotes(cs, self.c, {"statute:민법:제107조": None})
        self.assertEqual([p["code"] for p in problems], ["quote_mismatch", "not_consulted", "unknown_source"])
        self.assertEqual([g["unit"] for g in good], ["1"])
        self.assertEqual(len(bad), 3)

    def test_baseline_wrong_harness_corrected(self):
        """A 는 틀리고, B 는 도구를 쓴 뒤 모순과 틀린 인용을 지적받아 한 번 고쳐 맞힌다."""
        answers = {1: 4}
        a = harness.solve_baseline(TOY, Script({"final_choice": 1, "brief_reason": "착각"}))
        wrong = {"polarity_understood": "옳지 않은 것", "final_choice": 1,
                 "option_checks": checks(dict(zip("12345", "OOOXO")), u4={"source_key": "statute:민법:제107조", "quote": "알 수 있었을 경우에도 유효로 한다"})}
        right = {"polarity_understood": "옳지 않은 것", "final_choice": 4,
                 "option_checks": checks(dict(zip("12345", "OOOXO")), u4={"source_key": "statute:민법:제107조", "quote": "알 수 있었을 경우에는 무효로 한다"})}
        m = Script({"tool_calls": [{"name": "statute_lookup", "arguments": {"law_name": "민법", "article": "제107조"}}]}, wrong, right)
        b = harness.solve_harness(TOY, m, self.c)
        self.assertEqual((a["final_choice"], b["first_choice"], b["final_choice"]), (1, 1, 4))
        self.assertTrue(b["self_corrected"])
        self.assertEqual([p["code"] for p in b["gate_first"]], ["polarity_conflict", "quote_mismatch"])
        self.assertEqual((b["gate_final"], b["turns"], len(b["tool_calls"])), ([], 3, 1))
        self.assertEqual((len(b["verified_quotes"]), len(b["unverified_quotes"])), (1, 0))
        fix = m.sent[2][-1]["content"]
        self.assertIn("1번을 O 로 판정하고도", fix)
        self.assertIn("알 수 있었을 경우에는 무효로 한다", fix)  # 원문에서 가까운 곳을 보여 준다
        r = score_ab.score([TOY], answers, [{**HEAD, "q_num": 1, "status": "ok", **a}], [{**HEAD, "q_num": 1, "status": "ok", **b}])
        self.assertEqual((r["paired"]["gained"], r["arm_b"]["self_correction"]["wrong_to_right"]), (1, 1))

    def test_late_precedent_is_never_served(self):
        self.assertEqual([r["case_no"] for _, r in self.c.search_precedents("비진의 의사표시 표의자")], ["99다1"])
        box = tools.ToolBox(self.c)
        text = harness.recall({**TOY, "cited_cases": ["2026다1"]}, harness.analyze({**TOY, "cited_cases": ["2026다1"]}), self.c, box)
        self.assertNotIn("2026다1", text)
        self.assertEqual(box.call("precedent_search", {"case_no": "2026다1"})["results"], [])

    def test_turn_caps(self):
        call = lambda i: {"tool_calls": [{"name": "statute_search", "arguments": {"query": f"의사표시 {i}번째"}}]}  # noqa: E731
        m = Script(*(call(i) for i in range(4)), {"option_checks": checks(dict(zip("12345", "OOOXO"))), "final_choice": 4})
        r = harness.solve_harness(TOY, m, self.c)
        self.assertEqual((r["turns"], r["final_choice"], len(r["tool_calls"]), r["first_choice"]), (5, 4, 3, None))
        bad = {"option_checks": checks(dict(zip("12345", "OOOXO"))), "final_choice": 1}
        r = harness.solve_harness(TOY, Script(bad, bad), self.c)  # 교정은 한 번뿐이고 하네스가 답을 바꾸지 않는다
        self.assertEqual((r["turns"], r["final_choice"], len(r["gate_final"])), (2, 1, 1))
        r = harness.solve_harness(TOY, Script("모르겠다", "정답은 ③번이다", "", "답: 2", "최종 답: 4"), self.c)
        self.assertEqual((r["turns"], r["final_choice"], r["parse_fallback"]), (5, 4, True))

    def test_combo_end_to_end(self):
        m = Script({"statement_checks": checks(dict(zip("ㄱㄴㄷ", "OXO"))), "final_choice": 3})
        r = harness.solve_harness(COMBO, m, self.c)
        self.assertEqual((r["turns"], r["final_choice"], r["self_corrected"]), (1, 3, False))
        self.assertEqual({k: v["verdict"] for k, v in r["option_checks"].items()}, {"1": "X", "2": "X", "3": "O", "4": "X", "5": "X"})

    def test_baseline_fallback(self):
        r = harness.solve_baseline(TOY, Script("검토하면 정답은 ④번이다."))
        self.assertEqual((r["final_choice"], r["parse_fallback"]), (4, True))
        r = harness.solve_baseline(TOY, Script('```json\n{"final_choice": "3"}\n```'))
        self.assertEqual((r["final_choice"], r["parse_fallback"]), (3, False))


class CutoffTest(TempCase):
    """상한 뒤에 선고된 판례가 형식규칙을 거쳐 나가지 않는다(합성 자료)."""

    def rule(self, db, rid, **kw):
        row = {"rule_id": rid, "kind": "doctrine", "domain": "민사법", "provision": "민법 제107조", "question": "비진의 의사표시의 효력",
               "readings": json.dumps([{"name": "가", "claim": "비진의 의사표시는 원칙적으로 유효하다"}], ensure_ascii=False), "source": "toy", **kw}
        db.execute(f"INSERT INTO formal_rules({', '.join(row)}) VALUES({','.join('?' * len(row))})", tuple(row.values()))

    def corpus(self, *rules, merged=None, meta=None, **kw):
        path = toy_db(self.tmp / "c.db")
        db = corpus_mod.sqlite3.connect(path)
        with db:
            if merged:
                db.execute("UPDATE precedents SET case_no=? WHERE case_no='2026다1'", (merged,))
            if meta:
                db.execute("INSERT INTO meta VALUES('blocked_cases', ?)", (json.dumps(meta, ensure_ascii=False),))
            for rid, fields in rules:
                self.rule(db, rid, **fields)
        corpus_mod.finish_db(db)
        db.close()
        c = tools.Corpus(path, **kw)
        self.addCleanup(c.close)
        return c

    def test_case_number_helpers(self):
        self.assertEqual(case_list("2023다10,20(병합)"), ["2023다10", "2023다20"])
        self.assertEqual(case_list("2023다10, 2024나20"), ["2023다10", "2024나20"])
        self.assertEqual(case_list(None), [])
        p = case_pattern({"2023다10"})
        self.assertTrue(p.search("대법원2023 다 10 판결"))
        self.assertIsNone(p.search("2023다101, 12023다10"))
        self.assertIsNone(case_pattern(set()))
        self.assertEqual(late_cases("가(2020헌마1 등, 2026. 1. 29.) 나 2026. 4. 10.자 2025마2 결정, 2026년 3월 2일 선고 2024다3"), {"2020헌마1", "2025마2", "2024다3"})
        self.assertEqual(late_cases("2020헌마1, 2025. 10. 23., 개정 시한 2026. 2. 19. / 2025. 12. 31. 선고 2025다9"), set())
        self.assertEqual(late_cases("2026. 1. 1. 선고 2025다9"), {"2025다9"})  # 상한 당일은 상한 뒤와 같다

    def test_spaced_and_joined_numbers(self):
        for text, want in (("대법원 2025 다 32 판결", ["2025다32"]), ("2025다10,30 판결", ["2025다10", "2025다30"]), ("2025 다 10, 30, 40(병합)", ["2025다10", "2025다30", "2025다40"]),
                           ("2025다10(본소), 30(반소)", ["2025다10", "2025다30"]), ("2012헌마431, 2012헌가19(병합)", ["2012헌마431", "2012헌가19"]),
                           ("대법원2024다5·2025다6,7", ["2024다5", "2025다6", "2025다7"]),
                           ("2014다1, 2015. 3. 26. 선고", ["2014다1"]), ("2014다1, 10,000원", ["2014다1"]), ("2014다1, 3번 선지", ["2014다1"]), ("2014다1, 15.5", ["2014다1"]), ("10 나 3", [])):
            self.assertEqual(find_cases(text), want, text)
            self.assertEqual(set(case_list(text)) >= set(want) if text[0].isdigit() and want else True, True, text)
        both = {"2025다11", "2025다31"}
        for text in ("2026. 2. 3. 선고 2025다11,31 판결", "2025 다 11, 31(병합), 2026. 2. 3.", "헌재 2026. 2. 3. 2025다11,31", "2025다11,31 판결(2026. 2. 3. 선고)"):
            self.assertEqual(late_cases(text), both, text)
        self.assertEqual(joined_cases("2025다10,30과 2024다5", {"2025다30"}), {"2025다10", "2025다30"})
        self.assertEqual(joined_cases("2024다5, 2025다30", {"2025다30"}), set())
        for text in ("2025 다 30", "2025다10,30", "2025다10, 20, 30", "대법원2025다30"):
            self.assertTrue(names_late_case(text, frozenset({"2025다30"})), text)
        self.assertFalse(names_late_case("2025다10,301", frozenset({"2025다30"})))

    def test_late_ruling_notes(self):
        base = "제1조(모의) ① 벌한다. <개정 2020. 1. 14.>\n[전문개정 2004. 3. 12.]"
        for note in ("[단순위헌, 2020헌마956,2024헌마271(병합), 2026. 1. 29, 모의법(2020. 1. 14. 법률 제1호로 개정된 것) 제1조는 헌법에 위반된다.]",
                     "[헌법불합치, 2024 헌바 3, 4, 2026.5.21, 제1조 [별표 2]는 헌법에 합치되지 아니한다.]", "[위헌, 2026. 1. 29., 제1조]", "[단순위헌, 2026헌가1, 제1조는 위헌]",
                     "[2026. 9. 1. 법률 제9호에 의하여 2026. 1. 29. 헌법재판소에서 위헌결정된 이 조를 개정함.]", "[단순위헌, 2024헌마7, 2026. 1. 29. 닫히지 않은 부기", "단순위헌, 2024헌마7, 2026년 1월 29일, 제1조는 헌법에 위반된다."):
            for text in (base + "\n" + note, base + note):
                clean, notes = strip_late_notes(text)
                self.assertEqual((clean, len(notes)), (base, 1), note)
        for note in ("[단순위헌, 2018헌바146, 2022.2.24, 제1조는 헌법에 위반된다.]", "[헌법불합치, 2022헌마1, 2025. 10. 23., 2026. 2. 19.을 시한으로 개정할 때까지 계속 적용된다]",
                     "[2026. 3. 12. 법률 제2호에 의하여 2022. 6. 30. 헌법재판소에서 위헌 결정된 이 조를 개정함.]", "[본조신설 2026. 3. 12.]"):
            self.assertEqual(strip_late_notes(base + note), (base + note, []))
        self.assertEqual(strip_late_notes(base + "[위헌, 2024헌마7]", blocked=frozenset({"2024헌마7"}))[0], base)
        self.assertEqual(strip_late_notes(base + "[위헌, 2018헌바1, 2022. 2. 24.]", "2021-01-01")[0], base)

    def test_corpus_hides_late_notes_of_an_old_database(self):
        """빌드가 부기를 빼지 않은 앞 판 DB 를 열어도 조회 쪽이 막는다."""
        path = toy_db(self.tmp / "s.db")
        note = "[단순위헌, 2023헌가15,2024헌가3(병합), 2026. 5. 21. 민법 제108조는 헌법에 위반된다.]"
        db = corpus_mod.sqlite3.connect(path)
        with db:
            db.execute("UPDATE statutes SET body=body||? WHERE article='제108조'", ("\n" + note,))
            self.rule(db, "joined", conditions="2024헌가3 참조")
        corpus_mod.finish_db(db)
        db.close()
        c = tools.Corpus(path)
        self.addCleanup(c.close)
        self.assertLessEqual({"2023헌가15", "2024헌가3"}, c._blocked_cases)
        self.assertIsNone(c.rule("joined"))
        key, box = "statute:민법:제108조", tools.ToolBox(c)
        outs = [box.call("statute_lookup", {"law_name": "민법", "article": a}) for a in ("제107조", "제108조")]
        outs += [box.call("statute_search", {"query": q}) for q in ("통정한 허위의 의사표시", "단순위헌 헌법에 위반된다")]
        outs += [box.call("read_source", {"source_key": key}), c.source(key), harness.recall({**TOY, "stem": "민법 제108조 " + TOY["stem"]}, {**harness.analyze(TOY), "refs": statute_refs("민법 제108조")}, c, box)]
        self.assertFalse([o for o in outs if re.search("헌가|단순위헌", json.dumps(o, ensure_ascii=False))])
        self.assertIn(key, box.seen)
        quotes = {"1": {"source_key": key, "quote": note[:36]}}
        self.assertEqual(harness.gate_quotes(quotes, c, box.seen)[1], [])
        self.assertFalse(box.call("verify_quote", {"source_key": key, "quote": note[:36]})["ok"])

    def test_every_shown_field_is_checked(self):
        no = "2023다20"
        thm = json.dumps(["정리"], ensure_ascii=False)
        claim = lambda s: json.dumps([{"name": "가", "claim": s}], ensure_ascii=False)  # noqa: E731
        bad = {"case": {"case_no": no}, "prov": {"provision": f"민법 제107조({no})"}, "ques": {"question": f"비진의 의사표시 {no}"},
               "read": {"readings": claim("비진의 의사표시 2023 다 20 판결")}, "cond": {"conditions": f"대법원{no} 참조"}, "quot": {"quote": f"비진의 {no}"},
               "theo": {"theorems": json.dumps([f"정리 {no}"], ensure_ascii=False)}, "date": {"decided_on": "2026-01-02"},
               "text": {"readings": claim("비진의 의사표시(2020헌마7 등, 2026. 1. 29.)")}, "same": {"conditions": "2020헌마7 참조"}, "year": {"question": "비진의 2026다5"}}
        c = self.corpus(("fine", {"case_no": "99다1", "theorems": thm}), ("near", {"conditions": "2023다201 참조"}), *bad.items(), merged="2023다10,20")
        self.assertEqual(c._blocked_cases, {"2023다10", "2023다20", "2020헌마7"})
        for rid in bad:
            self.assertIsNone(c.rule(rid), rid)
            self.assertIsNone(c.source(f"rule:{rid}"), rid)
        self.assertEqual({r["rule_id"] for _, r in c.match_rules("비진의 의사표시", {("민법", "제107조"): 3.0}, limit=500, min_cover=0)}, {"fine", "near"})
        self.assertEqual({x["source_key"] for x in tools.ToolBox(c).call("vexations_check", {"query": "비진의 의사표시"})["results"]}, {"rule:fine", "rule:near"})

    def test_meta_and_live_tables_also_block(self):
        rules = [("m", {"conditions": "2025다77 참조"}), ("v", {"conditions": "2025다88 참조"}), ("ok", {})]
        live = self.tmp / "live.db"
        db = corpus_mod.new_db(live)
        with db:
            corpus_mod.insert_precedent(db, {"case_no": "2025다88", "case_name": "모의", "court": "대법원", "decided_on": "2026-03-01", "holdings": None, "summary": None,
                                             "ref_articles": None, "ref_cases": None, "body": "본문", "source": "toy"}, tier=4)
        db.close()
        c = self.corpus(*rules, meta=["2025다77"], live_path=live)
        self.assertEqual([c.rule(x) is not None for x in ("m", "v", "ok")], [False, False, True])

    def vex(self):
        vex = self.tmp / "vex"
        for d in corpus_mod.LEAN_DIRS:
            (vex / "Vexations" / d).mkdir(parents=True)
        prec = vex / "sources" / "precedents"
        prec.mkdir(parents=True)
        return vex, prec

    def test_build_normalizes_numbers_and_rejects_bad_dates(self):
        vex, prec = self.vex()
        for no, day in (("2025다30", "2026. 2. 3"), ("2024다7", "2025. 13. 42"), ("2025다40", "2026. 13. 42"), ("2024다8", "2025. 1. 2")):
            (prec / f"{no}.md").write_text(f"# 모의 [대법원 {day}. 선고 {no} 판결]\n\n【판시사항】\n비진의 의사표시\n", encoding="utf-8")
        (vex / "sources" / "law.md").write_text("# 모의법 — 본문\n## 제1조\n제1조(모의) 벌한다.\n[단순위헌, 2023헌가15,2024헌가3(병합), 2026. 5. 21. 제1조는 헌법에 위반된다.]\n"
                                                "## 제2조\n제2조(둘) 벌한다. <개정 2025. 13. 42.>\n[위헌, 2025다30]\n", encoding="utf-8")
        qs = ["2025다30 판결", "대법원 2025다10,30 판결", "대법원 2026. 2. 3. 선고 2025다11,31 판결", "2025다31 판결", "대법원 2026. 2. 3. 선고 2025 다 32 판결", "2025다32 판결",
              "대법원 2026. 2. 3. 선고 2025다33 판결", "2025다33 판결", "2025다10 판결", "2024헌가3 결정", "2025다40 판결", "2024다8 판결"]
        (vex / "Vexations" / "Doctrine" / "Toy.lean").write_text("\n".join(
            f'{{ id := "T-{i:02d}", provision := "민법 제107조", question := "비진의 의사표시와 {q}", textResolution := "법문으로 닫힘", theories := [] }}' for i, q in enumerate(qs, 1)), encoding="utf-8")
        out = self.tmp / "t.db"
        old = corpus_mod.new_db(out)  # 상한 뒤·무효 날짜 판례가 tier 3 으로 남은 앞 판
        row = {"case_name": "모의", "court": "대법원", "holdings": None, "summary": None, "ref_articles": None, "ref_cases": None, "body": "본문", "source": "toy"}
        with old:
            for no, day in (("2020다1", "2021-01-01"), ("2025다50,51", "2026-03-01"), ("2020다2", "2021-02-30"), ("2020다3", None)):
                corpus_mod.insert_precedent(old, {**row, "case_no": no, "decided_on": day}, tier=3)
            old.execute("INSERT INTO enrich_log VALUES('q:모의', 1)")
        old.close()
        hashes = []
        for _ in range(2):
            with contextlib.redirect_stdout(io.StringIO()):
                m = corpus_mod.build(out, None, vex)
            hashes.append(m["db_sha256"])
            self.assertEqual(m["formal_rules"]["excluded_after_cutoff"], [f"T-{i:02d}" for i in range(1, 12)])
            self.assertEqual((m["vexations_precedents"], m["carried_over_precedents"]), ({"rows": 1, "excluded_after_cutoff": ["2025다30"], "rejected_dates": ["2024다7", "2025다40"]}, 1))
            c = tools.Corpus(out)
            self.assertEqual([r[0] for r in c.db.execute("SELECT case_no FROM precedents ORDER BY case_no")], ["2020다1", "2024다8"])
            self.assertEqual(c.db.execute("SELECT count(*) FROM enrich_log").fetchone()[0], 1)
            for no in ("2025다30", "2024다7", "2025다50"):
                self.assertEqual(c.db.execute("SELECT count(*) FROM precedents_fts WHERE precedents_fts MATCH ?", (f'"{no}"',)).fetchone()[0], 0)
                self.assertIsNone(c.source("precedent:" + no))
            self.assertLessEqual({"2025다10", "2025다30", "2025다31", "2025다32", "2025다40", "2025다50", "2025다51", "2023헌가15", "2024헌가3"}, c._blocked_cases)
            self.assertNotIn("2024다7", c._blocked_cases)
            self.assertEqual([tuple(r) for r in c.db.execute("SELECT body, last_amended, timing FROM statutes ORDER BY sort")],
                             [("제1조(모의) 벌한다.", None, "ok"), ("제2조(둘) 벌한다. <개정 2025. 13. 42.>", None, "ok")])
            self.assertEqual([x["source_key"] for x in tools.ToolBox(c).call("vexations_check", {"query": "민법 제107조 비진의 의사표시"})["results"]], ["rule:T-12"])
            c.close()
        self.assertEqual(hashes[0], hashes[1])
        for p in (prec / "2025다30.md", vex / "sources" / "law.md"):
            p.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(len(corpus_mod.build(out, None, vex)["formal_rules"]["excluded_after_cutoff"]), 11)  # 원문이 사라져도 막은 번호는 남는다

    def test_local_dates_are_checked(self):
        for bad in ((2025, 13, 42), (2025, 2, 29), (0, 1, 1)):
            with self.assertRaises(ValueError):
                corpus_mod._iso(*bad)
        with self.assertRaises(corpus_mod.BadDate):
            corpus_mod.parse_precedent_md("# 모의 [대법원 2025. 2. 30. 선고 2024다7 판결]\n")
        self.assertEqual(corpus_mod._iso("2024", "2", "29"), "2024-02-29")
        self.assertEqual(corpus_mod.last_amended("벌한다 <개정 2020. 1. 14., 2025. 13. 42.>"), "2020-01-14")

    def test_joined_precedent_is_found_by_either_number(self):
        c = self.corpus()
        db = corpus_mod.sqlite3.connect(self.tmp / "c.db")
        with db:
            db.execute("UPDATE precedents SET case_no='99다1,22' WHERE case_no='99다1'")
        db.close()
        c = tools.Corpus(self.tmp / "c.db")
        self.addCleanup(c.close)
        self.assertEqual([(r := c.precedent(x)) and r["case_no"] for x in ("99다1", "99다22", "99다2", "99다222")], ["99다1,22", "99다1,22", None, None])

    def test_build_leaves_late_rules_out(self):
        vex, prec = self.vex()
        (prec / "2025다30.md").write_text("# 모의 [대법원 2026. 2. 3. 선고 2025다30 판결]\n\n【판시사항】\n비진의 의사표시\n", encoding="utf-8")
        issue = lambda rid, q: f'{{ id := "{rid}", provision := "민법 제107조", question := "{q}", textResolution := "법문으로 닫힘", theories := [] }}'  # noqa: E731
        (vex / "Vexations" / "Doctrine" / "Toy.lean").write_text("\n".join((
            issue("T-1", "비진의 의사표시의 효력"), issue("T-2", "비진의 의사표시와 2025다30 판결"), issue("T-3", "비진의(2020헌마7, 2026. 1. 29.)"), issue("T-4", "2020헌마7 의 범위"))), encoding="utf-8")
        out = self.tmp / "db" / "t.db"
        for _ in range(2):  # 다시 지어도 막은 번호를 잃지 않는다
            m = corpus_mod.build(out, None, vex)
            self.assertEqual((m["formal_rules"]["by_kind"]["doctrine"], m["formal_rules"]["excluded_after_cutoff"]), (1, ["T-2", "T-3", "T-4"]))
            db = corpus_mod.ro(out)
            self.assertEqual(json.loads(db.execute("SELECT value FROM meta WHERE key='blocked_cases'").fetchone()[0]), ["2020헌마7", "2025다30"])
            self.assertEqual(db.execute("SELECT count(*) FROM formal_rules_fts WHERE formal_rules_fts MATCH '\"2025다30\"'").fetchone()[0], 0)
            db.close()
        (prec / "2025다30.md").unlink()
        self.assertEqual(corpus_mod.build(out, None, vex)["formal_rules"]["excluded_after_cutoff"], ["T-2", "T-3", "T-4"])


class ChoiceTest(unittest.TestCase):
    def test_as_choice(self):
        for v, n in ((1, 1), (5, 5), ("3", 3), (" 3번 ", 3), ("④", 4)):
            self.assertEqual(harness.as_choice(v), n)
        for v in (0, 6, 12, -1, 1.5, 2.0, True, None, "", "12", "-1", "1.5", "① 또는 ②", "①②", "1, 2", "3번 선지", [1], {"a": 1}):
            self.assertIsNone(harness.as_choice(v), v)

    def test_invalid_structured_choice_is_no_answer(self):
        for v in (12, -1, 1.5, "① 또는 ②", None, [1, 2]):
            r = harness.solve_baseline(TOY, Script({"final_choice": v, "brief_reason": "정답은 1번이다"}))
            self.assertEqual((r["final_choice"], r["parse_fallback"]), (None, False), v)
            s = score_ab.arm_summary({1: {**r, "status": "ok"}}, {1: 1})
            self.assertEqual((s["correct"], s["no_choice"]), (0, 1))
        r = harness.solve_baseline(TOY, Script('{"final_choice": 12} 다시 보면 {"final_choice": 3}'))
        self.assertEqual(r["final_choice"], 3)

    def test_fallback(self):
        for text, n in (("정답은 ③번이다", 3), ("최종 답: **4**", 4), ("정답: 3. 1번은 틀리다", 3), ("정답은 3 (1번은 틀리다)", 3), ("정답: 3\n- 2번 선지는 틀리다", 3), ('{"final_choice": 2, "brief', 2),
                        ('{"final_choice": "⑤", "x', 5), ("정답은 12번. 고치면 정답은 2번", 2)):
            self.assertEqual(harness.fallback_choice(text), n, text)
        for text in ("정답은 -1", "정답은 1.5", "정답: 12", "정답은 ① 또는 ②", "정답: 1, 2", "답은 1번과 2번", "정답은 ①②", "정답: 1~2", "정답은 3번 혹은 4번", '{"final_choice": 12, "b', '{"final_choice": -1, "b',
                     '{"final_choice": 1.5, "b', '{"final_choice": "① 또는 ②", "b', '{"final_choice": [1, 2], "b', "모르겠다"):
            self.assertIsNone(harness.fallback_choice(text), text)

    def test_joined_answers_across_lines_and_marks(self):
        for text in ("정답은 ① 또는\n②", "정답은 1번, 또는 2번", "정답은 ①\n또는 ②", "정답은 1번 또는,\n\n2번", "정답: 1번 / 혹은 2번", "정답은 1번(또는 2번)", "정답은 1번,\n2번", "정답은 ①\n②", "정답: 1\n- 2",
                     "정답은 1번 또는 정답은 2번", "정답은 1번 또는\n- 2번", "정답은 1번 and\n2번", "정답은 1번이나,\n선지 2번", "정답은 1번; 2번", "정답은 1번이 아니라 2번"):
            self.assertIsNone(harness.fallback_choice(text), text)
            r = harness.solve_baseline(TOY, Script(text))
            self.assertEqual((r["final_choice"], score_ab.arm_summary({1: {**r, "status": "ok"}}, {1: 1})["correct"]), (None, 0), text)
        for text in ("정답: 3\n2번은 틀리다", "정답은 3번이다.\n1번, 2번은 틀리다", "정답은 3번,\n2번 선지는 틀리다", "정답: 3\n1. 의사표시는 유효하다", "정답은 ③\n\n① 옳다\n② 옳다", "정답: 3\n- 1번 또는 2번을 고르면 틀린다",
                     "정답은 1번. 다시 보면 정답은 3번", '{"final_choice": 3,\n "1": {"verd'):
            self.assertEqual(harness.fallback_choice(text), 3, text)
        self.assertIsNone(harness.fallback_choice("정답" + " " * 50000 + "은 1번" + "\n" * 50000 + "또는" + "\n" * 50000 + "2번"))


class ToolBudgetTest(TempCase):
    def setUp(self):
        super().setUp()
        path = toy_db(self.tmp / "t.db")
        db = corpus_mod.sqlite3.connect(path)
        st = {"title": None, "effective_on": None, "last_amended": None, "timing": "ok", "source": "toy", "law": "상법"}
        with db:
            corpus_mod.insert_statutes(db, [{**st, "article": f"제{i}조", "sort": i * 100, "body": f"제{i}조 주주총회 " + f"\"결의\"\n{i} " * 300} for i in range(1, 31)], tier=1)
            db.execute("INSERT INTO formal_rules(rule_id, kind, domain, question, readings, precedent_reading, case_no, decided_on, quote, quote_checked, source) VALUES(?,?,?,?,?,?,?,?,?,1,?)",
                       ("Q-1", "split", "민사법", "비진의 의사표시의 뜻", json.dumps([{"name": "읽기 A", "claim": "비진의 의사표시 " + "가" * 300}, {"name": "읽기 B", "claim": "나"}], ensure_ascii=False),
                        "읽기 A", "99다1", "2000-01-01", "진의란 특정한 내용의 의사표시를 하고자 하는", "toy"))
        corpus_mod.finish_db(db)
        db.close()
        self.c = tools.Corpus(path)
        self.addCleanup(self.c.close)

    def test_budget_and_seen(self):
        box = tools.ToolBox(self.c)
        calls = [{"name": "statute_lookup", "arguments": {"law_name": "상법", "article": f"제{i}조"}} for i in range(2, 30, 4)]
        out = harness.run_tools(calls, box)
        self.assertLessEqual(len(out), harness.TOOL_RESULT_BUDGET)
        self.assertGreater(len(out), harness.TOOL_RESULT_BUDGET * 0.8)
        parts = [json.loads(x.split("] ", 1)[1]) for x in out.split("\n\n")[:6]]  # 잘라도 읽을 수 있는 JSON 이다
        shown = [i["source_key"] for p in parts for i in (p, *p["neighbors"])]
        self.assertEqual(sorted(box.seen), sorted(shown))
        self.assertTrue(all(p["omitted"] for p in parts))
        hidden = "statute:상법:제1조"
        self.assertNotIn(hidden, box.seen)
        quote = {"1": {"source_key": hidden, "quote": self.c.source(hidden)[1][:40]}}
        self.assertEqual(harness.gate_quotes(quote, self.c, box.seen)[0][0]["code"], "not_consulted")
        self.assertNotIn("error", box.call("statute_lookup", {"law_name": "상법", "article": "제2조"}))  # 다 못 본 조회는 다시 할 수 있다

    def test_clipped_read_can_be_continued(self):
        box = tools.ToolBox(self.c)
        got = box.call_many([("read_source", {"source_key": "statute:상법:제3조", "max_chars": 2000})], 700)[0]
        body = self.c.source("statute:상법:제3조")[1]
        self.assertLessEqual(tools.json_len(got), 700)
        self.assertEqual(got["text"], body[:got["next_offset"]])
        self.assertEqual(box.call("read_source", {"source_key": "statute:상법:제3조", "offset": len(body) + 5})["text"], "")

    def test_rule_quote_counts_only_when_shown(self):
        whole, cut = tools.ToolBox(self.c), tools.ToolBox(self.c)
        whole.call("vexations_check", {"query": "비진의 의사표시"})
        self.assertEqual((list(whole.seen), list(whole.rule_hits)), (["rule:Q-1", "precedent:99다1"], ["Q-1"]))
        cut.call_many([("vexations_check", {"query": "비진의 의사표시"})], 260)
        self.assertEqual((list(cut.seen), list(cut.rule_hits)), (["rule:Q-1"], ["Q-1"]))
        none = tools.ToolBox(self.c)
        none.call_many([("vexations_check", {"query": "비진의 의사표시"})], 90)
        self.assertEqual((none.seen, none.rule_hits), ({}, {}))

    def test_recall_overflow_is_not_seen(self):
        box = tools.ToolBox(self.c, subject="민사법")
        q = {**TOY, "cited_cases": ["99다1"]}
        with mock.patch.object(harness, "RECALL_BUDGET", 10):
            harness.recall(q, harness.analyze(q), self.c, box)
        self.assertEqual((box.seen, box.rule_hits), ({}, {}))

    def test_recall_counts_separators(self):
        nums = [f"2020다{i}" for i in range(100, 110)]
        path = self.tmp / "r.db"
        db = corpus_mod.new_db(path)
        for no in nums:
            corpus_mod.insert_precedent(db, {"case_no": no, "case_name": "모의", "court": "대법원", "decided_on": "2020-01-01", "holdings": None, "summary": "가" * 868, "ref_articles": None,
                                             "ref_cases": None, "body": "가" * 868, "source": "toy"}, tier=2)
        corpus_mod.finish_db(db)
        db.close()
        c = tools.Corpus(path)
        self.addCleanup(c.close)
        q = {**TOY, "cited_cases": nums}
        box = tools.ToolBox(c)
        text = harness.recall(q, harness.analyze(q), c, box)
        self.assertEqual((len(text), len(box.seen)), (9 * 900 + 8 * 2, 9))
        with mock.patch.object(harness, "RECALL_BUDGET", 900 * 2 + 2):  # 딱 맞으면 싣고 한 글자라도 모자라면 뺀다
            self.assertEqual(len(harness.recall(q, harness.analyze(q), c, tools.ToolBox(c))), 1802)
        with mock.patch.object(harness, "RECALL_BUDGET", 900 * 2 + 1):
            self.assertEqual(len(harness.recall(q, harness.analyze(q), c, tools.ToolBox(c))), 900)

    def test_malformed_calls(self):
        box = tools.ToolBox(self.c)
        out = harness.run_tools([{"name": ["x"]}, {"name": {"a": 1}}, {"name": None}, {"name": "x" * 9000}, {"name": "read_source", "arguments": {"source_key": "y" * 9000}},
                                 {"name": "statute_search", "arguments": {"query": "x", "limit": float("inf")}}], box)
        self.assertLessEqual(len(out), harness.TOOL_RESULT_BUDGET)
        self.assertEqual((out.count('"error"'), len(box.calls), box.seen), (6, 6, {}))


def http_error(code, body=b"{}"):
    return urllib.error.HTTPError("http://x", code, "", email.message.Message(), io.BytesIO(body))


class Opener:
    def __init__(self, *items):
        self.items, self.reqs = list(items), []

    def __call__(self, req, timeout=None):
        self.reqs.append(req)
        x = self.items.pop(0)
        if isinstance(x, Exception):
            raise x
        return io.BytesIO(x if isinstance(x, bytes) else json.dumps(x, ensure_ascii=False).encode())


def answer_reply(n, **usage):
    return {"choices": [{"message": {"content": f'<think>{{"final_choice": 5}}</think>{{"final_choice": {n}}}'}, "finish_reason": "stop"}], "usage": usage}


class LlmTest(unittest.TestCase):
    def client(self, *items):
        o = Opener(*items)
        return o, llm.ChatClient("http://x/v1", "m", api_key="비밀key", session_id="s1", opener=o, sleep=lambda s: None)

    def test_headers_think_usage(self):
        o, c = self.client(answer_reply(2, prompt_tokens=7, completion_tokens=3))
        r = c.chat([{"role": "user", "content": "x"}])
        self.assertEqual((json.loads(r.text), r.prompt_tokens, r.completion_tokens), ({"final_choice": 2}, 7, 3))
        h = {k.lower(): v for k, v in o.reqs[0].header_items()}
        self.assertEqual((h["authorization"], h["x-opencode-session"]), ("Bearer 비밀key", "s1"))
        body = json.loads(o.reqs[0].data)
        self.assertEqual((body["temperature"], body["response_format"]), (0.0, {"type": "json_object"}))
        self.assertNotIn("비밀key", repr(c))

    def test_strip_think(self):
        self.assertEqual(llm.strip_think("<think>a</think>x<think>b</think>y"), "xy")
        self.assertEqual(llm.strip_think("a</think>x"), "x")
        self.assertEqual(llm.strip_think("x<think>끊김"), "x")

    def test_format_fallback_and_retry(self):
        o, c = self.client(http_error(503), http_error(502, b"structured_output_failed"), answer_reply(1))
        self.assertEqual(c.chat([{"role": "user", "content": "x"}]).response_format, "text")
        self.assertNotIn("response_format", json.loads(o.reqs[-1].data))

    def test_limits_stop_without_retry(self):
        for item in (http_error(429), http_error(402), http_error(500, b"usage limit reached"), {"error": {"message": "insufficient balance"}}):
            o, c = self.client(item)
            with self.assertRaises(llm.RateLimitStop):
                c.chat([{"role": "user", "content": "x"}])
            self.assertEqual(len(o.reqs), 1)
        _, c = self.client(http_error(401, "키 비밀key 가 틀림".encode()))
        with self.assertRaises(llm.LLMFatal) as e:
            c.chat([{"role": "user", "content": "x"}])
        self.assertNotIn("비밀key", str(e.exception))


    def test_odd_shapes_are_item_errors(self):
        msg = lambda c, **kw: {"choices": [{"message": {"content": c, **kw}}]}  # noqa: E731
        for item in ([], "글", 3, {}, {"choices": []}, {"choices": ["x"]}, {"choices": [{"message": []}]}, msg(3), msg({"a": 1}), msg([{"type": "image"}]), msg([{"type": "refusal", "refusal": "거절"}])):
            _, c = self.client(item)
            with self.assertRaises(llm.LLMError, msg=str(item)):
                c.chat([])
        _, c = self.client([{"error": {"message": "rate limit"}}])
        with self.assertRaises(llm.RateLimitStop):
            c.chat([])
        _, c = self.client(msg([{"type": "reasoning", "text": '{"final_choice": 5}'}, {"type": "text", "text": '{"final_choice"'}, {"type": "text", "text": ": 2}"}]))
        self.assertEqual(json.loads(c.chat([]).text), {"final_choice": 2})
        _, c = self.client({**msg(None, reasoning_content="정답은 3"), "usage": ["x"]})
        r = c.chat([])
        self.assertEqual((r.text, r.reasoning_chars, r.prompt_tokens), ("", 5, 0))
        _, c = self.client(msg('{"final_choice": 2, "note": "\\ud800"}'))
        json.dumps(llm.json_objects(c.chat([]).text), ensure_ascii=False).encode("utf-8")

    def test_cut_body_is_retried(self):
        o, c = self.client(http.client.IncompleteRead(b"{}", 15), answer_reply(2))
        self.assertEqual(json.loads(c.chat([]).text), {"final_choice": 2})
        o, c = self.client(*[http.client.IncompleteRead(b"{}", 15)] * 3)
        with self.assertRaises(llm.LLMError):
            c.chat([])
        self.assertEqual(len(o.reqs), 3)

    def test_extra_body_cannot_override(self):
        for k in ("model", "messages", "temperature", "max_tokens", "stream", "seed", "response_format"):
            with self.assertRaises(ValueError):
                llm.ChatClient("http://x", "m", extra_body={k: 1})
        with self.assertRaises(ValueError):
            llm.ChatClient("http://x", "m", extra_body=[])
        o = Opener(answer_reply(1))
        llm.ChatClient("http://x", "m", extra_body={"top_p": 0.5}, opener=o).chat([])
        self.assertEqual(json.loads(o.reqs[0].data)["top_p"], 0.5)


class RunScoreTest(TempCase):
    def setUp(self):
        super().setUp()
        self.db = toy_db(self.tmp / "t.db")
        self.q = self.tmp / "q.jsonl"
        self.q.write_text("".join(json.dumps({**TOY, "q_num": i}, ensure_ascii=False) + "\n" for i in range(1, 5)), encoding="utf-8")
        self.out = self.tmp / "run"

    def main(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()) as s:
            rc = run_ab.main(["--questions", str(self.q), "--db", str(self.db), "--out-dir", str(self.out), *extra])
        self.log = s.getvalue()
        return rc

    def test_mock_resume(self):
        self.assertEqual(self.main("--mock", "--limit", "2"), 0)
        first = (self.out / "arm_b.jsonl").read_bytes()
        self.assertEqual(self.main("--mock"), 2)  # --resume 없이 덧쓰지 않는다
        with open(self.out / "arm_a.jsonl", "a", encoding="utf-8") as f:
            f.write('{"q_num": 3, "sta')  # 쓰다 끊긴 줄
        self.assertEqual(self.main("--mock", "--resume"), 0)
        self.assertTrue((self.out / "arm_b.jsonl").read_bytes().startswith(first))
        for a in "ab":
            self.assertEqual([r["q_num"] for r in run_ab.read_rows(self.out / f"arm_{a}.jsonl")], [1, 2, 3, 4])
        self.assertTrue((self.out / "arm_a.jsonl.partial").exists())
        self.assertEqual(self.main("--mock", "--resume", "--max-turns", "2"), 2)
        self.assertIn("max_turns", self.log)
        rows = run_ab.read_rows(self.out / "arm_b.jsonl")
        for k in ("turns", "tool_calls", "vexations_hits", "verified_quotes", "unverified_quotes", "self_corrected", "prompt_tokens", "completion_tokens", "elapsed_s"):
            self.assertIn(k, rows[0])

    def test_429_stops_with_42(self):
        fine = {"choices": [{"message": {"content": json.dumps({"option_checks": checks(dict(zip("12345", "OOOXO"))), "final_choice": 4})}}]}
        o = Opener(answer_reply(1), fine, answer_reply(1), http_error(429))
        with mock.patch("urllib.request.urlopen", o):
            self.assertEqual(self.main(), run_ab.EXIT_LIMIT)
        self.assertEqual((len(o.reqs), run_ab.EXIT_LIMIT), (4, 42))
        self.assertEqual([len(run_ab.read_rows(self.out / f"arm_{a}.jsonl")) for a in "ab"], [2, 1])
        before = (self.out / "arm_a.jsonl").read_bytes()
        with mock.patch("urllib.request.urlopen", Opener()):  # 표식이 있으면 한 번도 부르지 않는다
            self.assertEqual(self.main("--resume"), 42)
        o = Opener(fine, answer_reply(4), fine, answer_reply(4), fine)
        with mock.patch("urllib.request.urlopen", o):
            self.assertEqual(self.main("--resume", "--clear-stop"), 0)
        self.assertTrue((self.out / "arm_a.jsonl").read_bytes().startswith(before))
        self.assertTrue((self.out / "STOP-LIMIT.cleared-1").exists())
        ans = self.tmp / "key_answers.json"
        ans.write_text(json.dumps({"exam": "모의/민사법", "answers": {str(i): 4 for i in range(1, 5)}}), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(score_ab.main(["--run-dir", str(self.out), "--questions", str(self.q), "--answers", str(ans)]), 0)
        r = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(r["paired"], {"n": 4, "both_correct": 2, "gained": 2, "regressed": 0, "both_wrong": 0, "acc_a": 0.5, "acc_b": 1.0, "delta_pp": 50.0})
        self.assertIn("+50.0%p", (self.out / "report.md").read_text(encoding="utf-8"))

    def test_external_stop_file_and_errors(self):
        flag = self.tmp / "gate-stop"
        flag.write_text("x")
        with mock.patch("urllib.request.urlopen", Opener()):
            self.assertEqual(self.main("--stop-file", str(flag)), 42)
        self.out = self.tmp / "run2"
        with mock.patch("urllib.request.urlopen", Opener(*(http_error(418) for _ in range(3)))):
            self.assertEqual(self.main(), 3)
        self.assertEqual(run_ab.read_rows(self.out / "arm_a.jsonl")[0]["status"], "error")

    def test_odd_replies_are_recorded_per_question(self):
        text = {"choices": [{"message": {"content": [{"type": "text", "text": '{"final_choice": 4}'}]}}]}
        with mock.patch("urllib.request.urlopen", Opener([], text, {"choices": [{"message": {"content": 7}}]}, text)):
            self.assertEqual(self.main("--arm", "A"), 0)
        self.assertEqual([r["status"] for r in run_ab.read_rows(self.out / "arm_a.jsonl")], ["error", "ok", "error", "ok"])
        self.out = self.tmp / "run2"
        final = {"option_checks": checks(dict(zip("12345", "OOOXO"))), "final_choice": 4}
        replies = [{"choices": [{"message": {"content": json.dumps(x)}}]} for x in ({"tool_calls": [{"name": ["x"]}]}, final)]
        with mock.patch("urllib.request.urlopen", Opener(*replies)):
            self.assertEqual(self.main("--arm", "B", "--limit", "1"), 0)
        self.assertEqual(run_ab.read_rows(self.out / "arm_b.jsonl")[0]["final_choice"], 4)

    def test_unreadable_number_is_an_error_of_that_question(self):
        big = "1" * 4301
        for text in ('{"final_choice":' + big + "}", '{"n":' + big + ', "x": {"final_choice": 1}}', '{"final_choice": 1, "n": -' + big + "}"):
            with self.assertRaises(llm.LLMError):
                llm.json_objects(text)
            for arm in "AB":
                self.out = self.tmp / f"run-{arm}-{len(text)}"
                o = Opener({"choices": [{"message": {"content": text}}]})
                with mock.patch("urllib.request.urlopen", o):
                    self.assertEqual(self.main("--arm", arm, "--limit", "1"), 0)
                rows = run_ab.read_rows(self.out / f"arm_{arm.lower()}.jsonl")
                self.assertEqual([(r["status"], r["final_choice"]) for r in rows], [("error", None)])
                self.assertEqual((len(o.reqs), score_ab.arm_summary({1: rows[0]}, {1: 1})["correct"]), (1, 0))
        r = harness.solve_baseline(TOY, Script('{"final_choice": 12345678901234567890}'))
        self.assertEqual((r["final_choice"], r["parse_fallback"]), (None, False))

    def test_out_dir_is_given_once_and_in_full(self):
        for extra in (("--out-dir", str(self.tmp / "other")), (f"--out-dir={self.tmp / 'other'}",), ("--out-d", str(self.tmp / "other"))):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                self.main("--mock", *extra)
            self.assertEqual(e.exception.code, 2)
        self.assertFalse(self.out.exists() or (self.tmp / "other").exists())

    def test_extra_body_is_refused_before_anything_runs(self):
        for bad in ('{"model": "m2", "temperature": 0.7}', "[]", "null", "3", "{"):
            with mock.patch("urllib.request.urlopen", Opener()), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                self.main("--extra-body", bad)
            self.assertEqual(e.exception.code, 2)
        self.assertFalse(self.out.exists())

    def test_results_without_config_are_not_mixed(self):
        self.assertEqual(self.main("--mock", "--limit", "1"), 0)
        (self.out / "run_config.json").unlink()
        for name in ("arm_a.jsonl", "arm_b.jsonl"):
            before = (self.out / name).read_bytes()
            for extra in ((), ("--resume",)):
                self.assertEqual(self.main("--mock", *extra), 2)
            self.assertEqual((self.out / name).read_bytes(), before)
            self.assertFalse((self.out / "run_config.json").exists())
            (self.out / name).unlink()
        self.assertEqual(self.main("--mock", "--limit", "1"), 0)

    def test_read_rows_cut_bytes(self):
        p = self.tmp / "r.jsonl"
        p.write_bytes(b'{"q_num":1}\n{"text":"\xeb')
        self.assertEqual(run_ab.read_rows(p), [{"q_num": 1}])
        p.write_bytes(b'{"q_num":1')
        self.assertEqual(run_ab.read_rows(p), [])
        for broken in (b'{"text":"\xeb\n{"q_num":2}\n', b'{"q_num":1}\n{"q_n\n'):
            p.write_bytes(broken)
            with self.assertRaises(ValueError):
                run_ab.read_rows(p)

    def test_answers_of_another_exam_are_refused(self):
        exam = "제15회 변호사시험"
        self.q.write_text(json.dumps({**TOY, "exam": exam, "subject": "공법"}, ensure_ascii=False) + "\n", encoding="utf-8")
        self.assertEqual(self.main("--mock"), 0)
        ans = self.tmp / "k_answers.json"

        def score(head):
            ans.write_text(json.dumps({**head, "answers": {"1": 1}}), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                return score_ab.main(["--run-dir", str(self.out), "--questions", str(self.q), "--answers", str(ans)])
        for head in ({"exam": "bar15-criminal"}, {"exam": "bar14-public"}, {}, {"exam": 3}):
            self.assertEqual(score(head), 2)
            self.assertFalse((self.out / "report.json").exists())
        self.assertEqual(score({"exam": "bar15-public"}), 0)
        with self.assertRaises(ValueError):
            score_ab.score([{**TOY, "exam": exam, "subject": "형사법"}], score_ab.load_answers(ans), [], [])

    def test_scoring_needs_config_and_matching_rows(self):
        exam = "제15회 변호사시험"
        files = {}
        for s, name in (("공법", "public"), ("형사법", "criminal")):
            q, ans = self.tmp / f"{name}.jsonl", self.tmp / f"{name}_answers.json"
            q.write_text(json.dumps({**TOY, "exam": exam, "subject": s}, ensure_ascii=False) + "\n", encoding="utf-8")
            ans.write_text(json.dumps({"exam": f"bar15-{name}", "answers": {"1": 1}}), encoding="utf-8")
            files[name] = (q, ans)

        def score(name):
            with contextlib.redirect_stdout(io.StringIO()):
                return score_ab.main(["--run-dir", str(self.out), "--questions", str(files[name][0]), "--answers", str(files[name][1])])
        self.q = files["public"][0]
        self.assertEqual(self.main("--mock"), 0)
        config = self.out / "run_config.json"
        saved = config.read_text(encoding="utf-8")
        config.unlink()
        self.assertEqual((score("public"), score("criminal")), (2, 2))  # 설정이 없으면 모의 실행인지 알 수 없다
        fake = {**json.loads(saved), "questions_sha256": sha256_file(files["criminal"][0])}
        for bad in ("[]", "{", "{}", json.dumps({**fake, "mock": None})):
            config.write_text(bad, encoding="utf-8")
            self.assertEqual(score("criminal"), 2, bad)
        config.write_text(json.dumps(fake), encoding="utf-8")  # 설정을 꾸며도 결과 행의 과목이 다르다
        self.assertEqual(score("criminal"), 2)
        self.assertFalse((self.out / "report.json").exists())
        config.write_text(saved, encoding="utf-8")
        self.assertEqual(score("public"), 0)
        self.assertIs(json.loads((self.out / "report.json").read_text(encoding="utf-8"))["mock"], True)
        row = {**HEAD, "q_num": 1, "status": "error", "final_choice": None}
        for a, b in (([{**row, "subject": "공법"}], []), ([], [{**row, "exam": "다른 시험"}]), ([row, {**row, "subject": "공법"}, row], [row]), ([{"q_num": 1}], [])):
            with self.assertRaises(ValueError):
                score_ab.score([TOY], {1: 1}, a, b)

    def test_statistics(self):
        self.assertEqual(score_ab.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(score_ab.mcnemar_exact(5, 0), 0.0625)
        self.assertAlmostEqual(score_ab.mcnemar_exact(10, 2), 2 * (1 + 12 + 66) / 4096)
        self.assertEqual(score_ab.mcnemar_exact(3, 3), 1.0)
        self.assertEqual(score_ab.mcnemar_exact(2, 9), score_ab.mcnemar_exact(9, 2))
        lo, hi = score_ab.wilson(35, 70)
        self.assertAlmostEqual(lo, 0.386, 3)
        self.assertAlmostEqual(lo + hi, 1.0, 5)
        self.assertEqual(score_ab.wilson(0, 10)[0], 0.0)
        self.assertTrue(math.isclose(score_ab.wilson(10, 10)[1], 1.0))
        rows = lambda v: [{**HEAD, "q_num": i + 1, "status": "ok", "final_choice": c, "turns": 1, "prompt_tokens": 1, "completion_tokens": 1, "elapsed_s": 0} for i, c in enumerate(v)]  # noqa: E731
        qs = [{**TOY, "q_num": i} for i in range(1, 5)]
        r = score_ab.score(qs, {i: 1 for i in range(1, 5)}, rows([1, 2, 1, None]), rows([1, 1, 2, 2]))
        self.assertEqual({k: r["paired"][k] for k in ("both_correct", "gained", "regressed", "both_wrong")}, {"both_correct": 1, "gained": 1, "regressed": 1, "both_wrong": 1})
        self.assertEqual((r["gained_ids"], r["regressed_ids"], r["mcnemar_exact_p"]), ([2], [3], 1.0))

    @need_db
    @need_raw
    def test_mock_on_real_data(self):
        self.q, self.db = ROOT / "data" / "bar15_civil_questions.jsonl", DB
        self.assertEqual(self.main("--mock", "--ids", "1,16,30,45,60"), 0)
        rows = run_ab.read_rows(self.out / "arm_b.jsonl")
        self.assertTrue(all(r["vexations_hits"] and r["turns"] <= 5 for r in rows))


def prec_xml(no, day, court="대법원", body="판결 이유<br/>비진의 의사표시의 효력에 관하여 본다. 소멸시효 중단"):
    return (f"<PrecService><판례정보일련번호>7</판례정보일련번호><사건명>모의</사건명><사건번호>{no}</사건번호><선고일자>{day}</선고일자><법원명>{court}</법원명>"
            f"<판결유형>판결</판결유형><판시사항>비진의 의사표시</판시사항><판결요지>요지</판결요지><판례내용><![CDATA[{body}]]></판례내용></PrecService>").encode()


def search_xml(*items):
    return ("<PrecSearch><totalCnt>1</totalCnt>" + "".join(
        f"<prec><판례일련번호>{s}</판례일련번호><사건번호>{n}</사건번호><선고일자>{d}</선고일자></prec>" for s, n, d in items) + "</PrecSearch>").encode()


class LawApiTest(TempCase):
    OC = "secret-oc"

    def client(self, *items):
        o = Opener(*items)
        return o, lawapi.LawClient(self.OC, opener=o, sleep=lambda s: None)

    def test_cutoff_court_and_redaction(self):
        o, c = self.client(search_xml((1, "2020다1", "2020.01.01"), (2, "2026다2", "2026.02.01")), prec_xml("2020다1", "20200101"), prec_xml("2026다2", "20260201"),
                           prec_xml("2020나3", "20200101", "서울고등법원"), http_error(403))
        self.assertEqual([x["case_no"] for x in c.search("의사표시")], ["2020다1"])
        self.assertIn("prncYd=19000101~20260101", o.reqs[0].full_url.replace("%7E", "~"))
        self.assertEqual(c.precedent("1")["decided_on"], "2020-01-01")
        self.assertIsNone(c.precedent("2"))
        self.assertIsNone(c.precedent("3"))
        with self.assertRaises(lawapi.LawApiAuthError) as e:
            c.search("x")
        self.assertNotIn(self.OC, str(e.exception) + repr(c) + c.redact(o.reqs[0].full_url))

    def test_only_real_dates_pass(self):
        for bad in ("20260000", "20251342", "2025.02.30", "26.02.01", "0", "", None):
            self.assertIsNone(lawapi._iso(bad), bad)
        self.assertEqual([lawapi._iso(x) for x in ("20240229", "2025. 1. 2.")], ["2024-02-29", "2025-01-02"])
        for bad in ("20260000", "20251342"):
            _, c = self.client(search_xml((1, "2024다1", bad)), prec_xml("2024다1", bad))
            self.assertEqual((c.search("모의"), c.precedent("1")), ([], None))

    def test_key_comes_from_one_variable(self):
        (self.tmp / "settings.json").write_text('{"oc": "dummy"}', encoding="utf-8")
        with mock.patch.dict(os.environ, {"COUNTERMODEL_DATA": str(self.tmp)}, clear=True):
            self.assertEqual(lawapi.load_oc(), "")
            with self.assertRaises(lawapi.LawApiAuthError):
                lawapi.LawClient(lawapi.load_oc())
        with mock.patch.dict(os.environ, {"LAW_GO_KR_OC": " dummy "}, clear=True):
            self.assertEqual(lawapi.load_oc(), "dummy")

    def test_enrich(self):
        db = toy_db(self.tmp / "t.db")
        base = sha256_file(db)
        q = {**TOY, "cited_cases": ["2020다1"]}
        o, c = self.client(search_xml((1, "2020다1", "2020.01.01")), prec_xml("2020다1", "20200101", body=f"OC={self.OC}&x 비진의 의사표시"), *[search_xml()] * 40)
        m = corpus_mod.enrich_file(db, c, [q])
        self.assertEqual((m["enrich"]["added"], m["precedents_by_tier"]), (1, {"2": 2, "3": 1}))
        self.assertNotEqual(m["db_sha256"], base)
        self.assertEqual(m["db_sha256"], sha256_file(db))
        self.assertNotIn(self.OC.encode(), db.read_bytes())
        c2 = tools.Corpus(db)
        self.assertEqual(c2.precedent("2020다1")["decided_on"], "2020-01-01")
        c2.close()
        o, c = self.client()  # 두 번째에는 끝난 검색을 다시 묻지 않는다
        self.assertEqual(corpus_mod.enrich_file(db, c, [q])["enrich"]["searched"], 0)
        self.assertEqual(o.reqs, [])

    def test_live_lookup(self):
        main = toy_db(self.tmp / "t.db")
        base = sha256_file(main)
        o, client = self.client(search_xml((9, "2021다5", "2021.05.05")), prec_xml("2021다5", "20210505"))
        c = tools.Corpus(main, live_path=self.tmp / "live.db")
        self.addCleanup(c.close)
        box = tools.ToolBox(c, live_client=client)
        self.assertEqual(box.call("precedent_search", {"case_no": "2021다5"})["results"][0]["source_key"], "precedent:2021다5")
        self.assertEqual(tools.ToolBox(c).call("precedent_search", {"query": "소멸시효 중단"})["results"][0]["source_key"], "precedent:2021다5")
        self.assertEqual((len(o.reqs), sha256_file(main)), (2, base))  # 원본 DB 는 그대로다


class FakeLaw:
    """검색어마다 정해 둔 판례를 돌려주는 가짜 법령정보센터. LawClient 의 검증을 거치지 않은 값도 그대로 낸다."""

    def __init__(self, found, broken=()):
        self.found, self.broken, self.searches, self.fetched = found, set(broken), [], []

    def search(self, query=None, *, case_no=None, cutoff, display):
        self.searches.append(query or case_no)
        got = self.found.get(query or case_no, [])
        if isinstance(got, Exception):
            raise got
        return [{"seq": r["case_no"], "case_no": r["case_no"], "decided_on": r["decided_on"]} for r in got][:display]

    def precedent(self, seq, *, cutoff):
        self.fetched.append(seq)
        if seq in self.broken:
            raise lawapi.LawApiError("읽지 않는 응답")
        return next(r for rows in self.found.values() if isinstance(rows, list) for r in rows if r["case_no"] == seq)


def prec(no, text, day="2020-01-01", court="대법원"):
    return {"case_no": no, "case_name": "모의", "court": court, "decided_on": day, "holdings": text, "summary": text, "ref_articles": None, "ref_cases": None, "body": text, "source": "toy"}


class LiveSearchTest(TempCase):
    """로컬에 약한 결과만 있을 때의 실시간 판례 검색(합성 자료)."""

    # 자료에 드문 순서: 점유취득시효·등기청구권(1건씩) > 부동산(2건) > 매매(여러 건)
    QUERY = "부동산 매매 등기청구권 점유취득시효"
    THREE, TWO = "점유취득시효 등기청구권 부동산", "점유취득시효 등기청구권"

    def corpus(self, *rows, blocked=()):
        path = self.tmp / "main.db"
        db = corpus_mod.new_db(path)
        with db:
            for r in rows:
                corpus_mod.insert_precedent(db, r, tier=2)
            corpus_mod.block(db, blocked)
        corpus_mod.finish_db(db)
        db.close()
        c = tools.Corpus(path, live_path=self.tmp / "live.db")
        self.addCleanup(c.close)
        return c

    WEAK = [prec("99다1", "부동산 인도에 관한 판단"), *(prec(f"99다{i}", "매매 대금에 관한 판단") for i in range(2, 6)),
            prec("99다6", "점유취득시효에 관한 판단"), prec("99다7", "등기청구권에 관한 판단"), prec("99다8", "부동산 경매에 관한 판단")]

    def keys(self, out):
        return [x["source_key"] for x in out["results"]]

    def log(self, c):
        return dict(tuple(r) for r in c.live.execute("SELECT query, hits FROM enrich_log"))

    def test_weak_local_match_triggers_live(self):
        c = self.corpus(*self.WEAK, blocked=["2025다77"])
        self.assertTrue(c.search_precedents(self.QUERY))  # 약한 결과가 있어도
        new = prec("2021다5", "점유취득시효 완성을 원인으로 한 등기청구권의 소멸")
        bad = [prec("2025다77", new["body"], "2025-01-01"), prec("2025다76,77", new["body"], "2025-01-01"), prec("2026다9", new["body"], "2026-02-01"),
               prec("2020나3", new["body"], court="서울고등법원")]
        law = FakeLaw({self.TWO: [*bad, new]})
        box = tools.ToolBox(c, live_client=law)
        self.assertEqual(box.live_budget, 8)
        out = box.call("precedent_search", {"query": self.QUERY})
        self.assertEqual(law.searches, [self.THREE, self.TWO])  # 셋으로 찾고 없으면 둘로
        self.assertEqual(self.keys(out)[0], "precedent:2021다5")
        self.assertIn("precedent:2021다5", box.seen)
        self.assertFalse({"2025다77", "2025다76,77"} & set(law.fetched))  # 막은 번호는 원문도 받지 않는다
        self.assertEqual([tuple(r) for r in c.live.execute("SELECT case_no, tier FROM precedents")], [("2021다5", 4)])
        self.assertEqual(c.live.execute("SELECT count(*) FROM precedents_fts WHERE precedents_fts MATCH '\"등기청구권\"'").fetchone()[0], 1)
        self.assertEqual(self.log(c), {"q:" + self.THREE: 0, "q:" + self.TWO: 3})
        self.assertEqual(box.live_budget, 6)
        again = tools.ToolBox(c, live_client=law)  # 다른 문항에서 말만 바꿔 물어도 같은 용어면 다시 부르지 않는다
        again.call("precedent_search", {"query": "부동산에 관한 매매의 점유취득시효와 등기청구권"})
        self.assertEqual((len(law.searches), again.live_budget), (2, 8))

    def live_searches(self, c, query, found=None):
        law = FakeLaw(found or {})
        out = tools.ToolBox(c, live_client=law).call("precedent_search", {"query": query})
        return law.searches, self.keys(out)

    def test_unknown_terms_do_not_displace_known_ones(self):
        c = self.corpus(*self.WEAK)
        typo = "점유치득시효"
        self.assertEqual((c.df("precedents", typo), c.expand("precedents", [typo])), (0, [typo]))
        self.assertGreater(c.idf("precedents", typo), c.idf("precedents", "점유취득시효"))  # 희소도만 보면 오타가 맨 앞이다
        found = {self.TWO: [prec("2021다5", "점유취득시효 완성을 원인으로 한 등기청구권의 소멸")]}
        searches, keys = self.live_searches(c, f"{typo} {self.QUERY}", found)
        self.assertEqual((searches, keys[0]), ([self.THREE, self.TWO], "precedent:2021다5"))

    def test_two_known_terms_are_enough(self):
        self.assertEqual(self.live_searches(self.corpus(*self.WEAK), "점유치득시효 부동산 매매")[0], ["부동산 매매"])

    def test_unknown_terms_fill_only_when_known_are_short(self):
        c = self.corpus(*self.WEAK)
        self.assertEqual(self.live_searches(c, "분묘기지권 점유치득시효 부동산")[0], ["부동산 점유치득시효 분묘기지권", "부동산 점유치득시효"])  # 있는 것 하나가 먼저
        self.assertEqual(self.live_searches(c, "전세권 분묘기지권 저당권")[0], ["분묘기지권 전세권 저당권", "분묘기지권 전세권"])  # 하나도 없으면 없는 것끼리

    def test_unknown_compound_is_split_first(self):
        c = self.corpus(*self.WEAK)
        self.assertEqual(self.live_searches(c, "부동산매매 점유치득시효")[0], ["부동산 매매"])

    def test_strong_local_match_stays_local(self):
        text = "부동산 매매 등기청구권 점유취득시효에 관한 판단"
        law = FakeLaw({})
        box = tools.ToolBox(self.corpus(prec("99다1", text), prec("99다2", text)), live_client=law)
        self.assertEqual(len(box.call("precedent_search", {"query": self.QUERY})["results"]), 2)
        self.assertEqual((law.searches, box.live_budget), ([], 8))

    def test_one_strong_match_is_not_enough(self):
        law = FakeLaw({})
        box = tools.ToolBox(self.corpus(prec("99다1", "부동산 매매 등기청구권 점유취득시효에 관한 판단"), prec("99다2", "임대차")), live_client=law)
        self.assertEqual(self.keys(box.call("precedent_search", {"query": self.QUERY})), ["precedent:99다1"])
        self.assertEqual(len(law.searches), 2)

    def test_blocked_number_is_not_asked(self):
        law = FakeLaw({"2025다77": [prec("2025다77", "본문", "2025-01-01")]})
        box = tools.ToolBox(self.corpus(*self.WEAK, blocked=["2025다77"]), live_client=law)
        for no in ("2025다77", "2025 다 77"):
            self.assertEqual(box.call("precedent_search", {"case_no": no})["results"], [])
        self.assertEqual((law.searches, box.live_budget), ([], 8))

    def test_failures_and_budget(self):
        good = prec("2021다5", "점유취득시효 등기청구권 부동산")
        rows = [prec("2021다4", "x"), good, prec("2021다6", "x"), prec("2021다7", "점유취득시효")]
        c = self.corpus(*self.WEAK)
        law = FakeLaw({self.THREE: rows}, broken=["2021다4", "2021다6"])
        box = tools.ToolBox(c, live_client=law)
        self.assertEqual(self.keys(box.call("precedent_search", {"query": self.QUERY}))[0], "precedent:2021다5")  # 한 건이 깨져도 다음 것은 받는다
        self.assertEqual((law.fetched, self.log(c)), (["2021다4", "2021다5", "2021다6"], {}))  # 다 받지 못한 검색은 끝난 것으로 적지 않는다
        law = FakeLaw({"2022다1": [prec("2022다10", "x"), prec("2022다1", "본문")]}, broken=["2022다10"])
        self.assertEqual(self.keys(tools.ToolBox(c, live_client=law).call("precedent_search", {"case_no": "2022다1"})), ["precedent:2022다1"])
        down = FakeLaw({"양도담보": lawapi.LawApiError("재시도 끝"), "유치권": lawapi.LawApiAuthError("인증")})
        box = tools.ToolBox(c, live_client=down, live_budget=3)
        for q in ("양도담보", "유치권", "지상권"):
            self.assertEqual(box.call("precedent_search", {"query": q}), {"results": []})
        self.assertEqual((down.searches, box.live, self.log(c)), (["양도담보", "유치권"], None, {}))
        law = FakeLaw({})
        box = tools.ToolBox(c, live_client=law, live_budget=1)
        box.call("precedent_search", {"query": "법정지상권 분묘기지권 전세권 저당권"})
        self.assertEqual((len(law.searches), box.live_budget, len(self.log(c))), (1, 0, 1))

    def test_cover_and_result_floor(self):
        c = self.corpus(*self.WEAK)
        got = c.search_precedents_with_cover(self.QUERY, limit=None)
        self.assertEqual([(s, r["case_no"]) for s, _, r in got], [(s, r["case_no"]) for s, r in c.search_precedents(self.QUERY, limit=99)])
        idf = {t: c.idf("precedents", t) for t in terms(self.QUERY, 14)}
        self.assertAlmostEqual({r["case_no"]: x for _, x, r in got}["99다1"], idf["부동산"] / sum(max(0.1, v) for v in idf.values()))
        covers = {r["case_no"]: x for _, x, r in got}
        out = self.keys(tools.ToolBox(c).call("precedent_search", {"query": self.QUERY}))
        floor = 0.22 if any(x > 0.22 for x in covers.values()) else 0.10
        self.assertEqual(set(out), {f"precedent:{k}" for k, x in covers.items() if x > floor})
        self.assertLess(len(out), len(covers))

    def test_snippet_reaches_the_second_holding(self):
        text = "[1] " + "가" * 440 + " 판단하여야 한다. [2] 유치권의 목적물에 관한 판단."
        box = tools.ToolBox(self.corpus(prec("99다1", text)))
        self.assertIn("[2] 유치권", box.call("precedent_search", {"query": "유치권 목적물 가가가가"})["results"][0]["text"])


class RecallOrderTest(TempCase):
    def recall(self, *rules, **kw):
        path = toy_db(self.tmp / "r.db")
        db = corpus_mod.sqlite3.connect(path)
        with db:
            for i in range(400):  # 용어가 드물어 점수가 나오게 하는 바탕 규칙
                self.rule(db, f"Z-{i}", 0, "주주총회 소집절차", "이사회 결의")
            for r in rules:
                self.rule(db, *r)
        corpus_mod.finish_db(db)
        db.close()
        c = tools.Corpus(path)
        self.addCleanup(c.close)
        box = tools.ToolBox(c, subject="민사법")
        q = {**TOY, **kw}
        return harness.recall(q, harness.analyze(q), c, box), box

    def rule(self, db, rid, checked, question, claim, provision=None):
        db.execute("INSERT INTO formal_rules(rule_id, kind, domain, provision, question, readings, precedent_reading, case_no, decided_on, quote, quote_checked, source) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                   (rid, "split", "민사법", provision, question, json.dumps([{"name": "읽기 A", "claim": claim}, {"name": "읽기 B", "claim": "반대"}], ensure_ascii=False), "읽기 A",
                    "99다1" if checked else None, "2000-01-01" if checked else None, "진의란 특정한 내용의 의사표시를" if checked else None, checked, "toy"))
        if provision:
            db.execute("INSERT INTO rule_articles(rule_id, law, article) VALUES((SELECT id FROM formal_rules WHERE rule_id=?),?,?)", (rid, "민법", "제107조"))

    STRONG = ("진의 아닌 의사표시의 상대방 표의자 원칙적 효력 무효 유효 선의 제3자 대항", "진의 아닌 의사표시 표의자 원칙적 효력 무효 유효 선의 대항")

    def test_checked_first_unchecked_last(self):
        text, box = self.recall(("C-1", 1, *self.STRONG), *((f"U-{i}", 0, *self.STRONG) for i in range(1, 4)), ("W-1", 0, "의사표시", "의사표시"),
                                cited_cases=["99다1"], stem="민법 제107조의 " + TOY["stem"])
        heads = re.findall(r"^\[(.+?)\]", text, re.M)
        self.assertEqual(heads[0], "갈림 경고 · rule:C-1")
        self.assertEqual(heads[-2:], ["참고 쟁점(원문 미대조) · rule:U-1", "참고 쟁점(원문 미대조) · rule:U-2"])  # 둘까지만
        self.assertTrue(any(h.startswith("statute:") for h in heads[1:-2]) and "precedent:99다1" in heads[1:-2])
        self.assertEqual(text.count("갈림 경고"), 1)
        self.assertNotIn("W-1", text)
        self.assertEqual(list(box.rule_hits), ["C-1", "U-1", "U-2"])
        self.assertLessEqual(len(text), harness.RECALL_BUDGET)
        self.assertEqual([k for k in box.seen if k not in text], [])

    def test_article_match_does_not_lower_the_bar(self):
        """인용 조문이 같다는 이유만으로 미대조 쟁점이 문턱을 넘지 못한다."""
        stem = "민법 제107조에 관한 설명 중 옳지 않은 것은?"
        with mock.patch.object(harness, "NOTE_SCORE", 0.0):
            text, box = self.recall(("A-1", 0, "의사표시", "의사표시", "민법 제107조"), stem=stem)
        self.assertIn("statute:민법:제107조", box.seen)
        self.assertEqual((box.rule_hits, "참고 쟁점" in text), ({}, False))

    def test_unchecked_overflow_is_not_seen(self):
        full, _ = self.recall(("U-1", 0, *self.STRONG))
        self.assertIn("rule:U-1", full)
        self.tmp = self.tmp / "again"
        self.tmp.mkdir()
        with mock.patch.object(harness, "RECALL_BUDGET", len(full) - 1):
            text, box = self.recall(("U-1", 0, *self.STRONG))
        self.assertEqual((box.rule_hits, "U-1" in text, "rule:U-1" in box.seen), ({}, False, False))


if __name__ == "__main__":
    unittest.main()
