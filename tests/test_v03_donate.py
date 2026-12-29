"""oyer donate 와 회차 확장의 시험. 망도 gh 도 브라우저도 쓰지 않는다. 개인정보 꼴은 모두 지어낸 것이고, 공개 게이트에 걸리지 않게 끊어 적는다."""

import contextlib
import gzip
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
import urllib.parse
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO / "src"), str(HERE)]

import v03_mutate as mu  # noqa: E402

from oyer_harness import __version__, cli, common, parse_moj_hwp, run_ab  # noqa: E402
from oyer_harness import donate as dn  # noqa: E402
from oyer_harness import profile as pf  # noqa: E402

SHA = "9" * 64  # 숫자뿐이어도 해시 칸은 가리지 않는다
MAIL, HOME = "hong" + "@" + "example.com", "/" + "Users/hong"
PII = {  # 종류: [(글, 남으면 안 되는 조각)]
    "주민등록번호": [("주민 900101-1234567 임", "1234567"), ("9001011234567", "900101"), ("900101 – 2234567", "2234567"), ("900101-1******", "900101")],
    "전화번호": [("연락처 010-1234-5678", "5678"), ("01012345678로", "1234"), ("+82 10 1234 5678", "5678"), ("(02) 345-6789", "6789"), ("031.234.5678", "5678")],
    "이메일": [(f"메일은 {MAIL} 이다", "hong"), ("a.b+c" + "@" + "mail.example.co.kr", "example")],
    "경로": [(f"{HOME}/My Documents/의뢰인 김갑동.pdf 를 열었다", "김갑동"), ("파일은" + "/" + "Volumes/Case/x.txt", "Case"), ("/" + "home/lee/runs", "lee"), ("C:\\Users\\lee\\소장 초안.hwp", "초안"), ("~/secret/a", "secret")],
    "인증값": [("sk" + "-" + "a1" * 12, "a1a1"), ("키는gh" + "p_" + "b2" * 12, "b2b2"), ("hf" + "_" + "c3" * 12, "c3c3"), ("Authorization: Bearer d4d4.e5e5-f6", "d4d4"), ('{"api_key": "zzzz9999"}', "zzzz"),
             ("https://me:pw12" + "@" + "host.example/x", "pw12"), ("-----BEGIN " + "RSA PRIVATE KEY-----\nQUJD\n-----END RSA", "QUJD")],
}
FINE = ["대법원 2021. 5. 6. 선고 2021다90003 판결", "민법 제750조 제1항", "2020헌바12, 34(병합)", "10,000,000원", "precedent:2014다231378", "statute:민법:제107조", "https://www.law.go.kr/precSc.do", "토큰 11698개", "ㄱ(○), ㄴ(×)", "2026-12-23"]


def row(n=1, **kw):
    check = {"verdict": "O", "source_key": "statute:민법:제107조", "quote": "진의 아닌 표시", "note": "요건"}
    return {"q_num": n, "arm": "B", "attempt": 1, "exam": "제15회 변호사시험", "subject": "민사법", "sub_area": "민법", "polarity": "incorrect", "model": "m", "at": "2026-12-23T11:22:33+0900", "status": "ok",
            "final_choice": 4, "turns": 2, "tool_calls": [{"name": "read_source", "args": {"source_key": "precedent:2014다1"}, "ok": True, "chars": 10, "sha256": SHA, "head": "[precedent:2014다1] 판결원문조각"}],
            "verified_quotes": [{"unit": "1", "source_key": "statute:민법:제107조", "quote": "진의 아닌 표시", "level": "exact", "secondary": False}],
            "unverified_quotes": [{"unit": "2", "source_key": None, "quote": "없는 말", "reason": "unknown_source"}],
            "gate_first": [{"code": "quote_mismatch", "message": '원문에서 가까운 곳: "검사문구원문"'}], "gate_final": [], "option_checks": {"1": check}, "statement_checks": {},
            "sources_shown": ["statute:민법:제107조", "precedent:2014다1", "rule:O-R17"], "responses": ['{"option_checks": {"1": {"source_key": "statute:민법:제107조"}}, "final_choice": 4}'],
            "usage_raw": [{"id": "제공자기록"}], "wall_s": 1.5, **kw}


CONFIG = {"harness_version": "0.3.0", "code_sha256": SHA, "questions": "비밀문항.jsonl", "exam": "bar15", "model": f"{HOME}/models/x.gguf", "extra_body": {"user": "아무개"}, "session_id": "oyer-abc", "started_at": "2026", "mock": False}


class Tty(io.StringIO):
    def isatty(self):
        return True


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = pathlib.Path(t.name)
        self.sent, self.opened = [], []
        self.gh_result = (0, "https://github.com/o/r/issues/7\n", "")
        # 끼운 것을 비켜 진짜 gh·브라우저·망으로 나가면 시험이 실패한다
        for target, name in ((subprocess, "Popen"), (dn, "open_browser"), (__import__("socket"), "create_connection")):
            p = mock.patch.object(target, name, side_effect=AssertionError("밖으로 나가려 했다"))
            p.start()
            self.addCleanup(p.stop)

    def run_dir(self, *rows, config=CONFIG, name="run"):
        d = self.tmp / name
        d.mkdir(parents=True)
        (d / "arm_b.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows or (row(),)), encoding="utf-8")
        if config:
            (d / "run_config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        return d

    def go(self, *argv, stdin=None, json_=True):
        """(종료 코드, 결과). 가짜 gh 와 브라우저를 끼운 oyer donate."""
        def gh(argv, body):
            self.sent.append((argv, body))
            if isinstance(self.gh_result, Exception):
                raise self.gh_result
            return types.SimpleNamespace(returncode=self.gh_result[0], stdout=self.gh_result[1], stderr=self.gh_result[2])

        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err, mock.patch.object(dn, "run_gh", gh), \
                mock.patch.object(dn, "open_browser", lambda u: self.opened.append(u) or True), mock.patch.object(sys, "stdin", stdin or io.StringIO()):
            code = cli.main(["donate", *map(str, argv), *(["--json"] if json_ else [])])
        self.out, self.err = out.getvalue(), err.getvalue()
        self.assertNotIn(str(self.tmp), self.out + self.err)
        return code, json.loads(self.out) if json_ and self.out else self.out

    def pack(self, *argv, name="p.jsonl.gz"):
        code, out = self.go(*argv, "--pack", self.tmp / name)
        self.assertEqual(code, 0, self.err)
        return [json.loads(x) for x in gzip.decompress((self.tmp / name).read_bytes()).decode("utf-8").splitlines()]


class ScrubTest(Base):
    def test_every_shape_is_masked_and_counted(self):
        self.assertEqual(set(PII), {k for k, _ in dn.SHAPES})
        for kind, cases in PII.items():
            for text, gone in cases:
                with self.subTest(text):
                    counts = dn.no_counts()
                    got = dn.scrub_text(text, counts)
                    self.assertNotIn(gone, got)
                    self.assertIn(f"[REDACTED:{kind}]", got)
                    self.assertEqual(counts, dn.no_counts() | {kind: 1})
                    self.assertEqual(dn.scrub_text(got, dn.no_counts()), got)

    def test_law_text_is_left_alone(self):
        for text in FINE:
            counts = dn.no_counts()
            self.assertEqual((dn.scrub_text(text, counts), sum(counts.values())), (text, 0))

    def test_hidden_letters_and_nesting(self):
        counts = dn.no_counts()
        got = dn.scrub({f"키 {MAIL}": [{"n": 9001011234567, "t": ("010-1234\u200b-5678",)}], "sha256": SHA, "args": {"q": SHA[:-1]}, "x": True, "y": None, "z": 1.5}, counts)
        self.assertEqual(got, {"키 [REDACTED:이메일]": [{"n": "[REDACTED:주민등록번호]", "t": ["[REDACTED:전화번호]"]}], "sha256": SHA, "args": {"q": SHA[:-1]}, "x": True, "y": None, "z": 1.5})
        self.assertEqual(sum(counts.values()), 3)

    def test_nothing_slips_through_a_run(self):
        """결과의 어느 칸에 있어도 꾸러미·주소·이슈 글 모두에서 가려진다."""
        dirty = " / ".join(t for cases in PII.values() for t, _ in cases[:1])
        r = row(responses=[dirty], polarity_understood=dirty, option_checks={"1": {"verdict": "O", "source_key": None, "quote": dirty, "note": dirty}}, ledger={"1": {"why": dirty}},
                tool_calls=[{"name": "statute_search", "args": {"query": dirty}, "ok": True, "chars": 1, "sha256": SHA, "head": dirty}], subject=MAIL)
        lines = self.pack(self.run_dir(r), "--issue-url", "--submit-gh", "--yes")
        out = json.loads(self.out)
        for text in (json.dumps(lines, ensure_ascii=False), urllib.parse.unquote(out["issue_url"]), self.sent[0][1], self.err):
            for cases in PII.values():
                self.assertNotIn(cases[0][1], text)
            self.assertNotIn(HOME, text)
        self.assertEqual(out["redactions"], lines[0]["redactions"])
        self.assertTrue(all(lines[0]["redactions"].values()), lines[0]["redactions"])
        self.assertIn(f"{sum(out['redactions'].values())}건", self.sent[0][1])


class BundleTest(Base):
    def test_header_and_fields(self):
        head, *rows = self.pack(self.run_dir(row(1), row(2), row(5)), "--ids", "1,5")
        self.assertEqual(list(head)[:4], ["license", "opt_in", "redactions", "tool_version"])
        self.assertEqual((head["license"], head["opt_in"], head["tool_version"], head["q_nums"], head["rows"]), ("CC0-1.0", True, __version__, [1, 5], 2))
        self.assertEqual((head["config"]["code_sha256"], head["config"]["exam"], head["config"]["model"]), (SHA, "bar15", "[REDACTED:경로]"))
        self.assertEqual([r["q_num"] for r in rows], [1, 5])
        r = rows[0]
        self.assertEqual((r["gate_first"], r["gate_final"], r["exam"]), (["quote_mismatch"], [], "제15회 변호사시험"))
        self.assertEqual(r["tool_calls"], [{"name": "read_source", "args": {"source_key": "precedent:2014다1"}, "ok": True, "chars": 10, "sha256": SHA}])
        self.assertEqual((r["responses"], r["verified_quotes"][0]["level"], r["unverified_quotes"][0]["reason"]), (row()["responses"], "exact", "unknown_source"))
        text = json.dumps([head, *rows], ensure_ascii=False)
        for w in ("판결원문조각", "검사문구원문", "제공자기록", "11:22:33", "비밀문항", "아무개", "oyer-abc", "started_at", "wall_s"):
            self.assertNotIn(w, text)

    def test_pack_is_a_new_anonymous_file(self):
        d = self.run_dir()
        self.pack(d)
        raw = (self.tmp / "p.jsonl.gz").read_bytes()
        self.assertEqual(raw[3:8], b"\0" * 5)  # 파일 이름도 만든 시각도 없다
        self.assertEqual([p.name for p in self.tmp.iterdir() if p.is_file()], ["p.jsonl.gz"])
        self.assertEqual(self.go(d, "--pack", self.tmp / "p.jsonl.gz")[0], 2)
        self.assertEqual((self.tmp / "p.jsonl.gz").read_bytes(), raw)
        self.assertEqual(self.go(d, "--pack", self.tmp / "p.txt")[0], 2)

    def test_default_only_previews(self):
        d = self.run_dir()
        before = sorted(self.tmp.rglob("*"))
        code, out = self.go(d, json_=False)
        self.assertEqual(code, 0)
        for w in ("미리보기", "CC0-1.0", "가린 것: 1건 (경로 1)", '"q_num":1', "이름, 사건의 사실관계", "아무 데도 보내지 않았다"):
            self.assertIn(w, out)
        self.assertEqual((self.sent, self.opened, sorted(self.tmp.rglob("*"))), ([], [], before))

    def test_a_real_run(self):
        """실행기가 실제로 쓴 결과(모의 모델)를 읽는다."""
        import v03_kit as kt
        k, out = kt.kit(self.tmp), self.tmp / "real"
        with contextlib.redirect_stdout(io.StringIO()) as log:
            code = run_ab.main(["--mock", "--questions", str(kt.write_questions(self.tmp / "q.jsonl")), "--db", str(k.base), "--out-dir", str(out)])
        self.assertEqual(code, 0, log.getvalue())
        head, *rows = self.pack(out)
        self.assertEqual((head["config"]["mock"], [r["q_num"] for r in rows]), (True, [1, 2]))
        self.assertTrue(all(r["tool_calls"] and r["sources_shown"] for r in rows))
        self.assertTrue(any("공개 기출이 아닌" in n for n in json.loads(self.out)["notices"]))
        self.assertTrue(all(r["exam"] is None for r in rows))

    def test_bad_input(self):
        d = self.run_dir()
        for argv in ((), (d, "--tip", "x"), (d, "--ids", "9"), (d, "--ids", "a"), (d, "--law", "민법 제1조"), ("--tip", " "), ("--tip", "x" * 2001), ("--tip", "x", "--case-no", "모름"), ("--tip", "x", "--ids", "1"),
                     (d, "--repo=--web"), (d, "--repo", "a/b/c"), (self.tmp / "none",), (d / "run_config.json",)):
            self.assertEqual(self.go(*argv)[0], 2, argv)
        for i, bad in enumerate((["x"], {"q": 1}, row(sources_shown=None), row(sources_shown="book:1"), {k: v for k, v in row().items() if k != "sources_shown"})):
            self.assertEqual(self.go(self.run_dir(bad, name=f"bad{i}"))[0], 2, bad)
        q = {"q_num": 1, "exam": "제15회 변호사시험", "stem": "합성 발문", "options": {}}
        for i, bad in enumerate((q, {**q, "arm": "B"}, {**q, "status": "ok"}, row(arm="C"))):  # 문항 파일과 실행 결과가 아닌 행
            d2 = self.run_dir(bad, name=f"q{i}")
            (d2 / "arm_b.jsonl").rename(d2 / "bar15_questions.jsonl")
            self.assertEqual(self.go(d2 / "bar15_questions.jsonl")[0], 2, bad)
        for argv in ((d, "--submit-gh", "--open"), (d, "--sub", "--y")):  # 줄인 이름은 받지 않는다
            with self.assertRaises(SystemExit) as e, contextlib.redirect_stderr(io.StringIO()):
                self.go(*argv)
            self.assertEqual(e.exception.code, 2)
        self.assertEqual(self.sent, [])


class RefusalTest(Base):
    def refused(self, *argv, says):
        target = self.tmp / "no.jsonl.gz"
        self.assertEqual(self.go(*argv, "--pack", target, "--submit-gh", "--yes")[0], 2)
        self.assertEqual((self.out, self.sent, target.exists()), ("", [], False))
        self.assertIn(says, self.err)
        self.assertNotIn("김갑동", self.err)

    def test_private_source_shown(self):
        """개인 자료를 연 실행은 그 문항을 고르지 않아도 거부한다."""
        for i, key in enumerate(("book:민법총칙 3쪽", "note:김갑동", "client:김갑동", "메모:김갑동", "BOOK:1", "precedents:x", "그냥 글", " statute:민법:제1조")):
            d = self.run_dir(row(1), row(2, sources_shown=["statute:민법:제1조", key]), name=f"r{i}")
            self.refused(d, says="의뢰인 자료나 개인 기록")
            self.refused(d, "--ids", "1", says="문 2")

    def test_private_source_cited(self):
        """보였다고 적히지 않아도 인용·도구·모델의 글에 있으면 거부한다. 다른 문항만 고르면 만든다."""
        key = "client:김갑동"
        spots = {"인용": {"verified_quotes": [{"unit": "1", "source_key": key}]}, "미확인 인용": {"unverified_quotes": [{"unit": "1", "source_key": "메모：김갑동"}]},
                 "판정": {"option_checks": {"1": {"source_key": key}}}, "도구 인자": {"tool_calls": [{"name": "read_source", "args": {"source_key": key}}]},
                 "도구 결과": {"tool_calls": [{"name": "precedent_search", "args": {}, "head": "[book:3쪽] 필기"}]}, "도구 결과의 머리": {"tool_calls": [{"name": "x", "head": dn.PLUGIN_HEAD}]},
                 "모델의 글": {"responses": ['{"source_key": "메모:김갑동"}']}, "모델의 말": {"responses": ["근거는 client:김갑동 이다"]}, "검사 문구": {"gate_first": [{"code": "x", "message": "1: note:김갑동 는 자료에 없다"}]}}
        for i, (name, change) in enumerate(spots.items()):
            with self.subTest(name):
                d = self.run_dir(row(1), row(2, **change), name=f"c{i}")
                self.refused(d, says="--ids")
                self.assertEqual(self.go(d, "--ids", "1")[0], 0)
        self.refused("--tip", "client:김갑동 사건에서 봤다", says="개인 기록")

    def test_public_shapes_are_not_refused(self):
        r = row(responses=['{"source_key":"rule:O-R17","note":"가"} [{"name":"x"}] [1:3]', "[시행일:2012.1.1] 조문", "https://example.org/a"], unverified_quotes=[{"unit": "1", "source_key": "대법원 2014다1 판결", "quote": "x", "reason": "unknown_source"}])
        self.assertEqual(self.go(self.run_dir(r))[0], 0, self.err)

    def test_answer_and_sealed_paths(self):
        body = json.dumps(row(), ensure_ascii=False) + "\n"
        for rel in ("bar15_civil_answers.json", "answers.jsonl", "정답.jsonl", "sealed/arm_b.jsonl", "sealed-v1/run/arm_b.jsonl", "dataset/arm_b.jsonl", "S2A.md"):
            p = self.tmp / "in" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
            self.refused(p, says="읽지 않는 경로")
        self.refused(self.tmp / "in" / "sealed", says="읽지 않는 경로")
        link = self.tmp / "ok.jsonl"
        with self.subTest(path="symlink"):
            try:
                link.symlink_to(self.tmp / "in" / "answers.jsonl")
            except OSError as exc:
                if getattr(exc, "winerror", None) != 1314:
                    raise
                self.skipTest("Windows symlink privilege unavailable")
            self.refused(link, says="읽지 않는 경로")
        for i, gold in enumerate(({"answers": {"1": 3}}, {"answer": 3}, {"정답": 3})):  # 이름을 바꿔도 안을 본다
            self.refused(self.run_dir(row(**gold), name=f"g{i}"), says="정답이 들어 있다")


class SendTest(Base):
    def test_no_terminal_no_yes_no_send(self):
        d = self.run_dir()
        for flag in ("--submit-gh", "--open"):
            code, out = self.go(d, flag, stdin=io.StringIO("y\n"))
            self.assertEqual((code, out["sent"], self.sent, self.opened), (0, False, [], []))
            self.assertIn("미리보기", self.err)
            self.assertIn("보내지 않았다", self.err)

    def test_only_y_sends(self):
        d = self.run_dir()
        for said in ("n\n", "\n", "", "yes\n", "ㅛ\n"):
            self.assertFalse(self.go(d, "--submit-gh", stdin=Tty(said))[1]["sent"])
        self.assertEqual(self.sent, [])
        code, out = self.go(d, "--submit-gh", stdin=Tty("y\n"))
        self.assertEqual((code, out["sent"], out["result"], len(self.sent)), (0, True, "https://github.com/o/r/issues/7", 1))
        self.assertLess(self.err.index("미리보기 끝"), self.err.index("보내려면 y"))
        self.assertIn(self.sent[0][1], self.err)  # 보여 준 글이 보낸 글이다

    def test_the_preview_is_out_before_the_question(self):
        order = []
        with mock.patch.object(sys, "stdout", mock.Mock(flush=lambda: order.append("미리보기"))), mock.patch.object(sys, "stderr", mock.Mock(write=order.append)):
            self.assertTrue(dn.consent(False, Tty("y\n"), "o/r"))
        self.assertEqual(order[0], "미리보기")
        self.assertIn("보내려면 y", order[1])

    def test_a_cut_row_is_said(self):
        """한 행뿐이어도 미리보기에서 잘렸으면 파일을 따로 읽으라고 알린다."""
        for name, words, said in (("short", "짧다", False), ("long", "길다 " * 40000, True)):
            code, out = self.go(self.run_dir(row(responses=[words]), name=name), "--pack", self.tmp / f"{name}.jsonl.gz")
            self.assertEqual((code, any("잘린 행" in n for n in out["notices"])), (0, said), name)

    def test_gh_call(self):
        self.go("--tip", "2020다1 은 변경되었다", "--case-no", "대법원 2021다12345", "--law", "민법  제750조", "--submit-gh", "--yes", "--repo", "o/r")
        argv, body = self.sent[0]
        self.assertEqual(argv, ["gh", "issue", "create", "--repo", "o/r", "--title", "[기여] 판례변경·개정법·반례 제보: 2021다12345, 민법 제750조", "--body-file", "-"])
        head, tip = (json.loads(x) for x in body.split("```json\n")[1].split("\n```")[0].split("\n"))
        self.assertEqual((head["kind"], head["license"], tip), ("tip", "CC0-1.0", {"tip": "2020다1 은 변경되었다", "case_no": ["2021다12345"], "law": "민법 제750조"}))

    def test_gh_trouble(self):
        d = self.run_dir()
        for result, code, says in (((1, "", f"bad {MAIL}"), 1, "gh 가 실패했다"), (subprocess.TimeoutExpired("gh", 1), 1, "보내졌는지 알 수 없"), (FileNotFoundError("gh"), 2, "--issue-url")):
            self.gh_result = result
            self.assertEqual(self.go(d, "--submit-gh", "--yes")[0], code)
            self.assertIn(says, self.out + self.err)
            self.assertNotIn(MAIL, self.out + self.err)

    def test_issue_url(self):
        d = self.run_dir(*(row(n, responses=["가 & 나 # ``` " * 200]) for n in range(1, 151)))
        for argv in ((d,), ("--tip", "가나 &#?=\n" * 200)):
            code, out = self.go(*argv, "--issue-url", "--repo", "o/r")
            url = out["issue_url"]
            self.assertEqual((code, out["sent"], self.opened, self.sent), (0, None, [], []))
            self.assertLessEqual(len(url), dn.URL_LIMIT)
            self.assertGreater(len(url), dn.URL_LIMIT - 100)  # 들어가는 데까지 싣는다
            self.assertRegex(url, r"^https://github\.com/o/r/issues/new\?[\x21-\x7e]+$")
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query, strict_parsing=True, errors="strict")
            self.assertEqual(set(q), {"labels", "title", "body"})
            self.assertIn("길이 상한 때문에", q["body"][0])
            self.assertIn("CC0-1.0", q["body"][0])
            self.assertIn(q["body"][0], self.err)
        self.go(d, "--submit-gh", "--yes")
        self.assertLessEqual(len(self.sent[0][1]), dn.BODY_LIMIT)
        self.assertEqual(self.go("--tip", "짧다", "--open", "--yes")[1]["sent"], True)
        self.assertEqual(self.opened, [json.loads(self.out)["issue_url"]])

    def test_the_only_ways_out(self):
        """이 모듈에서 밖으로 나가는 것은 gh 와 브라우저 두 함수뿐이고, 다른 모듈은 이 둘을 부르지 않는다."""
        src = REPO / "src" / "oyer_harness"
        text = (src / "donate.py").read_text(encoding="utf-8")
        for w in ("urllib.request", "http.client", "socket", "Popen", "os.system", "threading"):
            self.assertNotIn(w, text)
        self.assertEqual((text.count("subprocess.run("), text.count("webbrowser.open(")), (1, 1))
        users = [p.name for p in src.glob("*.py") if "donate" in p.read_text(encoding="utf-8") and p.name != "donate.py"]
        self.assertEqual(users, ["cli.py"])


# ---------- 회차 ----------


def para(t):
    return {"kind": "para", "text": t, "has_obj": False}


def fake_blocks(path):
    """법무부 문서의 꼴만 흉내 낸 합성 문항과 정답표."""
    subject, kind = pathlib.Path(path).stem.split("-")[1:]
    conf = parse_moj_hwp.SUBJECTS[subject]
    if kind == "mcq":
        return [para(t) for n in range(1, conf["count"] + 1) for t in (f"문 {n}.", f"합성 소송 {n}에 관한 설명 중 옳은 것은?", *(f"{c} 선지 {i}" for i, c in enumerate("①②③④⑤", 1)))]
    cells = [{"row": 0, "col": 0, "paras": ["문번"]}, {"row": 0, "col": 1, "paras": ["정답"]}]
    cells += [{"row": n, "col": c, "paras": [v]} for n in range(1, conf["count"] + 1) for c, v in ((0, str(n)), (1, str(n % 5 + 1)))]
    return [para(conf["name"]), {"kind": "table", "cells": cells}]


class ExamTest(Base):
    def parse(self, *argv):
        out = self.tmp / f"out{len(list(self.tmp.iterdir()))}"
        exam = argv[argv.index("--exam") + 1] if "--exam" in argv else "bar15"
        raw = self.tmp / f"raw-{exam}"
        raw.mkdir(exist_ok=True)
        for s in parse_moj_hwp.SUBJECTS:
            for k in ("mcq", "answer"):
                (raw / f"{exam}-{s}-{k}.hwp").write_bytes(b"toy")
        with mock.patch.object(parse_moj_hwp, "blocks", fake_blocks), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(parse_moj_hwp.main(["--raw-dir", str(raw), "--out-dir", str(out), *argv]), 0)
        self.err = err.getvalue()
        return out

    def test_every_round_uses_the_same_code(self):
        for argv, exam, title, ref in (((), "bar15", "제15회 변호사시험", "moj-603464"), (("--exam", "bar14", "--notice-ref", "moj-1"), "bar14", "제14회 변호사시험", "moj-1"), (("--exam", "bar8", "--notice-ref", "moj-2"), "bar8", "제8회 변호사시험", "moj-2")):
            with self.subTest(exam):
                out = self.parse(*argv)
                self.assertEqual({p.name for p in out.iterdir()}, {f"{exam}_{s}_{k}" for s in parse_moj_hwp.SUBJECTS for k in ("questions.jsonl", "answers.json")} | {f"{exam}_civil_parse_audit_sample.md"})
                for s, conf in parse_moj_hwp.SUBJECTS.items():
                    qs = common.load_questions(out / f"{exam}_{s}_questions.jsonl")  # 정해진 칸 밖이 있으면 멈춘다
                    self.assertEqual((len(qs), {q["exam"] for q in qs}, set(qs[0])), (conf["count"], {title}, set(common.QUESTION_KEYS)))
                    self.assertIsNone(run_ab.exam_problem(qs, pf.Exam(exam, "", "", "")))
                    self.assertTrue(run_ab.exam_problem(qs, pf.Exam("bar16", "", "", "")))
                    ans = json.loads((out / f"{exam}_{s}_answers.json").read_text(encoding="utf-8"))
                    self.assertEqual((ans["exam"], ans["notice_ref"], len(ans["answers"])), (f"{exam}-{s}", ref, conf["count"]))
                self.assertEqual(self.err, "")

    def test_missing_notice_is_said_and_bad_names_stop(self):
        out = self.parse("--exam", "bar14", "--subject", "public")
        self.assertIn("--notice-ref", self.err)
        self.assertTrue((out / "bar14_public_parse_audit_sample.md").exists())
        for bad in ("bar0", "bar100", "../bar14", "14", "bar14\n", ""):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_moj_hwp.main(["--exam", bad, "--raw-dir", str(self.tmp), "--out-dir", str(self.tmp / "no")])
        self.assertFalse((self.tmp / "no").exists())

    def test_bar14_cutoff(self):
        got = {n: (e.cutoff, e.law_as_of) for n in ("bar14", "bar15", "bar16") for e in [pf.load_exam(n)]}
        self.assertEqual(got, {"bar14": ("2025-01-01", "2025-01-14"), "bar15": ("2026-01-01", "2026-01-06"), "bar16": ("2027-01-01", "2027-01-12")})

    def test_bar14_index_stops_before_2025(self):
        """제14회 색인에는 2025년에 선고된 것이 한 건도 없다. 같은 자료로 만든 제15회 색인에는 있다."""
        import sqlite3

        import v03_fixture as fx
        from oyer_harness import indexer
        arc = fx.archive_at(self.tmp / "a.db")
        arc = arc if isinstance(arc, pathlib.Path) else self.tmp / "a.db"
        last = {}
        for name in ("bar14", "bar15"):
            e = pf.load_exam(name)
            indexer.build(arc, self.tmp / f"{name}.db", cutoff=e.cutoff, law_as_of=e.law_as_of, use_kiwi=False, workers=1, embed=fx.SPEC, log=lambda s: None)
            with contextlib.closing(sqlite3.connect(self.tmp / f"{name}.db")) as db:
                last[name] = db.execute("SELECT max(decided_on) FROM precedents").fetchone()[0]
        self.assertLess(last["bar14"], "2025-01-01")
        self.assertGreaterEqual(last["bar15"], "2025-01-01")


def rec(tag, level, payload=b""):
    return (tag | level << 10 | len(payload) << 20).to_bytes(4, "little") + payload


def hwp(*blocks) -> bytes:
    """합성 HWP5 본문 스트림. 글은 문단, 목록의 목록은 표(None 은 없는 칸)가 된다."""
    out = b""
    for b in blocks:
        if isinstance(b, str):
            out += rec(parse_moj_hwp.PARA_HEADER, 0) + rec(parse_moj_hwp.PARA_TEXT, 1, b.encode("utf-16le"))
            continue
        out += rec(parse_moj_hwp.PARA_HEADER, 0) + rec(parse_moj_hwp.CTRL_HEADER, 1, b"tbl "[::-1])
        for r, cells in enumerate(b):
            for c, v in enumerate(cells):
                if v is not None:
                    out += rec(parse_moj_hwp.LIST_HEADER, 2, bytes(8) + c.to_bytes(2, "little") + r.to_bytes(2, "little")) + rec(parse_moj_hwp.PARA_HEADER, 2) + rec(parse_moj_hwp.PARA_TEXT, 3, v.encode("utf-16le"))
    return out


MARKS, DING = "①②③④⑤", "".join(map(chr, range(0x2780, 0x2785)))
ASK = "합성 문항의 괄호에 들어갈 말로 옳은 것은?"
PLAIN = [f"{m} 선지 {i}" for i, m in enumerate(MARKS, 1)]
HEADED = [["", "(ㄱ)", "(ㄴ)", "(ㄷ)"], *([m, f"가{i}", f"나{i}", f"다{i}"] for i, m in enumerate(MARKS, 1))]


class HwpShapeTest(unittest.TestCase):
    """HWP5 의 바이트부터 읽는다. 문서는 모두 지어낸 것이다."""

    def read(self, *blocks, n=1):
        with mock.patch.object(parse_moj_hwp, "section_streams", lambda path: [hwp(*blocks)]):
            return parse_moj_hwp.split_questions(parse_moj_hwp.blocks("x"), n)

    def test_dingbat_numbers(self):
        self.assertEqual(DING, "➀➁➂➃➄")
        want = {str(i): f"선지 {i}" for i in range(1, 6)}
        split = [p.translate(str.maketrans(MARKS, DING)) for p in PLAIN]
        for name, lines in (("한 줄씩", split), ("한 줄에", [" ".join(split)]), ("섞어 적음", [*split[:2], *PLAIN[2:]])):
            with self.subTest(name):
                self.assertEqual(self.read("문 1.", ASK, *lines), [{"q_num": 1, "stem": ASK, "options": want}])
        self.assertEqual(self.read("문 1.", ASK, [[d, f"가{i}"] for i, d in enumerate(DING, 1)])[0]["options"], {str(i): f"가{i}" for i in range(1, 6)})
        self.assertEqual(self.read("문 1.", f"{DING[1]}에 관하여 옳은 것은?", *PLAIN)[0]["stem"], "②에 관하여 옳은 것은?")

    def test_dingbat_answers(self):
        """정답표의 칸도 같은 함수로 읽는다. 딩뱃과 보통 원숫자는 같은 글이 된다."""
        with mock.patch.object(parse_moj_hwp, "section_streams", lambda path: [hwp("공법", [["문번", "정답"], ["1", DING[2]]])]):
            self.assertEqual(parse_moj_hwp.blocks("x")[1]["cells"][3]["paras"], ["③"])

    def test_options_in_a_table(self):
        headed = {str(i): f"(ㄱ): 가{i}, (ㄴ): 나{i}, (ㄷ): 다{i}" for i in range(1, 6)}
        bare = {str(i): f"가{i} / 나{i} / 다{i}" for i in range(1, 6)}
        named = [["선지", *HEADED[0][1:]], *HEADED[1:]]
        for name, table, want in (("머리글", HEADED, headed), ("첫 칸에 이름", named, headed), ("첫 칸이 없음", [[None, *HEADED[0][1:]], *HEADED[1:]], headed), ("머리글 없음", HEADED[1:], bare)):
            with self.subTest(name):
                got = self.read("문 1.", ASK, table, "문 2.", ASK, *PLAIN, n=2)
                self.assertEqual((got[0]["stem"], got[0]["options"], got[1]["options"]), (ASK, want, {str(i): f"선지 {i}" for i in range(1, 6)}))
        blank = [*HEADED[1:5], ["⑤", "가5", "", "다5"]]
        self.assertEqual(self.read("문 1.", ASK, blank)[0]["options"]["5"], "가5 / 다5")

    def test_other_tables_stay_in_the_stem(self):
        box = [["ㄱ. 가는 나이다."]]
        data = [["구분", "값"], *([str(i), f"값{i}"] for i in range(1, 6))]
        got = self.read("문 1.", ASK, box, data, HEADED)[0]
        self.assertEqual(got["stem"], ASK + "\n[보기]\nㄱ. 가는 나이다.\n[/보기]\n[자료]\n구분 | 값\n" + "\n".join(f"{i} | 값{i}" for i in range(1, 6)) + "\n[/자료]")
        self.assertEqual(got["options"]["1"], "(ㄱ): 가1, (ㄴ): 나1, (ㄷ): 다1")
        for near in (HEADED[1:5], [HEADED[0], *HEADED], [HEADED[1], HEADED[3], HEADED[2], *HEADED[4:]]):  # 네 개뿐, 일곱 행, 차례가 다름
            got = self.read("문 1.", ASK, near, *PLAIN)[0]
            self.assertIn("[자료]", got["stem"])
            self.assertEqual(got["options"]["1"], "선지 1")

    def test_unreadable_option_tables_stop(self):
        merged = [*HEADED[:3], ["③", None, "나3", "다3"], *HEADED[4:]]  # 위 칸과 합쳐져 값이 없는 칸
        for table in (merged, [[m, ""] for m in MARKS]):
            with self.assertRaises(parse_moj_hwp.ParseError):
                self.read("문 1.", ASK, table)
        for head in (["", "(ㄱ)", None, "(ㄷ)"], ["", "(ㄱ)", "(ㄱ)", "(ㄷ)"], ["합성 표", None, None, None], ["", "(ㄱ)", "(ㄴ)", "(ㄷ)", "(ㄹ)"]):  # 합친 머리글, 겹친 이름, 제목 줄, 남는 칸
            with self.subTest(head), self.assertRaises(parse_moj_hwp.ParseError):
                self.read("문 1.", ASK, [head, *HEADED[1:]])
        for more in ("뒤에 붙은 글", HEADED):
            with self.assertRaises(parse_moj_hwp.ParseError):
                self.read("문 1.", ASK, HEADED, more)


class MutationTest(unittest.TestCase):
    def test_each_guard_is_load_bearing(self):
        src, never = mu.source, __import__("re").compile(r"(?!)")
        off = lambda kind: lambda: mock.patch.object(dn, "SHAPES", tuple((k, never if k == kind else p) for k, p in dn.SHAPES))  # noqa: E731
        both = ["ScrubTest.test_every_shape_is_masked_and_counted", "ScrubTest.test_nothing_slips_through_a_run"]
        mu.check(self, __name__, [
            *((f"{k} 를 가리지 않는다", off(k), both) for k, _ in dn.SHAPES),
            ("보이지 않는 글자를 남긴다", lambda: mock.patch.object(dn, "_UNSEEN_RE", never), ["ScrubTest.test_hidden_letters_and_nesting"]),
            ("행을 가리지 않는다", lambda: src(dn, "run_bundle", "scrub(slimmed, counts)", "slimmed"), ["ScrubTest.test_nothing_slips_through_a_run"]),
            ("설정을 가리지 않는다", lambda: src(dn, "run_bundle", "scrub({k: config[k] for k in CONFIG_KEYS if k in config}, counts)", "{k: config[k] for k in CONFIG_KEYS if k in config}"), ["BundleTest.test_header_and_fields"]),
            ("정한 칸 밖도 옮긴다", lambda: mock.patch.object(dn, "slim", dict), ["BundleTest.test_header_and_fields"]),
            ("보인 개인 자료를 넘긴다", lambda: mock.patch.object(dn, "shown_private", lambda r: None), ["RefusalTest.test_private_source_shown"]),
            ("고른 문항만 본다", lambda: src(dn, "refuse_private", "for r in rows:", "for r in picked:"), ["RefusalTest.test_private_source_shown"]),
            ("인용한 개인 자료를 넘긴다", lambda: mock.patch.object(dn, "claimed_private", lambda *a: None), ["RefusalTest.test_private_source_cited"]),
            ("보인 원문의 칸이 없어도 받는다", lambda: src(dn, "load_run", "if not isinstance(shown, list) and", "if False and"), ["BundleTest.test_bad_input"]),
            ("정답·봉인 경로를 연다", lambda: mock.patch.object(dn, "allowed_path", lambda p: p.resolve()), ["RefusalTest.test_answer_and_sealed_paths"]),
            ("이름만 보고 안의 정답을 보지 않는다", lambda: mock.patch.object(dn, "GOLD_KEYS", set()), ["RefusalTest.test_answer_and_sealed_paths"]),
            ("터미널이 아니어도 묻고 보낸다", lambda: src(dn, "consent", "not stdin.isatty()", "False"), ["SendTest.test_no_terminal_no_yes_no_send"]),
            ("묻지 않고 보낸다", lambda: mock.patch.object(dn, "consent", lambda *a: True), ["SendTest.test_no_terminal_no_yes_no_send", "SendTest.test_only_y_sends"]),
            ("y 가 아니어도 보낸다", lambda: src(dn, "consent", '.lower() == "y"', '.lower() != "n"'), ["SendTest.test_only_y_sends"]),
            ("시키지 않아도 보낸다", lambda: src(dn, "cmd", "if not (a.submit_gh or a.open):", "if False:", "if not consent(", "if False and not consent("), ["BundleTest.test_default_only_previews"]),
            ("있는 파일을 덮어쓴다", lambda: src(dn, "check_args", "or a.pack.exists()", ""), ["BundleTest.test_pack_is_a_new_anonymous_file"]),
            ("주소의 길이를 재지 않는다", lambda: mock.patch.object(dn, "URL_LIMIT", 10**9), ["SendTest.test_issue_url"]),
            ("딩뱃 원숫자를 그대로 둔다", lambda: mock.patch.object(parse_moj_hwp, "DINGBATS", {}), ["HwpShapeTest.test_dingbat_numbers", "HwpShapeTest.test_dingbat_answers"]),
            ("선지 표를 자료로 본다", lambda: mock.patch.object(parse_moj_hwp, "table_options", lambda t: None), ["HwpShapeTest.test_options_in_a_table"]),
            ("합친 칸을 말없이 넘긴다", lambda: src(parse_moj_hwp, "table_options", "if any(x != cols[0] or", "if False and any(x != cols[0] or"), ["HwpShapeTest.test_unreadable_option_tables_stop"]),
            ("머리글의 칸을 보지 않는다", lambda: src(parse_moj_hwp, "table_options", "[c for c, _ in grid[0]] not in (cols[0], cols[0][1:]) or", ""), ["HwpShapeTest.test_unreadable_option_tables_stop"]),
            ("겹친 머리글을 넘긴다", lambda: src(parse_moj_hwp, "table_options", " or len(set(names)) != len(names)", ""), ["HwpShapeTest.test_unreadable_option_tables_stop"]),
            ("문항 파일도 결과로 받는다", lambda: src(dn, "load_run", 'r.get("arm") not in ("A", "B") or "status" not in r', "False"), ["BundleTest.test_bad_input"]),
            ("status 를 보지 않는다", lambda: src(dn, "load_run", ' or "status" not in r', ""), ["BundleTest.test_bad_input"]),
            ("미리보기를 밀어내지 않고 묻는다", lambda: src(dn, "consent", "sys.stdout.flush()", "pass"), ["SendTest.test_the_preview_is_out_before_the_question"]),
            ("잘린 한 행을 알리지 않는다", lambda: src(dn, "cmd", " or dump(rows[0]) not in body", ""), ["SendTest.test_a_cut_row_is_said"]),
            ("차례가 다른 표도 선지로 본다", lambda: src(parse_moj_hwp, "table_options", "[r[0] for r in grid[-5:]] != [(0, m) for m in CIRCLED]", "{r[0] for r in grid[-5:]} != {(0, m) for m in CIRCLED}"), ["HwpShapeTest.test_other_tables_stay_in_the_stem"]),
            ("문항에 제15회라고 적는다", lambda: mock.patch.object(parse_moj_hwp, "exam_title", lambda e: "제15회 변호사시험"), ["ExamTest.test_every_round_uses_the_same_code", "ExamTest.test_missing_notice_is_said_and_bad_names_stop"]),
        ])


if __name__ == "__main__":
    unittest.main()
