"""공개 전 게이트와 oyer 명령의 시험. 파일 서버와 법령정보센터는 127.0.0.1 의 가짜이고, 판결·법령은 지어낸 것이다.

공개 직전에는 저장소 밖의 낱말 파일과 함께 돌린다:
  OYER_RELEASE_GATE=1 OYER_PRIVATE_WORDS=<한 줄에 하나씩 적은 파일> python -I -B -m unittest discover -s tests
"""

import contextlib
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import tomllib
import unicodedata
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO / "src"), str(HERE)]

import mock_law as ml  # noqa: E402
import v03_fixture as fx  # noqa: E402
import v03_mutate as mu  # noqa: E402

try:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from test_v03_search import HashEncoder
except ImportError:
    np = pa = pq = None
    HashEncoder = object

from oyer_harness import __version__, archive, cli, collect, indexer, lawapi, search, vectors  # noqa: E402
from oyer_harness.common import sha256_file  # noqa: E402

need_index = unittest.skipUnless(pa, "pyarrow·numpy 가 없다(선택 의존성 index)")

# ---------- 게이트 ----------

WORDS_ENV, GATE_ENV = "OYER_PRIVATE_WORDS", "OYER_RELEASE_GATE"
# 일반 꼴만 적는다. 이 파일도 검사를 받으므로 꼴은 그 자신과 맞지 않게 끊어 적는다
SHAPES = {
    "개인 경로": r"/(?:Users|Volumes|home)/[^\s\"'<>()|,]",
    "메일 주소": r"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
    "API 키": r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|AKIA[0-9A-Z]{16}|AIza[\w-]{30,}|xox[abprs]-[\w-]{10,})",
    "개인키": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "법령정보센터 인증값": r"\bOC=[A-Za-z0-9]",
    "날짜로 만든 식별 번호": r"\b[A-Z]{1,4}-20\d{6}-\d{4}\b|\b20\d{6}-\d{4,6}-[0-9a-f]{6,12}\b",
}


def tracked(repo: pathlib.Path) -> list[pathlib.Path]:
    """git 이 아는 파일과 곧 넣을 파일(무시한 것은 뺀다). git 이 없으면 폴더 전체."""
    r = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"], capture_output=True)
    if r.returncode == 0:
        return [repo / x for x in r.stdout.decode().split("\0") if x and (repo / x).is_file()]
    return [p for p in repo.rglob("*") if p.is_file() and not {".git", ".venv", ".claude", "__pycache__"} & set(p.relative_to(repo).parts)]


def private_words(env) -> list[str]:
    """저장소 밖의 낱말 파일. 공개 게이트인데 파일이 없거나 비었거나 저장소 안에 있으면 실패다."""
    name = env.get(WORDS_ENV)
    if not name:
        if env.get(GATE_ENV) == "1":
            raise AssertionError(f"공개 게이트에는 {WORDS_ENV} 가 있어야 한다")
        return []
    path = pathlib.Path(name).resolve()
    if path.is_relative_to(REPO):
        raise AssertionError("금지 낱말 파일을 저장소 안에 두지 않는다")
    words = [w.strip() for w in path.read_text(encoding="utf-8").splitlines() if w.strip()]
    if not words:
        raise AssertionError("금지 낱말 파일이 비었다")
    return words


def private_hits(files, words, base: pathlib.Path) -> list[str]:
    """[파일: 무엇]. 금지 낱말은 결과에도 적지 않고 몇째 낱말인지만 알린다."""
    fold = lambda s: unicodedata.normalize("NFC", s).casefold()  # noqa: E731
    out = []
    for p in files:
        name = p.relative_to(base).as_posix()
        text = unicodedata.normalize("NFC", name + "\n" + p.read_bytes().decode("utf-8", "replace"))
        out += [f"{name}: {k}" for k, pat in SHAPES.items() if re.search(pat, text)]
        low = fold(text)
        out += [f"{name}: 금지 낱말 {i}번째" for i, w in enumerate(words, 1) if fold(w) in low]
    return out


class PublicTextTest(unittest.TestCase):
    def test_no_private_strings(self):
        files = tracked(REPO)
        self.assertGreaterEqual(len(files), 40)
        self.assertEqual(private_hits(files, private_words(os.environ), REPO), [])

    def test_shapes_catch_what_they_name(self):
        """꼴마다 하나씩 심으면 잡고, 비슷하지만 괜찮은 것은 지나간다. 금지 낱말은 대소문자·자모 분리와 파일 이름까지 본다."""
        bad = {"개인 경로": "/" + "Users/someone/x", "메일 주소": "someone" + "@" + "example.com", "API 키": "sk" + "-" + "a1" * 12, "개인키": "-----BEGIN " + "RSA PRIVATE KEY-----",
               "법령정보센터 인증값": "OC" + "=someone", "날짜로 만든 식별 번호": "AB-" + "20260101-0101-abcd"}
        self.assertEqual(set(bad), set(SHAPES))
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            for i, (kind, text) in enumerate(bad.items()):
                p = d / f"{i}.txt"
                p.write_text(f"앞 {text} 뒤", encoding="utf-8")
                self.assertEqual(private_hits([p], [], d), [f"{i}.txt: {kind}"])
            fine = d / "fine.md"
            fine.write_text("1+dept" + "@" + "users.noreply.github.com LAW_GO_KR_OC=<인증값> OC=*** pip install x@y sk-learn 2026-12-23 " + unicodedata.normalize("NFD", "가상회사"), encoding="utf-8")
            self.assertEqual(private_hits([fine], ["다른낱말"], d), [])
            self.assertEqual(private_hits([fine], ["다른낱말", "가상회사", "SK-Learn"], d), ["fine.md: 금지 낱말 2번째", "fine.md: 금지 낱말 3번째"])
            self.assertEqual(private_hits([fine], ["FINE.md"], d), ["fine.md: 금지 낱말 1번째"])

    def test_release_gate_needs_the_word_file(self):
        self.assertEqual(private_words({}), [])
        with self.assertRaisesRegex(AssertionError, WORDS_ENV):
            private_words({GATE_ENV: "1"})
        p = REPO.parent / "mock-words.txt"
        with mock.patch.object(pathlib.Path, "read_text", return_value="하나\n\n 둘 \n"):
            self.assertEqual(private_words({GATE_ENV: "1", WORDS_ENV: str(p)}), ["하나", "둘"])
        with mock.patch.object(pathlib.Path, "read_text", return_value="\n"):
            self.assertRaises(AssertionError, private_words, {WORDS_ENV: str(p)})
        self.assertRaises(AssertionError, private_words, {WORDS_ENV: str(REPO / "README.md")})
        self.assertRaises(OSError, private_words, {GATE_ENV: "1", WORDS_ENV: "/nonexistent/words"})

    def test_the_gate_fails_as_a_whole(self):
        """환경 변수만 바꿔 실제 시험을 돌린다."""
        clean = {k: v for k, v in os.environ.items() if k not in (WORDS_ENV, GATE_ENV)}
        # Keep the external word list virtual even when TMPDIR is inside the checkout.
        p = REPO.parent / "mock-words.txt"
        for env, words, ok in (({}, None, True), ({GATE_ENV: "1"}, None, False),
                               ({GATE_ENV: "1", WORDS_ENV: str(p)}, "이 저장소에 없는 낱말 " + "하나", True),
                               ({WORDS_ENV: str(p)}, "Wil" + "son", False)):
            with mock.patch.dict(os.environ, {**clean, **env}, clear=True), mock.patch.object(
                    pathlib.Path, "read_text", return_value=words):
                self.assertEqual(mu.run(__name__, "PublicTextTest.test_no_private_strings").wasSuccessful(), ok, env)


QUOTES = {
    "README.md": "> **법전과 판례에 월세를 금한다.**<br>\n> 법은 읽을 수 있을 때 비로소 법이다. [선언문 전문 →](MANIFESTO.md)\n",
    "README.en.md": "> **Rent on Public Law Is Prohibited.**<br>\n> Law is law only when it can be read. [Read the manifesto →](MANIFESTO.en.md)\n",
}


class DocsTest(unittest.TestCase):
    def setUp(self):
        self.doc = {n: (REPO / n).read_text(encoding="utf-8") for n in ("README.md", "README.en.md", "AGENTS.md", "NOTICE")}

    def test_the_name_is_not_explained(self):
        for name, text in {**self.doc, "pyproject.toml": (REPO / "pyproject.toml").read_text(encoding="utf-8")}.items():
            for w in ("어원", "작명", "유래", "이름의 뜻", "이름은", "etymology", "named after"):
                self.assertNotIn(w, text, name)

    def test_layout_and_manifesto_bytes(self):
        for name, manifesto, size, digest, switch, title, last, quote, mention, start, below, design in (
            ("README.en.md", "MANIFESTO.en.md", 3074,
             "cf46f15fc97d9cdc89ba10f1b714abffc47008411f0eec7f46200e696c601fb7",
             "[한국어](README.md)", "# Rent on Public Law Is Prohibited.",
             "**Law is law only when it can be read. As of today, the toll on statutes and precedent is abolished.**",
             QUOTES["README.en.md"], "The [Manifesto](MANIFESTO.en.md) expresses",
             "## Your first five minutes", "## Reading the screen", "docs/ARCHITECTURE.en.md"),
            ("README.md", "MANIFESTO.md", 3442,
             "dc47c26a7f89d967e041b9d37b86c08883cf5e1b8afd54f155053a682b19bf04",
             "[English](README.en.md)", "# 법전과 판례에 월세를 금한다.",
             "**법은 읽을 수 있을 때 비로소 법이다. 오늘부로 법전과 판례의 통행세를 폐지한다.**",
             QUOTES["README.md"], "[선언문](MANIFESTO.md)은", "## 처음 5분", "## 화면 읽는 법", "docs/ARCHITECTURE.md"),
        ):
            raw = (REPO / manifesto).read_bytes()
            self.assertEqual((len(raw), hashlib.sha256(raw).hexdigest()), (size, digest))
            self.assertTrue(raw.startswith(title.encode() + b"\n") and raw.endswith(last.encode() + b"\n"))
            text = self.doc[name]
            lines = text.splitlines()
            # 언어 전환, 제목, 한 문장 소개, oyer-lex 안내 한 줄, 두 줄 인용, 세 단계의 차례다
            self.assertEqual(lines[:4], [switch, "", "# oyer-harness", ""])
            self.assertEqual((lines[5], lines[7]), ("", ""))
            self.assertIn("(https://github.com/midopa-dept/oyer-lex)", lines[6])
            self.assertEqual(lines[8:12], [*quote.splitlines(), "", start])
            self.assertEqual(text.count(quote), 1)
            self.assertIn(mention, text)
            self.assertNotIn(title, lines)
            self.assertNotIn("---", lines)
            self.assertNotIn("](#", text)
            self.assertEqual(lines.count(start), 1)
            self.assertEqual(lines.count(below), 1)
            first, body = text.split(f"\n{below}\n")
            # 처음 온 사람이 보는 곳에는 전문 용어도 점수도 두지 않는다
            self.assertEqual(re.findall(r"^\d+\. ", first, re.M), ["1. ", "2. ", "3. "])
            for term in ("35B", "GGUF", "MCP", "하네스", "KURE", "SQLite", "FTS5", "Modal", "v0.", "/150", "/60", "```", "!["):
                self.assertNotIn(term, first)
            self.assertNotIn("harness", first.replace("oyer-harness", "").lower())
            for term in ("Gatekeeper", "SmartScreen", "start-mac.command", "start-windows.bat", "legal_search_20270101-c.db",
                         "1.5 GB", "Enter", "Download ZIP", "LM Studio", "로컬 연결됨", "검색 시작", "원문 확인", "모델 대기 중",
                         "http://127.0.0.1:8797/", f"({design})",
                         # 처음 고를 모델, 문맥 길이, 메모리 확인, 예시 질문, 파일 목록, 끄는 법까지 첫 화면에서 끝난다
                         "`Qwen3.5-4B`", "Discover", "My Models", "Context Length", "16384", "16 GB", "Start server",
                         "Add python.exe to PATH", "`무권대리와 표현대리는 어떻게 다른가요?`", "oyer-lex-db/tree/main/v1.1.0", "`data`", "Ctrl+C"):
                self.assertIn(term, first)
            for term in ("$0 oyer-mcp", "pip install",
                         "legal_search_20270101-c.db", "oyer_harness.mcp_server", "--deadline",
                         "OYER_WEB_DEADLINE", "300", "3600", "run_ab", "score_ab", "CJK guard",
                         "OYER_NO_AUTO_DOWNLOAD=1", "--no-download", "oyer download-db", "--verify"):
                self.assertIn(term, body)
            self.assertNotIn("[pending " + "final run]", text)
            self.assertRegex(text, r"\bv1\.0\.1\b")
            # 예전 단추 이름('상담')이 찍힌 그림을 다시 싣지 않는다
            self.assertNotIn("상담", text)
            self.assertNotIn("screenshot", text)
        self.assertFalse((REPO / "docs/screenshot-web.png").exists())

    def test_release_numbers_in_both_languages(self):
        paired = [
            ("Q8_0", "Q8_0", "49.8 GB", "5/60 (8.3%)", "56/60 (93.3%)", "+85.0%p", "51/0", "8.88e-16"),
            ("Q6_K", "UD-Q6_K", "40.7 GB", "10/60 (16.7%)", "56/60 (93.3%)", "+76.7%p", "46/0", "2.84e-14"),
            ("Q4_K_M", "UD-Q4_K_M", "35.2 GB", "8/60 (13.3%)", "55/60 (91.7%)", "+78.3%p", "47/0", "1.42e-14"),
        ]
        completed = [
            ("Q8_0", "47/60", "5/13 (38.5%)", "52 / 56", "0.34"),
            ("Q6_K", "45/60", "10/15 (66.7%)", "55 / 56", "1.00"),
            ("Q4_K_M", "42/60", "8/18 (44.4%)", "50 / 55", "0.27"),
        ]
        for name, missing in (("README.md", "미실행"), ("README.en.md", "Not run")):
            with self.subTest(name=name):
                text = self.doc[name]
                step = next(line for line in text.splitlines() if "legal_search_" in line and "60,616" in line)
                for term in ("60,616", "5,533", "203,926", "2027-01-12", "OpenRAIL"):
                    self.assertIn(term, step)
                self.assertRegex(step, r"0 OpenRAIL|OpenRAIL 자료는 0건")
                modal, kaggle = text.split("### Modal", 1)[1].split("### Kaggle 4B Legal Engram")
                rows = [tuple(cell.strip() for cell in line.strip("|").split("|"))
                        for line in modal.splitlines() if line.startswith("| Q")]
                unpaired = ("Q3_K_M", "UD-Q3_K_XL", "30.9 GB", missing, "54/60 (90.0%)", "–", "–", "–")
                self.assertEqual(rows, [*paired, unpaired, *completed])
                for term in ("bar5-60", "llama.cpp", "v1.2.0", "IQ4_NL", "8,192", "0/180", "McNemar"):
                    self.assertIn(term, modal)
                self.assertNotIn("| Kaggle", text)
                for term in ("75/103", "4,096", "18/28 (64.3%)", "18/103 (17.5%)", "| 77/120 | 77/120 | 75/120 |",
                             "| 15/40 | 15/40 | 15/40 |", "-1.67", "p = 0.5"):
                    self.assertIn(term, kaggle.split("\n## ")[0])

    def test_readme_is_honest(self):
        t = self.doc["README.md"]
        for w in (f"v{__version__}", "개발 세트", "AGPL-3.0-or-later", "oyer init", "oyer doctor",
                  "oyer index", "oyer export-vectors", "oyer donate", "oyer ask", "--local-only",
                  "법률 자문이 아닙니다", cli.NO_LAW, "제16회", "## 처음 5분", "## 관련 저장소", "## 참고 및 한계"):
            self.assertIn(w, t)
        section = t.split("## 벤치마크\n")[1].split("\n## ")[0]
        for term in ("73/150", "94/150", "140/150", "129/150", "128/150", "137/150", "612개 중 611개", "미공개 어댑터",
                     "이 측정만 블라인드", "12-29에 같은 문항으로 다시 쟀으므로 블라인드가 아닙니다", "사전학습에서 보았을 수 있습니다",
                     "KURE-v1", "nlpai-lab", "FTS5", "웹 화면으로 시험 점수를 재지는 않았습니다"):
            self.assertIn(term, section)
        # 내려받을 수 있는 모델의 점수가 미공개 어댑터의 점수보다 먼저 나온다
        self.assertLess(section.index("129문항"), section.index("128/150"))
        self.assertNotRegex(t.split("## 벤치마크\n")[0], r"v0\.[34]")
        # 선언문에서 그대로 옮긴 두 줄만 평서체이고 나머지는 합니다체다
        self.assertEqual(t.count(QUOTES["README.md"]), 1)
        self.assertNotRegex(t.replace(QUOTES["README.md"], ""), r"(?<![니습])다\.(?:\s|$)")

    def test_notice_names_every_source_and_dependency(self):
        t = self.doc["NOTICE"]
        deps = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        names = [re.split(r"[<>=\[ ]", d)[0] for d in (*deps["dependencies"], *deps["optional-dependencies"]["index"], *deps["optional-dependencies"]["dense"])]
        for w in (*names, "국가법령정보센터", "대법원", "헌법재판소", "법무부", indexer.EMBED["model"], *(archive.SOURCES[c][0] for c, *_ in archive.HF_SETS), "CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/", "mosshoon/korean-constitutional-decisions, CC BY 4.0", "26,151", "6,017", "바꾼 점", "openrail", *archive.HF_REVISIONS.values(), "oyer-lex-db"):
            self.assertIn(w, t)
        # 끝나지 않은 검토를 공개 고지와 사용자의 DB 에 적지 않는다
        for text in (t, *(note for _, note in archive.SOURCES.values())):
            for w in ("법률 검토", "확인 필요", "검토 필요"):
                self.assertNotIn(w, text)

    def test_recovery_covers_the_messages(self):
        """실행 창에 나오는 안내마다 할 일이 두 README 에 있고, 안내 글은 실제 코드와 같다."""
        from oyer_harness import download
        code = pathlib.Path(download.__file__).read_text(encoding="utf-8") + "".join(p.read_text(encoding="utf-8") for p in (REPO / "launch").glob("*.txt"))
        for start, name in (("## 실행 창의 안내", "README.md"), ("## Launcher messages", "README.en.md")):
            table = self.doc[name].split(f"\n{start}\n")[1].split("\n## ")[0]
            for said in ("배포한 파일과 다릅니다", "받은 파일의 SHA-256 이 다릅니다", "배포한 색인이 아니어서 자동으로 쓰지 않습니다", "링크입니다", "보통 파일이 아닙니다",
                         "내장 디스크로 옮기고", "인터넷 주소가 아닌 곳을 가리켜 멈췄습니다", "프록시를 쓰지 않습니다", "SQLite 전문 검색(FTS5)을 지원하는", "다른 프로그램이 이 포트를 사용 중입니다"):
                self.assertIn(said, table, name)
                self.assertIn(said, code)
            for term in ("**B**", "**GGUF**", "**VRAM**", "1234", "10/40", "31/40", "24/40"):
                self.assertIn(term, self.doc[name])
            self.assertLess(self.doc[name].index("**GGUF**"), self.doc[name].index(start))
        for p in (REPO / "launch").glob("*.txt"):
            self.assertRegex(p.read_text(encoding="utf-8"), r"\n[A-Z][A-Za-z0-9 ,.()_]+\.\n$")  # 영어 한 줄

    def test_scores_are_not_overstated(self):
        """검색을 쓴 점수와 쓰지 않은 점수를 가르고, 동시 검색과 배포하지 않은 것을 있는 그대로 적는다."""
        docs = {**self.doc, **{n: (REPO / "docs" / n).read_text(encoding="utf-8") for n in ("ARCHITECTURE.md", "ARCHITECTURE.en.md")}}
        for name, wrong, right in (
            ("README.md", ("점수는 모두 선택형", "시험 점수는 모두"), ("선택형 시험과 O/X 문항", "모델 단독 점수와 아래 Kaggle 시험은 검색을 쓰지 않았습니다")),
            ("README.en.md", ("All scores below", "Every exam score"), ("O/X questions", "The model-alone scores and the Kaggle test below used no search")),
            ("ARCHITECTURE.md", ("시험 점수는 모두", "요청 하나만", "모델 파일은 내려받을 수 있지만"), ("4.1과 4.3의 하네스 점수", "HTTP 429", "기본 모델의 가중치", "v2 어댑터")),
            ("ARCHITECTURE.en.md", ("Every exam score", "one request at a time", "The model files can be downloaded"), ("harness scores in 4.1 and 4.3", "HTTP 429", "Base model weights", "v2 adapter")),
        ):
            for w in wrong:
                self.assertNotIn(w, docs[name], name)
            for w in right:
                self.assertIn(w, docs[name], name)

    def test_weak_comparisons_are_disclosed(self):
        """제5회의 불리한 단독 조건, 되풀이한 개발 실행, 재현할 수 없는 것을 네 문서가 모두 밝힌다."""
        docs = {**self.doc, **{n: (REPO / "docs" / n).read_text(encoding="utf-8") for n in ("ARCHITECTURE.md", "ARCHITECTURE.en.md")}}
        for name, terms in {
            "README.md": ("57, 57, 57, 53, 48, 55, 56", "개발용", "이 재요청이 없었습니다", "제16회 변호사시험에서 잴 계획", "원문을 주지 않고", "그대로 재현할 수 없습니다", "유료 이용을 금지하지 않습니다", "단독(검색 없음) 10/40", "단독(검색 없음) 8/60", "24/60(이 실행은 양자화 기록 없음)", "하네스 점수에만 KURE-v1 검색"),
            "README.en.md": ("57, 57, 57, 53, 48, 55 and 56", "development slice", "had no such retry", "For Bar 16, we plan", "closed-book recall", "not enough to reproduce", "does not prohibit paid use", "10/40 alone (no search)", "8/60 alone (no search)", "quantization not recorded for this run", "Only the harness scores used KURE-v1 search"),
            "ARCHITECTURE.md": ("개발·비교용", "단독 실행에는 이 단계가 없었다", "제16회에서 잴 계획", "원문을 주지 않고", "그대로 재현할 수 없다", "| 48/60 |", "| 53/60 |", "모델 단독(검색 없음)", "모델 단독 칸은 검색을 쓰지 않았다", "양자화 이름이 없다"),
            "ARCHITECTURE.en.md": ("development and ablation slice", "had no such step", "planned for the 16th exam", "closed-book recall", "not enough to reproduce", "| 48/60 |", "| 53/60 |", "Model alone (no retrieval)", "The model-alone cells used none", "does not name the quantization"),
        }.items():
            for term in (*terms, "p = 0.27–1.00", "24/60", "2,280/2,280", "--exam bar5", "11,068", "10,685"):
                self.assertIn(term, docs[name], name)
            for term in ("untouched", "손대지 않은", "preregistered", "사전 등록", "legal reasoning |", "법률 추론 평가"):
                self.assertNotIn(term, docs[name], name)

    def test_only_the_listed_exams_run(self):
        """문서가 적은 회차만 평가 명령이 받는다. bar5 는 없는 회차라고 알리고 끝난다."""
        from oyer_harness import run_ab
        exams = json.loads((REPO / "src/oyer_harness/profiles/exams.json").read_text(encoding="utf-8"))["exams"]
        self.assertEqual(sorted(exams), ["bar14", "bar15", "bar16"])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
            code = run_ab.main(["--exam", "bar5", "--questions", str(pathlib.Path(tmp) / "q.jsonl"), "--out-dir", str(pathlib.Path(tmp) / "o")])
        self.assertEqual(code, 2)
        self.assertIn("모르는 회차: bar5", out.getvalue())

    def test_architecture(self):
        """두 언어의 구조가 같고, 상대 링크가 모두 열리고, 두 번째 Engram 시험을 부풀리지 않는다."""
        docs = {n: (REPO / "docs" / n).read_text(encoding="utf-8") for n in ("ARCHITECTURE.md", "ARCHITECTURE.en.md")}
        shape = lambda t: ([len(x) for x in re.findall(r"^(#+) ", t, re.M)], len(re.findall(r"^\|", re.sub(r"(?s)```.*?```", "", t), re.M)), t.count("```"))  # noqa: E731
        self.assertEqual(*map(shape, docs.values()))
        for name, text in docs.items():
            for link in re.findall(r"\]\((?!https?:)([^)#]+)", text):
                self.assertTrue((REPO / "docs" / link).is_file(), (name, link))
            for term in ("129/150", "128/150", "KURE-v1", "`adaptive`", "v1.0.1", "77/120 (64.17%)", "75/120 (62.50%)", "15/40 (37.50%)",
                         "480", "0.025", "HOLD", "Qwen3.5-4B"):
                self.assertIn(term, text, name)
        for name in ("README.md", "README.en.md"):
            for link in re.findall(r"\]\((?!https?:)([^)#]+)", self.doc[name]):
                self.assertTrue((REPO / link).is_file(), (name, link))

    def test_agents_keeps_the_rules(self):
        t = self.doc["AGENTS.md"]
        for w in ("선고일 < cutoff", "profiles/exams.json", "score_ab.py", "check_path", "QUESTION_KEYS", "OYER_DATA_ROOT", "download.py", "OYER_NO_AUTO_DOWNLOAD", "SourcePlugin", "OYER_PRIVATE_WORDS"):
            self.assertIn(w, t)

    def test_package(self):
        d = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual((d["project"]["version"], __version__, d["project"]["scripts"]), ("1.1.0", "1.1.0", {"oyer": "oyer_harness.cli:main"}))
        data = {p for g in d["tool"]["setuptools"]["package-data"]["oyer_harness"] for p in (REPO / "src" / "oyer_harness").glob(g)}
        pkg = REPO / "src" / "oyer_harness"
        assets = {pkg / "web" / f for f in ("index.html", "app.js", "style.css")}
        self.assertEqual(data, set(pkg.rglob("*.json")) | assets)


# ---------- 가짜 서버로 oyer init 끝까지 ----------

NO_KEY = {lawapi.OC_ENV: "", "OYER_DATA_ROOT": ""}
LAWS = [ml.law("민법", "001", (11, "2013-07-01", "현행", "일부개정", {"제454조": "보리밭 사용권의 양도는 밭 주인의 동의가 있어야 한다.", "제455조": "물레방아의 공동 사용자는 균등하게 수로를 정비한다."})),
        ml.law("형법", "002", (21, "2020-01-01", "현행", "일부개정", {"제1조": "허수아비를 해친 자는 벌한다."}))]


class KureHash(HashEncoder):
    """색인이 적는 모델 이름과 커밋을 가진 해시 부호기."""

    name, revision = indexer.EMBED["model"], indexer.EMBED["revision"]


def parquet_bytes(rows) -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buf)
    return buf.getvalue()


def hf_rows() -> dict[str, list[dict]]:
    """합성 판결을 공개 파케이의 칸으로."""
    why = lambda r: r["body"].split("【전문】\n\n", 1)[1]  # noqa: E731
    sc = [{"판례정보일련번호": 1000 + i, "사건명": "모의", "사건번호": r["case_no"], "선고일자": int(r["decision_date"].replace("-", "")), "법원명": fx.SC, "판결유형": r["decision_type"], "판시사항": r["issues"],
           "판결요지": r["holdings"], "참조조문": r["referenced_articles"], "참조판례": r["referenced_cases"], "전문": why(r)} for i, r in enumerate(fx.DECISIONS) if r["court"] == fx.SC]
    cc = [{"헌재결정례ID": str(5000 + i), "헌재결정례본문": f"헌재결정례일련번호: {5000 + i}\n종국일자: {r['decision_date'].replace('-', '')}\n사건번호: {r['case_no']}\n사건명: 모의\n재판부구분: {r['panel']}\n"
           f"판시사항: {r['issues'] or ''}\n결정요지: {r['holdings'] or ''}\n전문: {why(r)}\n참조조문: {r['referenced_articles'] or ''}\n심판대상조문: {r['target_articles'] or ''}"}
          for i, r in enumerate(fx.DECISIONS) if r["court"] == fx.CC]
    return {"hf/prec": sc, "hf/detc": cc}


@need_index
class CliCase(unittest.TestCase):
    """파케이 여섯과 가짜 법령정보센터를 내는 서버 하나."""

    @classmethod
    def setUpClass(cls):
        rows = hf_rows()
        cls.parquet = {f"/hf/prec/p{i}.parquet": parquet_bytes(rows["hf/prec"][i::5]) for i in range(5)} | {"/hf/detc/d0.parquet": parquet_bytes(rows["hf/detc"])}

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = pathlib.Path(t.name)
        self.root = self.tmp / "data"
        p = mock.patch.dict(os.environ, NO_KEY)
        p.start()
        self.addCleanup(p.stop)
        self.files = dict(self.parquet)
        self.law = ml.MockLaw(prec=[ml.sc(9001, "2025-11-11"), ml.sc(9002, "2026-01-01")], detc=[ml.cc(9101, "2025-12-18"), ml.cc(9102, "2026-01-29")], laws=LAWS, ignore_days=True)
        cm = ml.serve(self.files, self.law)
        self.base, self.seen = cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)
        self.manifest = self.tmp / "manifest.json"
        self.write_manifest()

    def write_manifest(self, vectors_=None):
        sha = lambda b: indexer.hashlib.sha256(b).hexdigest()  # noqa: E731
        sets = [{"code": code, "folder": f"{code.split('/')[1]}/data", "at": "2026-10-11T00:00:00+09:00", "url": f"{self.base}/{code}",
                 "files": {k.rsplit("/", 1)[1]: sha(b) for k, b in self.parquet.items() if k.startswith(f"/{code}/")}} for code in ("hf/prec", "hf/detc")]
        self.manifest.write_text(json.dumps({"parquet": sets, "vectors": vectors_}), encoding="utf-8")

    def go(self, *argv, root=None, key=False):
        """(종료 코드, 결과 JSON 이나 글). key 면 가짜 법령정보센터를 끼운다."""
        client = collect.XmlClient(ml.OC, opener=ml.through(self.base, lawapi.BASE), sleep=lambda s: None) if key else None
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err, mock.patch.object(cli, "BACKOFF", (0, 0)):
            code = cli.main([argv[0], "--data-root", str(root or self.root), *argv[1:]], client=client)
        self.err = err.getvalue()
        for s in (ml.OC, str(self.tmp)):
            self.assertNotIn(s, out.getvalue() + self.err)  # 인증값도 경로도 찍지 않는다
        try:
            return code, json.loads(out.getvalue())
        except ValueError:
            return code, out.getvalue()

    def init(self, *more, sources=("--include-openrail",), **kw):
        """합성 판결은 두 출처에 나뉘어 있어 기본으로 둘 다 받는다. 기본 동작(hf/prec 빼기)은 test_guided 가 본다."""
        return self.go("init", "--json", *sources, "--no-kiwi", "--workers", "1", "--manifest", str(self.manifest), *more, **kw)

    def doctor(self, *more, **kw):
        code, out = self.go("doctor", "--json", "--manifest", str(self.manifest), *more, **kw)
        return code, {c["name"]: c for c in out["checks"]}

    def states(self, out):
        return [s["state"] for s in out["steps"].values()]

    def places(self, root=None):
        return cli.Places(root or self.root)

    def index(self, root=None):
        return self.places(root).index(cli.load_exam("bar15"))

    def q(self, path, sql, *a):
        with contextlib.closing(sqlite3.connect(path)) as db:
            return db.execute(sql, a).fetchall()

    def pack(self):
        """첫 기기에서 벡터를 만들고 내보낸 꾸러미. (폴더, 저장소)"""
        if not self.index().exists():
            self.init()
        vectors.build_vectors(self.index(), self.places().vectors, KureHash(), log=lambda s: None)
        code, out = self.go("export-vectors", "--json", "--out", str(self.tmp / "out"))
        self.assertEqual(code, 0, self.err)
        self.exported = out
        return self.tmp / "out" / out["dir"], self.places().vectors / out["dir"]

    def publish(self, folder: pathlib.Path) -> str:
        self.files.update({f"/pack/{p.name}": p.read_bytes() for p in folder.iterdir()})
        return f"{self.base}/pack"


class InitTest(CliCase):
    def test_five_steps_and_resume(self):
        """열쇠 없이 끝까지 → 조문이 없다고 알림 → 열쇠를 넣고 이어서 → 조문이 생기고 색인만 다시 → 또 이어서 하면 아무것도 하지 않는다."""
        code, out = self.init()
        self.assertEqual((code, self.states(out)), (0, ["done", "done", "skipped", "done", "skipped"]), self.err)
        self.assertIn(cli.NO_LAW, " ".join(out["notices"]))
        self.assertIn("어휘 검색만", " ".join(out["notices"]))
        self.assertEqual((out["steps"]["1_parquet"]["downloaded"], len(self.seen)), (6, 6))
        self.assertEqual(sorted(p.name for p in self.places().hf.rglob("*") if p.is_file()), ["d0.parquet", *(f"p{i}.parquet" for i in range(5))])
        self.assertGreater(self.q(self.index(), "SELECT count(*) FROM precedents")[0][0], 50)
        self.assertEqual(self.q(self.index(), "SELECT count(*) FROM precedents WHERE decided_on>='2026-01-01'"), [(0,)])
        self.assertEqual(self.init()[0], 2)  # --resume 없이는 앞의 결과에 손대지 않는다
        self.assertIn("--resume", self.err)
        code, out = self.init("--resume", key=True)
        self.assertEqual((code, self.states(out)), (0, ["skipped", "skipped", "done", "done", "skipped"]), self.err)
        self.assertNotIn(cli.NO_LAW, " ".join(out["notices"]))
        self.assertEqual(self.q(self.index(), "SELECT statute_key FROM statutes ORDER BY id"), [("민법 제454조",), ("민법 제455조",), ("형법 제1조",)])
        # 최근 판례는 상한 앞의 것만 들어왔다
        self.assertEqual(self.q(self.places().archive, "SELECT case_no FROM decisions WHERE parser_version LIKE '%/api_response' ORDER BY 1"), [("2025다9001",), ("2025헌마9101",)])
        n = len(self.seen)
        code, out = self.init("--resume", key=True)
        self.assertEqual((code, self.states(out), len(self.seen)), (0, ["skipped", "skipped", "done", "skipped", "skipped"], n))
        self.assertIn("회차 bar15", self.go("init", "--include-openrail", "--no-kiwi", "--workers", "1", "--manifest", str(self.manifest), "--resume")[1])

    def test_wrong_hash_stops_and_leaves_only_the_part(self):
        good = self.files["/hf/prec/p2.parquet"]
        self.files["/hf/prec/p2.parquet"] = good[:-1] + bytes([good[-1] ^ 1])
        code, _ = self.init()
        folder = self.places().hf / "prec" / "data"
        self.assertEqual((code, sorted(p.name for p in folder.iterdir())), (1, ["p0.parquet", "p1.parquet", "p2.parquet.part"]))
        self.assertIn("SHA-256 이 다르다: p2.parquet", self.err)
        self.assertFalse(self.places().archive.exists())
        self.assertEqual([x for x in self.seen if x.startswith("/hf/")][-1], "/hf/prec/p2.parquet")  # 뒤의 파일은 부르지도 않는다
        self.assertEqual(self.init("--resume")[0], 1)
        self.files["/hf/prec/p2.parquet"] = good
        code, out = self.init("--resume")
        self.assertEqual((code, out["steps"]["1_parquet"]["downloaded"], out["steps"]["1_parquet"]["kept"]), (0, 4, 2))
        self.assertFalse(list(self.root.rglob("*.part")))

    def test_file_already_there_is_checked_not_overwritten(self):
        p = self.places().hf / "prec" / "data" / "p0.parquet"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"someone else's file")
        self.assertEqual((self.init("--resume")[0], p.read_bytes()), (1, b"someone else's file"))

    def test_network_trouble_is_retried_then_resumed(self):
        """500 과 끊긴 응답은 다시 부르고, 계속 안 되면 덜 끝났다고 말한다. 끊긴 것을 해시 불일치로 부르지 않는다."""
        good, tries = self.files["/hf/prec/p0.parquet"], []

        def flaky():
            tries.append(1)
            return (500, (good[:100], len(good)), good)[min(len(tries), 3) - 1]

        self.files["/hf/prec/p0.parquet"] = flaky
        self.files["/hf/detc/d0.parquet"] = 404
        self.assertEqual((self.init()[0], len(tries)), (3, 3))
        self.assertIn("d0.parquet: HTTP 404", self.err)
        self.files["/hf/detc/d0.parquet"] = lambda: (b"PAR1", 999)
        self.assertEqual(self.init("--resume")[0], 3)
        self.assertNotIn("SHA-256", self.err)
        self.files["/hf/detc/d0.parquet"] = self.parquet["/hf/detc/d0.parquet"]
        self.assertEqual(self.init("--resume")[0], 0)

    def test_budget_leaves_a_usable_index_and_resumes(self):
        code, out = self.init("--day-budget", "3", key=True)
        self.assertEqual((code, out["steps"]["3_law"]["state"], out["steps"]["4_index"]["state"]), (3, "partial", "done"))
        self.assertIn("--resume", " ".join(out["notices"]))
        self.assertTrue(self.index().exists())
        code, out = self.init("--resume", key=True)
        self.assertEqual((code, out["steps"]["3_law"]["state"], out["steps"]["4_index"]["state"]), (0, "done", "done"))

    def test_bad_key_stops_before_the_index(self):
        self.law.fault = lambda *a: ml.http_error(403)
        self.assertEqual(self.init(key=True)[0], 1)
        self.assertIn(lawapi.OC_ENV, self.err)
        self.assertFalse(self.index().exists())
        self.assertEqual(self.init("--resume")[0], 0)  # 열쇠를 비우면 판례만으로 이어 간다

    def test_setup_errors(self):
        with mock.patch.object(cli.importlib.util, "find_spec", lambda n: None):
            self.assertEqual(self.init()[0], 2)
        self.assertIn("oyer-harness[index]", self.err)
        self.assertEqual(self.init("--exam", "bar99")[0], 2)
        good = json.loads(self.manifest.read_text(encoding="utf-8"))
        for bad in ({**good, "extra": 1}, {**good, "parquet": []}, {**good, "parquet": [{**good["parquet"][0], "folder": "../x"}]}, {**good, "parquet": [{**good["parquet"][0], "files": {"a.parquet": "0"}}]},
                    {**good, "parquet": [{**good["parquet"][0], "files": {"../a.parquet": "0" * 64}}]}, {**good, "vectors": {"url": "x"}}):
            self.manifest.write_text(json.dumps(bad))
            self.assertEqual(self.init()[0], 2)
        self.assertFalse(self.root.exists())
        with contextlib.redirect_stderr(io.StringIO()) as err, mock.patch.object(cli, "find_data_root", lambda: None):
            self.assertEqual(cli.main(["init"]), 2)  # 데이터 폴더를 모르면 지금 폴더에 쌓지 않는다
        self.assertIn("--data-root", err.getvalue())
        for url in ("http://example.com/x", "ftp://example.com/x", "file:///etc/hosts"):
            self.assertRaises(cli.SetupError, cli.open_url, url)

    def test_default_manifest_is_the_pinned_official_set(self):
        d = cli.default_manifest()
        self.assertEqual((sum(len(x["files"]) for x in d["parquet"]), d["vectors"], cli.hf_sets(d)), (6, None, archive.HF_SETS))
        for x in d["parquet"]:  # 가지 이름이 아니라 커밋으로 고정한다
            self.assertRegex(x["url"], r"^https://huggingface\.co/datasets/[\w.-]+/[\w.-]+/resolve/[0-9a-f]{40}/data$")
            self.assertIn(archive.HF_REVISIONS[x["code"]], archive.SOURCES[x["code"]][1])


class PackTest(CliCase):
    def test_pack_has_no_text_and_searches(self):
        """내보낸 꾸러미 전체에 글이 없고, 새 기기에서 받아 붙이면 원래 저장소와 같은 순위가 나온다."""
        folder, store = self.pack()
        self.assertEqual({p.name.split(".", 1)[1] for p in folder.iterdir()}, {"json", "db", "int8.npy", "bin.npy"})
        self.assertTrue(list(store.glob("*.fp16.npy")))
        # 메타: 바이트 전체가 한글 0자. 행렬: 머리말 뒤가 모두 숫자이고 원래 값과 같다
        for p in folder.iterdir():
            raw = p.read_bytes()
            if p.suffix != ".npy":
                self.assertIsNone(vectors.HANGUL_RE.search(raw.decode("utf-8", "ignore")), p.name)  # UTF-16·CP949 로 적은 글은 아래의 토막 대조가 본다
                continue
            head = raw[:raw.index(b"\n") + 1]
            self.assertTrue(head[10:].isascii())
            m = np.load(p)
            self.assertEqual((raw[len(head):], len(raw)), (m.tobytes(), len(head) + m.nbytes))
            self.assertTrue(np.array_equal(m, np.load(store / p.name)))
        (folder / "manifest.json").read_bytes().decode("ascii")
        # 색인에 든 판결문·머리글·조문·사건번호의 토막이 어느 파일에도 없다(UTF-8·UTF-16·CP949)
        blob = b"\0".join(p.read_bytes() for p in sorted(folder.iterdir()))
        texts = [x for (x,) in self.q(self.index(), "SELECT body FROM precedents UNION SELECT header FROM chunks UNION SELECT case_no FROM precedents UNION SELECT question FROM issue_units")]
        bits = {t[i:i + 8] for t in texts for i in range(0, max(1, len(t) - 7), 8) if re.search(r"[가-힣]", t[i:i + 8])}
        self.assertGreater(len(bits), 500)
        for enc in ("utf-8", "utf-16-le", "cp949"):
            self.assertFalse([b for b in bits if b.encode(enc, "ignore") in blob], enc)
        # 새 기기: 주소로 받아 붙이고, 벡터로 찾는다
        url = self.publish(folder)
        fresh = self.tmp / "second"
        code, out = self.init("--vector-pack", url, "--vector-pack-sha256", self.exported["manifest_sha256"], root=fresh)
        self.assertEqual((code, out["steps"]["5_vectors"]["state"], out["steps"]["5_vectors"]["share"]), (0, "done", 1.0), self.err)
        self.assertIn("100.0%", " ".join(out["notices"]))
        self.assertFalse(list((fresh / "vectors").rglob("*.fp16.npy")))
        answers = []
        for root, vdir in ((self.root, self.places().vectors), (fresh, fresh / "vectors"), (fresh, folder.parent)):  # 내보낸 폴더를 그대로 물려도 된다
            with contextlib.closing(search.SearchEngineV2(self.index(root), encoder=KureHash(), vector_dir=vdir)) as e:
                answers.append([[(e.rows[x["prec_id"]]["case_no"], x["dense_rank"]) for x in e.rank(q)[:10]] for q in fx.QUERIES])
                top = e.search_precedents("염전 임차인의 지붕 보수 의무", budget=3000)
                self.assertIn("2023다94001", [x["case_no"] for x in top["results"]])
        self.assertEqual(answers[0], answers[1])
        self.assertEqual(answers[0], answers[2])
        self.assertTrue(any(r is not None for a in answers[1] for _, r in a))
        self.assertRaises(vectors.IndexMismatch, search.SearchEngineV2, self.index(fresh), encoder=KureHash(), vector_dir=fresh / "vectors", vector_mode="fp16")  # fp16 은 없다고 말한다

    def test_partial_pack_is_told_and_topped_up(self):
        """덮지 못한 청크가 있으면 비율을 알리고, 부호기로 나머지를 채우면 된다."""
        folder, _ = self.pack()
        url = self.publish(folder)
        fresh = self.tmp / "second"
        self.init(root=fresh, key=True)  # 최근 판례가 더 들어와 꾸러미에 없는 청크가 생긴다
        code, out = self.init("--resume", "--vector-pack", url, root=fresh, key=True)
        v = out["steps"]["5_vectors"]
        self.assertEqual((code, v["state"]), (0, "partial_coverage"), self.err)
        self.assertTrue(0.5 < v["share"] < 1)
        self.assertIn(f"{v['share']:.1%}", " ".join(out["notices"]))
        self.assertRaises(vectors.IndexMismatch, search.SearchEngineV2, self.index(fresh), encoder=KureHash(), vector_dir=fresh / "vectors")
        self.assertEqual(self.doctor(root=fresh)[1]["벡터"]["state"], "warn")
        with mock.patch.object(vectors, "load_encoder", lambda *a, **k: KureHash()):
            code, out = self.go("index", "--json", "--no-kiwi", "--workers", "1", "--encoder", "x", root=fresh)
        self.assertEqual((code, out["index"]["state"], out["vectors"]["complete"], out["vectors"]["encoded"]), (0, "skipped", True, v["wanted"] - v["covered"]))
        search.SearchEngineV2(self.index(fresh), encoder=KureHash(), vector_dir=fresh / "vectors").close()

    def test_bad_pack_is_refused(self):
        folder, _ = self.pack()
        url = self.publish(folder)
        name = "/pack/shard-001.int8.npy"
        self.files[name] = self.files[name][:-1] + b"\x7e"
        fresh = self.tmp / "second"
        self.assertEqual(self.init("--vector-pack", url, root=fresh)[0], 1)
        self.assertEqual([p.name for p in (fresh / "vectors").rglob("*.part")], ["shard-001.int8.npy.part"])
        self.assertFalse([p for p in (fresh / "vectors").iterdir() if not p.name.startswith(".")])  # 제 이름의 저장소는 생기지 않는다
        self.assertEqual(self.init("--resume", "--vector-pack", url, "--vector-pack-sha256", "0" * 64, root=fresh)[0], 1)
        self.publish(folder)
        self.assertEqual(self.init("--resume", "--vector-pack", url, root=fresh)[0], 0, self.err)

    def test_unpinned_manifest_goes_through_the_same_download(self):
        """해시를 주지 않은 manifest 도 한 번만 부르고, 끊기거나 500 이면 다시 부른다."""
        folder, _ = self.pack()
        url = self.publish(folder)
        good, tries = self.files["/pack/manifest.json"], []

        def flaky():
            tries.append(1)
            return ((good[:50], len(good)), 500, good)[min(len(tries), 3) - 1]

        self.files["/pack/manifest.json"] = flaky
        self.assertEqual((self.init("--vector-pack", url, root=self.tmp / "second")[0], len(tries)), (0, 3), self.err)
        self.files["/pack/manifest.json"] = good
        self.seen.clear()
        self.assertEqual((self.init("--vector-pack", url, root=self.tmp / "third")[0], self.seen.count("/pack/manifest.json")), (0, 1))
        self.files["/pack/manifest.json"] = lambda: (good[:50], len(good))
        self.assertEqual(self.init("--vector-pack", url, root=self.tmp / "fourth")[0], 3)  # 끊긴 것은 상한 꾸러미가 아니라 덜 끝난 것이다
        self.assertEqual([p.name for p in (self.tmp / "fourth" / "vectors").rglob("manifest*")], ["manifest.json.part"])

    def test_leftovers_of_another_pack_do_not_block(self):
        """한 꾸러미를 받다 만 뒤 다른 꾸러미로 이어도, 앞의 것이 남긴 파일 때문에 막히지 않는다."""
        folder, _ = self.pack()
        url = self.publish(folder)
        man = json.loads(self.files["/pack/manifest.json"])
        extra = {n.replace("001", "002"): f for n, f in man["files"].items() if n.startswith("shard-001")}
        self.assertEqual(len(extra), 2)
        big = {**man, "files": {**man["files"], **extra}}
        self.files.update({f"/big/{n}": self.files[f"/pack/{n}"] for n in man["files"]} | {"/big/manifest.json": json.dumps(big).encode(), "/big/shard-002.int8.npy": self.files["/pack/shard-001.int8.npy"], "/big/shard-002.bin.npy": b"broken"})
        fresh = self.tmp / "second"
        self.assertEqual(self.init("--vector-pack", f"{self.base}/big", root=fresh)[0], 1)
        left = {p.name for p in (fresh / "vectors").rglob("shard-002*")}
        self.assertEqual(left, {"shard-002.int8.npy", "shard-002.bin.npy.part"})
        code, out = self.init("--resume", "--vector-pack", url, root=fresh)
        self.assertEqual((code, out and out["steps"]["5_vectors"]["share"], list((fresh / "vectors").rglob("shard-002*"))), (0, 1.0, []), self.err)

    def test_pack_is_not_ignored_silently(self):
        """덜 덮은 저장소가 이미 있는데 꾸러미를 주면 받지 않았다고 알린다. 주지 않았거나 다 덮었으면 말하지 않는다."""
        folder, _ = self.pack()
        url = self.publish(folder)
        said = lambda out: "받지 않았다" in " ".join(out["notices"])  # noqa: E731
        self.assertFalse(said(self.init("--resume", "--vector-pack", url)[1]))
        out = self.init("--resume", "--vector-pack", url, key=True)[1]  # 최근 판례와 조문이 들어와 저장소가 모자란다
        self.assertEqual((out["steps"]["5_vectors"]["state"], said(out)), ("partial_coverage", True))
        self.assertFalse(said(self.init("--resume", key=True)[1]))

    def test_received_pack_is_inspected(self):
        """해시까지 맞춰 글을 숨긴 꾸러미는 받은 뒤의 검사에서 걸리고 저장소가 되지 않는다."""
        folder, _ = self.pack()
        bad = self.tamper(folder, "shard-001.int8.npy", lambda p: p.write_bytes(p.read_bytes() + "소금 창고의 지붕".encode()))
        fresh = self.tmp / "second"
        self.assertEqual(self.init("--vector-pack", str(bad), root=fresh)[0], 1)
        self.assertIn("행렬 말고 다른 바이트", self.err)
        self.assertFalse([p for p in (fresh / "vectors").iterdir() if not p.name.startswith(".")])

    def tamper(self, folder, name, change):
        """꾸러미의 사본을 고치고 manifest 의 해시까지 맞춘다. 해시가 아니라 내용 검사를 본다."""
        d = self.tmp / f"t{len(list(self.tmp.iterdir()))}"
        shutil.copytree(folder, d)
        change(d / name)
        man = json.loads((d / "manifest.json").read_bytes())
        if name != "manifest.json" and name in man["files"]:
            man["files"][name]["sha256"] = sha256_file(d / name)
            (d / "manifest.json").write_text(json.dumps(man))
            if name.endswith(".npy"):
                with contextlib.closing(sqlite3.connect(d / "keys.db")) as db, db:
                    db.execute(f"UPDATE shards SET {name.split('.')[1]}=? WHERE shard=1", (man["files"][name]["sha256"],))
                man["files"]["keys.db"]["sha256"] = sha256_file(d / "keys.db")
                (d / "manifest.json").write_text(json.dumps(man))
        return d

    def test_text_cannot_hide_in_a_pack(self):
        folder, _ = self.pack()
        vectors.check_pack(self.tamper(folder, "shard-001.int8.npy", lambda p: None))
        secret = "염전 임차인은 소금 창고의 지붕을 보수할 의무를 부담하지 아니한다"

        def sql(*stmts):
            def run(p):
                with contextlib.closing(sqlite3.connect(p)) as db, db:
                    for s in stmts:
                        db.execute(s)
            return run

        def inside(p):
            m = np.load(p)
            raw = np.frombuffer(secret.replace(" ", "").encode(), dtype=np.int8)
            m.reshape(-1)[:len(raw)] = raw
            np.save(p, m)

        def note(p):
            man = json.loads(p.read_bytes())
            p.write_text(json.dumps({**man, "title": secret}), encoding="ascii")  # \uXXXX 로 적어도 한글이다

        for name, change in (("shard-001.int8.npy", lambda p: p.write_bytes(p.read_bytes() + secret.encode())), ("shard-001.int8.npy", inside), ("shard-001.bin.npy", lambda p: np.save(p, np.load(p).astype(np.uint16))),
                             ("manifest.json", note), ("manifest.json", lambda p: (p.parent / "readme.txt").write_text(secret, encoding="utf-8")),
                             ("keys.db", sql("CREATE TABLE extra(body TEXT)", f"INSERT INTO extra VALUES('{secret}')")), ("keys.db", sql("CREATE TABLE extra(body TEXT)")),
                             ("keys.db", sql("INSERT INTO meta VALUES('note','plain ascii')")), ("keys.db", sql("UPDATE keys SET embed_key='2023da94001' WHERE rowid IS NULL OR embed_key=(SELECT min(embed_key) FROM keys)"
                                                                                                                .replace("rowid IS NULL OR ", "")))):
            with self.subTest(name), self.assertRaises(vectors.PackError):
                vectors.check_pack(self.tamper(folder, name, change))

    def test_export_refuses(self):
        folder, store = self.pack()
        self.assertEqual(self.go("export-vectors", "--out", str(self.tmp / "out"))[0], 1)  # 덮어쓰지 않는다
        self.assertEqual(self.go("export-vectors", "--out", str(self.tmp / "o2"), "--store", "none")[0], 1)
        with contextlib.closing(sqlite3.connect(store / "keys.db")) as db, db:
            spec = db.execute("SELECT value FROM meta WHERE key='spec'").fetchone()[0]
            db.execute("UPDATE meta SET value=? WHERE key='spec'", (spec + " ",))  # 읽히지만 지금 부호기의 기록과 글자가 다르다
        self.assertEqual((self.go("export-vectors", "--out", str(self.tmp / "o4"))[0], list(self.tmp.glob("o4/.*"))), (2, []))  # 열지 못한 저장소는 임시 폴더를 남기지 않는다
        with contextlib.closing(sqlite3.connect(store / "keys.db")) as db, db:
            db.execute("UPDATE meta SET value=? WHERE key='spec'", (spec,))
        with open(store / "shard-001.int8.npy", "r+b") as f:
            f.seek(-1, 2)
            f.write(b"\x01")
        self.assertEqual((self.go("export-vectors", "--out", str(self.tmp / "o3"))[0], list(self.tmp.glob("o3/*")) + list(self.tmp.glob("o3/.*"))), (2, []))  # 기록과 다른 저장소는 내보내지 않고 흔적도 남기지 않는다


class DoctorTest(CliCase):
    def test_from_nothing_to_ready(self):
        code, c = self.doctor()
        self.assertEqual((code, c["아카이브"]["state"], c["색인"]["state"], c["쓸 수 있는 검색"]["state"]), (1, "fail", "fail", "fail"))
        self.assertIn("oyer init", c["아카이브"]["fix"])
        self.init()
        code, c = self.doctor()
        self.assertEqual((code, {k: v["state"] for k, v in c.items()}), (0, {"꾸러미": "ok", "법령정보센터 열쇠": "warn", "아카이브": "ok", "아카이브의 조문": "warn", "색인": "ok", "시점 상한": "ok", "조문": "warn",
                                                                              "형태소 분석기": "ok", "색인의 신선도": "ok", "벡터": "warn", "부호기": "warn", "쓸 수 있는 검색": "ok"}))
        self.assertIn(cli.NO_LAW, c["조문"]["detail"])
        self.assertIn("선고일 < 2026-01-01", c["시점 상한"]["detail"])
        self.assertIn("lexical", c["쓸 수 있는 검색"]["detail"])
        self.init("--resume", key=True)
        self.pack()
        model = self.tmp / f"models--{indexer.EMBED['model'].replace('/', '--')}" / "snapshots" / indexer.EMBED["revision"]
        model.mkdir(parents=True)
        (model / "config.json").write_text("{}")
        with mock.patch.object(cli.importlib.util, "find_spec", lambda n: n):
            code, c = self.doctor("--deep", "--encoder", str(model))
        self.assertEqual((code, c["부호기"]["state"], c["벡터"]["state"], c["아카이브 검증"]["state"], c["색인의 신선도"]["state"]), (0, "ok", "ok", "ok", "ok"), c)
        self.assertIn("adaptive", c["쓸 수 있는 검색"]["detail"])
        self.assertIn("빠진 기본 법령", c["조문"]["detail"])  # 가짜 서버에는 두 법밖에 없다
        text = self.go("doctor", "--manifest", str(self.manifest))[1]
        self.assertIn("[주의] 조문:", text)

    def test_names_what_is_wrong(self):
        self.pack()
        wrong = self.tmp / "models--other--model" / "snapshots" / ("a" * 40)
        wrong.mkdir(parents=True)
        (wrong / "config.json").write_text("{}")
        self.assertEqual(self.doctor("--encoder", str(wrong))[1]["부호기"]["state"], "fail")
        c = self.doctor("--encoder", str(self.tmp))[1]["부호기"]
        self.assertEqual((c["state"], "config.json" in c["detail"]), ("fail", True))
        next(self.places().vectors.rglob("*.bin.npy")).unlink()
        code, c = self.doctor()
        self.assertEqual((code, c["벡터"]["state"]), (1, "fail"))
        self.assertIn("shard-001.bin.npy", c["벡터"]["detail"])
        os.utime(self.places().archive, (4e9, 4e9))
        self.assertEqual(self.doctor()[1]["색인의 신선도"]["state"], "warn")
        with contextlib.closing(sqlite3.connect(self.index())) as db, db:
            db.execute("UPDATE meta SET value='2027-01-01' WHERE key='cutoff'")
        code, c = self.doctor()
        self.assertEqual((c["시점 상한"]["state"], c["쓸 수 있는 검색"]["state"]), ("fail", "fail"))

    def test_broken_vector_store_is_reported(self):
        """keys.db 가 깨졌거나 표가 없어도 doctor 는 끝까지 돌고 그렇다고 적는다."""
        self.pack()
        keys = next(self.places().vectors.glob("*/keys.db"))
        for i, raw in enumerate((b"not a database at all" * 100, b"")):
            keys.write_bytes(raw)
            with self.subTest(i):
                code, c = self.doctor()
                self.assertEqual((code, c["벡터"]["state"], c["쓸 수 있는 검색"]["state"]), (1, "fail", "ok"))
                self.assertIn("lexical", c["쓸 수 있는 검색"]["detail"])
        self.assertIn("[안 됨] 벡터:", self.go("doctor", "--manifest", str(self.manifest))[1])

    def test_late_decision_in_the_index(self):
        """상한과 같은 날의 판결이 색인에 하나라도 있으면 잡는다."""
        self.init()
        with contextlib.closing(sqlite3.connect(self.index())) as db, db:
            db.execute("UPDATE precedents SET decided_on='2026-01-01' WHERE id=(SELECT max(id) FROM precedents)")
        self.assertEqual(self.doctor()[1]["시점 상한"]["state"], "fail")


class IndexCommandTest(CliCase):
    def test_rebuild_and_curation_do_not_mix(self):
        self.assertEqual(self.go("index", "--no-kiwi")[0], 2)  # 아카이브가 없다
        self.init()
        sha = sha256_file(self.index())
        run = lambda *x: self.go("index", "--json", "--no-kiwi", "--workers", "1", *x)  # noqa: E731
        self.assertEqual(run()[1]["index"]["state"], "skipped")
        self.assertEqual((run("--rebuild")[1]["index"]["state"], sha256_file(self.index())), ("done", sha))
        self.assertEqual((run("--curation", "option_b")[1]["index"]["index"], sha256_file(self.index())), ("legal_search_20260101_option_b.db", sha))
        code, out = run("--exam", "bar16")
        self.assertEqual((code, out["index"]["index"]), (0, "legal_search_20270101.db"))
        self.assertGreaterEqual(out["index"]["decided_on_max"], "2026-01-01")


@need_index
class MutationTest(unittest.TestCase):
    def test_each_guard_is_load_bearing(self):
        src, me, never = mu.source, sys.modules[__name__], re.compile(r"(?!)")
        mu.check(self, __name__, [
            ("해시를 대조하지 않는다", lambda: src(cli, "fetch", "h.hexdigest() != want:", "False:"), ["InitTest.test_wrong_hash_stops_and_leaves_only_the_part"]),
            ("맞추기 전에 제 이름을 붙인다", lambda: src(cli, "fetch", "if want is not None and", "os.replace(part, dest)\n    if want is not None and"), ["InitTest.test_wrong_hash_stops_and_leaves_only_the_part"]),
            ("다른 파일을 덮어쓴다", lambda: src(cli, "step_parquet", "if dest.exists():", "if dest.exists() and sha256_file(dest) == want:"), ["InitTest.test_file_already_there_is_checked_not_overwritten"]),
            ("끊긴 응답을 끝으로 본다", lambda: src(cli, "fetch", "n < int(size)", "False"), ["InitTest.test_network_trouble_is_retried_then_resumed"]),
            ("조문이 없다고 알리지 않는다", lambda: src(cli, "cmd_init", "if not n_law:", "if False:"), ["InitTest.test_five_steps_and_resume"]),
            ("--resume 없이 이어 간다", lambda: src(cli, "cmd_init", "if not a.resume and", "if False and"), ["InitTest.test_five_steps_and_resume"]),
            ("덜 받고도 끝났다고 한다", lambda: src(cli, "cmd_init", 'return out, 3 if steps["3_law"]["state"] == "partial" else 0', "return out, 0"), ["InitTest.test_budget_leaves_a_usable_index_and_resumes"]),
            ("낡은 색인을 그대로 쓴다", lambda: mock.patch.object(cli, "index_current", lambda index, *a: index.is_file()), ["InitTest.test_five_steps_and_resume"]),
            ("한글을 보지 않는다", lambda: mock.patch.object(vectors, "HANGUL_RE", never), ["PackTest.test_text_cannot_hide_in_a_pack"]),
            ("행렬 속의 글을 보지 않는다", lambda: mock.patch.object(vectors, "HANGUL_RUN_RE", re.compile(rb"(?!)")), ["PackTest.test_text_cannot_hide_in_a_pack"]),
            ("행렬 뒤의 바이트를 보지 않는다", lambda: src(vectors, "_npy_shape", "path.stat().st_size != len(head.getvalue()) + m.nbytes", "False"), ["PackTest.test_text_cannot_hide_in_a_pack"]),
            ("꾸러미의 해시를 대조하지 않는다", lambda: src(cli, "fetch", "h.hexdigest() != want:", "False:"), ["PackTest.test_bad_pack_is_refused"]),
            ("꾸러미를 받고 검사하지 않는다", lambda: src(cli, "step_vectors", "vec.check_pack(inbox)", "pass"), ["PackTest.test_received_pack_is_inspected"]),
            ("앞의 꾸러미가 남긴 것을 치우지 않는다", lambda: src(cli, "step_vectors", "x.unlink()", "pass"), ["PackTest.test_leftovers_of_another_pack_do_not_block"]),
            ("해시 없는 manifest 를 먼저 한 번 더 부른다", lambda: src(cli, "step_vectors", 'fetch(join(pack["url"], "manifest.json"), man_path', 'open_url(join(pack["url"], "manifest.json")).close()\n        fetch(join(pack["url"], "manifest.json"), man_path'), ["PackTest.test_unpinned_manifest_goes_through_the_same_download"]),
            ("준 꾸러미를 말없이 무시한다", lambda: src(cli, "cmd_init", 'if v.get("pack_ignored"):', "if False:"), ["PackTest.test_pack_is_not_ignored_silently"]),
            ("깨진 저장소에서 doctor 가 죽는다", lambda: src(cli, "diagnose", 'except (vec.IndexMismatch, sqlite3.DatabaseError) as e:\n            bad = f"', 'except ZeroDivisionError as e:\n            bad = f"'), ["DoctorTest.test_broken_vector_store_is_reported"]),
            ("저장소를 열기 전에 임시 폴더를 만든다", lambda: src(vectors, "export_pack", "    store = VectorStore(", "    tmp.mkdir(parents=True)\n    store = VectorStore("), ["PackTest.test_export_refuses"]),
            ("공개 게이트가 낱말 파일 없이 지나간다", lambda: src(me, "private_words", 'if env.get(GATE_ENV) == "1":', "if False:"), ["PublicTextTest.test_release_gate_needs_the_word_file", "PublicTextTest.test_the_gate_fails_as_a_whole"]),
            ("금지 낱말을 찾지 않는다", lambda: src(me, "private_hits", "if fold(w) in low", "if False"), ["PublicTextTest.test_the_gate_fails_as_a_whole", "PublicTextTest.test_shapes_catch_what_they_name"]),
            ("색인의 상한을 보지 않는다", lambda: src(cli, "diagnose", '(last or "") < exam.cutoff', "True"), ["DoctorTest.test_late_decision_in_the_index"]),
            # 목록의 구간과 날짜 검사가 서로를 받친다. 하나씩은 test_v03_collect 가 보고, 여기서는 둘을 함께 푼다
            ("상한 당일을 받는다", lambda: mu.both(src(collect, "collectable", "in_time(day, cutoff)", "day <= cutoff"), src(collect.Run, "list_page", "a <= day <= b and ", "")), ["InitTest.test_five_steps_and_resume"]),
        ])


if __name__ == "__main__":
    unittest.main()
