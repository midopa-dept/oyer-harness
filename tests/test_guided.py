import contextlib
import io
import json
import pathlib
import sqlite3
import sys
from unittest.mock import patch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
from test_v03_harness import V3Base, kt
from test_v03_library import RunBase
from test_v03_public import CliCase
from oyer_harness import llm, profile
from oyer_harness.guided import Guided


class GuidedTest(V3Base):
    def test_native_request_is_isolated(self):
        p = profile.load_profile("qwen35_4b")
        lib = self.lib(base=None, retrieval="lexical")
        original = llm.ChatClient("http://localhost", "mock", phases=p.phases)
        client = Guided(original, p, lib, kt.Q_COMBO)
        messages = [{"role": "system", "content": "classic"}, {"role": "user", "content": "자료"}]
        reply = {"tool_calls": [{"function": {"name": "statute_lookup", "arguments": '{"query":"사용권"}'}}]}
        with patch.object(llm.ChatClient, "_post", return_value={"choices": [{"message": reply}]}) as post:
            parsed = json.loads(client.chat(messages, phase="tool").text)
            self.assertEqual(parsed["tool_calls"][0]["name"], "statute_search")
            body = post.call_args.args[0]
            self.assertEqual((len(body["tools"]), body["reasoning_budget_tokens"]), (3, 1536))
            self.assertIn("축 지문", body["messages"][1]["content"])
            original.chat(messages, phase="tool")
            self.assertNotIn("tools", post.call_args.args[0])
            self.assertEqual(messages[0]["content"], "classic")


class Selector(RunBase):
    def test_explicit_classic_overrides_small_profile(self):
        args = self.adaptive("--profile", "qwen35_4b", "--policy", "classic")
        with patch("oyer_harness.guided.Guided", side_effect=AssertionError("unexpected guided request")):
            self.assertEqual(self.main("--mock", *args), 0, self.log)
        self.assertEqual(self.config()["policy"], "classic")

    def test_classic_profile_selects_indexed_loop(self):
        self.assertEqual(self.main("--mock", *self.adaptive("--profile", "qwen4_35b_classic")), 0, self.log)
        self.assertEqual(self.config()["policy"], "classic")

    def test_classic_requires_adaptive(self):
        for args in (("--profile", "qwen4", "--policy", "classic"),
                     ("--profile", "qwen35_4b", "--policy", "classic"),
                     ("--profile", "qwen4_35b_classic"), ("--profile", "qwen4", "--harness-mode", "v04")):
            self.assertEqual(self.main("--mock", *self.index(*args)), 2, args)
            self.assertIn("--retrieval adaptive", self.log)
            self.assertFalse(self.out.exists())

    def test_v05_alias_selects_guided(self):
        args = self.index("--profile", "qwen4", "--harness-mode", "v05")
        self.assertEqual(self.main("--mock", *args), 0, self.log)
        self.assertEqual(self.config()["policy"], "guided")

    def test_renamed_schema_two_classic(self):
        path = self.d / "custom.json"
        path.write_bytes((profile.HERE / "qwen4_35b_classic.json").read_bytes())
        self.assertEqual(profile.load_profile(str(path)).schema, 2)
        self.assertEqual(profile.load_profile("qwen4").schema, 1)
        self.assertEqual(self.main("--mock", *self.adaptive("--profile", path)), 0, self.log)
        self.assertEqual((self.config()["harness_mode"], self.config()["policy"]), ("v03", "classic"))

    def test_guided_run(self):
        args = self.adaptive("--profile", "qwen35_9b", "--policy", "guided")
        self.assertEqual(self.main("--mock", *args), 0, self.log)
        self.assertEqual(self.config()["policy"], "guided")
        self.assertTrue(all(row["status"] == "ok" for row in self.rows()))


class CleanArchive(CliCase):
    def test_openrail_is_left_out_by_default(self):
        """아무 옵션이 없어도 hf/prec 는 받지 않고 아카이브에도 넣지 않는다. --public-clean 은 앞 판의 명령이 그대로 돌게 남겼다."""
        for i, flags in enumerate(((), ("--public-clean",))):
            with self.subTest(flags=flags):
                self.root = self.tmp / f"clean{i}"
                self.seen.clear()
                code, _ = self.init(sources=flags)
                self.assertEqual(code, 0, self.err)
                self.assertEqual(self.init("--resume", sources=())[0], 0, self.err)
                self.assertEqual([self.doctor(*f)[0] for f in ((), ("--public-clean",))], [0, 0])
                self.assertFalse(any(url.startswith("/hf/prec/") for url in self.seen))
                self.assertTrue(any(url.startswith("/hf/detc/") for url in self.seen))
                with contextlib.closing(sqlite3.connect(self.root / "archive" / "legal_archive.db")) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM raw_documents JOIN sources USING(source_id) WHERE code='hf/prec'").fetchone(), (0,))

    def test_openrail_needs_an_explicit_choice(self):
        self.assertEqual(self.init(sources=("--include-openrail",))[0], 0, self.err)
        self.assertTrue(any(url.startswith("/hf/prec/") for url in self.seen))
        self.assertIn("남에게 주지 않는다", self.err)
        for flags in ((), ("--public-clean",)):  # 섞인 아카이브를 말없이 이어 가지 않는다
            self.assertEqual(self.init("--resume", sources=flags)[0], 2)
            self.assertIn("--include-openrail", self.err)
        self.assertEqual(self.init("--resume", sources=("--include-openrail",))[0], 0, self.err)
        self.assertEqual([self.doctor()[0], self.doctor("--include-openrail")[0]], [0, 0])  # 진단은 있는 자료를 보고 정한다
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.go("init", "--include-openrail", "--public-clean")
