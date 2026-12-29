import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
from test_v03_ask import CliCase, Q, Script, SolveCase, STATUTE, FAKE, qa, study, adversarial
from oyer_harness import ask, cli, profile
from oyer_harness import cjk_guard as guard

LEGAL = "甲·乙·丙·丁·民法·刑法·憲法·判例·契約·債權·物權·訴訟·取消·無效·損害·賠償·責任·過失·故意·推定·看做·消滅·時效·善意·惡意·第三者·履行·解除·抗辯·占有·所有·登記·抵當·擔保·保證·連帶·相計·代理·代表·法人·株主·理事·會社·破産·回生·執行·押留·假處分·抗訴·上告·再審·管轄·證據·自白·共犯·未遂·中止·不能·正當·防衛·緊急·避難·罪刑·法定·違法·行政·處分·裁量·許可·認可·特許·申告·徵收·納稅·基本權·平等·自由·違憲·合憲"


class Tokens(unittest.TestCase):
    def test_language_boundary(self):
        self.assertEqual(guard.detect_cjk_leaks(LEGAL + " 이행不能 계약"), [])
        for term in ("因此 但是 虽然 因为 并且 根据 没有 不是 可以 应该 问题 用户 关于 "
                     "对于 进行 我们 他们 什么 怎么 已经 无法 不能够 其实 比如 あ カ 诉 讼 权 赔 偿").split():
            self.assertTrue(guard.detect_cjk_leaks(term), term)

    def test_prose_only_boundaries(self):
        self.assertEqual(guard.detect_cjk_leaks("提供・需要・回答・所以・或者・目前 不能以後 不能用語 ー"), [])
        for phrase in ("于此", "先后", "其与", "反之"):
            self.assertEqual(guard.detect_cjk_leaks("사건에서" + phrase + "는"), [phrase])
            self.assertFalse(guard._target(phrase))
        self.assertEqual(guard.detect_cjk_leaks("カ・ナ ー ひ"), ["カ", "ナ", "ひ"])

    def test_byte_and_plain_vocab(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "tokenizer.json"
            enc = {v: k for k, v in guard._BYTES.items()}
            bpe = lambda s: "".join(enc[b] for b in s.encode())
            words = ["あ", "权", bpe(" カ"), bpe("约"), "甲", "법", bpe("계약"), bpe("判例"),
                     "따라서", "因此", "民カ", "权계", bpe("あ")[:-1], "を", "法", "不能", *LEGAL]
            vocab = {s: i for i, s in enumerate(words)}
            path.write_text(json.dumps({"model": {"vocab": vocab}, "added_tokens": [{"id": 13, "special": True}]}))
            build = guard.build_logit_bias_from_tokenizer
            self.assertEqual(build(path), dict.fromkeys("0123", -100.0))
            self.assertEqual(build(path, bias=-50, max_entries=2), {"0": -50, "1": -50})
            self.assertEqual(build(path, max_entries=0), {})
            self.assertRaises(ValueError, build, path, max_entries=-1)

    def test_cli_body(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "bias.json"
            path.write_text('{"7":-90}')
            args = cli.parser().parse_args(["ask", "질문", "--cjk-logit-bias", str(path), "--no-cjk-guard"])
            self.assertTrue(args.no_cjk_guard)
            for p in (None, profile.load_profile("qwen4")):
                client = ask.make_client(args, p)
                with patch.object(client, "_post", return_value={"choices": [{"message": {"content": "{}"}}]}) as post:
                    client.chat([], phase="tool" if p else None)
                    self.assertEqual(post.call_args.args[0]["logit_bias"], {"7": -90})
            path.write_text('{"7":20}')
            self.assertRaises(ValueError, guard.load_bias, path)

    def test_offline_vocabulary(self):
        # Use a supplied local vocabulary for a full scan, otherwise exercise all protected forms.
        path = os.environ.get("OYER_TOKENIZER_JSON")
        if path:
            vocab = json.loads(pathlib.Path(path).read_text())["model"]["vocab"]
            bias = guard.build_logit_bias_from_tokenizer(path)
            self.assertTrue(bias)
            for token, i in vocab.items():
                if str(i) in bias:
                    text = guard._decode(token)
                    self.assertFalse(set(text).intersection(LEGAL + "계약"), text)
                    self.assertFalse(any("가" <= c <= "힣" for c in text))
                    self.assertTrue(any("぀" <= c <= "ヿ" or c in guard._SIMPLIFIED for c in text))
        for char in LEGAL + "계약":
            self.assertFalse(guard._target(char + "あ") if char != "·" else guard._target(char))


class Cleanup(SolveCase):
    def test_accept_and_verify_twice(self):
        with patch.object(ask, "inspect", wraps=ask.inspect) as verify:
            out = self.solve(qa(STATUTE, conclusion="因此 동의"), qa(STATUTE, conclusion="따라서 동의"))
        self.assertEqual((verify.call_count, out["turns"]), (2, 2))
        self.assertTrue(out["cjk_guard_triggered"] and out["cjk_guard_accepted"])
        self.assertEqual(out["cjk_leaks_after"], [])
        self.assertEqual(out["answer"]["citations"][0]["quote"].encode(), STATUTE["quote"].encode())

    def test_bad_rewrite_retains_original(self):
        first = qa(STATUTE, conclusion="した")
        for bad in ("invalid", "[]", qa(), qa(FAKE), qa(dict(STATUTE, quote=STATUTE["quote"] + " ")),
                    qa(STATUTE, conclusion=["한국어"]), qa(STATUTE, confidence="low"), first,
                    qa(STATUTE, reasoning="딴 내용"), qa(STATUTE, conclusion="2025다98765")):
            out = self.solve(first, bad)
            self.assertEqual(out["answer"]["conclusion"], "した")
            self.assertFalse(out["cjk_guard_accepted"])
            self.assertEqual(out["cjk_leaks_before"], out["cjk_leaks_after"])

    def test_failed_reverification_keeps_the_first_answer(self):
        first = qa(STATUTE, reasoning="因此 동의")
        original = ask.inspect
        calls = []

        def verify(*args, **kwargs):
            calls.append(args[0])
            if len(calls) == 1:
                return original(*args, **kwargs)
            return [], [], [{"reason": "quote_mismatch"}]

        with patch.object(ask, "inspect", verify):
            out = self.solve(first, qa(STATUTE, reasoning="따라서 동의"))
        self.assertEqual(len(calls), 2)
        self.assertFalse(out["cjk_guard_accepted"])
        self.assertTrue(out["grounded"])
        self.assertEqual(out["unverified_quotes"], [])

    def test_no_guard_or_quote_only(self):
        out = self.solve(qa(STATUTE, reasoning="因此"), cjk_guard=False)
        self.assertFalse(out["cjk_guard_triggered"])
        bad = qa(dict(FAKE, quote="因此 あ"))
        out = self.solve(bad, bad)
        self.assertTrue(out["unverified_quotes"])
        self.assertFalse(out["cjk_guard_triggered"])

    def test_study_and_adversarial(self):
        for mode, raw, target in [
            ("study", study(STATUTE, key_issues=["因此"]), study(STATUTE)),
            ("adversarial", adversarial(STATUTE, defendant_view="用户"), adversarial(STATUTE)),
        ]:
            out = self.solve(raw, target, mode=mode)
            self.assertTrue(out["cjk_guard_accepted"])

    def test_preserves_body_and_records_original(self):
        old = qa(STATUTE, conclusion="因此 묵시적 동의로도 충분하다.")
        revised = qa(STATUTE, conclusion="따라서 묵시적 동의로도 충분하다.")
        out = self.solve(old, revised)
        self.assertTrue(out["cjk_guard_accepted"])
        self.assertEqual(out["answer_before_cjk"], old)
        for change in ("서면 동의가 반드시 있어야 하고 묵시적 동의로는 부족하다.",
                       "따라서 묵시적 동의로도 충분하지 않다.", "없음",
                       "따라서 관련 사실관계를 종합하면 어떠한 조건도 없이 묵시적 동의로도 충분하다."):
            out = self.solve(old, qa(STATUTE, conclusion=change))
            self.assertFalse(out["cjk_guard_accepted"])
            self.assertEqual(out["answer"]["conclusion"], old["conclusion"])

    def test_new_authority_is_never_a_translation(self):
        for authority in ("민법 제999조", "제 123 조", "2011다90002", "2011 다 90002"):
            self.assertFalse(ask._allowed_edit("因此 동의", authority + " 동의"), authority)
        self.assertTrue(ask._allowed_edit("因此 민법 제454조에 따른 동의가 필요하다.",
                                          "따라서 민법 제454조에 따른 동의가 필요하다."))

    def test_relevance_is_frozen_and_not_counted(self):
        cite = dict(STATUTE, relevance="因此 동의")
        out = self.solve(qa(cite))
        self.assertEqual((out["turns"], out["cjk_guard_triggered"], out["cjk_leaks_before"]), (1, False, []))
        out = self.solve(qa(cite, reasoning="先后 동의"), qa(cite, reasoning="선후 동의"))
        self.assertEqual((out["cjk_leaks_before"], out["cjk_leaks_after"]), (["先后"], []))
        self.assertEqual(out["answer"]["citations"][0]["relevance"], cite["relevance"])

    def test_unchanged_empty_study_leaf(self):
        questions = [{"question": "동의가 없으면?", "answer": ""}]
        old = study(STATUTE, check_questions=questions, reasoning="因此 동의")
        out = self.solve(old, dict(old, reasoning="따라서 동의"), mode="study")
        self.assertTrue(out["cjk_guard_accepted"])
        self.assertEqual(out["answer"]["check_questions"], questions)
        self.assertFalse(ask._allowed_edit("因此", ""))


class CleanupLimit(CliCase):
    def test_save_then_stop_and_resume(self):
        class Limited(Script):
            def chat(self, messages, phase=None):
                if not self.replies:
                    raise ask.RateLimitStop("HTTP 429")
                return super().chat(messages, phase)

        path = self.d / "batch.jsonl"
        qs = self.battery({"id": "a", "question": Q}, {"id": "b", "question": Q})
        args = ("--questions-file", qs, "--out-jsonl", path)
        first = qa(STATUTE, conclusion="因此 동의")
        code, _, _ = self.go(*args, client=Limited(first))
        self.assertEqual(code, 42)
        row, = self.rows(path)
        self.assertTrue(row["cjk_rate_limited"] and row["all_verified"])
        self.assertEqual(row["answer"]["conclusion"], first["conclusion"])
        self.assertFalse(row["cjk_guard_accepted"])
        self.assertEqual(self.go(*args, "--resume", client=Script(qa(STATUTE)))[0], 0)
        self.assertEqual([x["id"] for x in self.rows(path)], ["a", "b"])
