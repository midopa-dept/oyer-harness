import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
from test_v03_harness import V3Base, call, combo, NEW, RECORD
from oyer_harness import harness_v03 as h


class FrozenClassic(V3Base):
    def wire(self, profile=RECORD):
        jobs = call(("statute_lookup", {"law_name": "민법", "article": "제454조"}),
                    ("precedent_search", {"query": "보리밭 사용권"}),
                    ("read_source", {"source_key": NEW["source_key"]}))
        _, script = self.solve(jobs, combo("OOO", 1), profile=profile,
                               lib=self.lib(base=None, retrieval="lexical"))
        first, second = script.sent[:2]
        return [*first, second[-1], h.TOOL_DOC_V03]

    def test_wire_bytes_at_4c201f1(self):
        # SHA-256 of original UTF-8 messages and schema captured from the clean checkout.
        from oyer_harness.profile import load_profile
        expected = [
            "32413d45989c0b429663888af34763c4d276992744e66d3cef7a0f4594be93e9",
            "65deada75d20a510bcffd9bf18f80ee3a2b947aa5aac9be2b243308953a32b6d",
            "011afea31ce33c58f83a4d55350c06ee527749625460b2b6f5ed9bb864d2ebc6",
            "f4d69d6e5402b7c3ed50f22d4461f42f80c9df1df3b720d8970216253cc032f1",
        ]
        for p in (RECORD, load_profile("qwen4_35b_classic")):
            self.assertEqual(p.policy, "classic")
            self.assertEqual([hashlib.sha256(s.encode()).hexdigest() for s in self.wire(p)], expected)
