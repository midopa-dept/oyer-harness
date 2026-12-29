"""v0.2 경로가 바뀌지 않았는지 본다: 합성 문항 5개의 요청 본문이 황금 파일과 바이트까지 같아야 한다."""

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import golden_v02  # noqa: E402


class GoldenTest(unittest.TestCase):
    def check(self, *extra):
        want = json.loads(golden_v02.GOLDEN.read_text(encoding="utf-8"))["bodies"]
        with tempfile.TemporaryDirectory() as d:
            got = golden_v02.record(pathlib.Path(d), *extra)
        self.assertEqual(len(got), len(want))
        for i, (a, b) in enumerate(zip(got, want)):
            self.assertEqual(a.encode(), b.encode(), f"{i}번째 요청 본문이 다르다")

    def test_request_bodies(self):
        self.check()


if __name__ == "__main__":
    unittest.main()
