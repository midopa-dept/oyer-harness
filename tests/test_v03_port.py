"""옮긴 코드가 원본과 같은 결과를 내는지 본다. 원본은 공개하지 않으므로 OYER_LABS_V03(원본 폴더)이 없으면 건너뛴다.

원본은 import 해서 읽기만 한다. 아카이브·색인·벡터는 모두 이 시험이 임시 폴더에 만든 합성 자료다.
"""

import json
import os
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import v03_fixture as fx  # noqa: E402
from test_v03_search import HashEncoder  # noqa: E402

from oyer_harness import archive, indexer, search, vectors  # noqa: E402
from oyer_harness.common import sha256_file  # noqa: E402

LABS = os.environ.get("OYER_LABS_V03")
quiet = lambda s: None  # noqa: E731


@unittest.skipUnless(LABS, "OYER_LABS_V03 이 없다")
class PortTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["OYER_HARNESS_SRC"] = str(HERE.parent / "src")
        sys.path.append(LABS)
        import archive_db
        import build_index
        import v03_search_v2
        cls.ar, cls.bi, cls.v2 = archive_db, build_index, v03_search_v2

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = pathlib.Path(t.name)

    def pair(self, name, **kw):
        """같은 아카이브에서 두 빌더가 만든 색인."""
        arc = self.d / "a.db"
        if not arc.exists():
            fx.make_archive(arc)
        kw = {"cutoff": fx.CUTOFF, "law_as_of": fx.AS_OF, "curation": "option_b", "use_kiwi": False, "workers": 1, "embed": fx.SPEC, "log": quiet} | kw
        old, new = self.d / f"{name}-labs.db", self.d / f"{name}-repo.db"
        self.bi.build(arc, old, **kw)
        indexer.build(arc, new, **kw)
        return old, new

    def test_archives_are_the_same(self):
        a, b = fx.make_archive(self.d / "labs.db", self.ar), fx.make_archive(self.d / "repo.db", archive)
        digests = []
        for p in (a, b):
            db = archive.ro(p)
            digests.append(archive.digest(db))
            db.close()
        self.assertEqual(*digests)
        self.assertTrue(archive.verify(b)["ok"])

    def test_option_b_is_the_same_file(self):
        for name, kw in (("rule", {}), ("kiwi", {"use_kiwi": True}), ("bar16", {"cutoff": "2027-01-01", "law_as_of": "2027-01-12"}), ("kure", {"embed": indexer.EMBED})):
            with self.subTest(name):
                old, new = self.pair(name, **kw)
                self.assertEqual(sha256_file(old), sha256_file(new))
                if name in ("rule", "kiwi"):
                    print(f"\noption_b {name}: {sha256_file(new)}", file=sys.stderr)

    def test_engine_gives_the_same_answers(self):
        """질의 20개 × 순위 방식 다섯 × 벡터 방식 둘, 조문·사건 조회가 글자 그대로 같다. 발췌는 두 단으로 바뀌어 견주지 않는다(그대로 옮긴 커밋에서 같음을 보았다). 벡터 저장소도 파일까지 같다."""
        old, new = self.pair("kiwi", use_kiwi=True)
        self.v2.build_vectors(old, self.d / "v-labs", HashEncoder(), log=quiet)
        vectors.build_vectors(new, self.d / "v-repo", HashEncoder(), log=quiet)
        shards = [{p.name: sha256_file(p) for p in sorted((self.d / v).rglob("*.npy"))} for v in ("v-labs", "v-repo")]
        self.assertEqual(*shards)
        self.assertEqual(len(shards[0]), 3)
        self.assertEqual(len(fx.QUERIES), 20)
        n = 0
        for vm in ("two_stage", "fp16"):
            a = self.v2.SearchEngineV2(old, encoder=HashEncoder(), vector_dir=self.d / "v-labs", archive_db=self.d / "a.db", vector_mode=vm)
            b = search.SearchEngineV2(new, encoder=HashEncoder(), vector_dir=self.d / "v-repo", archive_db=self.d / "a.db", vector_mode=vm)
            self.addCleanup(a.close)
            self.addCleanup(b.close)
            for q in fx.QUERIES:
                for kw in ({}, {"mode": "lexical"}, {"mode": "dense"}, {"source_filter": "cc"}, {"source_filter": "sc", "mode": "lexical"}):
                    self.assertEqual(json.dumps(a.rank(q, **kw)), json.dumps(b.rank(q, **kw)), (q, kw))
                    self.assertEqual(a.last_route, b.last_route)
                    n += 1
                self.assertEqual(json.dumps(a.absent(q)), json.dumps(b.absent(q)))
                self.assertEqual(json.dumps(a.proxies(q)), json.dumps(b.proxies(q)))
            for k in ("민법 제454조", "민법 455조", "헌법 제10조", "없는법 제1조", "민법 제458조"):
                self.assertEqual(json.dumps(a.article_lookup(k)), json.dumps(b.article_lookup(k)))
                self.assertEqual(a.statute_lookup(k), b.statute_lookup(k))
            for c in ("2011다90002", "2001다90001", "2006다93010", "2015다99999", "2026다90005", "2019다12345"):
                self.assertEqual(json.dumps(a.case_lookup(c)), json.dumps(b.case_lookup(c)))
        print(f"\n순위 대조 {n}건 같음", file=sys.stderr)


if __name__ == "__main__":
    unittest.main()
