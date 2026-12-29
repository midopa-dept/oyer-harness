"""검색기와 벡터 저장소의 시험. 망·모델·MPS 없음. 해시 부호기를 쓴다."""

import contextlib
import hashlib
import io
import json
import pathlib
import shutil
import sqlite3
import sys
import unittest
from unittest import mock

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import test_v03_index as ti  # noqa: E402
import v03_mutate as mu  # noqa: E402
from v03_fixture import REV, SPEC  # noqa: E402

from oyer_harness import archive as ar  # noqa: E402
from oyer_harness import indexer as bi  # noqa: E402
from oyer_harness import search as v2  # noqa: E402
from oyer_harness import vectors as vec  # noqa: E402

quiet = ti.quiet


class HashEncoder(vec.Encoder):
    """글자 3-그램을 256차원에 흩뿌린다. 뜻은 없지만 결정적이고, 글이 비슷하면 벡터도 비슷하다."""

    name, revision, pooling, query_prompt, dim, max_tokens, takes_batch = SPEC["model"], REV, "cls", "", 256, 512, True

    def __init__(self):
        self.seen: list[str] = []
        self.batches: list[int] = []

    def encode(self, texts, kind="passage", batch=16):
        self.seen += texts
        self.batches.append(batch)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = "".join(t.split())
            for j in range(max(1, len(t) - 2)):
                h = hashlib.blake2b(t[j:j + 3].encode(), digest_size=4).digest()
                out[i, h[0]] += 1 if h[1] & 1 else -1
        return vec.l2_normalize(out)


class SearchBase(ti.Base):
    def engine(self, **kw):
        if not (self.d / "i.db").exists():
            self.build()
        e = v2.SearchEngineV2(self.d / "i.db", **kw)
        self.addCleanup(e.close)
        return e

    def vectors(self, enc=None, **kw):
        if not (self.d / "i.db").exists():
            self.build()
        return vec.build_vectors(self.d / "i.db", self.d / "v", enc or HashEncoder(), log=quiet, **kw)


class SearchTest(SearchBase):
    def test_overruled_comes_with_its_successor(self):
        r = self.engine().search_precedents("보리밭 사용권 양도 서면 동의", limit=3, budget=3000)
        by = {x["case_no"]: x for x in r["results"]}
        self.assertIn("\n[⚠️ 판례변경됨: 2011다90002] 바꾼 판결을 먼저 읽는다\n", by["2001다90001"]["text"])
        self.assertEqual(by["2001다90001"]["overruled_by"], ["2011다90002"])
        self.assertIn("2011다90002", by)
        self.assertNotIn("warning", by["2011다90002"])

    def test_one_seat_goes_to_the_successor(self):
        r = self.engine().search_precedents("언제나 밭 주인의 서면 동의", limit=1, budget=3000)
        self.assertEqual([x["case_no"] for x in r["results"]], ["2011다90002"])

    def test_dissent_is_blocked_and_labelled(self):
        e = self.engine()
        r = e.search_precedents("보리밭 사용권 일신전속 허수아비 논증", budget=3000)
        x = next(x for x in r["results"] if x["case_no"] == "2011다90002")
        self.assertTrue(all(p["is_law"] for p in x["excerpts"]))
        self.assertNotIn("허수아비 논증", x["text"])
        r = e.search_precedents("보리밭 사용권 일신전속 허수아비 논증 반대의견", budget=3000)
        x = next(x for x in r["results"] if x["case_no"] == "2011다90002")
        self.assertIn("허수아비 논증", x["text"])
        for p in x["excerpts"]:
            self.assertEqual(p["is_law"], "판례 아님" not in p["label"])
        self.assertIn("[반대의견 — 판례 아님]", x["text"])

    def test_weight_lowers_dissent(self):
        """같은 글이면 반대의견의 점수가 0.3 배다."""
        e = self.engine()
        q = "허수아비 논증"
        low = next(x for x in e.lexical_rank(q, fusion=("chunks", 0)) if e.rows[x["prec_id"]]["case_no"] == "2011다90002")["score"]
        full = next(x for x in e.lexical_rank(q, fusion=("chunks", 0), separate=True) if e.rows[x["prec_id"]]["case_no"] == "2011다90002")["score"]
        self.assertAlmostEqual(low, 0.3 * full, places=6)

    def test_source_filter_and_number(self):
        e = self.engine()
        self.assertEqual({x["court"] for x in e.search_precedents("놀이의 자유 보리밭", source_filter="cc", budget=3000)["results"]}, {ar.CC})
        self.assertEqual({x["court"] for x in e.search_precedents("놀이의 자유 보리밭", source_filter="sc", budget=3000)["results"]}, {ar.SC})
        self.assertEqual(e.search_precedents("2021다90003 판결의 보리밭", budget=3000)["results"][0]["case_no"], "2021다90003")

    def test_budget_and_shares(self):
        e = self.engine()
        for budget in (400, 900, 3000):
            r = e.search_precedents("연날리기 금지조항 놀이의 자유 보리밭 사용권 양도 물레방아 공동 사용자", budget=budget)
            self.assertGreaterEqual(len(r["results"]) + len(r["headlines"]), 1 if budget == 400 else 4)
            self.assertLessEqual(len(r["text"]), budget)
        self.assertGreaterEqual(len(r["results"]), 4)
        for x in r["results"]:
            body, = self.q("SELECT body FROM precedents WHERE case_no=?", x["case_no"])[0]
            for p in x["excerpts"]:
                self.assertEqual(p["text"], body[p["start"]:p["stop"]])

    def test_proxy_and_absent_signals(self):
        e = self.engine()
        r = e.search_precedents("물레방아 공동 사용자의 수로 흙을 치울 의무 (민법 제454조)", budget=3000)
        self.assertEqual([(p["case_no"], p["quoted_by"]) for p in r["proxy_holdings"]], [("2015다99999", "precedent:2021다90003")])
        self.assertIn("재인용", r["proxy_holdings"][0]["label"])
        got = {x["case_no"]: x for x in r["known_absent"]["items"]}
        self.assertEqual(got["2012다90004"]["source_seq"], "779")
        self.assertIn("2015다99999", got)
        self.assertIn("재인용(원문 없음): 2015다99999", r["text"])
        self.assertRegex(r["text"], r"본문 없음: .*2015다99999\(인용 1회\)")

    def test_article_lookup(self):
        e = self.engine()
        for form in ("민법 제454조", "민법 454조", "민법제454조"):
            r = e.article_lookup(form)
            self.assertEqual([x["case_no"] for x in r["issues"]], ["2011다90002", "2025다90006", "2021다90003", "2001다90001"])
        self.assertEqual((r["issues"][0]["polarity"], r["absent_cases"], r["statute"]["status"]), ("적극", 1, "ok"))
        self.assertIn("판례변경됨", r["issues"][-1]["warning"])
        self.assertEqual(e.article_lookup("헌법 제10조")["statute_key"], "대한민국헌법 제10조")
        self.assertEqual(e.article_lookup("민법 제455조")["statute"]["status"], "no_text_asof")
        self.assertNotIn("앞으로의", json.dumps(e.statute_lookup("민법 제455조"), ensure_ascii=False))
        self.assertIn("error", e.article_lookup("없는법 제1조"))
        self.assertEqual(len(e.article_lookup("민법 제454조", limit=2)["issues"]), 2)

    def test_case_lookup(self):
        e = self.engine(archive_db=self.arc)
        self.assertEqual(e.case_lookup("2011 다 90002")["status"], "index")
        self.assertIn("label", next(u for u in e.case_lookup("2011다90002")["issues"] if u["opinion"] == "반대의견"))
        self.assertIn("판례변경됨", e.case_lookup("2001다90001")["warning"])
        r = e.case_lookup("2012다90004")
        self.assertEqual((r["status"], r["decided_on"]), ("archive", "2012-02-09"))
        self.assertNotIn("in_gazette", r)
        k = e.case_lookup("2015다99999")
        self.assertEqual((k["status"], len(k["proxy_holdings"])), ("known_absent", 1))
        self.assertEqual(self.engine().case_lookup("2012다90004")["status"], "known_absent")  # 아카이브를 주지 않으면 목록만

    def test_late_case_looks_unknown(self):
        """상한 뒤 판결은 아카이브에 있어도 없는 번호와 똑같은 답이다."""
        e = self.engine(archive_db=self.arc)
        for late in ("2026다90005", "2026다99997", "2025다90007"):
            self.assertEqual(e.case_lookup(late), {**e.case_lookup("2019다12345678"), "case_no": late})
        self.assertEqual(e.absent("2026다90005 판결")["count"], 0)

    def test_archive_overruling_is_cut_too(self):
        """아카이브에서 읽은 판결의 변경 표시도 상한 안 판결이 한 것만."""
        with contextlib.closing(sqlite3.connect(self.arc)) as db, db:
            src, = db.execute("SELECT decision_id FROM decisions WHERE case_no='2026다90005'").fetchone()
            db.execute("INSERT OR IGNORE INTO citation_edges(src_id, dst_case_no, edge_type, basis) SELECT ?, '2012다90004', 'overrules', basis FROM citation_edges LIMIT 1", (src,))
        self.build()
        # Windows에서는 같은 경로에 다시 빌드하기 전에 읽기 연결을 닫아야 한다.
        with contextlib.closing(v2.SearchEngineV2(self.d / "i.db", archive_db=self.arc)) as engine:
            self.assertNotIn("warning", engine.case_lookup("2012다90004"))
        self.build(cutoff="2027-01-01", law_as_of="2027-01-12")
        self.assertEqual(self.q("SELECT overruled_by FROM precedents WHERE case_no='2012다90004'"), [("2026다90005",)])

    def test_refuses_a_wrong_index(self):
        self.build()
        con = sqlite3.connect(self.d / "i.db")
        con.execute("UPDATE precedents SET decided_on='2026-01-01' WHERE case_no='2025다90006'")
        con.commit()
        con.close()
        with self.assertRaises(ValueError), contextlib.closing(v2.SearchEngineV2(self.d / "i.db")):
            pass

    def test_merged_case_with_a_late_number(self):
        """묶인 번호 하나가 상한 뒤 날짜로도 있으면 나머지 번호도 없는 번호와 똑같은 답이다."""
        ti.add_decisions(self.arc, *ti.MERGED)
        e = self.engine(archive_db=self.arc)
        for no in ("2014다96001", "2014다96002"):
            self.assertEqual(e.case_lookup(no), {**e.case_lookup("2019다12345678"), "case_no": no})
        self.assertEqual(e.case_lookup("2012다90004")["status"], "archive")


class VectorTest(SearchBase):
    def test_mapped_shards_close_even_on_partial_load(self):
        self.vectors(shard_rows=5)
        engine = self.engine(encoder=HashEncoder(), vector_dir=self.d / "v")
        handles = [array._mmap for array in engine.dense._map.values()]
        self.assertGreater(len(handles), 1)
        self.assertFalse(any(h.closed for h in handles))
        engine.close()
        self.assertTrue(all(h.closed for h in handles))
        load = np.load
        retained = []

        def fail_second(*args, **kwargs):
            if retained:
                raise OSError("partial load")
            retained.append(load(*args, **kwargs))
            return retained[-1]

        with mock.patch.object(np, "load", side_effect=fail_second), self.assertRaisesRegex(OSError, "partial load"):
            self.engine(encoder=HashEncoder(), vector_dir=self.d / "v")
        self.assertTrue(retained[0]._mmap.closed)

    def test_build_resume_and_formats(self):
        enc = HashEncoder()
        r = self.vectors(enc, shard_rows=5, block=3, max_seconds=0)
        self.assertEqual((r["encoded"], r["complete"], r["stopped"]), (3, False, "시간 상한"))
        with self.assertRaises(vec.IndexMismatch):  # 덜 채운 저장소로는 검색하지 않는다
            self.engine(encoder=HashEncoder(), vector_dir=self.d / "v")
        first = list(enc.seen)
        r = self.vectors(enc, shard_rows=5, block=3)
        self.assertTrue(r["complete"])
        self.assertEqual(len(enc.seen), len(set(enc.seen)))  # 이어서 할 때 같은 글을 다시 부호화하지 않는다
        self.assertTrue(set(first) <= set(enc.seen))
        self.assertEqual((self.vectors(enc)["encoded"], r["stored"]), (0, r["wanted"]))
        s = vec.VectorStore(self.d / "v", SPEC)
        self.addCleanup(s.close)
        f, i, b = (np.load(s.path(1, k)) for k in s.KINDS)
        self.assertEqual((f.dtype, i.dtype, b.dtype, f.shape[1], b.shape[1]), (np.float16, np.int8, np.uint8, 256, 32))
        self.assertGreater(float((vec.l2_normalize(f) * vec.l2_normalize(i)).sum(1).min()), 0.999)
        np.testing.assert_array_equal(np.unpackbits(b, axis=1).astype(bool), f > 0)

    def test_wrong_model_is_refused(self):
        self.vectors()
        enc = HashEncoder()
        enc.revision = "e" * 40
        with self.assertRaises(vec.IndexMismatch):
            self.vectors(enc)
        with self.assertRaises(vec.IndexMismatch):
            self.engine(encoder=enc, vector_dir=self.d / "v")

    def test_tampered_shard_is_refused(self):
        self.vectors()
        s = vec.VectorStore(self.d / "v", SPEC)
        p = s.path(1, "int8")
        s.close()
        m = np.load(p)
        m[0, 0] ^= 1
        np.save(p, m)
        with self.assertRaises(vec.IndexMismatch):
            self.engine(encoder=HashEncoder(), vector_dir=self.d / "v")

    def test_shared_between_cutoffs(self):
        """다음 회차 색인은 새 글만 부호화한다."""
        self.vectors()
        self.build("n.db", cutoff="2027-01-01", law_as_of="2027-01-12")
        enc = HashEncoder()
        r = vec.build_vectors(self.d / "n.db", self.d / "v", enc, log=quiet)
        old, new = ({k for k, in self.q("SELECT embed_key FROM chunks", db=n)} for n in ("i.db", "n.db"))
        self.assertEqual((r["encoded"], r["already"]), (len(new - old), len(new & old)))
        self.assertGreater(r["already"], r["encoded"])

    def store_of(self, m):
        """무작위 행렬만으로 만든 Dense."""
        keys = [f"{i:064x}" for i in range(len(m))]
        con = sqlite3.connect(self.d / "r.db")
        con.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, embed_key TEXT)")
        con.executemany("INSERT INTO chunks VALUES(?,?)", enumerate(keys, 1))
        con.commit()
        con.close()
        s = vec.VectorStore(self.d / "rv", SPEC, dim=m.shape[1], create=True)
        self.addCleanup(s.close)
        for i in range(0, len(m), 700):
            s.add(keys[i:i + 700], m[i:i + 700])
        return vec.Dense(self.d / "r.db", s)

    def test_two_stage_matches_exhaustive(self):
        rng = np.random.default_rng(7)
        centers = rng.standard_normal((40, 256))
        m = vec.l2_normalize(centers[rng.integers(0, 40, 2000)] + 0.6 * rng.standard_normal((2000, 256)))
        d = self.store_of(m)
        same = 0
        for i in range(0, 2000, 40):
            q = vec.l2_normalize(m[i] + 0.02 * rng.standard_normal(256))
            exact = [int(j) for j in np.argsort(-(m @ q.reshape(-1)), kind="stable")[:10]]
            full, two = (d.top(q, 10, mode=x) for x in ("fp16", "two_stage"))
            self.assertEqual(full[0][0], i)
            self.assertEqual(two[0][0], i)
            self.assertGreaterEqual(len({j for j, _ in full} & set(exact)), 9)
            same += len({j for j, _ in two} & set(exact))
        self.assertGreaterEqual(same / 500, 0.97)

    def test_filter_and_ties(self):
        m = np.ones((10, 256), dtype=np.float32) / 16
        d = self.store_of(m)
        ok = np.arange(10) >= 4
        for mode in v2.VECTOR_MODES:
            self.assertEqual([i for i, _ in d.top(m[0], 3, mode=mode)], [0, 1, 2])
            self.assertEqual([i for i, _ in d.top(m[0], 3, ok=ok, mode=mode)], [4, 5, 6])
            w = np.where(np.arange(10) == 0, 0.3, 1.0).astype(np.float32)
            self.assertNotIn(0, [i for i, _ in d.top(m[0], 9, weight=w, mode=mode)])

    def test_adaptive_search_and_small_batches(self):
        self.vectors()
        enc = HashEncoder()
        e = self.engine(encoder=enc, vector_dir=self.d / "v")
        r = e.search_precedents("연날리기 금지조항은 놀이의 자유를 침해하지 아니한다 바람을 타고 나는 연", budget=700)
        self.assertEqual(r["results"][0]["case_no"], "2015헌바9001")
        self.assertIsNotNone(r["route"])
        self.assertGreater(e.last_encoded, 0)
        self.assertLessEqual(e.last_encoded, v2.SENTENCE_CAP)
        self.assertLessEqual(len(enc.seen) - 1, v2.SENTENCE_CAP)  # 질의 하나와 발췌 문장뿐이다. 청크를 다시 부호화하지 않는다
        self.assertLessEqual(max(enc.batches[1:]), 8)
        for mode in v2.MODES:
            self.assertTrue(e.search_precedents("보리밭 사용권", mode=mode, budget=3000)["results"])
        self.assertTrue(all(e.rows[x["prec_id"]]["court"] == ar.CC for x in e.rank("보리밭", mode="dense", source_filter="cc")))

    def test_lexical_only_without_vectors(self):
        e = self.engine()
        self.assertEqual(e.search_precedents("보리밭", budget=3000)["mode"], "lexical")
        with self.assertRaises(vec.IndexMismatch):
            e.rank("보리밭", mode="dense")


    def test_pack_without_fp16(self):
        """int8 과 bin 만 받은 저장소로도 검색한다. 대조용 fp16 을 달라고 하면 거절한다."""
        self.vectors()
        q = "연날리기 금지조항은 놀이의 자유를 침해하지 아니한다"
        full = self.engine(encoder=HashEncoder(), vector_dir=self.d / "v").search_precedents(q, budget=3000)["text"]
        # Windows cannot rename files still memory-mapped by the first engine.
        partial = self.d / "partial"
        shutil.copytree(self.d / "v", partial, ignore=shutil.ignore_patterns("*.fp16.npy"))
        self.assertEqual(self.engine(encoder=HashEncoder(), vector_dir=partial).search_precedents(q, budget=3000)["text"], full)
        with self.assertRaises(vec.IndexMismatch):
            self.engine(encoder=HashEncoder(), vector_dir=partial, vector_mode="fp16")


class CliTest(SearchBase):
    def cli(self, model):
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
            return vec.main(["--index", str(self.d / "i.db"), "--vectors", str(self.d / "v"), "--model", str(model)]), err.getvalue()

    def test_index_without_embed_spec(self):
        self.build()
        with contextlib.closing(sqlite3.connect(self.d / "i.db")) as con, con:
            con.execute("DELETE FROM meta WHERE key='embed_spec'")
        code, said = self.cli(self.d / "m")
        self.assertEqual((code, said.strip()), (2, "색인에 embed_spec 이 없다"))
        with self.assertRaises(vec.IndexMismatch):
            self.vectors()

    def test_cache_folder_commit_and_name(self):
        """HF 캐시의 폴더는 경로가 이름과 커밋을 말한다. 링크로 가리켜도 같다."""
        self.build()
        made = []
        with mock.patch.object(vec, "LocalEncoder", lambda model, **kw: made.append(kw) or HashEncoder()):
            for name, rev, want in (("mock--hash", REV, 0), ("mock--hash", "f" * 40, 2), ("other--hash", REV, 2)):
                p = self.d / f"models--{name}" / "snapshots" / rev
                p.mkdir(parents=True)
                link = self.d / f"link-{name}-{rev[:4]}"
                paths = [p]
                with self.subTest(path="symlink"):
                    try:
                        link.symlink_to(p, target_is_directory=True)
                    except OSError as exc:
                        if getattr(exc, "winerror", None) != 1314:
                            raise
                        self.skipTest("Windows symlink privilege unavailable")
                    paths.append(link)
                for path in paths:
                    with self.subTest(path.name):
                        code, said = self.cli(path)
                        self.assertEqual(code, want, said)
                        self.assertEqual("다르다" in said, want == 2)
        self.assertEqual([k["revision"] for k in made], [REV] * len(paths))

    def test_model_folder_commit(self):
        """모델 폴더의 커밋이 색인의 것과 다르면 모델을 열기 전에 멈춘다."""
        self.build()
        p = self.d / "m" / ".cache" / "huggingface" / "download"
        p.mkdir(parents=True)
        (p / "model.safetensors.metadata").write_text("f" * 40 + "\netag\n1\n", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(vec.main(["--index", str(self.d / "i.db"), "--vectors", str(self.d / "v"), "--model", str(self.d / "m")]), 2)
        self.assertIn("커밋", err.getvalue())


class RouteTest(unittest.TestCase):
    def test_slot_merge(self):
        self.assertEqual(v2.slot_merge([1, 2, 3, 4, 5], [9, 8, 1]), [1, 2, 3, 9, 4, 5, 8])
        self.assertEqual(v2.slot_merge([], [1, 2]), [1, 2])

    def test_route_query(self):
        for q, cover, want in (("2011다90002 판결은 무엇을 말하는가 알려 달라", 0.0, "lexical"), ("보리밭 사용권 양도", 0.0, "lexical"), ("민법 제454조에 따른 동의가 있어야 하는지", 0.0, "lexical"),
                               ("보리밭을 쓸 권리를 남에게 넘기려면 주인의 허락을 받아야 하는가", 0.7, "lexical"), ("보리밭을 쓸 권리를 남에게 넘기려면 주인의 허락을 받아야 하는가", 0.3, "dense")):
            self.assertEqual(v2.route_query(q, cover)[0], want, q)


E2 = v2.SearchEngineV2
MUTANTS = [
    ("아카이브 조회의 두 날짜", lambda: mu.source(E2, "_from_archive", "x.decision_date >= ?", "x.decision_date >= ? AND 0"), ["SearchTest.test_late_case_looks_unknown"]),
    ("묶인 번호의 두 날짜", lambda: mu.source(E2, "_from_archive", "m.case_no=a.case_no", "m.case_no=a.case_no AND m.case_no=n.case_no"), ["SearchTest.test_merged_case_with_a_late_number"]),
    ("fp16 이 늘 있다고 본다", lambda: mu.source(vec.Dense, "__init__", 'kind == "fp16" and', "False and"), ["VectorTest.test_pack_without_fp16"]),
    ("embed_spec 없는 색인", lambda: mu.source(vec, "index_spec", "if r is None:", "if False:"), ["CliTest.test_index_without_embed_spec"]),
    ("캐시 폴더의 커밋", lambda: mu.source(vec, "local_revision", 'real.name if real.parent.name == "snapshots"', 'None if real.parent.name == "snapshots"'), ["CliTest.test_cache_folder_commit_and_name"]),
    ("캐시 폴더의 이름", lambda: mock.patch.object(vec, "cache_folder", lambda m: None), ["CliTest.test_cache_folder_commit_and_name"]),
    ("판례변경 경고", lambda: mock.patch.object(E2, "warning", lambda self, pid: None), ["SearchTest.test_overruled_comes_with_its_successor"]),
    ("변경한 판결 동반", lambda: mock.patch.object(E2, "_final", lambda self, pid: []), ["SearchTest.test_one_seat_goes_to_the_successor"]),
    ("반대의견 차단", lambda: mu.source(E2, "_best_chunk", "(separate or self.is_law[i - 1])", "True"), ["SearchTest.test_dissent_is_blocked_and_labelled"]),
    ("반대의견 표지", lambda: mu.source(E2, "_parts", 'None if r["is_law"] else', "None if True else"), ["SearchTest.test_dissent_is_blocked_and_labelled"]),
    ("article_lookup 순위", lambda: mu.source(E2, "article_lookup", "ORDER BY m.rank", "ORDER BY m.rank DESC"), ["SearchTest.test_article_lookup"]),
    ("시행 전 문언 안내", lambda: mu.source(E2, "statute_lookup", '"no_text_asof"', '"ok"'), ["SearchTest.test_article_lookup"]),
    ("case_lookup 의 상한", lambda: mu.source(E2, "_from_archive", "d.decision_date < ?", "d.decision_date < ? || 'z'", "not bi.in_time(r[4], self.cutoff)", "False", "x.decision_date >= ?", "x.decision_date >= ? AND 0"), ["SearchTest.test_late_case_looks_unknown"]),
    ("아카이브 변경 표시의 상한", lambda: mu.source(E2, "_from_archive", "s.decision_date < ? AND", "s.decision_date < ? || 'z' AND"), ["SearchTest.test_archive_overruling_is_cut_too"]),
    ("상한 어긋난 색인 거절", lambda: mu.source(E2, "_load", "if self.db.execute(\"SELECT 1 FROM precedents WHERE decided_on>=?", "if False and self.db.execute(\"SELECT 1 FROM precedents WHERE decided_on>=?"), ["SearchTest.test_refuses_a_wrong_index"]),
    ("재인용 표시", lambda: mu.swap(E2, "_proxy", lambda f: lambda self, r: {**f(self, r), "label": ""}), ["SearchTest.test_proxy_and_absent_signals"]),
    ("발췌 예산", lambda: mu.source(E2, "search_precedents", "[int(room * x) for x in w]", "[room for x in w]", "len(text) > budget", "False"), ["SearchTest.test_budget_and_shares"]),
    ("이어서 부호화", lambda: mu.source(vec, "build_vectors", "todo = want - have", "todo = set(want)"), ["VectorTest.test_build_resume_and_formats"]),
    ("덜 찬 저장소 거절", lambda: mu.source(vec.Dense, "__init__", "if lost:", "if False:"), ["VectorTest.test_build_resume_and_formats"]),
    ("샤드 해시", lambda: mock.patch.object(vec.VectorStore, "verify", lambda self, kinds=(): None), ["VectorTest.test_tampered_shard_is_refused"]),
    ("이진 후보 수", lambda: mu.source(vec.Dense, "top", "max(binary_k, k)", "k"), ["VectorTest.test_two_stage_matches_exhaustive"]),
    ("int8 다시 매기기", lambda: mock.patch.object(vec.Dense, "rescore", lambda self, q, idx: -self.hamming(q)[idx].astype(np.float32)), ["VectorTest.test_two_stage_matches_exhaustive"]),
    ("벡터 거르개", lambda: mu.source(vec.Dense, "top", "if ok is not None:", "if False:"), ["VectorTest.test_filter_and_ties"]),
    ("발췌 부호화 상한", lambda: mock.patch.object(v2, "SENTENCE_BATCH", 512), ["VectorTest.test_adaptive_search_and_small_batches"]),
    ("의견 무게(검색)", lambda: mock.patch.object(bi, "WEIGHTS", dict.fromkeys(bi.WEIGHTS, 1.0)), ["SearchTest.test_weight_lowers_dissent"]),
]


class MutationTest(unittest.TestCase):
    def test_each_guard_is_load_bearing(self):
        mu.check(self, __name__, MUTANTS)


if __name__ == "__main__":
    unittest.main()
