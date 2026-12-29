"""합성 공통지문과 본선반이 이미 강한 질의에서의 본문 보조 색인 시험."""

import contextlib
import sqlite3
import unittest
from unittest import mock

import v03_mutate as mu
from test_v03_harness import V3Base

from oyer_harness import common, indexer, library, search


class SharedTest(unittest.TestCase):
    def test_following_question(self):
        for tag in ("[보기]", "<보기>", "〈보기〉", "<자료>", "<사례>"):
            for ask, polarity in (("위 사례에 관한 설명 중 옳지 않은 것은?", "incorrect"),
                                  ("위 사례에서 계약의 효력은?", "correct")):
                stem = (f"※ 다음 사례에 관한 아래 각 문항에 답하시오.\n{tag}\n甲은 계약을 체결했다.\n"
                        f"*참조 조문: 가상법 제1조\n\n{ask} (다툼이 있는 경우에는 판례에 의함)")
                self.assertEqual(common.ask_sentence(stem), ask)
                self.assertEqual(common.classify_ask(stem), (polarity, None))
                self.assertEqual(common.ask_sentence(stem.replace("\n", "\r\n")), ask)

    def test_box_questions(self):
        box = ("[보기]\nㄱ. 틀린 것은?\n\n ㄴ. 다음의\n계약 효력은?\n\nㄷ. 옳은 것은?"
               "\n\nㄹ. 무엇인가?\n \n*참조 조문\n어떤 경우인가?\n\n甲은 “계약은 유효한가? 답하라”고 했다.")
        with self.assertRaises(ValueError):
            common.ask_sentence(box)
        with self.assertRaises(ValueError):
            common.ask_sentence("<사례>\n계약의 효력은?")
        ask = "다음 <보기> 중 옳은 것은?"
        self.assertEqual(common.ask_sentence(ask + "\n" + box), ask)
        self.assertEqual(common.ask_sentence(box + "\n\n" + ask), ask)


QUERY = "염전 임차인 수문 지붕"
LONG = "주위 사정 " * 55 + QUERY + " 문제를 살피고 " + "이러한 점을 종합하여 " * 30 + "판단한다."


class SentenceTest(V3Base):
    def with_sentence(self, sentence, **kw):
        with contextlib.closing(sqlite3.connect(self.k.archive)) as db, db:
            db.execute("UPDATE decisions SET body=replace(body, '요지만 있는 이유이다.', ?) WHERE case_no='2006다93010'", (sentence,))
        path = self.d / "third.db"
        indexer.build_shelf3(self.k.archive, self.k.exam.cutoff, path)
        return self.lib(retrieval="lexical", shelf3_index=path, **kw)

    def test_off(self):
        plain = self.lib(retrieval="lexical")
        off = self.lib(retrieval="lexical", shelf3_index=None)
        with mock.patch.object(library.Library, "_extra", side_effect=AssertionError):
            before = plain.search(QUERY, tool=True, budget=2400)
            self.assertEqual(before, off.search(QUERY, tool=True, budget=2400))
            top = plain.engine.rank(QUERY, mode="lexical")[:5]
            self.assertEqual(top, off.engine.rank(QUERY, mode="lexical")[:5])
        self.assertEqual(common.sha256_text(common.canon_json(top)), "2624be8611ea16a6d29097c249d1bffdca700f65b5f2f512f678c381ae263e04")
        # 변경 전의 본문, 제목, 발췌 위치, 순위를 포함한 응답 전체.
        self.assertEqual(common.sha256_text(common.canon_json(before)), "fb5bd4fd8c2ec4d6ae17d5a77eab8d3f42783fcbac52428c63f6c52d5d81095e")

    def test_strong_top_five(self):
        plain = self.lib(retrieval="lexical")
        lib = self.with_sentence(LONG)
        top = plain.engine.rank(QUERY, mode="lexical")[:5]
        self.assertEqual(lib.engine.query_cover(top[0]["prec_id"], QUERY), 1.0)
        for budget in (2400, 1900):
            before = plain.search(QUERY, tool=True, budget=budget)
            got = lib.search(QUERY, tool=True, budget=budget)
            self.assertEqual(len(before["results"]), 5)
            self.assertEqual(got["results"][:5], before["results"])
            self.assertTrue(got["text"].startswith("\n".join(x["text"] for x in before["results"]) + "\n[본문 색인]"))
            extra, = got["results"][5:]
            self.assertLessEqual(len(extra["text"]), 320)
            self.assertIn(QUERY, extra["text"])
            self.assertLessEqual(len(got["text"]), budget)
            self.assertEqual(got["headlines"], before["headlines"][:len(got["headlines"])])
            self.assertEqual(len(got["headlines"]) < len(before["headlines"]), budget == 1900)
        self.assertEqual(lib.engine.rank(QUERY, mode="lexical")[:5], top)

    def test_window(self):
        lib = self.with_sentence(LONG)
        extra = lib._extra(QUERY, 115, set(), strict_cover=True)
        self.assertLessEqual(len(extra["text"]), 115)
        e, = extra["excerpts"]
        self.assertFalse(e["full"])
        self.assertIn(QUERY, e["text"])
        self.assertIn("(앞 줄임)… " + e["text"] + " …(잘림)", extra["text"])
        body = lib._shown3[extra["case_no"]]["body"]
        self.assertEqual(body[e["start"]:e["stop"]], e["text"])
        self.assertIsNone(lib._extra(QUERY, 115, {e["chunk"]}, strict_cover=True))
        for budget in (1, 55, 100, 200, 300, 500):
            self.assertLessEqual(len(lib.search(QUERY, tool=True, budget=budget)["text"]), budget)

    def test_one_sentence(self):
        lib = self.with_sentence("염전 임차인 문제이다. 수문 지붕 문제이다.")
        for q in (QUERY, "염전 임차인 염전 임차인"):
            self.assertIsNone(lib._extra(q, 320, set(), strict_cover=True))
            self.assertIsNotNone(lib._extra(q, 320, set()))

    def test_threshold(self):
        lib = self.with_sentence(QUERY + " 물레방아 수선 비용 문제이다.")
        q = QUERY + " 물레방아 수선 비용 매도인 홍수 계약"
        self.assertIsNotNone(lib._extra(q + " 계약", 320, set(), strict_cover=True))
        self.assertIsNone(lib._extra(q.replace("비용", "면책"), 320, set(), strict_cover=True))

    def test_visible_hits(self):
        lib = self.with_sentence("염전 임차인 " + "이러한 점을 종합하여 " * 40 + "수문 지붕 문제이다.")
        self.assertIsNone(lib._extra(QUERY, 320, set(), strict_cover=True))
        self.assertFalse(lib._shown3)

    def test_filters(self):
        lib = self.with_sentence(LONG, shelf2_preview=True)
        with mock.patch.object(lib, "_extra", side_effect=AssertionError):
            lib.search(QUERY, tool=True, source_filter="cc", budget=2400)
            lib.search(QUERY, budget=2400)
            got = lib.search("물레방아 바퀴 교체", tool=True, budget=2400)
            self.assertIn("[게재 미확인]", got["text"])


class MutationTest(unittest.TestCase):
    def test_guards(self):
        engine = search.SearchEngineV2
        cases = [
            (common, "ask_sentence", "for box in boxes:", "for box in ():", "SharedTest.test_following_question"),
            (common, "ask_sentence", "box)[1:]", "box)[0:]", "SharedTest.test_box_questions"),
            (common, "ask_sentence", r"[ㄱ-ㅎ]\s*\.", "누락", "SharedTest.test_box_questions"),
            (common, "ask_sentence", r"\*\s*참조", "누락", "SharedTest.test_box_questions"),
            (library.Library, "search", "if self.shelf3 else None", "", "SentenceTest.test_off"),
            (engine, "search_precedents", "if shelf3 and", "if shelf3 and not items and", "SentenceTest.test_strong_top_five"),
            (engine, "search_precedents", "heads.pop()", "heads.pop(0)", "SentenceTest.test_strong_top_five"),
            (engine, "search_precedents", "items.append(extra)", "items[4:] = [extra]", "SentenceTest.test_strong_top_five"),
            (engine, "search_precedents", "lines.append(extra[\"text\"])", 'lines[4:] = [extra["text"]]', "SentenceTest.test_strong_top_five"),
            (engine, "search_precedents", ' and source_filter != "cc"', "", "SentenceTest.test_filters"),
            (engine, "search_precedents", " and not preview:", ":", "SentenceTest.test_filters"),
            (library.Library, "_extra", "min(room, 320)", "room", "SentenceTest.test_strong_top_five"),
            (library.Library, "_extra", "min(room, 320)", "320", "SentenceTest.test_window"),
            (library.Library, "_extra", "len(wanted) < 3", "False", "len(hits) < 3", "False", "SentenceTest.test_one_sentence"),
            (library.Library, "_extra", "self._tok3(body[a:b])", "self._tok3(body)", "SentenceTest.test_one_sentence"),
            (library.Library, "_extra", "< 0.70", "<= 0.70", "SentenceTest.test_threshold"),
            (library.Library, "_extra", "< 0.70", "< 0.60", "SentenceTest.test_threshold"),
            (library.Library, "_extra", "hits.intersection_update", "hits.intersection", "SentenceTest.test_visible_hits"),
            (library.Library, "_extra", '"full": (start, stop) == (a, b)', '"full": True', "SentenceTest.test_window"),
        ]
        mu.check(self, __name__, [(row[2], lambda row=row: mu.source(*row[:-1]), [row[-1]]) for row in cases])
