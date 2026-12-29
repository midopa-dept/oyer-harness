"""새 색인(legal_search)·아카이브·기존 자료 DB(legal_sensory)를 한 얼굴로 묶는다. 모델을 부르지 않는다.

찾는 차례
  조문         색인(법령 기준일의 문언) → 기존 DB(시행일을 확인하지 않았다는 주의를 붙인다) → 없음
  조문 검색    기존 DB 가 있으면 그것, 없으면 색인의 조문 검색표. 글은 언제나 위 차례로 다시 읽는다
  판례 본문    색인 → 아카이브(선고일 < cutoff) → 기존 DB
  형식규칙     기존 DB 에만 있다. 없으면 빈 목록이다
색인·기존 DB·벡터가 회차와 맞지 않으면 만들지 않는다(LibraryError). 벡터가 없다고 어휘 검색으로 내려가지 않는다.
"""

from __future__ import annotations

import contextlib
import copy
import json
import functools
import pathlib
import sqlite3

from . import indexer as bi
from . import textindex as ix
from .common import canon_law, case_list, find_cases, law_domain, quote_check, sha256_text
from .corpus import check_path, db_cutoff, ro
from .search import HEADLINES, SearchEngineV2
from .tools import RULE_KINDS, Corpus
from .vectors import IndexMismatch

RETRIEVALS = ("lexical", "adaptive")
ALL = 1 << 30
ITEM_CHARS = 700  # v0.2 도구가 판례 하나에 싣는 글자(650)에 맞춘 발췌 자리


class LibraryError(ValueError):
    """색인·벡터·기존 DB 가 회차나 서로와 맞지 않는다."""


class Library(Corpus):
    """Corpus 와 같은 조회를 새 색인으로 답한다. 기존 ToolBox 와 v0.2 하네스가 고치지 않고 그대로 쓴다."""

    def __init__(self, index, *, base=None, vectors=None, encoder=None, archive=None, cutoff: str, law_as_of: str, retrieval: str = "adaptive",
                 shelf2_preview: bool = False, shelf3_index=None, **engine):
        if retrieval not in RETRIEVALS:
            raise LibraryError(f"retrieval 은 {RETRIEVALS} 가운데 하나다")
        if retrieval == "adaptive" and (vectors is None or encoder is None):
            raise LibraryError("adaptive 에는 벡터와 부호기가 있어야 한다")
        self.cutoff, self.law_as_of, self.retrieval, self.archive = cutoff, law_as_of, retrieval, pathlib.Path(archive) if archive else None
        self.base = self.engine = self.live = self.shelf3 = None
        self.shelf2_preview = shelf2_preview
        self._shown3 = {}
        try:
            with_vectors = {"encoder": encoder, "vector_dir": vectors} if retrieval == "adaptive" else {}
            self.engine = SearchEngineV2(index, archive_db=self.archive, **with_vectors, **engine)
            for name, have, want in (("상한", self.engine.cutoff, cutoff), ("법령 기준일", self.engine.law_as_of, law_as_of)):
                if have != want:
                    raise LibraryError(f"색인의 {name} {have} 이 회차의 {want} 와 다르다")
            if shelf3_index:
                self.shelf3 = ro(check_path(shelf3_index))
                self.shelf3.row_factory = sqlite3.Row
                if dict(self.shelf3.execute("SELECT key,value FROM meta")).get("cutoff") != cutoff:
                    raise LibraryError("본문 색인의 상한이 회차와 다르다")
                if self.shelf3.execute("SELECT 1 FROM cases WHERE day>=? LIMIT 1", (cutoff,)).fetchone():
                    raise LibraryError("본문 색인에 상한 밖 판결이 있다")
                self._tok3 = ix.Tokenizer(use_kiwi=False)
            if self.archive:
                self._archive_rows("SELECT 1 FROM decision_case_nos JOIN decisions USING(decision_id) LIMIT 1")
            if base:
                with contextlib.closing(ro(base)) as db:
                    made = db_cutoff(db)
                if made > cutoff:
                    raise LibraryError(f"기존 DB 의 상한 {made} 이 회차의 상한 {cutoff} 보다 늦다")
                self.base = Corpus(base, cutoff=made)
        except (IndexMismatch, ValueError, KeyError, OSError, sqlite3.DatabaseError) as e:
            self.close()
            raise e if isinstance(e, LibraryError) else LibraryError(str(e)) from None
        self.db = self.engine.db
        self.laws = sorted({r[0] for r in self.db.execute("SELECT DISTINCT law FROM statutes")} | set(self.base.laws if self.base else ()))
        self._rows: dict[str, dict | None] = {}

    def close(self) -> None:
        for x in (self.engine, self.base, self.shelf3):
            if x is not None:
                x.close()

    def _archive_rows(self, sql: str, *a) -> list:
        db = ro(self.archive)
        try:
            return db.execute(sql, a).fetchall()
        finally:
            db.close()

    # ---------- 낱말 ----------

    def df(self, table: str, term: str) -> int:
        return self.engine.df(term)

    def idf(self, table: str, term: str) -> float:
        return self.engine.idf(term)

    # ---------- 조문 ----------

    def resolve_law(self, name: str) -> str | None:
        return self.engine.resolve_law(name) or self.engine.resolve_law(canon_law(str(name))) or (self.base.resolve_law(name) if self.base else None)

    def _base_law(self, law: str) -> str:
        return (self.base.resolve_law(law) if self.base else None) or law

    @staticmethod
    def _from_base(r) -> dict:
        r = dict(r)
        return {**r, "origin": "base", "timing": r["timing"] if r["timing"] in ("after", "check") else "base"}

    def statute(self, law: str, article: str) -> dict | None:
        r = self.db.execute("SELECT law, article, sort, title, body FROM statutes WHERE law=? AND article=?", (self.engine.resolve_law(law) or law, article)).fetchone()
        if r:
            return {**dict(r), "origin": "index", "timing": "ok"}
        r = self.base.statute(self._base_law(law), article) if self.base else None
        return self._from_base(r) if r else None

    def neighbors(self, row) -> list:
        """같은 법의 앞뒤 조문. 두 자료에 나뉘어 있으면 더 가까운 쪽이다."""
        found = []
        for op, way, near in (("<", "DESC", max), (">", "ASC", min)):
            got = [{**dict(r), "origin": "index", "timing": "ok"} for r in self.db.execute(
                f"SELECT law, article, sort, title, body FROM statutes WHERE law=? AND sort{op}? ORDER BY sort {way} LIMIT 1", (self.engine.resolve_law(row["law"]) or row["law"], row["sort"]))]
            if self.base:
                got += [self._from_base(r) for r in self.base.neighbors({"law": self._base_law(row["law"]), "sort": row["sort"]}) if (r["sort"] < row["sort"]) == (op == "<")]
            if got:
                found.append(near(got, key=lambda r: r["sort"]))
        return found

    @functools.lru_cache(maxsize=4096)  # noqa: B019
    def _law_hits(self, term: str) -> frozenset:
        return frozenset(r[0] for r in self.db.execute("SELECT rowid FROM statutes_fts WHERE statutes_fts MATCH ?", ('"' + term.replace('"', '""') + '"',)))

    def search_statutes(self, query: str, *, law: str | None = None, limit: int = 5, subject: str | None = None, min_cover: float = 0.0) -> list[tuple[float, dict]]:
        if self.base:
            rows = self.base.search_statutes(query, law=self._base_law(law) if law else None, limit=limit, subject=subject, min_cover=min_cover)
            return [(s, self.statute(r["law"], r["article"]) or self._from_base(r)) for s, r in rows]
        if not self.engine.has_statutes_fts:
            return []
        import math
        n = max(1, self.db.execute("SELECT count(*) FROM statutes").fetchone()[0])
        ts = [t for t in dict.fromkeys(self.engine.tok(query)) if len(t) > 1]
        weight = {t: max(0.1, math.log((n + 1) / (len(self._law_hits(t)) + 0.5))) for t in ts}
        total, out = sum(weight.values()), []
        for x in self.engine.statute_search(query, law=law, limit=max(20, limit)):
            r = self.db.execute("SELECT id, law, article FROM statutes WHERE statute_key=?", (x["statute_key"],)).fetchone()
            s = sum(w for t, w in weight.items() if r["id"] in self._law_hits(t))
            if total and s / total > min_cover:
                out.append((s * (0.3 if subject and law_domain(r["law"]) != subject else 1.0), self.statute(r["law"], r["article"])))
        return sorted(out, key=lambda x: -x[0])[:limit]  # 점수가 같으면 검색 순서

    # ---------- 판례 ----------

    def _hidden(self, no: str) -> bool:
        """아카이브가 상한 뒤 선고로 아는 번호이거나, 그런 번호와 한 판결로 묶인 번호. 기존 DB 에 다른 날짜로 있어도 내지 않는다."""
        return bool(self.archive and self._archive_rows("""SELECT 1 FROM decision_case_nos n JOIN decision_case_nos a ON a.decision_id=n.decision_id JOIN decision_case_nos m ON m.case_no=a.case_no
          JOIN decisions x ON x.decision_id=m.decision_id WHERE n.case_no=? AND x.decision_date>=? LIMIT 1""", no, self.cutoff))

    def precedent(self, case_no: str) -> dict | None:
        """{case_no, court, decided_on, case_name, holdings, summary, body, status, overruled_by}."""
        no = (find_cases(str(case_no)) or case_list(str(case_no)) or [str(case_no).strip()])[0]
        if no in self._shown3:
            return self._shown3[no]
        if no not in self._rows:
            if len(self._rows) > 256:
                self._rows.clear()
            self._rows[no] = self._precedent(no)
        return self._rows[no]

    def _precedent(self, no: str) -> dict | None:
        r = self.engine.case_lookup(no, max_chars=ALL)
        if r["status"] not in ("index", "archive"):
            b = self.base.precedent(no) if self.base and not self._hidden(no) else None
            return {**dict(b), "status": "base", "overruled_by": []} if b else None
        sec = ix.sections(r["text"])
        part = lambda k: r["text"][slice(*sec[k])] if k in sec else None  # noqa: E731
        return {"case_no": r["case_no"], "court": r["court"], "decided_on": r["decided_on"], "case_name": r["case_name"] or "", "holdings": part("판시사항"), "summary": part("판결요지"),
                "body": r["text"], "status": r["status"], "overruled_by": r.get("overruled_by", [])}

    def is_blocked(self, case_no: str) -> bool:
        return bool(self.base and self.base.is_blocked(case_no))

    def for_question(self):
        """연결은 공유하되 보조 색인에서 꺼낸 원문은 이 문항의 도구에만 보인다."""
        if self.shelf3 is None:
            return self
        view = copy.copy(self)
        view._shown3 = {}
        return view

    def _extra(self, query, room, shown, *, strict_cover=False):
        words = self._tok3(query)
        wanted = set(words)
        if not words or room < 1 or (strict_cover and len(wanted) < 3):
            return None
        sql = """SELECT s.id AS sid,s.start,s.stop,s.opinion,c.* FROM body_fts
                 JOIN sentences s ON s.id=body_fts.rowid JOIN cases c ON c.id=s.pid
                 WHERE body_fts MATCH ? AND c.day<? AND s.opinion IN ('법정의견','다수의견')
                 ORDER BY rank,s.id LIMIT 30"""
        for r in self.shelf3.execute(sql, (self.engine._match(words), self.cutoff)):
            chunk = -r["sid"]  # 본 색인 청크 번호는 양수다
            nos = find_cases(r["case_no"])
            if chunk in shown or not nos or r["source_key"] != f"precedent:{r['case_no']}":
                continue
            if any(self.db.execute("SELECT 1 FROM case_nos WHERE case_no=?", (no,)).fetchone() or self._hidden(no) or self.is_blocked(no) for no in nos):
                continue
            body, a, b = r["body"], r["start"], r["stop"]
            if not (0 <= a < b <= len(body)) or sha256_text(body) != r["body_sha256"]:
                continue
            changes = json.loads(r["overruled_before_cutoff"])
            head = f"[본문 색인] {r['source_key']} · {bi.SC} {r['day']}"
            if changes:
                head += f"\n[⚠️ 판례변경됨: {', '.join(changes)}] 바꾼 판결을 먼저 읽는다"
            record = {"case_no": r["case_no"], "court": bi.SC, "decided_on": r["day"], "case_name": r["case_name"] or "",
                      "status": "shelf3", "overruled_by": changes, "excluded": json.loads(r["excluded"]), "body": body, "summary": None, "holdings": None}
            if any(i < b and j > a for i, j, _ in record["excluded"]):
                continue
            # 한 행은 한 문장이다. 잘라 실을 때도 실제로 보인 낱말만 센다.
            width = min(room, 320) - len(head) - 1
            if width < min(20, b - a):
                continue
            span = {"start": a, "stop": b, "room": width}
            start, stop, front, back = self.engine._marked_window(body, span, words, {})
            excerpt = body[start:stop]
            if strict_cover:
                hits = wanted.intersection(self._tok3(body[a:b]))
                if (start, stop) != (a, b):
                    hits.intersection_update(self._tok3(excerpt))
                if len(hits) < 3 or len(hits) / len(wanted) < 0.70:
                    continue
            text = head + "\n" + front + excerpt + back
            self._shown3.update(dict.fromkeys(nos, record))
            e = {"chunk": chunk, "start": start, "stop": stop, "text": excerpt, "label": "[본문 색인]", "is_law": True, "opinion": r["opinion"], "full": (start, stop) == (a, b)}
            return {"case_no": r["case_no"], "court": bi.SC, "decided_on": r["day"], "source_key": r["source_key"], "shelf": 3, "text": text, "excerpts": [e]}
        return None

    def search(self, query: str, *, tool: bool = False, **kw) -> dict:
        if tool:
            kw.update(shelf2_preview=self.shelf2_preview, shelf3=self._extra if self.shelf3 else None)
        return self.engine.search_precedents(query, mode=self.retrieval, **kw)

    def search_precedents_with_cover(self, query: str, limit: int | None = 5, min_cover: float = 0.0) -> list[tuple[float, float, dict]]:
        """v0.2 가 부르는 꼴. 차례는 새 순위를 따르고, 점수는 맞은 낱말 IDF 의 합(v0.2 의 문턱과 같은 크기), summary 는 새 발췌다."""
        if not query.strip():
            return []
        n = HEADLINES if limit is None else min(HEADLINES, 2 * limit)
        ts, miss = self.engine.query_terms(query)
        total = sum(self.engine.idf(t) for t in (*ts, *miss))
        out, kept = [], set()
        for x in self.search(query, limit=n, budget=n * ITEM_CHARS, tail=(0, 0))["results"]:
            row = self.precedent(x["case_no"])
            text = "\n".join(e["text"] for e in x["excerpts"] if e["is_law"])
            cover = self.engine.query_cover(self.engine.db.execute("SELECT prec_id FROM case_nos WHERE case_no=?", ((case_list(x["case_no"]) or [x["case_no"]])[0],)).fetchone()[0], query)
            if text and (cover > min_cover or x.get("changes") in kept):  # 바꾼 판결은 바뀐 판결을 따라 들어온다
                kept.add(x["source_key"])
                name = f"{row['case_name']} {x['warning']}".strip() if "warning" in x else row["case_name"]
                out.append((cover * total, cover, {**row, "case_name": name, "summary": text}))
        return out[:limit]

    # ---------- 인용 검사 ----------

    def not_law_spans(self, case_no: str) -> list[tuple[int, int, str]]:
        """판결 본문에서 법정·다수의견이 아닌 자리 [(시작, 끝, 의견)]."""
        r = self.precedent(case_no)
        if r is None:
            return []
        if r["status"] == "shelf3":
            return r["excluded"]
        if r["status"] == "index":
            return [tuple(x) for x in self.db.execute("SELECT start, stop, opinion_type FROM chunks WHERE is_law=0 AND prec_id=(SELECT id FROM precedents WHERE case_no=?) ORDER BY start, stop", (r["case_no"],))]
        body = r["body"]
        parts = ix.chunk_cc(body) if r["court"] == bi.CC else ix.chunk(body, ix.is_en_banc(body))
        return [(c.start, c.stop, c.opinion) for c in (bi.not_law(c, body) for c in parts) if c.opinion not in bi.MAIN]

    def dissent_of(self, case_no: str, quote: str) -> str | None:
        """이 인용문이 법정·다수의견 아닌 곳에만 있으면 그 의견의 이름."""
        r = self.precedent(case_no)
        spans = self.not_law_spans(case_no)
        if not r or not spans or not quote_check(r["body"], quote)["ok"]:
            return None
        rest, at = [], 0
        for a, b, _ in spans:
            rest.append(r["body"][at:max(at, a)])
            at = max(at, b)
        if quote_check("\0".join([*rest, r["body"][at:]]), quote)["ok"]:
            return None
        # 토막의 경계에 걸친 인용은 처음 겹치는 의견으로 본다
        s, e = quote_check(r["body"], quote)["span"]
        return next((op for a, b, op in spans if a < e and s < b), spans[0][2])

    # ---------- 형식규칙 ----------

    def rule(self, rule_id: str):
        return self.base.rule(rule_id) if self.base else None

    def rule_articles(self, r) -> set[tuple[str, str]]:
        """이 규칙이 다루는 (법, 조)."""
        return {(self.resolve_law(law) or law, art) for law, art in self.base.db.execute("SELECT law, article FROM rule_articles WHERE rule_id=?", (r["id"],)) if law} if self.base else set()

    def match_rules(self, query: str, articles: dict[tuple, float] | None = None, *, subject: str | None = None, limit: int = 5, kinds=RULE_KINDS, min_cover: float = 0.15, strict: bool = False):
        if not self.base:
            return []
        return self.base.match_rules(query, {(self._base_law(law), art): w for (law, art), w in (articles or {}).items()}, subject=subject, limit=limit, kinds=kinds, min_cover=min_cover, strict=strict)
