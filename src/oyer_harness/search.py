"""검색기: indexer 가 만든 legal_search_<cutoff>.db 를 읽어 쟁점·청크 BM25 와 두 단계 벡터를 합친다. 망을 부르지 않는다.

순위
  - 어휘: 청크 BM25 앞 200개(의견 무게를 곱하고, 판결마다 요지 쪽·이유 쪽 최고점을 합친다)와 쟁점 항목 BM25 앞 100개를 더한다.
  - 벡터: 1비트로 줄인 전수 비교로 400개를 뽑고 int8 로 다시 매긴다. fp16 전수(vector_mode='fp16')는 대조용이다.
  - 적응형: route_query 가 질의 꼴로 앞세울 목록을 정하고 네 자리마다 한 자리를 다른 쪽에 준다. 벡터나 모델이 없으면 어휘만 쓴다.
두 단
  - 앞 다섯 건은 발췌하고 그다음은 제목 줄로만 알린다. 둘째 선반(게재를 확인하지 못한 옛 판결)은 따로 순위를 매기고 기본은 제목 줄에만 오른다.
  - 예산은 부르는 쪽이 준다. 제목 줄이 먼저 자리를 받고 나머지를 발췌가 쓴다. 다 붙인 글(text)이 예산을 넘지 않으므로 뒤에서 자르지 않는다.
  - 이미 보인 청크(shown)만 남은 판결은 제목 줄로 내리고 다음 순위를 올린다.
발췌
  - 방식은 셋이다: balanced(요지 60·이유 40, 앞 판결에 많이), holdings_even(요지만, 고르게), best_chunk_even(질의와 가장 가까운 청크 하나, 고르게).
  - 어느 청크인지는 저장된 벡터로 고르므로 부호화가 없다. 긴 청크에서 문장을 고를 때만, 낱말로 먼저 추린 문장을 질의당 많아야 12개, 길이순 8개씩 부호화한다.
안전
  - is_law=0 인 글에는 언제나 의견 표지가 붙고, 질의가 그 의견을 묻지 않으면 싣지 않는다. 변경된 판결은 변경한 판결과 함께 내고 머리에 경고를 단다.
  - 색인에 없는 판결은 아카이브에서 읽되 선고일 < cutoff 를 SQL 에서 건다. 상한 뒤 판결은 '자료에 없음'과 똑같이 답한다(있다는 것도 알리지 않는다).
"""

from __future__ import annotations

import functools
import json
import math
import pathlib
import re
import sqlite3
import unicodedata

from . import indexer as bi
from . import textindex as ix
from .common import case_list, find_cases, statute_refs
from .corpus import ro
from .vectors import DENSE_K, Dense, Encoder, IndexMismatch, VectorStore, encode_by_length, index_spec, l2_normalize, spec_of

VERSION = "v0.3c-1"
CHUNK_POOL, ISSUE_POOL = 200, 100
HEADER_WEIGHT, SECOND, ARTICLE_BOOST = 0.5, 0.3, 0.10
# 인용 문맥 251쌍의 홀수 절반(문장·핵심어 252질의)에서 고른 값. 쟁점 색인을 쓰는 갈래 가운데 R@5 가 가장 높다
FUSION = ("sum", 0.25)
AUTHORITY = 0.15  # 판결 점수에 곱하는 권위 1 + AUTHORITY·(전합·피인용 0–1). 인용 문맥의 정답은 정의상 인용된 판결이라 이 묶음은 권위에 후하다. 그래서 작게 둔다
LEX_K = 100  # 어휘 쪽에서 합치기에 넣는 판결 수
KEYWORD_MAX = 4  # 어절이 이만큼 이하면 핵심어 질의
REF_MAX = 8  # 조문 인용이 든 질의를 핵심어로 보는 어절 수
COVER_LEX = 0.6  # BM25 1위 판결이 담은 질의 낱말 IDF 의 몫. 이 이상이면 판결문 말투로 보고 어휘를 앞세운다
SIDE_EVERY = 4  # 적응형 순위에서 이 자리마다 다른 쪽 목록에 한 자리를 준다(반환 4건 가운데 1건)
SUMMARY_SHARE = 0.6
EXCERPTS = ("balanced", "holdings_even", "best_chunk_even")
HEADLINES, SHELF2_TAIL = 10, 3  # 제목 줄의 수와 그 가운데 둘째 선반의 몫. 0 이면 모두 본선반에 준다
LINE_MAX, HEAD_MAX, HEAD_SHARE = 90, 900, 0.4  # 제목 한 줄의 글자, 제목 줄 전체의 글자와 예산의 몫
SIDE_MAX, SIDE_SHARE = 400, 0.15  # 재인용·본문 없음 줄의 글자와 예산의 몫
ITEM_MIN, PART_MIN = 170, 40  # 발췌 한 건에 보장하는 자리(머리 줄 포함), 이보다 짧은 토막은 싣지 않는다
HEAD_TITLE = "제목만(본문을 보기 전에는 근거로 쓰지 않는다. 필요하면 read_source)"
SENTENCE_CAP, SENTENCE_BATCH = 12, 8
MODES = ("adaptive", "lexical", "dense")
VECTOR_MODES = ("two_stage", "fp16", "binary")
LABELS = {"별개의견": "[별개의견]", "보충의견": "[보충의견]", "반대의견": "[반대의견 — 판례 아님]", "소수의견": "[소수의견 — 판례 아님]", bi.UNSPLIT: "[의견 구분 안 됨 — 판례로 인용하지 말 것]"}
ASKS_OPINION = re.compile(r"(?:반대|별개|보충|소수|헌법불합치|한정위헌|한정합헌|단순위헌|일부위헌|위헌|합헌|인용|기각|각하)\s?의견")
UNKNOWN = "자료에 없는 사건번호다. 시점 안에 있는지, 번호가 맞는지 확인되지 않는다."


# ---------- 검색기 ----------


_ARTICLE_RE = re.compile(r"제\s?\d+\s?조")


def slot_merge(main, side, every: int = SIDE_EVERY) -> list:
    """main 순서를 지키되 every 번째 자리마다 side 에서 아직 안 나온 것을 넣는다. 한쪽이 떨어지면 다른 쪽으로 채운다. 겹치는 것은 한 번만."""
    queues, out, seen = [iter(main), iter(side)], [], set()
    pick = lambda q: next((x for x in q if x not in seen), None)  # noqa: E731
    while True:
        first = 1 if (len(out) + 1) % every == 0 else 0
        x = pick(queues[first])
        if x is None and (x := pick(queues[1 - first])) is None:
            return out
        seen.add(x)
        out.append(x)


def route_query(query: str, coverage: float) -> tuple[str, str]:
    """(앞세울 목록 'lexical'|'dense', 까닭). 질의의 꼴과 덮개율만 본다. 법률 낱말이나 문항을 적어 둔 목록은 쓰지 않는다."""
    n = len(query.split())
    if find_cases(query):
        return "lexical", "사건번호"
    if n <= KEYWORD_MAX:
        return "lexical", "핵심어"
    if n <= REF_MAX and _ARTICLE_RE.search(query):
        return "lexical", "조문 인용"
    if coverage >= COVER_LEX:
        return "lexical", "판결문 말투"
    return "dense", "풀어쓴 말"


def shares(n: int, r: float = 0.75) -> list[float]:
    """앞 판결일수록 많이 받는 발췌 몫."""
    w = [r ** i for i in range(n)]
    return [x / sum(w) for x in w]


def level(want: list[int], room: int) -> list[int]:
    """고르게 나누되, 다 쓰지 않는 몫은 모자란 쪽에 돌린다."""
    out, left = [0] * len(want), room
    order = sorted(range(len(want)), key=lambda i: (want[i], i))
    for k, i in enumerate(order):
        out[i] = min(want[i], left // (len(want) - k))
        left -= out[i]
    return out


def tail_clip(s: str, n: int) -> str:
    """끝을 남긴다. 쟁점은 끝에 물음과 극성이 있다."""
    return s if len(s) <= n else "…" + s[len(s) - n + 1:] if n > 1 else ""


class SearchEngineV2:
    def __init__(self, index_db, *, encoder: Encoder | None = None, vector_dir=None, archive_db=None, vector_mode: str = "two_stage", fusion=None, authority: float | None = None,
                 tokenizer: ix.Tokenizer | None = None, verify: bool = True, excerpt: str = "balanced", shelf2_tail: int = SHELF2_TAIL, shelf2_vector_mode: str | None = None):
        if vector_mode not in VECTOR_MODES or shelf2_vector_mode not in (None, *VECTOR_MODES):
            raise ValueError(f"vector_mode 는 {VECTOR_MODES} 가운데 하나다")
        if excerpt not in EXCERPTS or not 0 <= shelf2_tail <= HEADLINES:
            raise ValueError(f"excerpt 는 {EXCERPTS} 가운데 하나, shelf2_tail 은 0–{HEADLINES} 다")
        self.excerpt, self.shelf2_tail, self.shelf2_vector_mode = excerpt, shelf2_tail, shelf2_vector_mode or vector_mode
        self.path, self.archive_db, self.vector_mode = pathlib.Path(index_db), archive_db, vector_mode
        self.fusion, self.authority_w = fusion or FUSION, AUTHORITY if authority is None else authority
        self.dense = None
        self.db = ro(index_db)
        self.db.row_factory = sqlite3.Row
        try:
            self._load(encoder, vector_dir, tokenizer, verify)
        except BaseException:
            self.close()
            raise

    def _load(self, encoder, vector_dir, tokenizer, verify: bool) -> None:
        """색인을 읽고 벡터와 맞춘다. 맞지 않으면 예외를 낸다."""
        import numpy as np
        self.meta = dict(self.db.execute("SELECT key, value FROM meta").fetchall())
        if "builder_version" not in self.meta or "cutoff" not in self.meta:
            raise ValueError("2층 색인이 아니다. oyer_harness.indexer 로 만든다")
        self.cutoff, self.law_as_of = self.meta["cutoff"], self.meta["law_as_of"]
        if self.db.execute("SELECT 1 FROM precedents WHERE decided_on>=? LIMIT 1", (self.cutoff,)).fetchone():
            raise ValueError("색인에 상한 뒤 판결이 들어 있다. 쓰지 않는다")
        self.tok = tokenizer or ix.Tokenizer(use_kiwi=self.meta["kiwi"] == "1", words=json.loads(self.meta["user_words"]), workers=1)
        if self.tok.name != self.meta["tokenizer_version"]:
            raise ValueError(f"색인은 {self.meta['tokenizer_version']} 로 만들었는데 지금 분석기는 {self.tok.name} 이다")
        self.rows = {r["id"]: r for r in self.db.execute(f"SELECT id, case_no, court, case_name, decided_on, en_banc, authority, cited_by, overruled_by, source, {'shelf' if "shelf2_first_chunk" in self.meta else '1 AS shelf'} FROM precedents")}
        c = self.db.execute("SELECT prec_id, kind, is_law, rank_weight FROM chunks ORDER BY id").fetchall()
        self.owner = np.array([r[0] for r in c], dtype=np.int64)  # 청크 번호 − 1 로 찾는다
        self.kind = [r[1] for r in c]
        self.is_law = np.array([r[2] for r in c], dtype=bool)
        self.weight = np.array([r[3] for r in c], dtype=np.float32)
        self.is_cc = np.array([self.rows[p]["court"] == bi.CC for p in self.owner.tolist()], dtype=bool)
        self.span: dict[int, tuple[int, int]] = {}
        for i, p in enumerate(self.owner.tolist(), 1):
            a, _ = self.span.get(p, (i, i))
            self.span[p] = (a, i)
        self.issue_owner = {r[0]: (r[1], r[2]) for r in self.db.execute("SELECT id, prec_id, opinion_type FROM issue_units")}
        self.edge = int(self.meta.get("shelf2_first_chunk", 1 << 60))  # 둘째 선반의 첫 청크. 선반이 없는 색인은 모두 본선반이다
        self.issue_edge = min((i for i, (p, _) in self.issue_owner.items() if self.rows[p]["shelf"] == 2), default=1 << 60)
        # {변경된 판결: [변경한 판결]}
        self.changed_by: dict[int, list[int]] = {}
        when = lambda p: (self.rows[p]["decided_on"], p)  # noqa: E731
        for dst, src in self.db.execute("SELECT DISTINCT dst, src FROM cites JOIN precedents p ON p.id=dst WHERE edge_type IN ('overrules','modifies') AND p.overruled_by IS NOT NULL ORDER BY dst, src"):
            if when(src) > when(dst):
                self.changed_by.setdefault(dst, []).append(src)
        for v in self.changed_by.values():
            v.sort(key=when)
        self.aliases = dict(self.db.execute("SELECT alias_key, law FROM law_aliases").fetchall())
        self.n_docs = max(1, len(c))
        self.has_statutes_fts = bool(self.db.execute("SELECT 1 FROM sqlite_master WHERE name='statutes_fts'").fetchone())
        self.db.execute("CREATE VIRTUAL TABLE temp.vocab USING fts5vocab(main, chunks_fts, 'row')")
        self._df: dict[str, int] = {}
        self.encoder = encoder
        if encoder is not None and vector_dir is not None:
            if index_spec(self.db) != {k: spec_of(encoder)[k] for k in bi.EMBED_FIELDS}:
                raise IndexMismatch("부호기의 모델·커밋·글 규칙이 색인의 embed_key 와 다르다")
            store = VectorStore(vector_dir, spec_of(encoder), dim=encoder.dim)
            try:
                self.dense = Dense(self.path, store, verify=verify, mode=self.vector_mode)
            except BaseException:
                store.close()
                raise
        self._q: dict[str, object] = {}
        self._primed: dict[tuple, list] = {}
        self._masks: dict[tuple, object] = {}
        self.last_route: tuple | None = None
        self.last_encoded = 0  # 마지막 검색이 부호화한 발췌 문장 수

    def close(self):
        if self.dense:
            self.dense.store.close()
        self.db.close()

    # ---------- 낱말 ----------

    def df(self, term: str) -> int:
        if term not in self._df:
            r = self.db.execute("SELECT doc FROM temp.vocab WHERE term=?", (term.lower(),)).fetchone()
            self._df[term] = r[0] if r else 0
        return self._df[term]

    def idf(self, table_or_term: str, term: str | None = None) -> float:
        """_word_window 가 idf(표, 낱말) 꼴로 부른다."""
        return math.log((self.n_docs + 1) / (self.df(term if term is not None else table_or_term) + 0.5))

    @functools.lru_cache(maxsize=2048)  # noqa: B019
    def query_terms(self, query: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """(자료에 있는 질의 낱말, 자료에 없는 낱말). 없는 합성어는 자료에 있는 두 조각으로 나눈다."""
        out: dict[str, None] = {}
        raw = [t for t in dict.fromkeys(self.tok(query)) if len(t) > 1]
        for t in raw:
            parts = [t]
            if len(t) >= 4 and not self.df(t):
                parts = next(([t[:i], t[i:]] for i in range(len(t) - 2, 1, -1) if self.df(t[:i]) and self.df(t[i:])), [t])
            out.update(dict.fromkeys(parts))
        have = tuple(t for t in out if self.df(t))
        return have, tuple(t for t in raw if not self.df(t) and not any(x in t for x in have))

    @staticmethod
    def _match(ts) -> str:
        return " OR ".join('"' + t.replace('"', '""') + '"' for t in ts)

    # ---------- 어휘 순위 ----------

    def _weights(self, separate: bool):
        import numpy as np
        return np.ones_like(self.weight) if separate else self.weight

    @functools.lru_cache(maxsize=1024)  # noqa: B019
    def _chunk_hits(self, ts: tuple[str, ...], limit: int, lo: int = 0, hi: int = 1 << 60) -> tuple[tuple[int, float], ...]:
        """((청크 번호, BM25(클수록 좋음)), …)."""
        if not ts:
            return ()
        return tuple((i, -s) for i, s in self.db.execute(f"SELECT rowid, bm25(chunks_fts, {HEADER_WEIGHT}, 1.0) AS s FROM chunks_fts WHERE chunks_fts MATCH ? AND rowid BETWEEN ? AND ? ORDER BY s, rowid LIMIT ?",
                                                             (self._match(ts), lo, hi, limit)))

    @functools.lru_cache(maxsize=1024)  # noqa: B019
    def _issue_hits(self, ts: tuple[str, ...], limit: int, lo: int = 0, hi: int = 1 << 60) -> tuple[tuple[int, float], ...]:
        if not ts:
            return ()
        return tuple((i, -s) for i, s in self.db.execute("SELECT rowid, bm25(issue_fts) AS s FROM issue_fts WHERE issue_fts MATCH ? AND rowid BETWEEN ? AND ? ORDER BY s, rowid LIMIT ?", (self._match(ts), lo, hi, limit)))

    def allowed(self, pid: int, source_filter: str) -> bool:
        return source_filter == "all" or (self.rows[pid]["court"] == bi.CC) == (source_filter == "cc")

    @functools.cached_property
    def _top_cited(self) -> float:
        return math.log1p(max((r["cited_by"] for r in self.rows.values()), default=0)) or 1.0

    def authority(self, pid: int) -> float:
        """0–1. 변경된 판결은 0."""
        r = self.rows[pid]
        return 0.0 if r["overruled_by"] else 0.6 * r["en_banc"] + 0.4 * math.log1p(r["cited_by"]) / self._top_cited

    def query_articles(self, query: str) -> list[str]:
        return list(dict.fromkeys(f"{self.resolve_law(r['law']) or r['law']} {r['article']}" for r in statute_refs(query) if r["law"]))

    def lexical_rank(self, query: str, *, source_filter: str = "all", separate: bool = False, exclude=frozenset(), fusion=None, authority: float | None = None, shelf: int = 1) -> list[dict]:
        """[{prec_id, score, chunk, issue}]. 청크 점수에 쟁점 항목 점수를 더한다."""
        how, w = fusion or self.fusion
        ts, _ = self.query_terms(query)
        pool = 1 if source_filter == "all" else 4  # 법원을 거르면 그만큼 더 깊이 본다
        weight = self._weights(separate)
        tops: dict[int, dict[bool, tuple[float, int]]] = {}
        for i, s in self._chunk_hits(ts, CHUNK_POOL * pool, *((1, self.edge - 1) if shelf == 1 else (self.edge, 1 << 60))):
            p = int(self.owner[i - 1])
            if p in exclude or not self.allowed(p, source_filter):
                continue
            s, side = s * float(weight[i - 1]), self.kind[i - 1] == "reasoning"
            if (s, -i) > tops.setdefault(p, {}).get(side, (-1.0, 0)):
                tops[p][side] = (s, -i)
        chunk = {}
        for p, t in tops.items():
            first, *second = sorted(t.values(), reverse=True)
            chunk[p] = (first[0] + sum(SECOND * s for s, _ in second), -first[1])
        issue: dict[int, tuple[float, int]] = {}
        for i, s in self._issue_hits(ts, ISSUE_POOL * pool, *((1, self.issue_edge - 1) if shelf == 1 else (self.issue_edge, 1 << 60))) if how != "chunks" else ():
            p, op = self.issue_owner[i]
            s *= 1.0 if separate else bi.opinion_weight(op)
            if p not in exclude and self.allowed(p, source_filter) and s > issue.get(p, (0.0, 0))[0]:
                issue[p] = (s, i)
        score = {p: chunk.get(p, (0.0,))[0] + w * issue.get(p, (0.0,))[0] for p in chunk.keys() | issue.keys()}
        linked = self._linked(self.query_articles(query))
        a = self.authority_w if authority is None else authority
        out = [{"prec_id": p, "score": s * (1 + ARTICLE_BOOST * (p in linked)) * (1 + a * self.authority(p)), "chunk": chunk[p][1] if p in chunk else None, "issue": issue[p][1] if p in issue else None}
               for p, s in score.items()]
        return sorted(out, key=lambda x: (-x["score"], x["prec_id"]))

    def _linked(self, keys) -> set[int]:
        return {r[0] for k in keys for r in self.db.execute("SELECT prec_id FROM statute_precedent_map WHERE statute_key=?", (k,))}

    # ---------- 벡터 순위 ----------

    def qvec(self, query: str):
        if query not in self._q:
            if len(self._q) > 4096:
                self._q.clear()
            self._q[query] = l2_normalize(self.encoder.encode([query], "query"))[0]
        return self._q[query]

    def _ok(self, source_filter: str, shelf: int = 1):
        """후보로 볼 청크. 거를 것이 없으면 None."""
        import numpy as np
        if source_filter == "all" and self.edge > self.n_docs:
            return None if shelf == 1 else np.zeros(len(self.owner), dtype=bool)
        if (source_filter, shelf) not in self._masks:
            on = np.arange(1, len(self.owner) + 1) < self.edge
            m = on if shelf == 1 else ~on
            self._masks[source_filter, shelf] = m if source_filter == "all" else m & (self.is_cc if source_filter == "cc" else ~self.is_cc)
        return self._masks[source_filter, shelf]

    def prime(self, queries: list[str], vector_mode: str | None = None) -> None:
        """평가에서 여러 질의를 한 번에 부호화하고 fp16 전수도 한 번에 훑는다."""
        import numpy as np
        todo = [q for q in dict.fromkeys(queries) if q not in self._q]
        if todo:
            self._q.update(zip(todo, l2_normalize(np.asarray(self.encoder.encode(todo, "query")))))
        if (vector_mode or self.vector_mode) == "fp16":
            qs = list(dict.fromkeys(queries))
            for i in range(0, len(qs), 64):
                for q, hits in zip(qs[i:i + 64], self.dense.top_fp16([self._q[q] for q in qs[i:i + 64]], weight=self.weight, ok=self._ok("all"))):
                    self._primed[q, "fp16"] = hits

    def dense_rank(self, query: str, *, source_filter: str = "all", separate: bool = False, exclude=frozenset(), vector_mode: str | None = None, shelf: int = 1) -> list[dict]:
        """판결마다 가장 가까운 청크. [{prec_id, chunk, sim}]."""
        mode = vector_mode or self.vector_mode
        hits = self._primed.get((query, mode)) if source_filter == "all" and not separate and shelf == 1 else None
        if hits is None:
            hits = self.dense.top(self.qvec(query), DENSE_K, weight=self._weights(separate), ok=self._ok(source_filter, shelf), mode=mode)
        best: dict[int, tuple[int, float]] = {}
        for i, s in hits:
            p = int(self.owner[i])
            if p not in exclude:
                best.setdefault(p, (i + 1, s))
        return [{"prec_id": p, "chunk": c, "sim": s} for p, (c, s) in best.items()]

    # ---------- 합치기 ----------

    def query_cover(self, pid: int, query: str) -> float:
        """이 판결이 담은 질의 낱말 IDF 의 몫. 자료에 없는 낱말도 분모에 넣는다."""
        ts, miss = self.query_terms(query)
        total = sum(self.idf(t) for t in (*ts, *miss))
        lo, hi = self.span.get(pid, (0, -1))
        has = lambda t: self.db.execute("SELECT 1 FROM chunks_fts WHERE chunks_fts MATCH ? AND rowid BETWEEN ? AND ? LIMIT 1", (self._match([t]), lo, hi)).fetchone()  # noqa: E731
        return sum(self.idf(t) for t in ts if has(t)) / total if total else 0.0

    def rank(self, query: str, *, mode: str = "adaptive", source_filter: str = "all", exclude=frozenset(), vector_mode: str | None = None, shelf: int = 1) -> list[dict]:
        """한 선반 안의 판결 순위. exclude 는 후보에서 뺄 판결 번호(질의를 뽑아 온 판결을 빼는 평가용)."""
        if mode not in MODES:
            raise ValueError(f"mode 는 {MODES} 가운데 하나다")
        if source_filter not in ("all", "sc", "cc"):
            raise ValueError("source_filter 는 all·sc·cc 가운데 하나다")
        if mode == "dense" and self.dense is None:
            raise IndexMismatch("벡터나 부호기가 없다. mode='lexical' 을 쓴다")
        separate = bool(ASKS_OPINION.search(query))
        kw = {"source_filter": source_filter, "separate": separate, "exclude": exclude, "shelf": shelf}
        named = [r[0] for c in find_cases(query) for r in self.db.execute("SELECT prec_id FROM case_nos WHERE case_no=?", (c,)) if r[0] not in exclude and self.rows[r[0]]["shelf"] == shelf and self.allowed(r[0], source_filter)]
        lex = [] if mode == "dense" else self.lexical_rank(query, **kw)
        den = [] if mode == "lexical" or self.dense is None else self.dense_rank(query, vector_mode=vector_mode, **kw)
        lx, dn = {x["prec_id"]: (n, x) for n, x in enumerate(lex, 1)}, {x["prec_id"]: (n, x) for n, x in enumerate(den, 1)}
        self.last_route = None
        if not den:
            order = list(lx)
        elif mode == "dense":
            order = list(dn)
        else:
            cover = self.query_cover(lex[0]["prec_id"], query) if lex else 0.0
            side, why = route_query(query, cover)
            self.last_route = (side, why, round(cover, 4))
            top = list(lx)[:LEX_K]
            order = slot_merge(top, list(dn)) if side == "lexical" else slot_merge(list(dn), top)
        order = list(dict.fromkeys([*named, *order]))  # 사건번호를 적었으면 그 판결이 먼저다
        return [{"prec_id": p, "lex_rank": lx.get(p, (None,))[0], "dense_rank": dn.get(p, (None,))[0], "score": lx[p][1]["score"] if p in lx else None, "sim": dn[p][1]["sim"] if p in dn else None,
                 "issue": lx[p][1]["issue"] if p in lx else None} for p in order]

    def _final(self, pid: int) -> list[int]:
        """이 판결을 변경한 판결들(그것이 또 변경됐으면 그 판결까지)."""
        out, todo = [], list(self.changed_by.get(pid, ()))
        while todo:
            i = todo.pop(0)
            if i != pid and i not in out:
                out.append(i)
                todo += self.changed_by.get(i, ())
        return out

    def pick(self, ranked: list[dict], limit: int, source_filter: str = "all", skip=lambda p: False) -> tuple[list[int], list[int], dict[int, int]]:
        """(앞에서부터 limit 건, skip 이 참이라 건너뛴 것, {변경한 판결: 그것이 바꾼 판결}). 변경된 판결은 변경한 판결과 함께 넣고, 자리가 모자라면 변경한 판결만 넣는다."""
        picked: list[int] = []
        passed: list[int] = []
        why: dict[int, int] = {}
        for x in ranked:
            p = x["prec_id"]
            if p in picked:
                continue
            if skip(p):
                passed.append(p)
                continue
            new = [i for i in self._final(p) if i not in picked and self.rows[i]["shelf"] == 1 and self.allowed(i, source_filter) and not skip(i)]
            group = [p, *new]
            if len(picked) + len(group) > limit:
                group = new[-(limit - len(picked)):] if new else []
            picked += group
            why |= {i: p for i in group if i != p}
            if len(picked) >= limit:
                break
        return picked, passed, why

    # ---------- 발췌 ----------

    def warning(self, pid: int) -> str | None:
        by = self.rows[pid]["overruled_by"]
        return f"[⚠️ 판례변경됨: {by}]" if by else None

    def _best_chunk(self, pid: int, kinds, ts, separate: bool, q) -> int | None:
        """판결 안에서 질의에 가장 맞는 청크 번호. 의견을 묻지 않은 질의에는 법정·다수의견만 고른다. 벡터가 있으면 저장된 int8 로, 없으면 BM25 로."""
        import numpy as np
        lo, hi = self.span.get(pid, (1, 0))
        ids = [i for i in range(lo, hi + 1) if self.kind[i - 1] in kinds and (separate or self.is_law[i - 1])]
        if len(ids) <= 1:
            return ids[0] if ids else None
        if q is not None:
            s = self.dense.rescore(q, np.array(ids) - 1)
            return ids[int(np.argmax(s))]
        want = set(ids)
        return next((i for i, _ in self._chunk_hits(ts, 1000, lo, hi) if i in want), ids[0])

    def _choose(self, pid: int, ts, separate: bool, q, how: str) -> list[int]:
        """이 판결에서 발췌할 청크. 예산과 상관없이 정해진다."""
        best = lambda *kinds: self._best_chunk(pid, kinds, ts, separate, q)  # noqa: E731
        if how == "best_chunk_even":
            got = [best("holding", "reasoning") or best("issue")]
        elif how == "holdings_even":
            got = [best("holding") or best("issue") or best("reasoning")]
        else:
            got = [best("holding") or best("issue"), best("reasoning")]
        return [i for i in got if i is not None]

    def _parts(self, ids) -> list[dict]:
        """청크의 자리와 앞에 붙일 표지. 법이 아닌 의견에는 언제나 의견 이름이 붙는다."""
        parts = []
        for i in ids:
            r = self.db.execute("SELECT kind, opinion_type, is_law, header, start, stop FROM chunks WHERE id=?", (i,)).fetchone()
            name = re.search(r"(?:판시사항|판결요지|결정요지|이유) \d+/\d+", r["header"])[0]
            tag = " ".join(filter(None, (None if r["is_law"] else LABELS.get(r["opinion_type"], f"[{r['opinion_type']} — 판례 아님]"), f"[{name}]"))) + " "
            parts.append({"chunk": i, **dict(r), "tag": tag, "size": r["stop"] - r["start"]})
        return parts

    @staticmethod
    def _fit(parts: list[dict], room: int) -> list[dict]:
        """실을 토막: 요지(없으면 판시사항) 60 · 이유 40. 짧은 쪽이 남긴 자리는 다른 쪽이 쓴다. 둘 다 싣기에 좁으면 앞 토막만 싣는다."""
        fits = lambda p: p["room"] >= min(PART_MIN, p["size"])  # noqa: E731
        if len(parts) == 2:
            a, b = parts
            left = room - sum(len(p["tag"]) + 1 for p in parts)
            a["room"] = min(max(int(left * SUMMARY_SHARE), left - b["size"]), a["size"])
            b["room"] = left - a["room"]
            if fits(a) and fits(b):
                return parts
        for p in parts[:1]:
            p["room"] = room - len(p["tag"]) - 1
        return [p for p in parts[:1] if fits(p)]

    def _window(self, body: str, p: dict, ts, sims: dict[str, float]) -> tuple[int, int]:
        """긴 토막에서 가장 가까운 문장과 그 둘레. 부호화한 문장이 없으면 낱말이 모인 자리."""
        a, b, limit = p["start"], p["stop"], p["room"]
        if b - a <= limit:
            return a, b
        units = [(s, e) for s, e, _ in ix.sentences(body, a, b)]
        known = [i for i, (s, e) in enumerate(units) if body[s:e] in sims and e - s <= limit]
        if not known:
            return self._word_window(body, a, b, list(ts), limit)
        i = max(known, key=lambda i: (sims[body[slice(*units[i])]], -i))
        s, e = units[i]
        for _, w in units[i + 1:]:
            if w - s > limit:
                break
            e = w
        for u, _ in reversed(units[:i]):
            if e - u > limit:
                break
            s = u
        return s, e

    def _word_window(self, body: str, a: int, b: int, ts: list[str], limit: int) -> tuple[int, int]:
        """[a, b) 안에서 드문 질의 낱말이 가장 많이 든 이어진 문장들. 문장 하나가 limit 보다 길면 낱말이 모인 자리를 자른다."""
        if b - a <= limit:
            return a, b
        # 색인 낱말은 띄어쓰기를 없앤 꼴이고 동사는 '갚다' 꼴이다. 원문에는 '제 107 조' 처럼 띄어 쓴 것도 있어 글자 사이 공백을 허용한다
        found = []
        for t in ts:
            form = t[:-1] if t.endswith("다") and len(t) > 1 else t
            pat = r"\s?".join(map(re.escape, form))
            w = max(0.1, self.idf("precedents", t))
            found += [(m.start(), m.end(), t, w) for m in re.compile(pat).finditer(body, a, b)]
        # 합성어와 그 조각이 같은 자리에서 겹치면 긴 쪽만 센다. 그러지 않으면 합성어 하나가 여러 낱말 몫을 한다
        kept: list[tuple[int, int, str, float]] = []
        for f in sorted(found, key=lambda f: (f[0], -f[1])):
            if not kept or f[1] > kept[-1][1]:
                kept.append(f)
        found = kept
        units = []
        for s, e, _ in ix.sentences(body, a, b):
            while e - s > limit:  # 긴 문장: 낱말이 가장 많이 드는 창을 띄어쓰기에 맞춰 자른다
                k = body.rfind(" ", s + limit // 2, s + limit)
                k = k if k > 0 else s + limit
                units.append((s, k))
                s = k + 1 if body[k:k + 1].isspace() else k
            units.append((s, e))
        best, span = -1.0, units[0]
        for i, (s, _) in enumerate(units):
            for j in range(i, len(units)):
                e = units[j][1]
                if e - s > limit:
                    break
                seen: dict[str, float] = {}
                again = 0.0
                for x, y, t, w in found:
                    if s <= x and y <= e:
                        again += w * (t in seen)
                        seen[t] = w
                value = sum(seen.values()) + 0.02 * again
                if value > best + 1e-9:
                    best, span = value, (s, e)
        s, e = span
        for u, v in units:  # 남은 자리는 뒤 문장, 그다음 앞 문장으로 채운다
            if u >= e and v - s <= limit:
                e = v
        for u, v in reversed(units):
            if v <= s and e - u <= limit:
                s = u
        return s, e

    def _shortlist(self, body: str, p: dict, ts, n: int) -> list[str]:
        """이 토막에서 부호화할 문장 후보: 질의 낱말 IDF 가 많이 든 순서로 n 개. 동점이면 앞 문장."""
        if p["stop"] - p["start"] <= p["room"]:
            return []
        units = [body[s:e] for s, e, _ in ix.sentences(body, p["start"], p["stop"])]
        flat = [re.sub(r"\s", "", u) for u in units]
        value = lambda i: sum(self.idf(t) for t in ts if (t[:-1] if t.endswith("다") else t) in flat[i])  # noqa: E731
        return [units[i] for i in sorted((i for i, u in enumerate(units) if len(u) <= p["room"]), key=lambda i: (-value(i), i))[:n]]

    def _marked_window(self, body, x, ts, sims):
        """표지까지 예산 안에 둔다. 원문과 인용 위치는 표지를 뺀 범위다."""
        front, back = "(앞 줄임)… ", " …(잘림)"
        a, b = self._window(body, x, ts, sims)
        if (a, b) == (x["start"], x["stop"]):
            return a, b, "", ""
        def fits(s, e):
            return e - s + len(front) * (s > x["start"]) + len(back) * (e < x["stop"]) <= x["room"]

        units = ix.sentences(body, x["start"], x["stop"])
        whole = [(s, e) for s, e, _ in units if fits(s, e) and body[s:e].endswith((".", "?", "!"))]
        if whole:
            # 원래 창에 가장 많이 걸친 문장에서 시작하고 양쪽으로 넓힌다.
            s, e = max(whole, key=lambda z: (min(b, z[1]) - max(a, z[0]), -z[0]))
            for u, v in whole:
                if v > e and fits(s, v):
                    e = v
            for u, v in reversed(whole):
                if u < s and fits(u, e):
                    s = u
            a, b = s, e
        else:
            room = x["room"] - len(front) - len(back)
            a, b = self._window(body, {**x, "room": room}, ts, sims)
        return a, b, front if a > x["start"] else "", back if b < x["stop"] else ""

    def _fill(self, plans: list[tuple[int, list[dict]]], ts, q, *, recall=False) -> dict[int, list[dict]]:
        """토막마다 실제로 실을 자리를 정해 글을 자른다. {판결: [발췌]}."""
        import numpy as np
        bodies = {p: self.db.execute("SELECT body FROM precedents WHERE id=?", (p,)).fetchone()[0] for p, _ in plans}
        sims: dict[str, float] = {}
        long = [(p, x) for p, parts in plans for x in parts if x["size"] > x["room"]]
        if q is not None and long:
            each = max(2, SENTENCE_CAP // len(long))
            texts = list(dict.fromkeys(t for p, x in long for t in self._shortlist(bodies[p], x, ts, each)))[:SENTENCE_CAP]
            if texts:  # 길이가 비슷한 것끼리 작은 묶음으로. 큰 묶음 하나는 채움이 늘어 더 느렸다(앞 실측 1,439ms / 창별 871ms)
                sims = {t: float(np.dot(v, q)) for t, v in zip(texts, l2_normalize(encode_by_length(self.encoder, texts, batch=SENTENCE_BATCH)))}
        self.last_encoded = len(sims)
        out = {}
        for p, parts in plans:
            out[p] = []
            for x in parts:
                if recall:  # 자동 자료의 문장 끝과 표지는 holding_text 에서 정한다.
                    a, b = self._window(bodies[p], x, ts, sims)
                    front = back = ""
                else:
                    a, b, front, back = self._marked_window(bodies[p], x, ts, sims)
                out[p].append({"chunk": x["chunk"], "kind": x["kind"], "opinion": x["opinion_type"], "is_law": bool(x["is_law"]), "label": x["tag"].strip(), "start": a, "stop": b,
                               "full": a == x["start"] and b == x["stop"], "text": bodies[p][a:b], "display": front + bodies[p][a:b] + back})
        return out

    def issue_of(self, pid: int, ts, text: str = "") -> str:
        """발췌한 요지(text)와 번호가 같은 쟁점의 물음. 번호를 모르면 질의 낱말이 가장 많이 든 것. 끝에 (적극)·(소극)이 붙어 있다. 법정·다수의견의 쟁점만 본다."""
        rows = self.db.execute("SELECT item_no, question, holding, polarity FROM issue_units WHERE prec_id=? AND opinion_type IN ('법정의견','다수의견') ORDER BY id", (pid,)).fetchall()
        if not rows:
            return ""
        no = re.match(r"\s*\[?(\d{1,2})\s?[\].]", text)
        rows = [r for r in rows if no and r["item_no"] == int(no[1])] or rows
        value = lambda r: sum(self.idf(t) for t in ts if (t[:-1] if t.endswith("다") else t) in re.sub(r"\s", "", r["question"] + (r["holding"] or "")))  # noqa: E731
        r = max(rows, key=value)  # 같으면 앞 항목
        text = re.sub(r"\s+", " ", r["question"]).strip()
        return text if not r["polarity"] or text.rstrip(" .)").endswith(r["polarity"]) else f"{text}({r['polarity']})"

    def _headline(self, pid: int, ts) -> dict:
        r = self.rows[pid]
        no = r["case_no"] if len(r["case_no"]) <= 30 else case_list(r["case_no"])[0] + " 등"
        head = " · ".join(filter(None, (f"- precedent:{no}", r["decided_on"][:4], "게재 미확인" if r["shelf"] == 2 else None, "변경된 판례" if r["overruled_by"] else None))) + " · "
        return {"source_key": f"precedent:{r['case_no']}", "case_no": r["case_no"], "decided_on": r["decided_on"], "shelf": r["shelf"],
                "line": head + tail_clip(self.issue_of(pid, ts) or r["case_name"] or "쟁점 미상", LINE_MAX - len(head))}

    def _head(self, n: int, pid: int, ts, why: dict[int, int], room: int, parts: list[dict]) -> list[str]:
        """발췌 앞에 붙는 줄: 열쇠와 무게, 변경 경고, 쟁점."""
        r = self.rows[pid]
        out = [" · ".join(filter(None, (f"[{n}] precedent:{r['case_no']}", f"{r['court']} {r['decided_on']}", "전합" if r["en_banc"] else None, f"인용 {r['cited_by']}" if r["cited_by"] else None,
                                        f"{self.rows[why[pid]]['case_no']} 을 바꾼 판결" if pid in why else None)))]
        if warn := self.warning(pid):
            out.append(warn + " 바꾼 판결을 먼저 읽는다")
        clip_to = min(LINE_MAX, (room - sum(len(x) + 1 for x in out)) // 3)  # 쟁점 줄이 본문 자리를 잡아먹지 않게
        lead = next((self.db.execute("SELECT substr(body, ?, 12) FROM precedents WHERE id=?", (x["start"] + 1, pid)).fetchone()[0] for x in parts if x["kind"] != "reasoning"), "")
        if clip_to >= 30 and (issue := self.issue_of(pid, ts, lead)):
            out.append("쟁점: " + tail_clip(issue, clip_to))
        return out

    # ---------- 도구 ----------

    def _preview(self, pid, query, fifth, shown, ranges, room):
        cover = self.query_cover(pid, query)
        if cover < 0.55 or (fifth is not None and cover < self.query_cover(fifth, query)):
            return None
        r = self.rows[pid]
        key = f"precedent:{r['case_no']}"
        head = f"[5] {key} · {r['court']} {r['decided_on']} [게재 미확인]"
        if warn := self.warning(pid):
            head += "\n" + warn + " 바꾼 판결을 먼저 읽는다"
        body = self.db.execute("SELECT body FROM precedents WHERE id=?", (pid,)).fetchone()[0]
        ts = self.query_terms(query)[0]
        candidates = []
        for i, start, stop, op in self.db.execute(
                "SELECT id,start,stop,opinion_type FROM chunks WHERE prec_id=? AND kind='holding' AND is_law=1 ORDER BY id", (pid,)):
            if i in shown or op not in bi.MAIN:
                continue
            for a, b, _ in ix.sentences(body, start, stop):
                if b - a > min(220, room - len(head) - 1) or not body[a:b].endswith((".", "?", "!")):
                    continue
                if any(j == i and s < b and a < e for j, s, e in ranges):
                    continue
                score = sum(self.idf(t) for t in ts if t in body[a:b])
                candidates.append((score, {"chunk": i, "kind": "holding", "is_law": True, "opinion": op, "label": "[게재 미확인]",
                                           "start": a, "stop": b, "text": body[a:b], "full": a == start and b == stop}))
        if not candidates:
            return None
        e = max(candidates, key=lambda pair: pair[0])[1]
        item = {"source_key": key, "case_no": r["case_no"], "court": r["court"], "decided_on": r["decided_on"],
                "text": head + "\n" + e["text"], "excerpts": [e], "shelf": 2}
        if warn:
            item |= {"warning": warn, "overruled_by": [self.rows[i]["case_no"] for i in self.changed_by.get(pid, ())]}
        return item

    def search_precedents(self, query: str, *, budget: int, limit: int = 5, tail: tuple[int, int] | None = None, source_filter: str = "all", shown=frozenset(), mode: str = "adaptive",
                          excerpt: str | None = None, exclude=frozenset(), shelf2_preview: bool = False, ranges=(), shelf3=None, recall=False) -> dict:
        """{results, headlines, proxy_holdings, known_absent, route, text}. text 는 모델에게 줄 글이고 budget 자를 넘지 않는다.

        shown 은 이미 보인 청크 번호다. 발췌할 청크가 모두 거기 있는 판결은 제목 줄로 내린다. tail 은 제목 줄에 오를 (본선반, 둘째 선반) 수다.
        """
        how = excerpt or self.excerpt
        if how not in EXCERPTS:
            raise ValueError(f"excerpt 는 {EXCERPTS} 가운데 하나다")
        main_n, second_n = tail if tail is not None else (HEADLINES - self.shelf2_tail, self.shelf2_tail)
        ts, _ = self.query_terms(query)
        separate = bool(ASKS_OPINION.search(query))
        ranked = self.rank(query, mode=mode, source_filter=source_filter, exclude=exclude)
        route = self.last_route
        pool = max(second_n, int(shelf2_preview))
        second = self.rank(query, mode=mode, source_filter=source_filter, exclude=exclude, vector_mode=self.shelf2_vector_mode, shelf=2)[:pool] if pool and self.edge <= self.n_docs else []
        q = self.qvec(query) if self.dense is not None else None
        chosen: dict[int, list[int]] = {}

        def fresh(p: int) -> list[int]:
            if p not in chosen:
                chosen[p] = [i for i in self._choose(p, ts, separate, q, how) if i not in shown]
            return chosen[p]

        head_cap, side_cap = min(HEAD_MAX, int(budget * HEAD_SHARE)), min(SIDE_MAX, int(budget * SIDE_SHARE))
        seats = min(max(1, int(limit)), HEADLINES, max(1, (budget - head_cap - side_cap) // ITEM_MIN))
        picked, passed, why = self.pick(ranked, seats, source_filter, skip=lambda p: not fresh(p))
        proxies = self.proxies(query, 2, source_filter=source_filter)
        absent = self.absent(query, picked)
        side = self._side_lines(proxies, absent, side_cap)

        def headlines(first: list[int]) -> list[dict]:
            """본선반 둘마다 둘째 선반 하나씩 자리를 주고, 낼 때는 선반끼리 모은다."""
            seen = dict.fromkeys([*first, *(x["prec_id"] for x in ranked if x["prec_id"] not in on)])
            order = slot_merge(list(seen)[:main_n], [x["prec_id"] for x in second[:second_n]], every=3)
            out, room = [], head_cap - len(HEAD_TITLE) - 1
            for p in order:
                h = self._headline(p, ts)
                if len(h["line"]) + 1 > room:
                    break
                room -= len(h["line"]) + 1
                out.append(h)
            return sorted(out, key=lambda h: h["shelf"])

        size = lambda hs: len(HEAD_TITLE) + 1 + sum(len(h["line"]) + 1 for h in hs) if hs else 0  # noqa: E731
        on = set(picked)
        heads = headlines(passed)
        room = budget - size(heads) - sum(len(s) + 1 for s in side)
        parts = {p: self._parts(fresh(p)) for p in picked}
        n = len(picked)
        w = shares(n) if how == "balanced" else ([1 / n] * n if n else [])
        given = [int(room * x) for x in w]
        if n and given[-1] < ITEM_MIN:  # 뒤 판결도 읽을 만큼은 받는다
            given = [min(ITEM_MIN, room // n) + int(max(0, room - n * ITEM_MIN) * x) for x in w]
        fixed = {p: self._head(i, p, ts, why, g, parts[p]) for i, (p, g) in enumerate(zip(picked, given), 1)}
        fixed_len = {p: sum(len(x) + 1 for x in fixed[p]) for p in picked}
        if how != "balanced":
            given = level([fixed_len[p] + sum(x["size"] + len(x["tag"]) + 1 for x in parts[p]) for p in picked], room)
        plans = [(p, self._fit(parts[p], g - fixed_len[p])) for p, g in zip(picked, given)]
        bare = [p for p, x in plans if not x]
        plans = [(p, x) for p, x in plans if x]
        excerpts = self._fill(plans, ts, q, recall=recall)
        if bare:  # 자리가 모자라 본문을 싣지 못한 판결은 제목 줄로 내린다
            on -= set(bare)
            heads = headlines([*bare, *passed])
        info = {x["prec_id"]: x for x in ranked}
        items, lines = [], []
        for i, (p, _) in enumerate(plans, 1):
            r, x = self.rows[p], info.get(p, {})
            head = [re.sub(r"^\[\d+\]", f"[{i}]", fixed[p][0]), *fixed[p][1:]]
            text = "\n".join([*head, *(f"{e['label']} {e['display']}" for e in excerpts[p])])
            if sum(len(s) + 1 for s in lines) + len(text) > budget:
                break
            lines.append(text)
            item = {"source_key": f"precedent:{r['case_no']}", "case_no": r["case_no"], "court": r["court"], "decided_on": r["decided_on"], "case_name": r["case_name"], "en_banc": bool(r["en_banc"]),
                    "authority": r["authority"], "cited_by": r["cited_by"], "source_url": r["source"], "text": text, "excerpts": excerpts[p], "lex_rank": x.get("lex_rank"), "dense_rank": x.get("dense_rank")}
            if warn := self.warning(p):
                item |= {"warning": warn, "overruled_by": [self.rows[i]["case_no"] for i in self.changed_by.get(p, ())]}
            if p in why:
                item["changes"] = f"precedent:{self.rows[why[p]]['case_no']}"
            items.append(item)
        # 본선반 발췌를 모두 확정한 뒤에만 추가한다. 재인용 자리도 남겨 둔다.
        spare = budget - sum(len(s) + 1 for s in side)
        preview = None
        # 5위가 앞의 변경된 판결을 바꾼 판결이면 짝을 유지한다.
        if shelf2_preview and second and limit == 5 and (len(items) < 5 or "changes" not in items[4]):
            fifth = plans[4][0] if len(items) >= 5 else None
            room = spare - sum(len(s) + 1 for s in lines[:4])
            preview = self._preview(second[0]["prec_id"], query, fifth, shown, ranges, room)
            if preview:
                items[4:] = [preview]
                lines[4:] = [preview["text"]]
                heads = [h for h in heads if h["source_key"] != preview["source_key"]]
        if shelf3 and source_filter != "cc" and not preview:
            weak = not items or self.query_cover(plans[0][0], query) < 0.45
            room = spare - sum(len(s) + 1 for s in lines)
            if extra := shelf3(query, room, shown, strict_cover=not weak):
                # 본문과 재인용은 그대로 두고 필요한 만큼만 끝 제목부터 뺀다.
                while heads and size(heads) + len(extra["text"]) + 1 > room:
                    heads.pop()
                items.append(extra)
                lines.append(extra["text"])
        used = sum(len(s) + 1 for s in lines)
        kept = []
        for h in heads:
            if used + size([*kept, h]) <= budget:
                kept.append(h)
        lines += [HEAD_TITLE, *(h["line"] for h in kept)] if kept else []
        for s in side:
            if sum(len(x) + 1 for x in lines) + len(s) <= budget:
                lines.append(s)
        text = "\n".join(lines) or "찾은 판례가 없다"[:budget]
        return {"query": query, "mode": mode if self.dense is not None or mode != "adaptive" else "lexical", "excerpt": how, "route": dict(zip(("side", "why", "cover"), route)) if route else None,
                "cutoff": self.cutoff, "results": items, "headlines": kept, "proxy_holdings": [p for p in proxies if p["line"] in lines], "known_absent": absent, "text": text}

    def _side_lines(self, proxies: list[dict], absent: dict, room: int) -> list[str]:
        """재인용과 본문 없음 줄. 두 줄이 자리를 다투면 본문 없음이 먼저다(짧다)."""
        out = []
        if absent["items"]:
            line = ""
            for x in absent["items"]:
                more = f"{x['case_no']}(인용 {x['cited_by']}회{', case_no 로 읽을 수 있음' if x['in_archive'] and self.archive_db else ''})"
                if len(line) + len(more) + 2 > min(room, 160):
                    break
                line = f"{line}, {more}" if line else f"본문 없음: {more}"
            if line:
                out.append(line)
                room -= len(line) + 1
        for p in proxies:
            src = p["quoted_by"]
            frame = f"재인용(원문 없음): {p['case_no']} — \"\" ({src} 이 옮긴 문장. 인용은 이 열쇠로 한다)" + (f" {p['warning']}" if "warning" in p else "")
            n = room - len(frame) - 1
            p["line"] = ""
            if n >= PART_MIN:
                quote = re.sub(r"\s+", " ", p["text"]).strip()
                quote = quote if len(quote) <= n else quote[:n - 1] + "…"
                p["line"] = frame.replace('""', f'"{quote}"', 1)
                out.append(p["line"])
                room -= len(p["line"]) + 1
        return out

    def _proxy(self, r) -> dict:
        src = self.rows[r["src"]]
        body = self.db.execute("SELECT substr(body, ?, ?) FROM precedents WHERE id=?", (r["start"] + 1, r["stop"] - r["start"], r["src"])).fetchone()[0]
        out = {"case_no": r["dst_case"], "label": f"[재인용 — {r['dst_case']} 원문 없음, {src['case_no']} 이 옮긴 문장]", "text": body, "quoted_by": f"precedent:{src['case_no']}", "quoted_on": src["decided_on"]}
        return out | ({"warning": self.warning(r["src"])} if src["overruled_by"] else {})

    def proxies(self, query: str, limit: int = 3, *, source_filter: str = "all", min_cover: float = 0.35) -> list[dict]:
        """본문이 없는 판례를 다른 판결이 옮겨 적은 문장. 질의 낱말의 min_cover 넘게 든 것만, 판례마다 하나."""
        ts, miss = self.query_terms(query)
        total = sum(self.idf(t) for t in (*ts, *miss))
        out, seen = [], set()
        if not ts:
            return out
        for (i,) in self.db.execute("SELECT rowid FROM proxy_fts WHERE proxy_fts MATCH ? ORDER BY bm25(proxy_fts), rowid LIMIT 20", (self._match(ts),)).fetchall():
            r = self.db.execute("SELECT * FROM proxy_holdings WHERE id=?", (i,)).fetchone()
            if r["dst_case"] in seen or (r["src"], r["start"]) in seen or source_filter != "all" and ("헌" in r["dst_case"]) != (source_filter == "cc"):
                continue
            got = self._proxy(r)
            words = set(self.tok(got["text"]))
            if sum(self.idf(t) for t in ts if t in words) >= min_cover * total:
                seen |= {r["dst_case"], (r["src"], r["start"])}  # 병합 번호가 같은 문장을 두 번 내지 않게 한다
                out.append(got)
                if len(out) >= limit:
                    break
        return out

    def absent(self, query: str, picked=(), limit: int = 5) -> dict:
        """있다는 것은 알지만 색인에 없는 관련 판결: 질의에 적힌 번호, 질의의 조문에 걸린 것, 찾은 판결이 인용한 것."""
        nos: dict[str, str] = {c: "질의에 적힌 번호" for c in find_cases(query)}
        for k in self.query_articles(query):
            nos |= {c: f"{k} 참조" for (c,) in self.db.execute("SELECT case_no FROM absent_articles WHERE statute_key=? ORDER BY case_no", (k,)) if c not in nos}
        for p in picked:
            nos |= {c: f"{self.rows[p]['case_no']} 이 인용" for (c,) in self.db.execute("SELECT DISTINCT dst_case FROM cites WHERE src=? AND dst IS NULL ORDER BY dst_case", (p,)) if c not in nos}
        rows = [self._absent_row(r) | {"why": nos[c]} for c in nos if (r := self.db.execute("SELECT * FROM known_absent WHERE case_no=?", (c,)).fetchone())]
        rows.sort(key=lambda r: (r["why"] != "질의에 적힌 번호", -r["cited_by"], r["case_no"]))
        return {"count": len(rows), "items": rows[:limit]}

    @staticmethod
    def _absent_row(r) -> dict:
        return {"case_no": r["case_no"], "court": r["court"], "decided_on": r["decided_on"], "case_name": r["case_name"], "source_seq": r["source_seq"], "cited_by": r["cited_by"],
                "in_archive": bool(r["in_archive"]), "not_found": bool(r["not_found"])}

    def resolve_law(self, name: str) -> str | None:
        return self.aliases.get(ix.squash(unicodedata.normalize("NFC", str(name))))

    def statute_key(self, key: str) -> str | None:
        """'민법 454조'·'민법제454조'·'헌법 제10조' → '민법 제454조'·'대한민국헌법 제10조'. '구 ○○법 제N조' 도 받는다."""
        m = re.match(r"\s*(?P<old>구\s+)?(?P<law>.+?)\s*제?\s*(?P<n>\d{1,4})\s*조(?:\s*의\s*(?P<b>\d{1,2}))?", unicodedata.normalize("NFC", str(key)))
        law = m and self.resolve_law(m["law"])
        return f"{'구 ' if m['old'] else ''}{law} {bi.article_label(int(m['n']), int(m['b'] or 0))}" if law else None

    def statute_lookup(self, statute_key: str) -> dict:
        """law_as_of 에 시행 중인 문언. 없으면 없다고 적는다(뒤의 문언을 대신 내지 않는다)."""
        key = self.statute_key(statute_key)
        r = self.db.execute("SELECT * FROM statutes WHERE statute_key=?", (key,)).fetchone() if key else None
        if r:
            return {"statute_key": key, "status": "ok", "title": r["title"], "body": r["body"], "effective_from": r["effective_from"], "as_of": self.law_as_of}
        g = self.db.execute("SELECT * FROM statute_gaps WHERE statute_key=?", (key,)).fetchone() if key else None
        if g:
            return {"statute_key": key, "status": "no_text_asof", "note": f"{self.law_as_of} 에 시행 중인 문언이 자료에 없다", "as_of": self.law_as_of}
        return {"statute_key": key or statute_key, "status": "unknown", "note": "자료에 없는 조문이다"}

    def statute_search(self, query: str, *, law: str | None = None, limit: int = 5) -> list[dict]:
        """law_as_of 문언의 어휘 검색. 질의에 적힌 조문이 맨 앞이다. 조문 검색표가 없는 색인이면 빈 목록."""
        rows = [self.statute_lookup(k) for k in self.query_articles(query)]
        out = {r["statute_key"]: {k: r[k] for k in ("statute_key", "title", "body", "effective_from")} for r in rows if r["status"] == "ok"}
        ts = [t for t in dict.fromkeys(self.tok(query)) if len(t) > 1]
        if ts and self.has_statutes_fts:
            for r in self.db.execute(f"SELECT s.statute_key, s.title, s.body, s.effective_from FROM statutes_fts JOIN statutes s ON s.id=statutes_fts.rowid WHERE statutes_fts MATCH ?{' AND s.law=?' if law else ''}"
                                     " ORDER BY bm25(statutes_fts, 2.0, 1.0), s.id LIMIT ?", (self._match(ts), *([law] if law else []), limit)):
                out.setdefault(r["statute_key"], dict(r))
        return [r for r in out.values() if not law or r["statute_key"].rsplit(" ", 1)[0] == law][:limit]

    def article_lookup(self, statute_key: str, limit: int = 8, *, per_case: bool = True) -> dict:
        """조문 → 대표 쟁점 판례(statute_precedent_map 순위). 한 판결의 쟁점이 여럿 걸리면 가장 앞 것을 내고 나머지는 more_issues 로 센다."""
        key = self.statute_key(statute_key)
        if key is None:
            return {"statute_key": statute_key, "error": "모르는 법 이름이거나 조문 꼴이 아니다", "issues": []}
        rows = self.db.execute("""SELECT m.rank, m.score, m.via, m.prec_id, i.item_no, i.question, i.polarity, i.holding, i.opinion_type, p.case_no, p.court, p.decided_on, p.en_banc, p.cited_by, p.overruled_by
          FROM statute_precedent_map m JOIN issue_units i ON i.id=m.issue_id JOIN precedents p ON p.id=m.prec_id
          WHERE m.statute_key=? AND i.opinion_type IN ('법정의견','다수의견') ORDER BY m.rank""", (key,)).fetchall()
        out: dict = {}
        for r in rows:
            k = r["prec_id"] if per_case else r["rank"]
            if k in out:
                out[k]["more_issues"] += 1
            elif len(out) < max(1, limit):
                warn = self.warning(r["prec_id"])
                out[k] = {x: r[x] for x in ("rank", "case_no", "court", "decided_on", "item_no", "question", "polarity", "holding", "cited_by", "score", "via")} | {"en_banc": bool(r["en_banc"]), "more_issues": 0} | ({"warning": warn} if warn else {})
        absent = self.db.execute("SELECT count(*) FROM absent_articles WHERE statute_key=?", (key,)).fetchone()[0]
        st = self.statute_lookup(key)
        return {"statute_key": key, "statute": {k: st[k] for k in ("status", "title", "effective_from", "note") if k in st}, "issues": list(out.values()), "total_issues": len(rows),
                "total_cases": len({r["prec_id"] for r in rows}), "absent_cases": absent}

    def case_lookup(self, case_no: str, archive_db=None, *, max_chars: int = 4000) -> dict:
        """사건번호 → 색인 → 아카이브(선고일 < cutoff) → 본문 없음 목록 → 모름. 상한 뒤 판결은 '모름' 과 똑같은 답이다."""
        no = (find_cases(str(case_no)) or case_list(str(case_no)) or [re.sub(r"\s", "", str(case_no))])[0]
        r = self.db.execute("SELECT prec_id FROM case_nos WHERE case_no=?", (no,)).fetchone()
        if r:
            p, x = r[0], self.rows[r[0]]
            body = self.db.execute("SELECT body FROM precedents WHERE id=?", (p,)).fetchone()[0]
            issues = [dict(u) for u in self.db.execute("SELECT item_no, question, holding, polarity, opinion_type AS opinion FROM issue_units WHERE prec_id=? ORDER BY id", (p,))]
            for u in issues:
                if u["opinion"] not in bi.MAIN:
                    u["label"] = LABELS.get(u["opinion"], f"[{u['opinion']} — 판례 아님]")
            out = {"status": "index", "case_no": x["case_no"], "court": x["court"], "decided_on": x["decided_on"], "case_name": x["case_name"], "en_banc": bool(x["en_banc"]), "cited_by": x["cited_by"],
                   "issues": issues, "text": body[:max_chars], "total_chars": len(body), "source_url": x["source"]}
            return out | ({"warning": self.warning(p), "overruled_by": [self.rows[i]["case_no"] for i in self.changed_by.get(p, ())]} if x["overruled_by"] else {})
        path = archive_db or self.archive_db
        if path and (got := self._from_archive(path, no, max_chars)):
            return got
        k = self.db.execute("SELECT * FROM known_absent WHERE case_no=?", (no,)).fetchone()
        if k:
            px = [self._proxy(r) for r in self.db.execute("SELECT * FROM proxy_holdings WHERE dst_case=? ORDER BY id LIMIT 3", (no,)).fetchall()]
            return {"status": "known_absent", **self._absent_row(k), "note": "목록이나 인용으로 있는 것은 알지만 본문이 색인에 없다", "proxy_holdings": px}
        return {"status": "unknown", "case_no": no, "note": UNKNOWN}

    def _from_archive(self, path, no: str, max_chars: int) -> dict | None:
        """아카이브 읽기 전용 조회. 시점은 SQL 의 decision_date < cutoff 로 걸고, 그 판결의 번호 가운데 하나라도(병합 사건) 상한 뒤 날짜로 있으면 내지 않는다. 게재 표시는 상한 뒤 인용까지 본 값이라 내지 않는다."""
        db = ro(path)
        try:
            r = db.execute("""SELECT d.decision_id, d.court, d.case_no, d.case_name, d.decision_date, d.is_en_banc, d.issues, d.holdings, d.body, d.source_url FROM decision_case_nos n JOIN decisions d USING(decision_id)
              WHERE n.case_no=? AND d.decision_date < ? AND NOT EXISTS (SELECT 1 FROM decision_case_nos a JOIN decision_case_nos m ON m.case_no=a.case_no JOIN decisions x ON x.decision_id=m.decision_id
                WHERE a.decision_id=d.decision_id AND x.decision_date >= ?) ORDER BY d.holdings IS NULL, d.decision_date DESC, d.decision_id LIMIT 1""", (no, self.cutoff, self.cutoff)).fetchone()
            if r is None or not bi.in_time(r[4], self.cutoff):
                return None
            by = [x[0] for x in db.execute("""SELECT DISTINCT s.case_no FROM citation_edges e JOIN decisions s ON s.decision_id=e.src_id
              WHERE e.dst_case_no IN (SELECT case_no FROM decision_case_nos WHERE decision_id=?) AND e.edge_type IN ('overrules','modifies') AND s.decision_date < ? AND s.decision_date > ? ORDER BY s.decision_date, s.case_no""",
                                           (r[0], self.cutoff, r[4]))]
        finally:
            db.close()
        out = {"status": "archive", "case_no": r[2], "court": r[1], "decided_on": r[4], "case_name": r[3], "en_banc": bool(r[5]), "issues_text": r[6], "holdings_text": r[7], "text": r[8][:max_chars],
               "total_chars": len(r[8]), "source_url": r[9], "note": "검색 색인에는 없는 판결이다(정선 기준 밖). 아카이브 원문을 읽었다"}
        return out | ({"warning": f"[⚠️ 판례변경됨: {', '.join(by)}]", "overruled_by": by} if by else {})
