"""자료 DB 조회와 여섯 도구. 모델을 부르지 않는다(0토큰, 결정론).

원문 열쇠(source_key): statute:민법:제107조 · precedent:2014다231378 · rule:O-R17
선고일이 시점 상한 앞이 아닌 판례, 그런 판례를 든 형식규칙, 조문에 붙은 상한 뒤 결정 부기는 어떤 조회에서도 돌려주지 않는다.
"""

import json
import math
import pathlib
import re
import sqlite3

from .common import (
    EXAM_CUTOFF, article_label, canon_law, case_list, case_pattern, find_cases, in_time, law_domain, quote_check, sha256_text, statute_refs, strip_late_notes, terms, textnorm)
from .corpus import SCHEMA, blocked_cases, cites_late, db_cutoff, insert_precedent, is_day
from .lawapi import LawApiAuthError, LawApiError

RULE_KINDS = ("split", "doctrine", "model_note")
TIMING_NOTE = {"after": "시험일 뒤에 개정된 조문 — 시험 당시 문언과 다를 수 있음",
               "check": "시험 전 1년 안에 개정된 조문 — 시험일에 시행 중이었는지 확인 필요",
               "base": "기존 자료의 문언 — 시험일에 시행 중이었는지 확인하지 않음"}  # library 가 붙인다. 자료 DB 에는 없는 값이다
_ARTICLE_RE = re.compile(r"제?\s*(\d{1,4})\s*조?(?:\s*의\s*(\d{1,2}))?")


def article_of(s) -> str | None:
    m = _ARTICLE_RE.match(str(s).strip())
    return article_label(int(m.group(1)), int(m.group(2) or 0)) if m else None


def clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n].rstrip() + " …(잘림)"


class Corpus:
    """legal_sensory.db 를 읽기만 한다. live 는 실시간으로 받은 판례를 두는 곁 DB(없어도 된다)."""

    def __init__(self, path, *, live_path=None, cutoff: str = EXAM_CUTOFF):
        self.cutoff, self.live = cutoff, None
        self.db = sqlite3.connect(f"{pathlib.Path(path).resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        try:
            self._open(live_path)
        except BaseException:
            self.close()
            raise

    def _open(self, live_path) -> None:
        cutoff = self.cutoff
        self.db.row_factory = sqlite3.Row
        self.db_cutoff = db_cutoff(self.db)
        if cutoff > self.db_cutoff:  # 그 사이에 선고된 것이 빠져 있고, 빠졌다는 것도 알 수 없다
            raise ValueError(f"시점 상한 {cutoff} 이 자료 DB 의 상한 {self.db_cutoff} 보다 늦다")
        if live_path:
            new = not pathlib.Path(live_path).exists()
            self.live = sqlite3.connect(str(live_path))
            self.live.row_factory = sqlite3.Row
            if new:
                self.live.executescript(SCHEMA)
        self.laws = [r[0] for r in self.db.execute("SELECT DISTINCT law FROM statutes ORDER BY law")]
        self._law_by_norm = {textnorm(x): x for x in self.laws}
        self._n = {t: max(1, self.db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]) for t in ("statutes", "precedents", "formal_rules")}
        self._blocked_cases = frozenset().union(*(blocked_cases(c, cutoff) for c in self._conns()))
        self._blocked_re = case_pattern(self._blocked_cases)
        # 빌드가 이미 뺐어야 하지만, 앞 판 DB 나 더 이른 cutoff 에서도 새지 않게 여기서 다시 뺀다
        self._cleaned = {i: clean for i, body in self.db.execute("SELECT id, body FROM statutes")
                         for clean, notes in [strip_late_notes(body, cutoff, self._blocked_cases)] if notes}
        self._texts: dict[str, list[tuple[int, str]]] = {}
        self._hits: dict[tuple, frozenset] = {}

    def close(self) -> None:
        self.db.close()
        if self.live:
            self.live.close()

    # ---------- 순위 매기기 ----------

    _BODY = {"statutes": "coalesce(title,'')||' '||body", "precedents": "coalesce(holdings,'')||' '||coalesce(summary,'')||' '||body",
             "formal_rules": "coalesce(provision,'')||' '||coalesce(question,'')||' '||readings||' '||coalesce(conditions,'')"}

    def postings(self, table: str, term: str) -> frozenset:
        """용어가 든 줄의 id. 세 글자 이상은 FTS5, 두 글자는 메모리에 올린 본문에서 찾고 한 번 찾은 것은 기억한다."""
        key = (table, term)
        if key not in self._hits:
            if len(term) >= 3:
                rows = self.db.execute(f"SELECT rowid FROM {table}_fts WHERE {table}_fts MATCH ?", ('"' + term.replace('"', '""') + '"',))
                self._hits[key] = frozenset(r[0] for r in rows)
            else:
                if table not in self._texts:
                    self._texts[table] = [tuple(r) for r in self.db.execute(f"SELECT id, {self._BODY[table]} FROM {table} ORDER BY id")]
                self._hits[key] = frozenset(i for i, text in self._texts[table] if term in text)
        return self._hits[key]

    def df(self, table: str, term: str) -> int:
        return len(self.postings(table, term))

    def idf(self, table: str, term: str) -> float:
        return math.log((self._n[table] + 1) / (self.df(table, term) + 0.5))

    def expand(self, table: str, ts: list[str]) -> list[str]:
        """자료에 없는 합성어는 자료에 있는 두 조각으로 나눈다(신주발행무효 → 신주발행 + 무효)."""
        out: dict[str, None] = {}
        for t in ts:
            parts = [t]
            if len(t) >= 4 and not self.df(table, t):
                parts = next(([t[:i], t[i:]] for i in range(len(t) - 2, 1, -1) if self.df(table, t[:i]) and self.df(table, t[i:])), [t])
            out.update(dict.fromkeys(parts))
        return list(out)

    def _candidates(self, conn, table: str, ts: list[str], limit: int = 80) -> list[sqlite3.Row]:
        """세 글자 이상은 FTS5(trigram), 두 글자 용어는 본문 검색으로 후보를 모은다."""
        ids: dict[int, None] = {}
        long = [t for t in ts if len(t) >= 3]
        if long:
            match = " OR ".join('"' + t.replace('"', '""') + '"' for t in long)
            ids.update(dict.fromkeys(r[0] for r in conn.execute(
                f"SELECT rowid FROM {table}_fts WHERE {table}_fts MATCH ? ORDER BY bm25({table}_fts), rowid LIMIT ?", (match, limit))))
        short = sorted((t for t in ts if len(t) == 2), key=lambda t: (-self.idf(table, t), t))[:4]
        pairs = [(a, b) for i, a in enumerate(short) for b in short[i + 1:]] or [(a, a) for a in short]
        body = self._BODY[table]
        for a, b in pairs:
            if conn is self.db:
                ids.update(dict.fromkeys(sorted(self.postings(table, a) & self.postings(table, b))[:120]))
            else:
                ids.update(dict.fromkeys(r[0] for r in conn.execute(f"SELECT id FROM {table} WHERE instr({body}, ?) AND instr({body}, ?)", (a, b))))
        if not ids:
            return []
        return conn.execute(f"SELECT * FROM {table} WHERE id IN ({','.join('?' * len(ids))}) ORDER BY id", list(ids)).fetchall()

    def _score(self, table: str, ts: list[str], fields: list[tuple[str, float]], length: int, typical: int) -> tuple[float, float]:
        """용어마다 idf × 포화 빈도 × 칸 무게. (점수, 맞은 용어 idf 의 비율)."""
        score, hit, total = 0.0, 0.0, 0.0
        for t in ts:
            best = 0.0
            idf = max(0.1, self.idf(table, t))
            total += idf
            for text, w in fields:
                tf = text.count(t)
                if tf:
                    best = max(best, w * tf / (tf + 0.6 + 0.6 * length / typical))
            if best:
                hit += idf
                score += idf * best
        return score, hit / total if total else 0.0

    # ---------- 조문 ----------

    def resolve_law(self, name: str) -> str | None:
        n = canon_law(str(name))
        if n in self.laws:
            return n
        return self._law_by_norm.get(textnorm(n))

    def _served(self, r):
        """모든 조문 조회가 거치는 곳: 상한 뒤 결정 부기를 뺀 본문으로 바꾼다."""
        return {**dict(r), "body": self._cleaned[r["id"]]} if r and r["id"] in self._cleaned else r

    def statute(self, law: str, article: str) -> sqlite3.Row | dict | None:
        return self._served(self.db.execute("SELECT * FROM statutes WHERE law=? AND article=?", (law, article)).fetchone())

    def neighbors(self, row) -> list:
        out = [self.db.execute(f"SELECT * FROM statutes WHERE law=? AND sort{op}? ORDER BY sort {way} LIMIT 1", (row["law"], row["sort"])).fetchone()
               for op, way in (("<", "DESC"), (">", "ASC"))]
        return [self._served(r) for r in out if r]

    def search_statutes(self, query: str, *, law: str | None = None, limit: int = 5, subject: str | None = None,
                        min_cover: float = 0.0) -> list[tuple[float, sqlite3.Row]]:
        ts = self.expand("statutes", terms(query, 14))
        scored = []
        for r in self._candidates(self.db, "statutes", ts, 160 if law else 80):
            if law and r["law"] != law:
                continue
            r = self._served(r)
            s, hit = self._score("statutes", ts, [(r["title"] or "", 1.6), (r["body"], 1.0)], len(r["body"]), 220)
            if subject and law_domain(r["law"]) != subject:
                s *= 0.3
            if hit > min_cover and "삭제" not in r["body"][:20]:
                scored.append((s, r))
        return sorted(scored, key=lambda x: (-x[0], x[1]["law"], x[1]["sort"]))[:limit]

    # ---------- 판례 ----------

    def _conns(self):
        return [c for c in (self.db, self.live) if c is not None]

    def precedent(self, case_no: str) -> sqlite3.Row | None:
        """사건번호로 찾는다. 병합 사건('2014다1,2')은 그중 하나로도 찾는다."""
        want = (find_cases(case_no) or [re.sub(r"\s", "", case_no)])[0]
        tail = re.search(r"\d*$", want)[0]
        for c in self._conns():
            for r in c.execute("SELECT * FROM precedents WHERE instr(case_no, ?) AND decided_on<? ORDER BY case_no", (tail, self.cutoff)):
                if in_time(r["decided_on"], self.cutoff) and (r["case_no"] == want or want in case_list(r["case_no"])):  # 날짜가 빈 판례는 내지 않는다
                    return r
        return None

    def is_blocked(self, case_no: str) -> bool:
        """상한 앞에 선고되지 않은 것으로 막은 번호인가. 병합 사건은 하나라도 걸리면 막는다."""
        return not self._blocked_cases.isdisjoint([*find_cases(case_no), *case_list(case_no)])

    def search_precedents(self, query: str, *, limit: int = 5, min_cover: float = 0.0) -> list[tuple[float, sqlite3.Row]]:
        return [(s, r) for s, _, r in self.search_precedents_with_cover(query, limit=limit, min_cover=min_cover)]

    def search_precedents_with_cover(self, query: str, limit: int | None = 5, min_cover: float = 0.0) -> list[tuple[float, float, sqlite3.Row]]:
        """(점수, 맞은 용어의 idf 비율, 판례). limit 이 None 이면 후보를 모두 돌려준다."""
        ts = self.expand("precedents", terms(query, 14))
        scored = {}
        for c in self._conns():
            for r in self._candidates(c, "precedents", ts):
                if not in_time(r["decided_on"], self.cutoff):
                    continue
                head = (r["holdings"] or "") + "\n" + (r["summary"] or "")
                s, hit = self._score("precedents", ts, [(head, 1.5), (r["body"], 0.7)], len(head) or 800, 800)
                if hit > min_cover:
                    scored.setdefault(r["case_no"], (s, hit, r))
        return sorted(scored.values(), key=lambda x: (-x[0], x[2]["case_no"]))[:limit]

    def passage(self, text: str, query: str, limit: int = 420) -> str:
        """원문에서 검색어가 가장 많이 든 이어진 토막을 글자 그대로 자른다."""
        ts = terms(query, 14)
        units = [m.span() for m in re.finditer(r"[^\n]+?(?:다\.(?=\s|$)|$)|[^\n]+", text, re.M)]
        if not units:
            return clip(text, limit)
        value = [sum(self.idf("precedents", t) for t in ts if t in text[a:b]) for a, b in units]
        best = max(range(len(units)), key=lambda i: (value[i], -i))
        a, b = units[best]
        i = best + 1
        while i < len(units) and units[i][1] - a <= limit:
            b = units[i][1]
            i += 1
        return clip(text[a:b].strip(), limit)

    # ---------- 형식규칙 ----------

    def _rule_ok(self, r: sqlite3.Row) -> bool:
        """보일 수 있는 어느 칸에도 상한 뒤에 선고된 판례가 없어야 한다."""
        return not cites_late(r, self._blocked_cases, self.cutoff)

    def rule(self, rule_id: str) -> sqlite3.Row | None:
        r = self.db.execute("SELECT * FROM formal_rules WHERE rule_id=?", (rule_id,)).fetchone()
        return r if r and self._rule_ok(r) else None

    def match_rules(self, query: str, articles: dict[tuple, float] | None = None, *, subject: str | None = None, limit: int = 5,
                    kinds=RULE_KINDS, min_cover: float = 0.15, strict: bool = False) -> list[tuple[float, sqlite3.Row]]:
        """글에 든 용어와 조문이 함께 맞는 규칙. articles: {(법, 조): 무게}. strict 면 인용 조문이 같아도 min_cover 를 넘어야 한다."""
        ts = self.expand("formal_rules", terms(query, 20))
        articles = articles or {}
        rows = {r["id"]: r for r in self._candidates(self.db, "formal_rules", ts, 120)}
        bonus: dict[int, float] = {}
        for (law, art), w in articles.items():
            for r in self.db.execute("SELECT f.* FROM formal_rules f JOIN rule_articles a ON a.rule_id=f.id WHERE a.article=? AND a.law=? ORDER BY f.id", (art, law)):
                rows.setdefault(r["id"], r)
                bonus[r["id"]] = max(bonus.get(r["id"], 0.0), w)
        out = []
        for i, r in sorted(rows.items()):
            if r["kind"] not in kinds or not self._rule_ok(r) or (subject and r["domain"] != subject):
                continue
            claims = " ".join(x.get("claim") or "" for x in json.loads(r["readings"]))
            s, hit = self._score("formal_rules", ts, [(f"{r['question'] or ''} {r['provision'] or ''}", 1.4), (claims, 1.0), (r["conditions"] or "", 0.5)],
                                 len(claims) + len(r["question"] or ""), 300)
            if hit < min_cover and (strict or not (hit and bonus.get(i, 0) >= 3)):
                continue
            s += bonus.get(i, 0.0)
            s *= {"split": 1.25, "doctrine": 1.0, "model_note": 0.5}[r["kind"]]
            out.append((s, r))
        return sorted(out, key=lambda x: (-x[0], x[1]["rule_id"]))[:limit]

    # ---------- 원문 열쇠 ----------

    def source(self, key: str) -> tuple[str, str] | None:
        """(정리한 열쇠, 원문). 열쇠를 읽지 못하거나 원문이 없으면 None."""
        k = str(key or "").strip()
        kind, _, rest = k.partition(":")
        kind, rest = (kind.strip().lower(), rest.strip()) if rest else ("", k)
        if kind == "rule":
            r = self.rule(rest)
            return (f"rule:{r['rule_id']}", rule_text(r)) if r else None
        if kind == "precedent" or (not kind and find_cases(rest)):
            r = self.precedent(rest)
            return (f"precedent:{r['case_no']}", r["body"]) if r else None
        if kind == "statute" or not kind:
            law, art = (rest.rsplit(":", 1) + [""])[:2] if ":" in rest else (None, None)
            if law is None:
                refs = statute_refs(rest)
                law, art = (refs[0]["law"], refs[0]["article"]) if refs and refs[0]["law"] else (None, None)
            law, art = self.resolve_law(law) if law else None, article_of(art) if art else None
            r = self.statute(law, art) if law and art else None
            return (f"statute:{r['law']}:{r['article']}", r["body"]) if r else None
        return None


def rule_text(r: sqlite3.Row, cond_limit: int = 4000, brief: bool = False) -> str:
    """규칙을 줄글로. 원문을 확인한 것과 아닌 것을 분명히 적는다. brief 는 겹치는 학설과 정리 이름을 뺀다."""
    lines = [f"쟁점 {r['rule_id']} [{r['provision'] or '조문 미지정'}] {r['question'] or ''}".rstrip()]
    readings = json.loads(r["readings"])
    named = {x["name"]: x.get("claim") or "" for x in readings}
    verified = bool(r["quote_checked"])
    status = "판결 원문과 대조함" if verified else ("판례의 결론을 확인하지 못함" if not r["precedent_reading"] else "판결 원문 미대조 — 참고만 할 것")
    if r["kind"] == "model_note":
        lines += [f"조문 형식화 설명: {readings[0].get('claim', '')}"]
    else:
        if r["precedent_reading"]:
            case = f"{r['case_no']} ({r['decided_on']})" if r["case_no"] and r["decided_on"] else (r["case_no"] or "사건번호 미기재")
            lines.append(f"대법원 판례 읽기({status}, {case}): {named.get(r['precedent_reading'], '')}")
        if r["text_reading"] and r["text_reading"] != r["precedent_reading"]:
            lines.append(f"문언에 충실한 읽기({r['text_reading']}): {named.get(r['text_reading'], '')}")
        shown = {textnorm(named.get(x, "")) for x in (r["precedent_reading"], r["text_reading"]) if x}
        pair = {"읽기 A", "읽기 B"} if brief and r["kind"] == "split" else set(named)
        lines += [f"다른 읽기({n}): {c}" for n, c in named.items() if n in pair and c and textnorm(c) not in shown]
        if not r["precedent_reading"]:
            lines.append(f"상태: {status}")
    if r["quote"] and verified:
        lines.append(f"판결 문장(precedent:{r['case_no']}): \"{r['quote']}\"")
    if r["conditions"]:
        lines.append("핵심 조건: " + clip(r["conditions"], cond_limit))
    thms = json.loads(r["theorems"] or "[]")
    if thms and r["kind"] == "split" and not brief:
        lines.append("Lean 정리: " + ", ".join(thms[:4]))
    return "\n".join(lines)


def diverges(r: sqlite3.Row) -> bool:
    """판례가 택한 읽기가 있고, 다른 읽기와 갈리는 규칙."""
    return bool(r["precedent_reading"]) and len(json.loads(r["readings"])) >= 2


# ---------- 도구 ----------

TOOL_DOC = """- statute_lookup {"law_name": "민법", "article": "제107조"} : 조문 전문과 앞뒤 조문
- statute_search {"query": "검색어", "law_name": null, "limit": 5} : 조문 검색
- precedent_search {"query": "검색어", "case_no": null, "limit": 5} : 대법원 판례 검색
- read_source {"source_key": "precedent:2014다231378", "offset": 0, "max_chars": 2500} : 원문 읽기
- vexations_check {"query": "쟁점 설명"} : 조문의 문언 읽기와 판례가 갈리는 쟁점 조회
- verify_quote {"source_key": "statute:민법:제107조", "quote": "원문 구절"} : 인용이 원문에 글자 그대로 있는지 확인"""

_ARGS = {
    "statute_lookup": ({"law_name": str, "article": str}, {}),
    "statute_search": ({"query": str}, {"law_name": str, "limit": int}),
    "precedent_search": ({}, {"query": str, "case_no": str, "limit": int}),
    "read_source": ({"source_key": str}, {"offset": int, "max_chars": int}),
    "vexations_check": ({"query": str}, {}),
    "verify_quote": ({"source_key": str, "quote": str}, {}),
}


# 로컬 판례가 이만큼 맞지 않으면 실시간으로 더 찾는다: 가장 잘 맞은 것의 비율, 적정하다고 볼 비율과 건수
TOP_COVER, GOOD_COVER, GOOD_HITS = 0.72, 0.55, 2
RESULT_COVERS = (0.22, 0.10)  # 판례 검색 결과의 최소 비율. 앞의 값으로 하나도 없을 때만 뒤의 값을 쓴다
MIN_TEXT = 80  # 글을 이보다 짧게 잘라야 들어가는 항목은 아예 뺀다


def json_len(x) -> int:
    return len(json.dumps(x, ensure_ascii=False))


def shrink(item: dict, room: int) -> dict | None:
    """본문 칸 하나를 잘라 room 글자에 맞춘다. 맞출 수 없으면 None."""
    k = next((k for k in ("text", "closest_passage", "error", "reason") if isinstance(item.get(k), str)), None)
    if k is None:
        return None

    def cut(n: int) -> dict:
        if "next_offset" in item:  # 원문 읽기는 자른 자리부터 이어 읽게 한다
            return {**item, k: item[k][:n], "next_offset": item["offset"] + n}
        return {**item, k: clip(item[k], n)}

    lo, hi = min(MIN_TEXT, len(item[k])), len(item[k])
    if json_len(cut(lo)) > room:
        return None
    while lo < hi:  # 들어가는 가장 긴 길이
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if json_len(cut(mid)) <= room else (lo, mid - 1)
    return cut(lo)


def fit(out: dict, room: int) -> dict:
    """도구 결과를 JSON 으로 room 글자 안에 들게 한다. 뒤 항목부터 빼고 뺀 수를 omitted 에 적는다."""
    if json_len(out) <= room:
        return out
    listed = next((k for k in ("results", "neighbors") if isinstance(out.get(k), list)), None)
    if not listed:
        return shrink(out, room) or {"error": "결과가 글자 수 상한을 넘어 싣지 못했다"}
    items = out[listed]
    pack = lambda kept: {**out, listed: kept, "omitted": len(items) - len(kept)}  # noqa: E731
    if json_len(pack([])) > room:
        return shrink(pack([]), room) or {"error": "결과가 글자 수 상한을 넘어 싣지 못했다"}
    kept: list[dict] = []
    for it in items:
        spare = room - json_len(pack(kept + [it])) + json_len(it)
        small = it if json_len(it) <= spare else shrink(it, spare)
        if small:
            kept.append(small)
        if small is not it:
            break
    return pack(kept)


class ToolBox:
    """문항 하나 동안의 도구 묶음. 모델에게 실제로 보여 준 원문 열쇠(seen)·규칙(rule_hits)과 호출 기록을 갖는다.

    도구는 결과만 만들고 기록하지 않는다. 글자 수에 맞춰 자른 뒤 전달한 것만 show 가 기록한다.
    """

    def __init__(self, corpus: Corpus, *, subject: str | None = None, live_client=None, live_budget: int = 8):
        self.corpus = corpus
        self.subject = subject
        self.live = live_client if corpus.live is not None else None
        self.live_budget = live_budget
        self.seen: dict[str, None] = {}
        self.rule_hits: dict[str, None] = {}
        self.calls: list[dict] = []
        self._done: dict[str, None] = {}

    def show(self, out: dict) -> dict:
        """전달한 결과에 본문이나 대조 결과가 실제로 든 원문만 조회한 것으로 적는다."""
        for it in (out, *out.get("results", ()), *out.get("neighbors", ())):
            key = it.get("source_key")
            if not key or it.get("text") == "":
                continue
            self.seen[key] = None
            if key.startswith("rule:") and "text" in it:
                self.rule_hits[key.removeprefix("rule:")] = None
                for quoted in re.findall(r'^판결 문장\((precedent:[^)\n]+)\): "\S', it["text"], re.M):
                    self.seen[quoted] = None
        return out

    def call(self, name, args) -> dict:
        """한 번 부르고 결과를 자르지 않고 그대로 보여 준다."""
        return self.call_many([(name, args)])[0]

    def call_many(self, jobs: list[tuple], budget: int | None = None) -> list[dict]:
        """차례로 부른 뒤 결과의 JSON 길이 합이 budget 을 넘지 않게 나눠 싣는다. 짧은 결과가 남긴 자리는 긴 결과가 쓴다."""
        jobs = [(n, {k: v for k, v in a.items() if v is not None} if isinstance(a, dict) else None) for n, a in jobs]
        outs, asked = [], []
        for n, a in jobs:
            before = len(self._done)
            outs.append(self._call(n, a))
            asked.append(list(self._done)[before:])
        shown = list(outs)
        if budget is not None:
            order = sorted(range(len(outs)), key=lambda i: json_len(outs[i]))
            for rank, i in enumerate(order):
                shown[i] = fit(outs[i], budget // (len(order) - rank))
                budget -= json_len(shown[i])
        for (name, args), keys, full, out in zip(jobs, asked, outs, shown):
            if out is not full:  # 다 보여 주지 못한 조회는 다시 부를 수 있게 한다
                for k in keys:
                    self._done.pop(k, None)
            self.show(out)
            text = json.dumps(out, ensure_ascii=False)
            self.calls.append({"name": clip(str(name), 60), "args": args, "ok": "error" not in out, "chars": len(text), "sha256": sha256_text(text), "head": text[:200]})
        return shown

    def _call(self, name, args) -> dict:
        """잘못된 이름·인자는 예외가 아니라 error 로 돌려준다."""
        if not isinstance(name, str):
            return {"error": "도구 이름은 문자열이어야 한다", "available": sorted(_ARGS)}
        if name not in _ARGS:
            return {"error": f"없는 도구: {name}", "available": sorted(_ARGS)}
        if args is None:
            return {"error": "arguments 는 JSON 객체여야 한다"}
        need, opt = _ARGS[name]
        kinds = {**need, **opt}
        missing, extra = sorted(set(need) - set(args)), sorted(set(args) - set(kinds))
        if missing or extra:
            return {"error": f"인자 오류: 빠짐 {missing}, 모름 {extra}"}
        try:
            args = {k: kinds[k](v) for k, v in args.items()}
        except (TypeError, ValueError, OverflowError):
            return {"error": "인자 형식이 맞지 않는다"}
        key = json.dumps([name, args], ensure_ascii=False, sort_keys=True)
        if key in self._done:
            return {"error": "같은 조회를 이미 했다. 앞의 결과를 쓰거나 다른 조회를 한다"}
        self._done[key] = None
        if "limit" in args:
            args["limit"] = min(max(args["limit"], 1), 8)
        return getattr(self, name)(**args)

    def statute_lookup(self, law_name: str, article: str) -> dict:
        c = self.corpus
        law, art = c.resolve_law(law_name), article_of(article)
        if not law:
            near = [x for x in c.laws if textnorm(law_name)[:2] in textnorm(x)][:6]
            return {"error": f"자료에 없는 법령: {law_name}", "similar": near}
        r = c.statute(law, art) if art else None
        if not r:
            return {"error": f"{law} {article}: 자료에 없는 조문"}
        out = {"source_key": f"statute:{law}:{art}", "text": clip(r["body"], 2500)}
        if r["timing"] in TIMING_NOTE:
            out["caution"] = TIMING_NOTE[r["timing"]]
        out["neighbors"] = [{"source_key": f"statute:{n['law']}:{n['article']}", "text": clip(n["body"], 350)} for n in c.neighbors(r)]
        return out

    def statute_search(self, query: str, law_name: str | None = None, limit: int = 5) -> dict:
        law = self.corpus.resolve_law(law_name) if law_name else None
        if law_name and not law:
            return {"error": f"자료에 없는 법령: {law_name}"}
        rows = self.corpus.search_statutes(query, law=law, limit=limit, subject=self.subject)
        return {"results": [self.statute_item(r, 500) for _, r in rows]}

    def statute_item(self, r, n: int) -> dict:
        out = {"source_key": f"statute:{r['law']}:{r['article']}", "text": clip(r["body"], n)}
        if r["timing"] in TIMING_NOTE:
            out["caution"] = TIMING_NOTE[r["timing"]]
        return out

    def precedent_item(self, r, query: str, n: int = 650) -> dict:
        return {"source_key": f"precedent:{r['case_no']}", "decided_on": r["decided_on"], "case_name": r["case_name"],
                "text": self.corpus.passage(r["summary"] or r["holdings"] or r["body"], query or (r["holdings"] or ""), n)}

    def precedent_search(self, query: str = "", case_no: str | None = None, limit: int = 5) -> dict:
        if not query.strip() and not case_no:
            return {"error": "query 나 case_no 가운데 하나는 있어야 한다"}
        c = self.corpus
        if case_no:
            r = c.precedent(case_no)
            if not r and not c.is_blocked(case_no):
                self._live(case_no=case_no)
                r = c.precedent(case_no)
            if r:
                return {"results": [self.precedent_item(r, query, 900)]}
            if not query.strip():
                return {"results": [], "note": "자료에 없는 사건번호. 이 번호를 근거로 쓰지 않는다"}
        if self.live is not None and self.live_budget > 0:
            covers = [cover for _, cover, _ in c.search_precedents_with_cover(query, limit=None)]
            if max(covers, default=0.0) < TOP_COVER or sum(x >= GOOD_COVER for x in covers) < GOOD_HITS:
                self._live_query(query)
        rows = next((rows for m in RESULT_COVERS if (rows := c.search_precedents_with_cover(query, limit=limit, min_cover=m))), [])
        return {"results": [self.precedent_item(r, query) for _, _, r in rows]}

    def _live_query(self, query: str) -> None:
        """긴 검색어를 자료에서 가장 드문 용어 셋으로 줄여 찾고, 없으면 둘로 한 번 더 찾는다(법령정보센터는 AND 검색이다).

        자료에 없는 용어는 오타일 수 있어, 자료에 있는 용어가 둘이 안 될 때만 뒤에 붙인다.
        끝난 검색은 곁 DB 의 enrich_log 에 적어 다시 부르지 않는다. 도중에 실패한 검색은 적지 않는다.
        """
        c = self.corpus
        ts = c.expand("precedents", terms(query, 12))
        known = [t for t in ts if c.df("precedents", t) > 0]
        ranked = sorted(known, key=lambda t: (-c.idf("precedents", t), -len(t)))
        if len(known) < 2:
            ranked += sorted((t for t in ts if c.df("precedents", t) == 0), key=lambda t: -len(t))
        for short in dict.fromkeys(" ".join(ranked[:n]) for n in (3, 2)):
            done = c.live.execute("SELECT hits FROM enrich_log WHERE query=?", (f"q:{short}",)).fetchone()
            hits = done[0] if done else self._live(query=short, display=5)
            if hits is None:
                return
            if not done:
                with c.live as db:
                    db.execute("INSERT INTO enrich_log VALUES(?,?)", (f"q:{short}", hits))
            if hits:
                return

    def _live(self, *, display: int = 3, **job) -> int | None:
        """법령정보센터에서 한 번 찾아 대법원 판례를 곁 DB 에 넣는다. 찾은 건수를 돌려주고, 부르지 못했거나 다 받지 못했으면 None."""
        if self.live is None or self.live_budget <= 0 or not any(job.values()):
            return None
        self.live_budget -= 1
        c, failed = self.corpus, 0
        try:
            items = [x for x in self.live.search(**job, cutoff=c.cutoff, display=display)[:display] if not c.is_blocked(x["case_no"])]
            for it in items:
                if c.precedent(it["case_no"]):
                    continue
                try:
                    row = self.live.precedent(it["seq"], cutoff=c.cutoff)
                except LawApiAuthError:
                    raise
                except LawApiError:  # 한 건을 읽지 못하면 다음 것으로 가고, 두 번째면 멈춘다
                    failed += 1
                    if failed > 1:
                        break
                    continue
                if row and self._may_store(row):
                    self._store(row)
        except LawApiAuthError:
            self.live = None
            return None
        except LawApiError:
            return None
        return None if failed else len(items)

    def _may_store(self, row: dict) -> bool:
        """클라이언트가 이미 걸렀어야 하지만 곁 DB 에 넣기 전에 다시 본다: 대법원, 달력에 있고 상한 안인 선고일, 막지 않은 번호, 새 판례."""
        c = self.corpus
        return (row["court"] == "대법원" and is_day(row["decided_on"]) and in_time(row["decided_on"], c.cutoff)
                and not c.is_blocked(row["case_no"]) and not c.precedent(row["case_no"]))

    def _store(self, row: dict) -> None:
        with self.corpus.live as db:
            insert_precedent(db, row, tier=4)
            rid = db.execute("SELECT id FROM precedents WHERE case_no=?", (row["case_no"],)).fetchone()[0]
            db.execute("INSERT INTO precedents_fts(rowid, case_no, case_name, holdings, summary, body) VALUES(?,?,?,?,?,?)",
                       (rid, row["case_no"], row["case_name"], row["holdings"], row["summary"], row["body"]))

    def read_source(self, source_key: str, offset: int = 0, max_chars: int = 2500) -> dict:
        got = self.corpus.source(source_key)
        if not got:
            return {"error": f"자료에 없는 원문: {source_key}"}
        key, body = got
        offset, max_chars = max(0, offset), min(max(200, max_chars), 4000)
        part = body[offset:offset + max_chars]
        return {"source_key": key, "offset": offset, "total_chars": len(body), "text": part,
                "next_offset": offset + max_chars if offset + max_chars < len(body) else None}

    def rule_card(self, r, cond: int = 350) -> dict:
        return {"source_key": f"rule:{r['rule_id']}", "text": rule_text(r, cond, brief=True)}

    def vexations_check(self, query: str) -> dict:
        arts = {(x["law"], x["article"]): 3.0 for x in statute_refs(query) if x["law"]}
        rows = self.corpus.match_rules(query, arts, subject=self.subject, limit=4)
        return {"results": [self.rule_card(r, 500) for _, r in rows]}

    def verify_quote(self, source_key: str, quote: str) -> dict:
        got = self.corpus.source(source_key)
        if not got:
            return {"ok": False, "reason": f"자료에 없는 원문: {source_key}"}
        key, body = got
        q = quote_check(body, quote)
        out = {"ok": q["ok"], "source_key": key, "level": q["level"]}
        if not q["ok"]:
            out["closest_passage"] = self.corpus.passage(body, quote, 300)
        return out
