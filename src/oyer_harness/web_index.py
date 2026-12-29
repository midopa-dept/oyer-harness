"""SQLite lexical retrieval for AskBox, without the classic vector engine."""
import contextlib
import sqlite3

from . import ask, corpus
from .common import case_list, terms
from .library import Library
from .mcp_server import Index, statute_dates
from .v05 import redact, window


@contextlib.contextmanager
def open_index(path):
    with contextlib.closing(corpus.ro(corpus.check_path(path))) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA trusted_schema=OFF")
        yield WebIndex(db)


class WebIndex(Index):
    """Share MCP's date-filtered lookups. Filter every read, even for mixed dates."""

    def __init__(self, db):
        self.db = db
        db.row_factory = sqlite3.Row
        meta = dict(db.execute("SELECT key,value FROM meta WHERE key IN ('cutoff','law_as_of')"))
        self.cutoff, self.as_of = meta["cutoff"], meta["law_as_of"]
        if not all(corpus.is_day(d) for d in (self.cutoff, self.as_of)):
            raise ValueError("색인 날짜 오류")
        self.aliases = dict(db.execute("SELECT alias_key,law FROM law_aliases"))
        db.execute("SELECT law,article,body,effective_from FROM statutes LIMIT 0")
        db.execute("""SELECT p.case_no,p.body,p.decided_on,p.overruled_by,p.court,p.case_name,
                      c.start,c.stop,c.opinion_type,c.is_law,n.case_no FROM precedents p
                      JOIN chunks c ON c.prec_id=p.id JOIN case_nos n ON n.prec_id=p.id LIMIT 0""")
        db.execute("SELECT rowid FROM chunks_fts LIMIT 0")

    def case_lookup(self, no, *, max_chars=4000):
        row = self.case(no)
        if not row:
            return {"status": "unknown"}
        return dict(status="index", case_no=row["case_no"], court=row["court"],
                    case_name=self.safe(row["case_name"] or ""), decided_on=row["decided_on"],
                    text=self.safe(row["body"])[:max_chars],
                    overruled_by=case_list(self.safe(row["overruled_by"] or "")))

    def article_lookup(self, name, limit=8):
        law, _, article = name.rpartition(" ")
        statute = self.source(f"statute:{law}:{article}")
        if not statute:
            return {"issues": []}
        rows = self.db.execute("""
            SELECT m.rank,m.score,m.via,m.prec_id,i.item_no,i.question,i.polarity,i.holding,
                   p.case_no,p.court,p.decided_on,p.en_banc,p.cited_by,p.overruled_by
              FROM statute_precedent_map m JOIN issue_units i ON i.id=m.issue_id AND i.prec_id=m.prec_id
              JOIN precedents p ON p.id=m.prec_id
             WHERE m.statute_key=? AND i.opinion_type IN ('법정의견','다수의견')
               AND p.decided_on<>'' AND p.decided_on<? ORDER BY m.rank
        """, (statute["statute_key"], self.cutoff))
        out = {}
        for row in rows:
            pid = row["prec_id"]
            if pid in out:
                out[pid]["more_issues"] += 1
            elif len(out) < limit and self.safe(row["case_no"]) == row["case_no"]:
                item = dict(row)
                del item["prec_id"]
                if item.pop("overruled_by"):
                    item["warning"] = "변경된 판례"
                for key in ("question", "holding", "polarity"):
                    if item[key]:
                        item[key] = self.safe(item[key])
                out[pid] = dict(item, en_banc=bool(row["en_banc"]), more_issues=0)
        return {"statute_key": statute["statute_key"], "issues": list(out.values()), **statute_dates(statute)}

    def query_terms(self, query):
        return terms(query), []

    def _word_window(self, body, a, b, words, limit):
        start = a + window(body[a:b], " ".join(words), limit)
        return start, min(b, start + limit)


class WebLibrary(Library):
    """Keep Library.source, precedent, dissent_of and AskBox's seen-source gate."""

    def __init__(self, index):
        self.engine, self.db = index, index.db
        self.cutoff, self.law_as_of = index.cutoff, index.as_of
        self.base = self.archive = self.shelf3 = None
        self._rows, self._shown3 = {}, {}
        self.warnings = {}
        self.laws = {r[0] for r in self.db.execute("SELECT DISTINCT law FROM statutes")}

    def precedent(self, case_no):
        # The frozen library extracts the first number before consulting the engine.
        # Preserve the full key here and let case() handle aliases and free text.
        no = str(case_no).strip()
        if no not in self._rows:
            if len(self._rows) >= 256:
                self._rows.clear()
            self._rows[no] = self._precedent(no)
        return self._rows[no]

    def not_law_spans(self, case_no):
        spans = super().not_law_spans(case_no)
        if not spans:
            return spans
        original = self.engine.case(case_no)["body"]
        if original == self.precedent(case_no)["body"]:
            return spans
        edits = []
        redact(original, self.cutoff, edits=edits)

        def position(offset, end=False):
            delta = 0
            for a, b, size in edits:
                if offset <= a:
                    break
                if offset < b:
                    # Include the entire mask when it straddles an opinion boundary.
                    return a + delta + (size if end else 0)
                delta += size - (b - a)
            return offset + delta

        return [(position(a), position(b, end=True), op) for a, b, op in spans]

    def resolve_law(self, name):
        law = self.engine.law(name)
        return law if law in self.laws else None

    def statute(self, law, article):
        r = self.engine.source(f"statute:{law}:{article}")
        if r:
            dates = statute_dates(r)
            if "warning" in dates:
                self.warnings[f"{law} {article}"] = dates["warning"]
            return dict(r) | dates | {"body": self.engine.safe(r["body"]), "timing": "ok"}

    def search_statutes(self, query, *, law=None, limit=5, subject=None):
        if not query.strip():
            return
        rows = self.engine.statute_query(query, law or "", limit=limit)
        for row in rows:
            _, name, art = row["source_key"].split(":")
            if "warning" in row:
                self.warnings[f"{name} {art}"] = row["warning"]
            yield 1, {"law": name, "article": art, "body": row["text"], "timing": "ok", **statute_dates(row)}

    def search(self, query, *, budget, **kwargs):
        lines, results = [], []
        try:
            hits = self.engine.precedent_search(query)
        except ValueError as exc:
            if str(exc) != "missing terms":
                raise
            hits = []
        for r in hits:
            key = r["source_key"]
            if self.engine.safe(key) != key:
                continue
            warning = " [변경된 판례]" if r["overruled"] else ""
            head = f"[{key}] {r['decided_on']}{warning}\n"
            text = r["text"][:max(0, budget - len(head) - 1)]
            if not text:
                break
            lines.append(head + text)
            budget -= len(lines[-1]) + 1
            # A search snippet does not mark the entire chunk as read.
            results.append({"source_key": key, "excerpts": [{"full": False}]})
        return dict(text="\n".join(lines) or "찾은 판례가 없다", results=results,
                    query=query, route=None, proxy_holdings=[])

    def passage(self, text, query, limit=420):
        start = window(text, query, limit)
        return text[start:start + limit]


def recall(question, box):
    """Show named sources first, then search both collections through the same tools."""
    plan = ask.plan_of(question)
    jobs = [("statute_lookup", {"law_name": r["law"], "article": r["article"]})
            for r in plan["refs"][:5] if r["law"]]
    jobs.extend(("case_text", {"case_no": n}) for n in plan["cases"][:5])
    jobs.extend((name, {"query": question}) for name in ("statute_search", "precedent_search"))
    return "\n\n".join(box.call_many(jobs, 8500))
