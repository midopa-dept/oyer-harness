"""Read-only stdio MCP. Run from src with python -S -m oyer_harness.mcp_server --index FILE."""
import argparse
import contextlib
from datetime import date
from functools import cached_property
import json
import re
import sqlite3
import sys
from pathlib import Path
import unicodedata

from . import __version__, indexer, textindex
from .tools import article_of
from .common import canon_law, find_cases, quote_check, terms
from .corpus import check_path, ro
from .v05 import grade, paragraph, redact, window


def schema(required=(), **fields):
    return {"type": "object", "properties": fields, "required": list(required), "additionalProperties": False}


STRING = {"type": "string", "minLength": 1, "maxLength": 2000}
LIMIT = {"type": "integer", "minimum": 1, "maximum": 10}
CITE = schema(("source_key", "quote"), source_key=STRING, quote=STRING)
TOOLS = [
    ("statute_query", "법령명·조 번호 또는 검색어로 조회", schema(query=STRING, law_name=STRING, article=STRING, limit=LIMIT)),
    ("precedent_search", "선고일 상한 전 판례를 낱말이나 사건번호로 조회", schema(query=STRING, case_no=STRING, limit=LIMIT)),
    ("read_source", "원문 일부와 결론 열람", schema(("source_key",), source_key=STRING, query=STRING,
                                           offset={"type": "integer", "minimum": 0, "maximum": 10**8})),
    ("audit_citations", "각 인용과 원문의 연속 부분문자열 일치 검사", schema(("citations",), citations={
        "type": "array", "items": CITE, "minItems": 1, "maxItems": 30})),
]
SPECS = {n: s for n, _, s in TOOLS}
VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


def validate(x, spec):
    kind = spec["type"]
    if kind == "object" and isinstance(x, dict):
        fields = spec["properties"]
        if not set(x) - fields.keys() and set(spec["required"]) <= x.keys():
            for k, v in x.items():
                validate(v, fields[k])
            return
    if kind == "array" and isinstance(x, list) and spec["minItems"] <= len(x) <= spec["maxItems"]:
        for item in x:
            validate(item, spec["items"])
        return
    if kind == "string" and isinstance(x, str) and x.strip() and len(x) <= spec["maxLength"]:
        return
    if kind == "integer" and type(x) is int and spec["minimum"] <= x <= spec["maximum"]:
        return
    raise ValueError("invalid arguments")


ORDER = re.compile(r"【\s*주\s*문\s*】|^[ \t]*주[ \t]*문[ \t]*$", re.M)
OTHER_OPINION = re.compile(
    r"(?m)^[ \t]*(?:\d+\.\s*)?(?:[^\n]{0,160}?(?:대법관|재판관)[^\n]{0,160}?)?"
    r"(반대|별개|보충|소수)\s*의견\s*[:.]?[ \t]*$|[【\[［(（]\s*(반대|별개|보충|소수)\s*의견"
)


def name_key(name):
    """Same act, different typing: decomposed Hangul, spacing, punctuation, two middle dots."""
    return re.sub(r"[\W_ㆍ]+", "", unicodedata.normalize("NFC", name))


def statute_dates(row):
    if row is None or "effective_from" not in row.keys():
        return {}
    day = row["effective_from"]
    result = {"effective_from": day}
    if day > date.today().isoformat():
        result["warning"] = f"시행 전 조문입니다. {day} 시행 예정으로 현행 조문과 다를 수 있습니다."
    return result


def body_opinion(row, start, stop):
    """The public index stores opinion spans in chunks, except orders and shelf 2 reasons."""
    body = row["body"]
    why = textindex.CC_WHY_RE.search(body)
    order = ORDER.search(body, 0, why.start() if why else len(body))
    if order and order.start() <= start and stop <= (why.start() if why else len(body)):
        a = order.end()
    elif row["shelf"] == 2 and why and why.start() <= start:
        a = why.end()
    else:
        return None
    # Shelf 2 has no reasoning chunks. Recheck the original offsets even if
    # the panel flag is missing, including explicit minority headings.
    if match := OTHER_OPINION.search(body, a, stop):
        return (match[1] or match[2]) + "의견"
    if indexer.SELF_DISSENT_RE.search(body, a, stop):
        return indexer.UNSPLIT
    for op, _, left, right in textindex.split_reasoning(body, a, len(body), True):
        if left < stop and start < right and op not in indexer.MAIN:
            return op
    return "법정의견"


class Index:
    def __init__(self, db):
        self.db = db
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        meta = dict(db.execute("SELECT key,value FROM meta"))
        self.cutoff, self.as_of = meta["cutoff"], meta["law_as_of"]
        if db.execute("SELECT 1 FROM precedents WHERE decided_on>=? LIMIT 1", (self.cutoff,)).fetchone():
            raise ValueError("index exceeds cutoff")
        self.ready = False

    @cached_property
    def court_dates(self):
        return dict(self.db.execute("""SELECT court, max(decided_on) FROM precedents
            WHERE decided_on<>'' AND decided_on<? GROUP BY court ORDER BY court""", (self.cutoff,)))

    def unambiguous(self, sql):
        out = {}
        for typed, law in self.db.execute(sql):
            out.setdefault(name_key(typed), set()).add(law)
        return {k: v.pop() for k, v in out.items() if len(v) == 1}

    @cached_property
    def law_names(self):
        """Official names, including acts held without text in force."""
        return self.unambiguous("SELECT law,law FROM statutes UNION SELECT law,law FROM statute_gaps")

    @cached_property
    def aliases(self):
        return self.unambiguous("SELECT alias_key,law FROM law_aliases")

    def law(self, name):
        name = canon_law(unicodedata.normalize("NFC", name))
        # Official names win. No letter is dropped, so mixed Hanja stays unresolved
        # instead of turning one act into another.
        key = name_key(name)
        if key in self.law_names:
            return self.law_names[key]
        # Some public indexes contain the act but omit its common short name.
        return self.aliases.get(key, "국가배상법" if key == "국배법" else name)

    def case(self, no):
        # A canonical compound number can share an alias with another decision.
        # Exact index keys need no extraction from prose, including rare case types.
        if not no or self.safe(no) != no:
            return None
        row = self.db.execute("SELECT * FROM precedents WHERE case_no=?", (no,)).fetchone()
        if row is None:
            row = self.db.execute("""SELECT p.* FROM case_nos n JOIN precedents p ON p.id=n.prec_id
                                     WHERE n.case_no=?""", (no,)).fetchone()
        if row is None:
            row = self._case_from_text(no)
        if (row and row["decided_on"] and row["decided_on"] < self.cutoff
                and self.safe(row["case_no"]) == row["case_no"]):
            return row
        return None

    def _case_from_text(self, no):
        numbers = find_cases(no)
        if not numbers or self.safe(no) != no:
            return None
        row = self.db.execute("""SELECT p.* FROM precedents p JOIN case_nos n ON n.prec_id=p.id
            WHERE n.case_no=? AND p.decided_on<>'' AND p.decided_on<?""", (numbers[0], self.cutoff)).fetchone()
        return row if row and set(numbers) <= set(find_cases(row["case_no"])) else None

    def safe(self, text):
        return redact(text, self.cutoff)

    def source(self, key):
        if key.startswith("statute:") and key.count(":") == 2:
            _, law, art = key.split(":")
            return self.db.execute("SELECT * FROM statutes WHERE law=? AND article=? AND effective_from<=?",
                                   (self.law(law), article_of(art), self.as_of)).fetchone()
        if key.startswith("precedent:"):
            no = key.split(":", 1)[1]
            row = self.case(no)
            return row if row and row["case_no"] == no else None
        return None

    def statute_query(self, query="", law_name="", article="", limit=5):
        law_name = self.law(law_name)
        if article:
            if not law_name:
                raise ValueError("missing law")
            if article.isdigit():
                article = f"제{article}조"
            rows = [self.source(f"statute:{law_name}:{article}")]
        elif query:
            words = terms(query, 6) or [query]
            score = " + ".join(["(instr(body,?)>0)"] * len(words))
            rows = self.db.execute(f"""SELECT *, {score} AS hits FROM statutes
                WHERE effective_from<=? AND (?='' OR law=?) AND hits>0 ORDER BY hits DESC,id LIMIT ?""",
                (*words, self.as_of, law_name, law_name, limit))
        else:
            raise ValueError("missing query")
        return [{"source_key": f"statute:{r['law']}:{r['article']}", "text": self.safe(paragraph(r["body"], query)),
                 **statute_dates(r)} for r in rows if r]

    def precedent_search(self, query="", case_no="", limit=5):
        words = terms(query, 12) or re.findall(r"\w+", query)[:12]
        if case_no:
            rows = [self.case(case_no)]
        elif words:
            match = " OR ".join('"' + w + '"' for w in words)
            rows = self.db.execute("""SELECT p.case_no,p.decided_on,p.overruled_by,substr(p.body,c.start+1,c.stop-c.start) AS body
                FROM chunks_fts f JOIN chunks c ON c.id=f.rowid JOIN precedents p ON p.id=c.prec_id
                WHERE chunks_fts MATCH ? AND c.is_law=1 AND p.decided_on<>'' AND p.decided_on<?
                ORDER BY rank,c.id LIMIT ?""", (match, self.cutoff, limit * 10))
        else:
            raise ValueError("missing terms")
        out = {}
        for r in rows:
            if not r or r["case_no"] in out:
                continue
            body = r["body"]
            a = window(body, query, 800)
            text = self.safe(body[a:a + 800])
            cover = sum(w in text for w in words) / len(words) if words else 1
            out[r["case_no"]] = {"source_key": "precedent:" + r["case_no"], "decided_on": r["decided_on"],
                                 "overruled": bool(r["overruled_by"]), "text": text, "grade": grade(cover)}
            if len(out) == limit:
                break
        return list(out.values())

    def read_source(self, source_key, query="", offset=0):
        row = self.source(source_key)
        if not row:
            raise ValueError("unknown source")
        body = row["body"]
        width = 5100 if query and len(body) - offset > 6000 else 6000
        a = window(body, query, width, offset)
        text = body[a:a + width]
        if width < 6000 and a + width < len(body):
            text += "\n…\n" + body[max(a + width, len(body) - 897):]
        key = "precedent:" + row["case_no"] if "case_no" in row.keys() else f"statute:{row['law']}:{row['article']}"
        return {"source_key": key, "start": a, "length": len(body), "text": self.safe(text)[:6000], **statute_dates(row)}

    def audit_citations(self, citations):
        out = []
        for i, c in enumerate(citations):
            r = self.source(c["source_key"])
            result = quote_check(r["body"], c["quote"]) if r and self.safe(c["quote"]) == c["quote"] else {
                "ok": False, "level": "unknown_or_blocked"}
            result.update(statute_dates(r))
            if result["ok"]:
                # quote_check also recognizes punctuation and whitespace variants.
                # MCP certifies literal text only, using original SQLite offsets.
                start = r["body"].find(c["quote"])
                if start < 0:
                    result.update(ok=False, verbatim=False, level="mismatch", span=None)
                else:
                    stop = start + len(c["quote"])
                    result.update(verbatim=True, span=[start, stop])
            if r and "case_no" in r.keys():
                result.update(source_key="precedent:" + r["case_no"], overruled_by=r["overruled_by"], opinion=None)
                if result["ok"]:
                    chunks = self.db.execute("""SELECT start,stop,opinion_type,is_law FROM chunks
                        WHERE prec_id=? AND start<? AND stop>? ORDER BY start,stop""",
                        (r["id"], stop, start)).fetchall()
                    blocked = next((c["opinion_type"] for c in chunks if not c["is_law"]), None)
                    if blocked:
                        op = blocked
                    else:
                        # A partial intersection cannot legitimize an uncovered
                        # gap (for example, a party name before the order).
                        cursor = start
                        for chunk in chunks:
                            if r["body"][cursor:chunk["start"]].strip():
                                break
                            cursor = max(cursor, chunk["stop"])
                        op = chunks[0]["opinion_type"] if chunks and cursor >= stop else body_opinion(r, start, stop)
                    result.update(opinion=op, ok=bool(not blocked and op in indexer.MAIN and not r["overruled_by"]))
            out.append({"index": i, **result})
        return out

    def absent(self, name, args):
        """Why a lookup came back empty. An index gap must not read as "no such law"."""
        def one(sql, *values):
            return self.db.execute(sql, values).fetchone()
        if name == "precedent_search":
            no = args.get("case_no", "")
            asked = find_cases(no) or [no]
            # One number only: a reason for the first is not a reason for the rest.
            row = one("SELECT cited_by FROM known_absent WHERE case_no=?", asked[0]) if no and self.safe(no) == no and len(asked) == 1 else None
            if row and row[0]:
                return "인용된 기록은 있지만 원문은 이 색인에 없는 사건입니다."
            return "이 색인에서 찾지 못했습니다. 그런 판례가 없다는 뜻은 아닙니다."
        law, article = self.law(args.get("law_name", "")), args.get("article", "")
        if not law:
            return "이 색인에서 찾지 못했습니다. 낱말을 줄이거나 바꿔 보세요."
        held = one("SELECT 1 FROM statutes WHERE law=?", law)
        if article:
            article = article_of(f"제{article}조" if article.isdigit() else article)
            if not article:
                return "조문 번호를 읽지 못했습니다. '750'이나 '제750조의2'처럼 적어 주세요."
            gap = one("SELECT next_from FROM statute_gaps WHERE law=? AND article=?", law, article)
            if gap:
                return "이 조문은 기준일에 시행 중인 글이 색인에 없습니다." + (f" {gap[0]} 시행 예정인 글이 있습니다." if gap[0] else "")
        if article and one("SELECT 1 FROM statutes WHERE law=? AND article='전문'", law):
            return "이 법은 조문 번호가 없습니다. article 에 '전문'이라고 적으면 글 전체를 읽습니다."
        if held:
            return "이 법은 있지만 그 조문을 찾지 못했습니다. 삭제됐거나 번호가 다를 수 있습니다." if article else "이 법에서 그 낱말을 찾지 못했습니다."
        if one("SELECT 1 FROM statute_gaps WHERE law=?", law):
            return "이 법은 이름만 실렸고 기준일에 시행 중인 글이 색인에 없습니다."
        key = name_key(law)
        near = sorted((v for k, v in self.law_names.items() if key in k), key=lambda x: (len(x), x))[:5] if len(key) > 1 else []
        # An unlisted short name looks the same as an act we do not hold, so do not claim either.
        return ("이 이름으로는 이 색인에서 법을 찾지 못했습니다. 약칭이면 정식 이름으로 다시 찾아 보세요. 그런 법이 없다는 뜻은 아닙니다."
                + (f" 비슷한 이름: {', '.join(near)}" if near else ""))

    def dispatch(self, req):
        if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
            return error(None, -32600, "Invalid Request")
        method, p, rid = req["method"], req.get("params", {}), req.get("id")
        if p is None:
            p = {}
        if "id" not in req:
            return None
        if type(rid) not in (str, int, type(None)):
            return error(None, -32600, "Invalid Request")
        if not isinstance(p, dict):
            return error(rid, -32602, "Invalid params")
        if method == "initialize":
            version = p.get("protocolVersion")
            self.ready = True
            result = {"protocolVersion": version if version in VERSIONS else VERSIONS[0],
                      "capabilities": {"tools": {"listChanged": False}}, "serverInfo": {"name": "oyer-mcp", "version": __version__}}
        elif method == "ping":
            result = {}
        elif not self.ready:
            return error(rid, -32002, "Not initialized")
        elif method == "tools/list":
            result = {"tools": [{"name": n, "description": d, "inputSchema": s} for n, d, s in TOOLS]}
        elif method == "tools/call":
            name, args = p.get("name"), p.get("arguments", {})
            if not isinstance(name, str) or name not in SPECS:
                return error(rid, -32602, "Unknown tool")
            try:
                validate(args, SPECS[name])
            except ValueError:
                return error(rid, -32602, "Invalid arguments")
            try:
                data = getattr(self, name)(**args)
                payload = {"cutoff": self.cutoff, "law_as_of": self.as_of,
                           "court_dates": self.court_dates, "data": data}
                if data == []:
                    payload["note"] = self.absent(name, args)
                result = {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}], "isError": False}
            except ValueError:
                result = {"isError": True, "content": [{"type": "text", "text": "조회 대상 또는 인자가 올바르지 않습니다"}]}
            except sqlite3.Error:
                result = {"isError": True, "content": [{"type": "text", "text": "Index query failed"}]}
        else:
            return error(rid, -32601, "Method not found")
        return {"jsonrpc": "2.0", "id": rid, "result": result}


def error(rid, code, message):
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True, type=Path)
    index = parser.parse_args(argv).index
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    with contextlib.ExitStack() as stack:
        try:
            db = stack.enter_context(contextlib.closing(ro(check_path(index))))
            server = Index(db)
        except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
            print(f"설정 오류: {exc}", file=sys.stderr)
            return 2
        for line in sys.stdin.buffer:
            if not line.strip():
                continue
            try:
                response = server.dispatch(json.loads(line))
            except (ValueError, RecursionError):
                response = error(None, -32700, "Parse error")
            if response is not None:
                print(json.dumps(response, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
