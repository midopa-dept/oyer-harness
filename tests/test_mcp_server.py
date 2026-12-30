"""Offline MCP server regressions. No model, vector cache or answer key is required."""
import contextlib
import json
import os
import pathlib
import sqlite3
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path[:0] = [str(SRC), str(HERE)]
from test_v03_harness import V3Base

from oyer_harness.mcp_server import Index
from oyer_harness.tools import article_of
from oyer_harness.web_index import open_index
from oyer_harness.corpus import ro


def pipe(index, requests):
    args = [sys.executable, "-BS", "-m", "oyer_harness.cli", "mcp", "--index", str(index)]
    r = subprocess.run(args, cwd=SRC, input="".join(json.dumps(q) + "\n" for q in requests),
                       capture_output=True, check=True, encoding='utf-8', timeout=30)
    return [json.loads(line) for line in r.stdout.splitlines()]


def request(method, i, **params):
    return {"jsonrpc": "2.0", "id": i, "method": method, "params": params}


@unittest.skipUnless(os.environ.get("OYER_PUBLIC_INDEX"), "optional clean release index")
class PublicIndexTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("OYER_PUBLIC_ARCHIVE"), "optional public archive")
    def test_release_archive_matches_index(self):
        from oyer_harness.common import sha256_file
        archive = pathlib.Path(os.environ["OYER_PUBLIC_ARCHIVE"])
        with contextlib.closing(ro(archive)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM statutes").fetchone()[0], 2066)
            self.assertEqual(db.execute("""SELECT count(*) FROM raw_documents JOIN sources USING(source_id)
                                           WHERE code='hf/prec'""").fetchone()[0], 0)
        with contextlib.closing(ro(os.environ["OYER_PUBLIC_INDEX"])) as db:
            digest, = db.execute("SELECT value FROM meta WHERE key='archive_sha256'").fetchone()
            self.assertEqual(digest, sha256_file(archive))

    def test_clean_release_index(self):
        with contextlib.closing(ro(os.environ["OYER_PUBLIC_INDEX"])) as db:
            index = Index(db)
            self.assertEqual(index.as_of, "2027-01-12")
            self.assertEqual(tuple(db.execute("SELECT count(DISTINCT law),count(*) FROM statutes").fetchone()),
                             (2007, 96137))
            self.assertEqual(dict(db.execute("SELECT court,count(*) FROM precedents GROUP BY court")),
                             {"대법원": 52182, "헌법재판소": 8434})
            for law, number, key in (("공정거래법", "1", "독점규제 및 공정거래에 관한 법률:제1조"),
                                     ("특허법", "29", "특허법:제29조"), ("국배법", "2", "국가배상법:제2조")):
                hit, = index.statute_query(law_name=law, article=number)
                self.assertEqual(hit["source_key"], "statute:" + key)
                self.assertTrue(hit["text"].strip())
            self.assertEqual(db.execute("SELECT count(*) FROM precedents").fetchone()[0], 60616)
            self.assertEqual(index.court_dates, {"대법원": "2026-10-30", "헌법재판소": "2026-11-26"})
            for article in ("335-3", "제335조-3", "제335조의3"):
                hit, = index.statute_query(law_name="상법", article=article)
                self.assertEqual(hit["source_key"], "statute:상법:제335조의3")
            import re
            row = db.execute("""SELECT case_no,body FROM precedents WHERE shelf=2
                AND overruled_by IS NULL AND instr(body,'【이 유】')>0 ORDER BY id LIMIT 1""").fetchone()
            key = "precedent:" + row["case_no"]
            reason = row["body"].split("【이 유】", 1)[1].strip()[:80]
            quotes = [dict(source_key=key, quote=reason), dict(source_key=key, quote=reason + "변조")]
            for no in ("4287행상60", "4287형상174", "4287형상189"):
                body = index.case(no)["body"]
                order = re.search(r"【주\s*문】(.*?)【이\s*유】", body, re.S)[1].strip()
                quotes.append(dict(source_key="precedent:" + no, quote=order))
            for label in ("반대의견", "별개의견", "보충의견", "의견미분리"):
                no, text = db.execute("""SELECT p.case_no,substr(p.body,c.start+1,90) FROM chunks c
                    JOIN precedents p ON p.id=c.prec_id WHERE c.opinion_type=? AND c.stop-c.start>100
                    AND p.overruled_by IS NULL ORDER BY c.id LIMIT 1""", (label,)).fetchone()
                quotes.append(dict(source_key="precedent:" + no, quote=text))
            self.assertEqual([r["ok"] for r in index.audit_citations(quotes)],
                             [True, False, True, True, True, False, False, False, False])
        with open_index(os.environ["OYER_PUBLIC_INDEX"]) as index:
            self.assertTrue(index.article_lookup("민법 제750조")["issues"])


class MCPTest(V3Base):
    def test_rare_case_and_canonical_source(self):
        with contextlib.closing(sqlite3.connect(self.k.index)) as db, db:
            db.execute("UPDATE precedents SET case_no='93추175' WHERE case_no='2011다90002'")
            db.execute("UPDATE case_nos SET case_no='93추175' WHERE case_no='2011다90002'")
        key = "precedent:93추175"
        with contextlib.closing(ro(self.k.index)) as db:
            index = Index(db)
            self.assertEqual(index.precedent_search(case_no="93추175")[0]["source_key"], key)
            self.assertEqual(index.read_source(key)["source_key"], key)
            for tail in ("' OR 1=1 --", "; DROP TABLE precedents", ",2099다1"):
                self.assertIsNone(index.source(key + tail))
            self.assertEqual(index.source(key)["case_no"], "93추175")
            index.cutoff = index.source(key)["decided_on"]
            self.assertIsNone(index.source(key))
        replies = pipe(self.k.index, [request("initialize", 1), request("tools/call", 2,
                       name="read_source", arguments={"source_key": key})])
        self.assertEqual(json.loads(replies[-1]["result"]["content"][0]["text"])["data"]["source_key"], key)
        with contextlib.closing(sqlite3.connect(self.k.index)) as db, db:
            db.execute("UPDATE precedents SET case_no='93추175,93추176' WHERE case_no='93추175'")
        with contextlib.closing(ro(self.k.index)) as db:
            index = Index(db)
            self.assertIsNone(index.source(key))
            self.assertIsNotNone(index.source(key + ",93추176"))

    def test_branch_and_future_statutes(self):
        key = "statute:상법:제335조의3"
        with contextlib.closing(sqlite3.connect(self.k.index)) as db, db:
            db.execute("UPDATE meta SET value='9999-01-01' WHERE key='law_as_of'")
            db.execute("""UPDATE statutes SET law='상법', article='제335조의3', statute_key='상법 제335조의3',
                          effective_from='9999-01-01' WHERE law='민법' AND article='제454조'""")
        with contextlib.closing(ro(self.k.index)) as db:
            index = Index(db)
            for form in ("335-3", "제335조-3", "제335조의3", "335의3", "제335조의3 제2항"):
                self.assertEqual(article_of(form), "제335조의3")
                row, = index.statute_query(law_name="상법", article=form)
                self.assertEqual(row["source_key"], key)
                self.assertIn("시행 전", row["warning"])
            for bad in ("335-", "335-3x", "335-0", "335-123"):
                self.assertIsNone(article_of(bad))
            self.assertIn("시행 전", index.read_source(key)["warning"])
            quote = index.source(key)["body"][:30]
            self.assertIn("시행 전", index.audit_citations([dict(source_key=key, quote=quote)])[0]["warning"])
            self.assertEqual(index.court_dates, dict(db.execute("SELECT court,max(decided_on) FROM precedents GROUP BY court")))

    def test_unindexed_spans_are_not_blanket_approval(self):
        order = "이 사건을 원심법원에 돌려보낸다."
        why = "이 사건 사용권은 별도의 동의가 필요하다."
        dissent = "그러나 이 사건에서는 동의가 필요하지 않다고 본다."
        key = "precedent:2011다90002"
        for label in ("반대의견", "별개의견", "보충의견", "소수의견"):
            body = f"【전문】\n【주 문】\n{order}\n【이 유】\n{why}\n[{label}]\n{dissent}"
            with contextlib.closing(sqlite3.connect(self.k.index)) as db, db:
                db.execute("DELETE FROM chunks WHERE prec_id=(SELECT id FROM precedents WHERE case_no=?)", (key[10:],))
                db.execute("UPDATE precedents SET body=?,shelf=2,overruled_by=NULL WHERE case_no=?", (body, key[10:]))
            with contextlib.closing(ro(self.k.index)) as db:
                index = Index(db)
                quotes = [order, why, dissent, why.replace(" ", "  "), why + "변조", body[body.index(why):]]
                results = index.audit_citations([dict(source_key=key, quote=q) for q in quotes])
                self.assertEqual([r["ok"] for r in results], [True, True, False, False, False, False])
                self.assertEqual(results[2]["opinion"], label)

    def test_related_issues_respect_cutoff(self):
        with open_index(self.k.index) as index:
            rows = index.article_lookup("민법 제454조", limit=5)["issues"]
            self.assertTrue(rows)
            self.assertEqual(len({r["case_no"] for r in rows}), len(rows))
            self.assertTrue(all(r["question"] for r in rows))
            index.cutoff = "1900-01-01"
            self.assertEqual(index.article_lookup("민법 제454조")["issues"], [])

    def test_mcp(self):
        key = "statute:민법:제454조"
        asks = [request("initialize", 1, protocolVersion="2025-03-26"),
                {"jsonrpc": "2.0", "method": "notifications/initialized"}, request("tools/list", 2)]
        for name, args in (("statute_query", dict(law_name="민법", article="454")),
                           ("precedent_search", dict(query="보리밭")), ("read_source", dict(source_key=key)),
                           ("audit_citations", dict(citations=[{"source_key": key, "quote": "보리밭 사용권의 양도는 밭 주인의 동의가 있어야"},
                                                               {"source_key": key, "quote": "가짜"}]))):
            asks.append(request("tools/call", len(asks), name=name, arguments=args))
        replies = pipe(self.k.index, asks + [request("tools/call", 7, name="read_source", arguments={"source_key": key, "offset": -1})])
        self.assertEqual([r["id"] for r in replies], list(range(1, 8)))
        self.assertEqual(len(replies[1]["result"]["tools"]), 4)
        data = [json.loads(r["result"]["content"][0]["text"])["data"] for r in replies[2:6]]
        self.assertTrue(all(data))
        self.assertEqual([x["ok"] for x in data[-1]], [True, False])
        self.assertEqual(replies[-1]["error"]["code"], -32602)
        db = ro(self.k.index)
        self.addCleanup(db.close)
        Index(db)
        with self.assertRaises(sqlite3.OperationalError):
            db.execute("CREATE TABLE forbidden(i)")

    def test_stdout_is_utf8_lf_even_under_a_legacy_locale(self):
        payload = b"".join((json.dumps(req) + "\n").encode() for req in
                           (request("initialize", 1), request("tools/list", 2)))
        for encoding in ("ascii", "cp949"):
            proc = subprocess.run([sys.executable, "-BS", "-m", "oyer_harness.mcp_server",
                                   "--index", str(self.k.index)], cwd=SRC, input=payload,
                                  capture_output=True, timeout=30, env={**os.environ, "PYTHONIOENCODING": encoding})
            self.assertEqual((proc.returncode, proc.stderr), (0, b""))
            self.assertNotIn(b"\r", proc.stdout)
            self.assertEqual(proc.stdout.count(b"\n"), 2)
            self.assertIn("법령명", proc.stdout.decode("utf-8"))

    def test_index_errors_exit_cleanly(self):
        invalid = self.d / "invalid.db"
        invalid.write_bytes(b"invalid database")
        incomplete = self.d / "incomplete.db"
        db = sqlite3.connect(incomplete)
        db.execute("CREATE TABLE meta(key,value)")
        db.close()
        for module in ("oyer_harness.mcp_server", "oyer_harness.cli"):
            subcommand = ["mcp"] if module.endswith(".cli") else []
            for path in (self.d / "missing.db", self.d / "sealed.db", invalid, incomplete):
                proc = subprocess.run([sys.executable, "-BS", "-m", module, *subcommand, "--index", str(path)],
                                      cwd=SRC, input=b"", env=dict(os.environ, PYTHONIOENCODING="utf-8"), capture_output=True, timeout=30)
                self.assertEqual((proc.returncode, proc.stdout), (2, b""))
                self.assertIn("설정 오류: ", proc.stderr.decode())
                self.assertNotIn(b"Traceback", proc.stderr)
