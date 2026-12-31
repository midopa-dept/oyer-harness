"""공개 공공자료로 법률 자료 DB(legal_sensory.db, SQLite FTS5 trigram)를 만든다.

원천 1 --law-cache: 국가법령정보센터 현행 법령 조문 스냅샷(SQLite).
원천 2 --vexations: 공개 형식화 저장소의 법령·대법원 판례 원문과 Lean 형식화 소스. 스냅샷에 있는 조문은 덮지 않는다.
원천 3 --enrich-precedents: 문항(정답 없음)에서 만든 검색어로 대법원 판례를 Open API 에서 더 받는다(인증값 필요).

읽지 않는 것: 경로에 sealed 가 든 것, Dataset, 봉인 작업 파일(S2*·RecordsS2*), 이름에 answer 가 든 파일.
"""

import argparse
import datetime
import json
import mmap
import os
import pathlib
import re
import sqlite3
import time
import unicodedata

from .common import (
    EXAM_CUTOFF, article_label, canon_law, case_list, default_path, find_cases, in_time, joined_cases, late_cases, law_domain, load_questions,
    names_late_case, quote_check, sha256_file, statements, statute_refs, strip_late_notes, terms, write_text)
from .lawapi import LawApiAuthError, LawApiError, LawClient, load_oc

LEAN_DIRS = ("Splits", "Doctrine", "Minbeob", "Minsa", "Minso", "Sangbeob")
SKIP_LEAN = {"All.lean", "Recoded.lean", "RecodedData.lean", "Report.lean", "Overview.lean", "Argument.lean", "Premise.lean"}

SCHEMA = """
CREATE TABLE statutes(
  id INTEGER PRIMARY KEY, law TEXT NOT NULL, article TEXT NOT NULL, sort INTEGER NOT NULL, title TEXT, body TEXT NOT NULL,
  effective_on TEXT, last_amended TEXT, timing TEXT NOT NULL, tier INTEGER NOT NULL, source TEXT NOT NULL, UNIQUE(law, article));
CREATE TABLE precedents(
  id INTEGER PRIMARY KEY, case_no TEXT NOT NULL UNIQUE, case_name TEXT, court TEXT, decided_on TEXT, holdings TEXT, summary TEXT,
  ref_articles TEXT, ref_cases TEXT, body TEXT NOT NULL, tier INTEGER NOT NULL, source TEXT NOT NULL);
CREATE TABLE formal_rules(
  id INTEGER PRIMARY KEY, rule_id TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, area TEXT, domain TEXT NOT NULL, provision TEXT, question TEXT,
  readings TEXT NOT NULL, text_reading TEXT, precedent_reading TEXT, standing TEXT, case_no TEXT, decided_on TEXT, quote TEXT,
  quote_checked INTEGER NOT NULL DEFAULT 0, conditions TEXT, theorems TEXT, source TEXT NOT NULL);
CREATE TABLE rule_articles(rule_id INTEGER NOT NULL, law TEXT, article TEXT NOT NULL);
CREATE INDEX rule_articles_ix ON rule_articles(article, law);
CREATE TABLE enrich_log(query TEXT PRIMARY KEY, hits INTEGER NOT NULL);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE VIRTUAL TABLE statutes_fts USING fts5(law, title, body, content='statutes', content_rowid='id', tokenize='trigram');
CREATE VIRTUAL TABLE precedents_fts USING fts5(case_no, case_name, holdings, summary, body, content='precedents', content_rowid='id', tokenize='trigram');
CREATE VIRTUAL TABLE formal_rules_fts USING fts5(provision, question, readings, conditions, content='formal_rules', content_rowid='id', tokenize='trigram');
"""
FTS_TABLES = ("statutes_fts", "precedents_fts", "formal_rules_fts")


class ForbiddenPath(PermissionError):
    """봉인·데이터셋·정답 파일은 열지 않는다."""


def check_path(path: pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(path).resolve()
    low = [x.lower() for x in p.parts]
    if (any("sealed" in x for x in low) or "dataset" in low or re.match(r"(records)?s2.*\.(lean|md)$", low[-1])
            or "answer" in low[-1]):
        raise ForbiddenPath(f"읽지 않는 경로: {p.name}")
    return p


def read_text(path: pathlib.Path) -> str:
    return check_path(path).read_text(encoding="utf-8")


# 규칙에서 모델에게 보일 수 있는 칸
RULE_TEXT = ("rule_id", "case_no", "provision", "question", "readings", "text_reading", "precedent_reading", "standing", "conditions", "quote", "theorems", "source")


def rule_words(r) -> str:
    return unicodedata.normalize("NFC", "\n".join(str(r[k] or "") for k in RULE_TEXT))


def blocked_cases(db, cutoff: str = EXAM_CUTOFF) -> set[str]:
    """선고일이 상한 앞이 아닌 사건번호: 판례 표, 빌드 때 남긴 meta, 조문의 결정 부기, 형식규칙이 스스로 적은 선고일에서 모은다."""
    out = {c for (no,) in db.execute("SELECT case_no FROM precedents WHERE decided_on>=?", (cutoff,)) for c in case_list(no)}
    for (v,) in db.execute("SELECT value FROM meta WHERE key='blocked_cases'"):
        out.update(c for no in json.loads(v) for c in case_list(no))
    for (body,) in db.execute("SELECT body FROM statutes"):
        out |= note_cases(strip_late_notes(body, cutoff)[1])
    cur = db.execute(f"SELECT decided_on, {', '.join(RULE_TEXT)} FROM formal_rules")
    names = [c[0] for c in cur.description]
    for row in cur:
        out |= late_in_rule(dict(zip(names, row)), cutoff)
    return out


def note_cases(notes: list[str]) -> set[str]:
    """뺀 결정 부기에 든 사건번호(병합 번호까지)."""
    return {c for n in notes for c in find_cases(n)}


def block(db, cases) -> None:
    """막은 사건번호를 meta 에 더한다. 본문은 남기지 않는다."""
    old = db.execute("SELECT value FROM meta WHERE key='blocked_cases'").fetchone()
    both = set(json.loads(old[0]) if old else ()) | {c for no in cases for c in case_list(no)}
    db.execute("INSERT OR REPLACE INTO meta VALUES('blocked_cases', ?)", (json.dumps(sorted(both), ensure_ascii=False),))


def late_in_rule(r, cutoff: str) -> set[str]:
    late = late_cases(rule_words(r), cutoff)
    return late | set(case_list(r["case_no"])) if (r["decided_on"] or "") >= cutoff else late


def cites_late(r, blocked: frozenset, cutoff: str = EXAM_CUTOFF) -> bool:
    """상한 뒤에 선고된 판례를 든 규칙인가. 선고일을 모르는 번호는 상한이 든 해부터 접수된 것이면 상한 뒤로 본다."""
    return (r["decided_on"] or "") >= cutoff or names_late_case(rule_words(r), blocked, cutoff)


def allowed_files(base: pathlib.Path, pattern: str) -> tuple[list[pathlib.Path], list[str]]:
    ok, skipped = [], []
    for p in sorted(base.rglob(pattern)):
        try:
            check_path(p)
            ok.append(p)
        except ForbiddenPath:
            skipped.append(str(p.relative_to(base)))
    return ok, skipped


class BadDate(ValueError):
    """달력에 없는 날짜."""


def _iso(y, m, d) -> str:
    try:
        return datetime.date(int(y), int(m), int(d)).isoformat()
    except (ValueError, OverflowError):
        raise BadDate(f"달력에 없는 날짜: {y}. {m}. {d}") from None


def is_day(s) -> bool:
    """YYYY-MM-DD 로 적은, 달력에 있는 날인가."""
    m = re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)", str(s or ""))
    try:
        return bool(m and _iso(*m.groups()))
    except BadDate:
        return False


def last_amended(body: str) -> str | None:
    """조문 글의 <개정 …>·[전문개정 …]·[본조신설 …] 날짜 가운데 가장 늦은 것. 달력에 없는 날짜는 세지 않는다."""
    dates = []
    for tag in re.findall(r"<[^<>]*\d{4}\.[^<>]*>|\[[^\[\]]*\d{4}\.[^\[\]]*\]", body):
        dates += [d for g in re.findall(r"(\d{4})\.\s*(\d{1,2})\.\s*(\d{1,2})", tag) if is_day(d := "{}-{:0>2}-{:0>2}".format(*g))]
    return max(dates) if dates else None


def timing(last: str | None, law_effective: str | None, cutoff: str = EXAM_CUTOFF) -> str:
    """시험 시점과의 관계. after: 시험 뒤 개정. check: 시험 전 1년 안에 개정됐고 법 전체 시행일이 시험 뒤라 시행 여부 확인 필요."""
    if last and last > cutoff:
        return "after"
    if last and last >= f"{int(cutoff[:4]) - 1}-01-01" and (law_effective or "") > cutoff:
        return "check"
    return "ok"


# ---------- 원천 1: 현행 법령 스냅샷 ----------


def ro(path: pathlib.Path) -> sqlite3.Connection:
    """원본을 바꾸지 않고(-wal·-shm 도 만들지 않고) 연다."""
    return sqlite3.connect(f"{pathlib.Path(path).resolve().as_uri()}?mode=ro&immutable=1", uri=True)


def strip_statute(r: dict, blocked: frozenset = frozenset(), cutoff: str = EXAM_CUTOFF) -> list[str]:
    """조문 한 줄에서 상한 뒤 결정 부기를 빼고 개정일을 다시 읽는다. 뺀 토막을 돌려준다."""
    r["body"], notes = strip_late_notes(r["body"], cutoff, blocked)
    # '2026. 9. 1. 법률 제1호에 의하여 …' 로 시작하는 부기는 빼더라도 조문이 그날 바뀐 것은 맞다
    changed = " ".join(f"<{m[0]}>" for n in notes for m in re.finditer(r"\d{4}\.\s*\d{1,2}\.\s*\d{1,2}(?=\s*\.?\s*법률\s*제\s*\d+\s*호에\s*의하여)", n))
    r["last_amended"] = last_amended(r["body"] + changed)
    return notes


def load_law_cache(db, path: pathlib.Path, cutoff: str = EXAM_CUTOFF) -> dict:
    src = ro(check_path(path))
    rows, notes = [], []
    try:
        for law, eff, mst, jo, label, title, art_eff, body in src.execute(
                "SELECT l.name, l.effective_on, l.mst, a.jo, a.label, a.title, a.effective_on, a.body FROM law_article a"
                " JOIN law l USING(mst) WHERE a.is_article=1 AND l.status='current' ORDER BY l.name, a.jo"):
            r = {"law": canon_law(law), "article": label, "sort": int(jo), "title": title, "body": body.strip(), "effective_on": art_eff or eff,
                 "source": f"law.go.kr MST={mst}"}
            notes += strip_statute(r, cutoff=cutoff)
            rows.append({**r, "timing": timing(r["last_amended"], eff, cutoff)})
    finally:
        src.close()
    insert_statutes(db, rows, tier=1)
    block(db, note_cases(notes))
    return {"rows": len(rows), "laws": len({r["law"] for r in rows}), "sha256": sha256_file(path), "late_notes_removed": len(notes),
            "timing": {t: sum(r["timing"] == t for r in rows) for t in ("ok", "check", "after")}}


# ---------- 원천 2: 법령(보충) ----------

_HEAD_LAW_RE = re.compile(r"^# (.+?)(?:\s+—|\s+제\d+조|\s+부칙|\s+\[|$)")
_ART_RE = re.compile(r"^제(\d{1,4})조(?:의(\d{1,2}))?(?=[\s(（]|$)")


def parse_statute_md(text: str) -> list[dict]:
    """'# 법령 — …' 아래 '## 제N조' 절들. 절 머리가 없는 파일은 줄 첫머리의 '제N조(' 로 자른다."""
    out: list[dict] = []
    law = eff = None
    cur = None
    headed = bool(re.search(r"^## 제\d+조", text, re.M))

    def start(m):
        nonlocal cur
        num, br = int(m.group(1)), int(m.group(2) or 0)
        cur = {"law": law, "article": article_label(num, br), "sort": num * 100 + br, "effective_on": eff, "lines": []}
        out.append(cur)

    for line in text.split("\n"):
        if line.startswith("# "):
            # 부칙만 실은 파일의 '제1조'는 본칙 제1조가 아니므로 싣지 않는다
            law = None if "부칙" in line else canon_law(_HEAD_LAW_RE.match(line).group(1))
            eff = cur = None
        elif line.startswith("## "):
            m = _ART_RE.match(line[3:].strip())
            cur = None
            if m:
                start(m)
        elif line.startswith("- ") and cur is None:
            m = re.search(r"시행일\s*(\d{4})(\d{2})(\d{2})", line) or re.search(r"\[시행\s*(\d{4})\.\s*(\d{1,2})\.\s*(\d{1,2})", line)
            if m:
                eff = _iso(*m.groups())
        else:
            if not headed and law:
                m = _ART_RE.match(line)
                if m:
                    start(m)
            if cur is not None:
                cur["lines"].append(line.rstrip())
    rows = []
    for a in out:
        body = "\n".join(x for x in a.pop("lines") if x.strip()).strip()
        if not body or not a["law"]:
            continue
        m = re.match(r"제\d+조(?:의\d+)?\s*[(（]([^)）]+)[)）]", body)
        rows.append({**a, "title": m.group(1) if m else None, "body": body})
    return rows


def load_statutes(db, vex: pathlib.Path, cutoff: str = EXAM_CUTOFF) -> dict:
    files, skipped = allowed_files(vex / "sources", "*.md")
    best: dict[tuple, dict] = {}
    differ, used, notes = [], set(), {}
    for p in files:
        rel = p.relative_to((vex / "sources").resolve())
        if rel.parts[0] == "precedents":
            continue
        for r in parse_statute_md(read_text(p)):
            key = (r["law"], r["article"])
            r["source"] = f"vexations/sources/{rel}"
            notes.update(dict.fromkeys(strip_statute(r, cutoff=cutoff)))
            used.add(str(rel))
            old = best.get(key)
            if old and "".join(old["body"].split()) != "".join(r["body"].split()):
                differ.append(" ".join(key))
            # 같은 조가 두 파일에 있으면 시행일이 늦은 것, 같으면 긴 것
            if not old or (r["effective_on"] or "", len(r["body"])) > (old["effective_on"] or "", len(old["body"])):
                best[key] = r
    have = set(db.execute("SELECT law, article FROM statutes"))
    rows = [r for r in sorted(best.values(), key=lambda r: (r["law"], r["sort"])) if (r["law"], r["article"]) not in have]
    for r in rows:
        r["timing"] = timing(r["last_amended"], r["effective_on"], cutoff)
    insert_statutes(db, rows, tier=2)
    block(db, note_cases(list(notes)))
    no_article = sorted(str(p.relative_to((vex / "sources").resolve())) for p in files
                        if "precedents" not in p.parts and str(p.relative_to((vex / "sources").resolve())) not in used)
    return {"articles_read": len(best), "rows_added": len(rows), "files_used": len(used), "late_notes_removed": len(notes),
            "files_without_articles": no_article, "files_skipped": skipped, "duplicate_articles_with_different_text": sorted(set(differ))}


def insert_statutes(db, rows, tier: int) -> None:
    db.executemany(
        "INSERT INTO statutes(law, article, sort, title, body, effective_on, last_amended, timing, tier, source) VALUES(?,?,?,?,?,?,?,?,?,?)",
        [(r["law"], r["article"], r["sort"], r["title"], r["body"], r["effective_on"], r["last_amended"], r["timing"], tier, r["source"])
         for r in rows])


# ---------- 원천 2: 판례 ----------

_PREC_HEAD_RE = re.compile(r"^# (.*) \[(\S+) (\d{4})\. (\d{1,2})\. (\d{1,2})\. (?:선고|자) (\S+) (.*?(?:판결|결정|명령))\]$")


def parse_precedent_md(text: str) -> dict:
    m = _PREC_HEAD_RE.match(text.split("\n", 1)[0].strip())
    if not m:
        raise ValueError(f"판례 머리 줄을 읽지 못했다: {text[:80]!r}")
    name, court, y, mo, d, case_no, _ = m.groups()
    sec: dict[str, str] = {}
    for label, body in re.findall(r"^【(판시사항|판결요지|결정요지|참조조문|참조판례)】\s*\n(.*?)(?=^【|\Z)", text, re.M | re.S):
        sec[label] = "\n".join(x.strip() for x in body.split("\n") if x.strip())
    url = re.search(r"^출처:\s*(\S+)", text, re.M)
    return {"case_no": case_no, "case_name": name.strip(), "court": court, "decided_on": _iso(y, mo, d),
            "holdings": sec.get("판시사항"), "summary": sec.get("판결요지") or sec.get("결정요지"),
            "ref_articles": sec.get("참조조문"), "ref_cases": sec.get("참조판례"), "body": text.strip(),
            "source": url.group(1) if url else ""}


def insert_precedent(db, r: dict, tier: int) -> None:
    db.execute("INSERT INTO precedents(case_no, case_name, court, decided_on, holdings, summary, ref_articles, ref_cases, body, tier, source)"
               " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
               (r["case_no"], r["case_name"], r["court"], r["decided_on"], r["holdings"], r["summary"], r["ref_articles"],
                r["ref_cases"], r["body"], tier, r["source"]))


def load_precedents(db, vex: pathlib.Path, cutoff: str = EXAM_CUTOFF) -> dict:
    """선고일이 상한 앞이 아닌 판례는 번호만 meta 에 남기고, 선고일이 달력에 없는 판례는 싣지 않는다."""
    files, _ = allowed_files(vex / "sources" / "precedents", "*.md")
    n, late, bad = 0, [], []
    for p in files:
        text = read_text(p)
        try:
            r = parse_precedent_md(text)
        except BadDate as e:
            print(f"[판례] {p.name} 을 싣지 않는다: {e}", flush=True)
            bad.append(p.stem)
            block(db, late_cases(text.split("\n", 1)[0], cutoff))  # '2026. 13. 42.' 처럼 해만으로 상한 뒤인 것은 번호도 막는다
            continue
        if r["case_no"] != p.stem:
            raise ValueError(f"파일 이름과 사건번호가 다르다: {p.name} / {r['case_no']}")
        if not in_time(r["decided_on"], cutoff):
            late.append(r["case_no"])
            continue
        insert_precedent(db, r, tier=2)
        n += 1
    block(db, late)
    return {"rows": n, "excluded_after_cutoff": late, "rejected_dates": bad}


# ---------- 원천 2: Lean 형식화 소스 ----------


def _skip_string(s: str, i: int) -> int:
    """s[i] 가 여는 따옴표일 때 닫는 따옴표 다음 위치."""
    i += 1
    while i < len(s):
        if s[i] == "\\":
            i += 2
        elif s[i] == '"':
            return i + 1
        else:
            i += 1
    raise ValueError("닫히지 않은 문자열")


def _balanced(s: str, i: int) -> int:
    """s[i] 가 여는 괄호일 때 짝이 되는 닫는 괄호 다음 위치(문자열·주석 안은 세지 않는다)."""
    depth = 0
    while i < len(s):
        c = s[i]
        if c == '"':
            i = _skip_string(s, i)
            continue
        if s.startswith("--", i):
            i = s.find("\n", i)
            if i < 0:
                break
            continue
        if c in "{[(":
            depth += 1
        elif c in "}])":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("닫히지 않은 괄호")


def _fields(block: str) -> dict[str, str]:
    """'{ a := 식 b := 식 }' 의 바깥 깊이 칸을 글자 그대로 나눈다."""
    inner = block[1:-1]
    marks, i, depth = [], 0, 0
    while i < len(inner):
        c = inner[i]
        if c == '"':
            i = _skip_string(inner, i)
            continue
        if inner.startswith("--", i):
            j = inner.find("\n", i)
            i = len(inner) if j < 0 else j
            continue
        if c in "{[(":
            depth += 1
        elif c in "}])":
            depth -= 1
        elif depth == 0:
            m = re.compile(r"([A-Za-z_]\w*)\s*:=").match(inner, i)
            if m and (i == 0 or not (inner[i - 1].isalnum() or inner[i - 1] in "_.")):
                marks.append((m.group(1), i, m.end()))
                i = m.end()
                continue
        i += 1
    return {k: inner[e:(marks[n + 1][1] if n + 1 < len(marks) else len(inner))].strip().rstrip(",").strip()
            for n, (k, _, e) in enumerate(marks)}


def _strings(expr: str) -> list[str]:
    """식 안의 문자열들. s!"…{식}…" 의 {식} 은 계산해야 아는 값이라 '…' 로 둔다."""
    out, i = [], 0
    while i < len(expr):
        if expr[i] == '"':
            j = _skip_string(expr, i)
            t = expr[i + 1:j - 1].replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")
            out.append(re.sub(r"\{[^{}]*\}", "…", t) if expr[max(0, i - 2):i] == "s!" else t)
            i = j
        else:
            i += 1
    return out


def _s1(expr: str | None) -> str | None:
    v = _strings(expr or "")
    return v[0] if v else None


def lean_structs(text: str):
    """'{ id := "…"' 로 시작하는 구조체 값들."""
    for m in re.finditer(r'\{\s*id := "', text):
        yield _fields(text[m.start():_balanced(text, m.start())])


_SEALED_WORDS = re.compile(r"봉인\s*(v|판|묶음|쟁점|문항|폴더|자료|목록)|sealed", re.I)


def parse_splits(text: str) -> list[dict]:
    out = []
    for f in lean_structs(text):
        if "readingA" not in f:
            continue
        side = re.search(r"some (true|false)", f.get("precedentTakesA", ""))
        day = re.search(r"⟨(\d+),\s*(\d+),\s*(\d+)⟩", f.get("decidedOn", ""))
        out.append({"id": _s1(f["id"]), "a": _s1(f["readingA"]), "b": _s1(f["readingB"]),
                    "takes": None if not side else ("A" if side.group(1) == "true" else "B"),
                    "standing": f.get("standing", ".unknown").lstrip("."), "case_no": _s1(f.get("case")),
                    "quote": _s1(f.get("quote")), "scope": _s1(f.get("scope")),
                    "supersedes": _s1(f.get("supersedes")), "decided_on": _iso(*day.groups()) if day else None,
                    "theorems": re.findall(r"``([\w.']+)", f.get("theorems", ""))})
    return out


def parse_issues(text: str) -> list[dict]:
    out = []
    for f in lean_structs(text):
        if "provision" not in f:
            continue
        theories = []
        body = f.get("theories", "[]")
        for m in re.finditer(r'\{\s*name := "', body):
            t = _fields(body[m.start():_balanced(body, m.start())])
            eff = re.search(r"\.textFidelity\s*=>\s*(-?\d)", t.get("effect", ""))
            theories.append({"name": _s1(t["name"]), "claim": _s1(t.get("claim")), "standing": t.get("standing", "").lstrip("."),
                             "basis": t.get("basis", "").lstrip("."), "text_fidelity": int(eff.group(1)) if eff else 0,
                             "grounds": [g for g in _strings(t.get("grounds", "")) if not g.startswith("계산")]})
        out.append({"id": _s1(f["id"]), "provision": _s1(f["provision"]), "question": _s1(f.get("question")),
                    "text_resolution": _s1(f.get("textResolution")), "theories": theories})
    return out


_DECL_RE = re.compile(r"/--(.*?)-/\s*(?:@\[[^\]]*\]\s*)*(?:private |protected |noncomputable )*(theorem|def|inductive|structure|abbrev|lemma)\s+([\w.'!?]+)", re.S)


def parse_docs(text: str, default_law: str | None) -> tuple[list[dict], dict[str, str]]:
    """(조문이 적힌 설명 조각, 선언 이름 → 설명). 조각은 선언 앞 설명과 파일 머리의 '- ' 항목이다."""
    notes, docs = [], {}
    ns = re.search(r"^namespace\s+(\S+)", text, re.M)
    prefix = (ns.group(1) + ".") if ns else ""
    for m in _DECL_RE.finditer(text):
        doc = " ".join(m.group(1).split())
        docs[m.group(3)] = doc
        if re.search(r"제\s?\d+조", doc) and len(doc) >= 20:
            notes.append({"name": prefix + m.group(3), "kind": m.group(2), "text": doc})
    head = re.search(r"/-!(.*?)-/", text, re.S)
    if head:
        for i, item in enumerate(re.split(r"\n(?=- )", head.group(1))[1:], 1):
            t = " ".join(item.split("\n\n")[0].split())
            if re.search(r"제\s?\d+조", t) and len(t) >= 20:
                notes.append({"name": f"{prefix}head.{i}", "kind": "header", "text": t[2:]})
    for n in notes:
        n["refs"] = statute_refs(n["text"], default_law)
    return [n for n in notes if not _SEALED_WORDS.search(n["text"])], docs


_AREA_BY_DIR = {"Minbeob": "민법", "Sangbeob": "상법", "Minso": "민사소송·집행", "Minsa": "민사특별법"}
_LAW_BY_FILE = {
    "CommercialLease": "상가건물 임대차보호법", "Condominium": "집합건물의 소유 및 관리에 관한 법률", "HousingLease": "주택임대차보호법",
    "Interest": "이자제한법", "Minor": None, "ProvisionalRegistration": "가등기담보 등에 관한 법률",
    "TitleTrust": "부동산 실권리자명의 등기에 관한 법률", "Findings": None,
}


def file_law(p: pathlib.Path, text: str) -> str | None:
    d = p.parent.name
    if d == "Minbeob" or (d == "Splits" and p.name.startswith("Minbeob")):
        return "민법"
    if d == "Minsa":
        return _LAW_BY_FILE.get(p.stem)
    if d == "Sangbeob":
        return "상법"
    head = re.search(r"/-!(.*?)-/", text, re.S)
    return next((r["law"] for r in statute_refs(head.group(1)) if r["law"]), None) if head else None


_PUBLIC_AREAS = ("Haengjeong", "Heonbeob", "Election", "Gukhoe", "Jeongdang")


def rule_domain(source: str, refs: list[dict]) -> str:
    """규칙의 과목. 폴더·파일 이름으로 뚜렷하지 않으면 걸린 조문의 법으로 정한다."""
    if re.search(r"/Hyeong", source):
        return "형사법"
    if any(a in source for a in _PUBLIC_AREAS):
        return "공법"
    if re.search(r"/(Joseh|Nodong)", source):
        return "선택과목"
    found = [law_domain(r["law"]) for r in refs if r["law"]]
    return max(sorted(set(found)), key=found.count) if found else "민사법"


def text_reading(theories: list[dict]) -> str | None:
    """문언에 가장 충실하다고 기록된 읽기. 점수가 없거나 1등이 둘이면 None."""
    best = max((t["text_fidelity"] for t in theories), default=0)
    top = [t["name"] for t in theories if t["text_fidelity"] == best]
    return top[0] if best > 0 and len(top) == 1 else None


def load_formal_rules(db, vex: pathlib.Path, exclude_ids: set[str], cutoff: str = EXAM_CUTOFF) -> dict:
    splits: dict[str, dict] = {}
    issues: dict[str, dict] = {}
    notes: list[dict] = []
    docs: dict[str, str] = {}
    skipped_files: list[str] = []
    for d in LEAN_DIRS:
        files, skipped = allowed_files(vex / "Vexations" / d, "*.lean")
        skipped_files += [f"{d}/{x}" for x in skipped]
        for p in files:
            if p.name in SKIP_LEAN:
                continue
            text = read_text(p)
            rel = str(p.relative_to(vex.resolve()))
            if d == "Splits":
                for s in parse_splits(text):
                    if s["id"] in splits:
                        raise ValueError(f"갈림 기록 id 가 겹친다: {s['id']}")
                    splits[s["id"]] = {**s, "source": rel}
            if d == "Doctrine":
                for s in parse_issues(text):
                    if s["id"] in issues:
                        raise ValueError(f"쟁점 id 가 겹친다: {s['id']}")
                    issues[s["id"]] = {**s, "source": rel, "area": p.stem}
                continue
            ns, dd = parse_docs(text, file_law(p, text))
            docs.update(dd)
            if d != "Splits":
                notes += [{**n, "source": rel, "area": _AREA_BY_DIR[d]} for n in ns]

    prec = {r[0]: r[1] for r in db.execute("SELECT case_no, body FROM precedents")}
    counts = {"split": 0, "doctrine": 0, "model_note": 0}
    excluded = 0
    pending: list[tuple[dict, list[dict]]] = []

    def insert(rule_id, kind, area, provision, question, readings, taken, standing, case_no, decided, quote, cond, thms, source, refs, textual=None):
        checked = int(bool(quote and case_no in prec and quote_check(prec[case_no], quote)["ok"]))
        pending.append(({
            "rule_id": rule_id, "kind": kind, "area": area, "domain": rule_domain(source, refs), "provision": provision, "question": question,
            "readings": json.dumps(readings, ensure_ascii=False), "text_reading": textual, "precedent_reading": taken, "standing": standing, "case_no": case_no,
            "decided_on": decided, "quote": quote, "quote_checked": checked, "conditions": cond, "theorems": json.dumps(thms, ensure_ascii=False),
            "source": source}, refs))

    for rid in sorted(set(splits) | set(issues)):
        if rid in exclude_ids:
            excluded += 1
            continue
        s, i = splits.get(rid), issues.get(rid)
        prov = i["provision"] if i else None
        if s:
            law = None if i else ("민법" if re.search(r"Minbeob|Records[D-GV]|Precedents", s["source"]) else None)
            text = " ".join(x for x in (s["a"], s["b"], s["scope"]) if x)
            refs = statute_refs(prov) if prov else statute_refs(text, law)
            if not prov:
                prov = "·".join(dict.fromkeys(r["article"] for r in refs)) or None
            readings = [{"name": "읽기 A", "claim": s["a"]}, {"name": "읽기 B", "claim": s["b"]}]
            for t in (i["theories"] if i else []):
                readings.append({k: t[k] for k in ("name", "claim", "standing", "basis", "text_fidelity")})
            thm = [{"name": t, "doc": docs.get(t.rsplit(".", 1)[-1], "")} for t in s["theorems"]]
            cond = "\n".join(x for x in ([s["scope"]] if s["scope"] else []) + [t["doc"] for t in thm if t["doc"]])
            if s["supersedes"]:
                cond = f"앞 판례 {s['supersedes']} 를 바꾸었다\n" + cond
            insert(rid, "split", i["area"] if i else "Splits", prov, i["question"] if i else None, readings,
                   {"A": "읽기 A", "B": "읽기 B"}.get(s["takes"]), s["standing"], s["case_no"], s["decided_on"], s["quote"],
                   cond, [t["name"] for t in thm], s["source"], refs, text_reading(i["theories"]) if i else None)
        else:
            taken = [t for t in i["theories"] if t["standing"] == "precedent"]
            cond = "\n".join(x for x in ([i["text_resolution"]] if i["text_resolution"] else []) +
                             [f"{t['name']}: {'; '.join(t['grounds'])}" for t in i["theories"] if t["grounds"]])
            basis = taken[0]["basis"] if taken else "unknown"
            text = json.dumps(i, ensure_ascii=False)
            cases = find_cases(text)
            insert(rid, "doctrine", i["area"], prov, i["question"], i["theories"] or [{"name": "법문으로 닫힘", "claim": i["text_resolution"]}],
                   taken[0]["name"] if taken else None, basis, cases[0] if cases else None, None, None, cond, [], i["source"],
                   statute_refs(prov or ""), text_reading(i["theories"]))
    seen = set()
    for n in notes:
        if n["name"] in seen:
            continue
        seen.add(n["name"])
        insert(n["name"], "model_note", n["area"], "·".join(dict.fromkeys(r["article"] for r in n["refs"])), None,
               [{"name": n["kind"], "claim": n["text"]}], None, "computed", None, None, None, None, [n["name"]], n["source"], n["refs"])
    # 상한 뒤 판례를 든 규칙은 표에도 색인에도 넣지 않는다. 막은 번호는 meta 에 남겨 조회 쪽이 다시 확인한다
    blocked = blocked_cases(db, cutoff).union(*(late_in_rule(r, cutoff) for r, _ in pending))
    blocked = frozenset(blocked.union(*(joined_cases(rule_words(r), blocked) for r, _ in pending)))
    block(db, blocked)
    late = []
    for r, refs in pending:
        if cites_late(r, blocked, cutoff):
            late.append(r["rule_id"])
            continue
        cur = db.execute(f"INSERT INTO formal_rules({', '.join(r)}) VALUES({','.join('?' * len(r))})", tuple(r.values()))
        db.executemany("INSERT INTO rule_articles VALUES(?,?,?)",
                       [(cur.lastrowid, law, art) for law, art in dict.fromkeys((x["law"], x["article"]) for x in refs)])
        counts[r["kind"]] += 1
    unchecked = [r[0] for r in db.execute("SELECT rule_id FROM formal_rules WHERE quote IS NOT NULL AND quote<>'' AND quote_checked=0 ORDER BY rule_id")]
    return {"rows": sum(counts.values()), "by_kind": counts, "excluded_by_id": excluded, "excluded_after_cutoff": late,
            "verified_quotes_rechecked": db.execute("SELECT count(*) FROM formal_rules WHERE quote_checked=1").fetchone()[0],
            "quotes_not_found_in_sources": unchecked, "files_skipped": skipped_files}


# ---------- 원천 3: 문항에서 만든 검색어로 판례 받기 ----------


def question_queries(db, q: dict, per_question: int) -> list[str]:
    """문항 글(정답 없음)에서만 만든 검색어: 지문·선지마다 용어 둘(자료에 있는 용어 먼저, 긴 것 먼저), 그리고 발문 주제."""
    def known(t: str) -> bool:
        return any(db.execute(f"SELECT 1 FROM {f} WHERE {f} MATCH ? LIMIT 1", (f'"{t}"',)).fetchone() for f in ("statutes_fts", "precedents_fts"))

    units = list(statements(q["stem"]).values()) or list(q["options"].values())
    topic = [t for t in terms(q["stem"].split("\n")[0], 6) if len(t) >= 3][:1]
    out = []
    for u in units:
        ts = [t for t in terms(u, 10) if len(t) >= 3 and t not in topic]
        ts = sorted(ts, key=lambda t: not known(t))[:2]
        if ts:
            out.append(" ".join(ts))
    return list(dict.fromkeys(out + topic))[:per_question]


def enrich_jobs(db, questions, per_question: int) -> list[tuple[str, dict]]:
    """[(장부 열쇠, 검색 인자)]: 문항의 사건번호 → 형식규칙이 든 사건번호 → 문항 검색어."""
    have = {r[0] for r in db.execute("SELECT case_no FROM precedents")}
    cases = [c for q in questions for c in q["cited_cases"]]
    cases += [c for r in db.execute("SELECT case_no, readings, conditions FROM formal_rules WHERE domain='민사법' ORDER BY id")
              for c in find_cases(" ".join(x or "" for x in r)) if re.search(r"\d(다|므|스|마|그|도|두|후)\d", c)]
    jobs = [(f"nb:{c}", {"case_no": c}) for c in dict.fromkeys(cases) if c not in have]
    return jobs + [(f"q:{s}", {"query": s}) for s in dict.fromkeys(s for q in questions for s in question_queries(db, q, per_question))]


def enrich(db, client, questions, *, cutoff=EXAM_CUTOFF, per_question=6, per_query=3, max_fetch=600, max_seconds=3000) -> dict:
    """한 건씩 저장하므로 중간에 멈춰도 이어서 할 수 있다. 끝난 검색은 enrich_log 에 남겨 다시 묻지 않는다."""
    have = {r[0] for r in db.execute("SELECT case_no FROM precedents")}
    done = {r[0] for r in db.execute("SELECT query FROM enrich_log")}
    log = {"cutoff": cutoff, "jobs": 0, "skipped_done": 0, "searched": 0, "zero_hit": 0, "added": 0, "rejected": 0, "errors": 0, "stopped": None}
    seen: set[str] = set()
    t0 = time.monotonic()
    for key, args in enrich_jobs(db, questions, per_question):
        log["jobs"] += 1
        if key in done:
            log["skipped_done"] += 1
            continue
        if log["added"] >= max_fetch or time.monotonic() - t0 > max_seconds:
            log["stopped"] = "max_fetch" if log["added"] >= max_fetch else "max_seconds"
            break
        try:
            items = client.search(**args, cutoff=cutoff, display=per_query)[:per_query]
            if not items and " " in args.get("query", ""):  # 두 용어가 함께 든 판례가 없으면 앞 용어만으로
                items = client.search(args["query"].split()[0], cutoff=cutoff, display=per_query)[:per_query]
            log["searched"] += 1
            log["zero_hit"] += not items
            for it in items:
                if it["case_no"] in have or it["seq"] in seen:
                    continue
                seen.add(it["seq"])
                row = client.precedent(it["seq"], cutoff=cutoff)
                if row is None or row["case_no"] in have:
                    log["rejected"] += 1
                    continue
                with db:
                    insert_precedent(db, row, tier=3)
                have.add(row["case_no"])
                log["added"] += 1
            with db:
                db.execute("INSERT INTO enrich_log VALUES(?,?)", (key, len(items)))
        except LawApiAuthError as e:
            log["stopped"] = f"auth: {client.redact(str(e))[:120]}"
            break
        except LawApiError as e:
            log["errors"] += 1
            print("[판례] 오류", client.redact(str(e))[:120], flush=True)
        if log["jobs"] % 20 == 0:
            print(f"[판례] 검색 {log['searched']} · 저장 {log['added']}", flush=True)
    return log


# ---------- 묶기 ----------


def new_db(path) -> sqlite3.Connection:
    db = sqlite3.connect(str(path))
    db.executescript("PRAGMA page_size=4096; PRAGMA journal_mode=DELETE;" + SCHEMA)
    return db


def db_cutoff(db) -> str:
    """자료 DB 를 만들 때의 상한. 적혀 있지 않은 옛 DB 는 제15회 것이다."""
    r = db.execute("SELECT value FROM meta WHERE key='exam_cutoff'").fetchone()
    return r[0] if r else EXAM_CUTOFF


def finish_db(db) -> None:
    for t in FTS_TABLES:
        db.execute(f"INSERT INTO {t}({t}) VALUES('rebuild')")
        db.execute(f"INSERT INTO {t}({t}) VALUES('optimize')")
    db.commit()
    db.execute("VACUUM")


def scrub_statutes(db, cutoff: str = EXAM_CUTOFF) -> int:
    """막은 번호가 모두 모인 뒤 조문을 한 번 더 훑는다. 선고일을 적지 않은 부기는 번호로만 걸린다."""
    blocked, n = frozenset(blocked_cases(db, cutoff)), 0
    for rid, body in db.execute("SELECT id, body FROM statutes").fetchall():
        clean, notes = strip_late_notes(body, cutoff, blocked)
        if notes:
            db.execute("UPDATE statutes SET body=? WHERE id=?", (clean, rid))
            block(db, note_cases(notes))
            n += 1
    return n


def _written(path: pathlib.Path, words: list[bytes]) -> list[bytes]:
    """words 가운데 사람이 읽는 칸 어디에든 있는 것. FTS 가 만든 번호 묶음(_data·_idx·_docsize)만 뺀다.

    긴 글은 여러 페이지에 끊겨 담기므로 파일을 바이트로 훑는 것만으로는 끊긴 자리에 걸친 것을 놓친다. 그래서 칸을 읽는다.
    """
    db = ro(path)
    try:
        virtual = [n for n, in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND sql LIKE 'CREATE VIRTUAL%'")]
        skip = {*virtual, *(f"{v}_{x}" for v in virtual for x in ("data", "idx", "docsize"))}
        found: set[bytes] = set()
        for t in [n for n, in db.execute("SELECT name FROM sqlite_master WHERE type='table'") if n not in skip]:
            t = t.replace('"', '""')
            cols = [c[1].replace('"', '""') for c in db.execute(f'PRAGMA table_xinfo("{t}")')]
            hit = ", ".join("coalesce(max(" + " OR ".join(f'instr(CAST("{c}" AS BLOB), ?{i}) > 0' for c in cols) + "), 0)" for i in range(1, len(words) + 1))
            found |= {w for w, yes in zip(words, db.execute(f'SELECT {hit} FROM "{t}"', words).fetchone()) if yes}
        return [w for w in words if w in found]
    finally:
        db.close()


def assert_clean(path: pathlib.Path, secret: str = "") -> None:
    """만든 DB 에 인증값·인증 주소·봉인 경로가 없는지 확인한다. 파일의 바이트와 칸의 값을 따로 본다."""
    address = b"DRF/"
    names = {address: "인증 주소", b"sealed/": "봉인 경로", **({secret.encode(): "인증값"} if secret else {})}
    # 네 바이트는 몇 GB 짜리 색인의 번호 묶음에서 우연히 나올 수 있다(1.1.0 을 만들 때 그랬다). 바이트로는 온전한 주소 꼴만, 칸에서는 네 바이트도 본다
    raw = {address + b"law": address, **{w: w for w in names if w != address}}
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:  # 색인은 몇 GB 라 메모리에 올리지 않는다
        found = {w for pat, w in raw.items() if m.find(pat) >= 0}
    found |= set(_written(path, list(names)))
    if found:
        raise RuntimeError(f"DB 에 있어서는 안 되는 것이 있다: {[n for w, n in names.items() if w in found]}")


def stats(db, cutoff: str = EXAM_CUTOFF) -> dict:
    one = lambda q: db.execute(q).fetchone()[0]  # noqa: E731
    group = lambda q: {str(k): n for k, n in db.execute(q)}  # noqa: E731
    return {
        "tables": {t: one(f"SELECT count(*) FROM {t}") for t in ("statutes", "precedents", "formal_rules", "rule_articles")},
        "laws": one("SELECT count(DISTINCT law) FROM statutes"),
        "statutes_by_tier": group("SELECT tier, count(*) FROM statutes GROUP BY tier"),
        "precedents_by_tier": group("SELECT tier, count(*) FROM precedents GROUP BY tier"),
        "precedents_after_cutoff_not_served": db.execute("SELECT count(*) FROM precedents WHERE decided_on>=?", (cutoff,)).fetchone()[0],
        "rules_by_kind": group("SELECT kind, count(*) FROM formal_rules GROUP BY kind"),
        "rules_by_domain": group("SELECT domain, count(*) FROM formal_rules GROUP BY domain ORDER BY 2 DESC"),
        "rules_quote_checked": one("SELECT count(*) FROM formal_rules WHERE quote_checked=1"),
        "statutes_by_law": group("SELECT law, count(*) FROM statutes GROUP BY law ORDER BY 2 DESC, 1")}


def publish(db_path: pathlib.Path, tmp: pathlib.Path, info: dict, secret: str = "", *, cutoff: str = EXAM_CUTOFF) -> dict:
    """검사 → 바꿔치기 → manifest.json."""
    try:
        assert_clean(tmp, secret)
    except RuntimeError:
        tmp.unlink()
        raise
    with_db = ro(tmp)
    try:
        st = stats(with_db, cutoff)
    finally:
        with_db.close()
    os.replace(tmp, db_path)
    manifest = {"db": db_path.name, "db_sha256": sha256_file(db_path), "sqlite": sqlite3.sqlite_version, "exam_cutoff": cutoff,
                "sources": {"1": "국가법령정보센터 현행 법령 조문 스냅샷", "2": "공개 형식화 저장소(법령·대법원 판례 원문, Lean 소스 " + ", ".join(LEAN_DIRS) + ")",
                            "3": "국가법령정보센터 Open API 대법원 판례"},
                "not_read": "sealed 경로, Dataset, S2*·RecordsS2*(봉인 작업 파일), 정답 파일", **st, **info}
    write_text(db_path.with_name("manifest.json"), json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest


def build(out: pathlib.Path, law_cache: pathlib.Path | None, vex: pathlib.Path | None, *, exclude_ids=frozenset(), cutoff: str = EXAM_CUTOFF) -> dict:
    """원천 1·2 로 새로 만든다. 이미 있는 DB 에 원천 3 으로 받은 판례가 있으면 옮겨 온다."""
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".building")
    tmp.unlink(missing_ok=True)
    db = new_db(tmp)
    info: dict = {}
    try:
        with db:
            if out.exists():  # 앞 판이 막은 사건번호를 먼저 물려받는다
                old = ro(out)
                block(db, blocked_cases(old, cutoff))
                old.close()
            if law_cache:
                info["law_cache"] = load_law_cache(db, law_cache, cutoff)
            if vex:
                vex = pathlib.Path(vex).resolve()
                info["vexations_statutes"] = load_statutes(db, vex, cutoff)
                info["vexations_precedents"] = load_precedents(db, vex, cutoff)
                info["formal_rules"] = load_formal_rules(db, vex, set(exclude_ids), cutoff)
            if out.exists():
                old = ro(out)
                old.row_factory = sqlite3.Row
                have = {r[0] for r in db.execute("SELECT case_no FROM precedents")}
                rows = [dict(r) for r in old.execute("SELECT * FROM precedents WHERE tier=3 ORDER BY id") if r["case_no"] not in have]
                kept = [r for r in rows if is_day(r["decided_on"]) and in_time(r["decided_on"], cutoff)]  # 상한 뒤 번호는 위에서 이미 물려받았다
                for r in kept:
                    insert_precedent(db, r, tier=3)
                db.executemany("INSERT INTO enrich_log VALUES(?,?)", [tuple(r) for r in old.execute("SELECT query, hits FROM enrich_log ORDER BY query")])
                old.close()
                info["carried_over_precedents"], info["carry_over_rejected"] = len(kept), len(rows) - len(kept)
            info["statutes_rescrubbed"] = scrub_statutes(db, cutoff)
            db.execute("INSERT INTO meta VALUES('exam_cutoff', ?)", (cutoff,))
        finish_db(db)
    finally:
        db.close()
    return publish(out, tmp, info, cutoff=cutoff)


def enrich_file(path: pathlib.Path, client, questions, **opts) -> dict:
    """작업 사본에 판례를 더한 뒤 바꿔치기한다. 멈추거나 끊겨도 사본(.enriching)이 남아 다음 실행이 이어받는다."""
    path = pathlib.Path(path)
    tmp = path.with_name(path.name + ".enriching")
    base = sha256_file(path)
    if tmp.exists():
        db = sqlite3.connect(str(tmp))
        old = db.execute("SELECT value FROM meta WHERE key='enrich_base'").fetchone()
        if not old or old[0] != base:
            db.close()
            raise SystemExit(f"{tmp.name} 이 지금 DB 와 다른 판에서 시작했다. 옮긴 뒤 다시 실행한다")
    else:
        part = path.with_name(path.name + ".copying")
        part.write_bytes(path.read_bytes())
        db = sqlite3.connect(str(part))
        with db:
            db.execute("INSERT OR REPLACE INTO meta VALUES('enrich_base', ?)", (base,))
        db.close()
        os.replace(part, tmp)
        db = sqlite3.connect(str(tmp))
    try:
        limit = db_cutoff(db)
        if opts.setdefault("cutoff", limit) > limit:
            raise SystemExit(f"판례를 {opts['cutoff']} 까지 받을 수 없다. 이 DB 의 상한은 {limit} 이다")
        log = enrich(db, client, questions, **opts)
        with db:
            db.execute("DELETE FROM meta WHERE key='enrich_base'")
        finish_db(db)
    finally:
        db.close()
    prev = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8")) if path.with_name("manifest.json").exists() else {}
    keep = {k: prev[k] for k in ("law_cache", "vexations_statutes", "vexations_precedents", "formal_rules") if k in prev}
    return publish(path, tmp, {**keep, "enrich": log}, client._oc, cutoff=limit)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oyer_harness.corpus", description=__doc__.split("\n")[0])
    ap.add_argument("--out", "--db", dest="out", type=pathlib.Path, default=default_path("corpus", "legal_sensory.db"))
    ap.add_argument("--law-cache", type=pathlib.Path, help="현행 법령 조문 스냅샷(SQLite)")
    ap.add_argument("--vexations", type=pathlib.Path, help="공개 형식화 저장소 폴더")
    ap.add_argument("--exam", default="bar15", help="회차. 시점 상한을 여기서 읽는다")
    ap.add_argument("--exclude-rule-ids", type=pathlib.Path, help="형식규칙에서 뺄 쟁점 id 목록(한 줄에 하나)")
    ap.add_argument("--enrich-precedents", action="store_true", help="대법원 판례를 Open API 로 더 받는다(인증값 필요)")
    ap.add_argument("--questions", type=pathlib.Path, nargs="*", default=[], help="검색어를 만들 문항 JSONL(정답 없음)")
    ap.add_argument("--max-fetch", type=int, default=600)
    ap.add_argument("--max-seconds", type=int, default=3000)
    ap.add_argument("--per-question", type=int, default=6)
    ap.add_argument("--per-query", type=int, default=3)
    a = ap.parse_args(argv)
    if not (a.law_cache or a.vexations or a.enrich_precedents):
        ap.error("--law-cache·--vexations·--enrich-precedents 가운데 하나는 있어야 한다")
    if a.enrich_precedents and not a.questions:
        ap.error("--enrich-precedents 에는 --questions 가 있어야 한다")
    from .profile import load_exam

    try:
        cutoff = load_exam(a.exam).cutoff
    except ValueError as e:
        ap.error(str(e))
    m: dict = {}
    if a.law_cache or a.vexations:
        exclude = {x.strip() for x in a.exclude_rule_ids.read_text(encoding="utf-8").splitlines() if x.strip()} if a.exclude_rule_ids else set()
        m = build(a.out, a.law_cache, a.vexations, exclude_ids=exclude, cutoff=cutoff)
    if a.enrich_precedents:
        questions = [q for p in a.questions for q in load_questions(p)]
        try:
            client = LawClient(load_oc())
        except LawApiAuthError as e:
            print(e)
            return 2
        m = enrich_file(a.out, client, questions, cutoff=cutoff, max_fetch=a.max_fetch, max_seconds=a.max_seconds,
                        per_question=a.per_question, per_query=a.per_query)
    print(json.dumps({k: v for k, v in m.items() if k != "statutes_by_law"}, ensure_ascii=False, indent=1))
    return 2 if str(m.get("enrich", {}).get("stopped") or "").startswith("auth") else 0


if __name__ == "__main__":
    raise SystemExit(main())
