"""법률 정본 아카이브(legal_archive.db): 응답 원문 저장, 정규화 표, 공개 Parquet 적재, 검증. 망·모델을 쓰지 않는다.

  python -m oyer_harness.archive ingest-hf --archive legal_archive.db --root <Parquet 폴더>
  python -m oyer_harness.archive verify --archive legal_archive.db
  python -m oyer_harness.archive status --archive legal_archive.db

원칙
- raw_documents 는 덧붙이기만 한다(트리거가 UPDATE·DELETE 를 막는다). 정규화 표는 언제든 원문에서 다시 만들 수 있는 파생물이다.
- 원문은 인증값만 가린 바이트를 zlib 로 눌러 담고, raw_sha256 은 누르기 전 바이트의 해시다. 같은 (출처, 일련번호, 해시)는 한 줄이다.
- 시점은 원천에서 거르지 않는다. 조회·색인 때 '선고일 < cutoff' 로만 거른다.
- 같은 판결이 여러 출처에 있으면 원문은 모두 두고, decisions 는 api_response > legacy_parsed > hf_parquet 순서로 하나만 쓴다.
- HF 헌재 본문은 줄바꿈이 사라져 있어 재판관 의견을 가를 수 없다. 의견·쟁점 행을 만들지 않고 비워 둔다(비어 있으면 '모름'이고, 법정의견이라는 뜻이 아니다).
- decisions.reasoning 은 비워 둔다. body 의 [첫 의견 start, 끝 의견 stop) 과 같은 글이라 두 번 담지 않는다.
- 조문의 시행 구간은 [effective_from, effective_to). 받지 않은 판이 사이에 있으면 그 구간은 비운다(모르는 것을 메우지 않는다).

종료 코드: 0 정상 · 1 검증 실패 · 2 설정 오류
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import datetime
import hashlib
import html
import json
import multiprocessing
import pathlib
import re
import sqlite3
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zlib

from . import textindex as ix
from .common import _CASE_GROUP_RE, LAW_ALIASES, article_label, canon_json, canon_law, case_list, find_cases, sha256_file, strip_late_notes, textnorm
from .corpus import is_day, ro
from .lawapi import LawClient, _case_no, _clean, _iso

SC_CASE_RE = re.compile(r"\d+(?:다카|다|도|두|누|마|므|스|후|그|모|부|수|추|오|초|민상|형상|행상)\d+")
CC_CASE_RE = re.compile(r"\d{2,4}헌(?:가|나|다|라|마|바|사|아)\d+")
DETC_URL = "https://www.law.go.kr/LSW/detcInfoP.do?detcSeq={}&mode=0"


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def cases_of(case_no: str) -> set[str]:
    """병합 표기까지 편 번호. '2020헌마956, 2024헌마271(병합)' → 둘 다."""
    return {*case_list(case_no or ""), *find_cases(case_no or "")}


def is_cc_no(case_no: str) -> bool:
    cs = cases_of(case_no)
    return bool(cs) and all(CC_CASE_RE.fullmatch(c) for c in cs)


def detc_url(seq) -> str:
    seq = str(seq).strip()
    if not re.fullmatch(r"\d{1,12}", seq):
        raise ValueError("헌재결정례일련번호가 숫자가 아니다")
    return DETC_URL.format(seq)


def article_body(unit: ET.Element) -> str:
    """조문내용·항내용·호내용·목내용을 차례로 줄바꿈으로 잇는다(법령 스냅샷과 같은 꼴). 글 속의 <개정 …> 은 지우지 않는다."""
    return "\n".join(t for el in unit.iter() if el.tag in ("조문내용", "항내용", "호내용", "목내용") and el.text for t in [html.unescape(el.text).strip()] if t)

PARSER_VERSION = "archive-1/" + ix.VERSION
NO_CUTOFF = "9999-12-31"  # 파싱할 때 쓴다. 시점은 원천에서 거르지 않는다

DDL = """
CREATE TABLE sources(
  source_id INTEGER PRIMARY KEY, code TEXT NOT NULL UNIQUE,
  base_url TEXT, license_note TEXT) STRICT;

CREATE TABLE fetch_runs(
  run_id INTEGER PRIMARY KEY, started_at TEXT NOT NULL, ended_at TEXT, collector TEXT NOT NULL, code_sha256 TEXT NOT NULL,
  policy_sha256 TEXT NOT NULL,
  call_budget INTEGER NOT NULL, calls INTEGER NOT NULL DEFAULT 0, stopped_reason TEXT) STRICT;

CREATE TABLE raw_documents(
  raw_id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources, source_seq TEXT NOT NULL,
  raw_sha256 TEXT NOT NULL, raw_zlib BLOB NOT NULL, raw_bytes INTEGER NOT NULL, fetched_at TEXT NOT NULL,
  run_id INTEGER REFERENCES fetch_runs,
  provenance TEXT NOT NULL CHECK(provenance IN ('api_response','legacy_parsed','hf_parquet')),
  UNIQUE(source_id, source_seq, raw_sha256)) STRICT;
CREATE TRIGGER raw_no_update BEFORE UPDATE ON raw_documents BEGIN SELECT RAISE(ABORT, 'raw_documents 는 고치지 않는다'); END;
CREATE TRIGGER raw_no_delete BEFORE DELETE ON raw_documents BEGIN SELECT RAISE(ABORT, 'raw_documents 는 지우지 않는다'); END;

CREATE TABLE catalog(
  source_id INTEGER NOT NULL REFERENCES sources, source_seq TEXT NOT NULL, case_no TEXT NOT NULL, case_name TEXT,
  court TEXT NOT NULL, decision_date TEXT NOT NULL, weekday INTEGER NOT NULL CHECK(weekday BETWEEN 0 AND 6),
  first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL, list_run_id INTEGER REFERENCES fetch_runs,
  PRIMARY KEY(source_id, source_seq)) STRICT, WITHOUT ROWID;
CREATE INDEX catalog_case ON catalog(case_no);
CREATE INDEX catalog_day ON catalog(court, decision_date);

CREATE TABLE catalog_slices(
  source_id INTEGER NOT NULL REFERENCES sources, date_from TEXT NOT NULL, date_to TEXT NOT NULL, params_json TEXT NOT NULL,
  total INTEGER, listed INTEGER NOT NULL DEFAULT 0, complete INTEGER NOT NULL DEFAULT 0 CHECK(complete IN (0,1)),
  PRIMARY KEY(source_id, date_from, date_to, params_json)) STRICT, WITHOUT ROWID;

CREATE TABLE fetch_queue(
  queue_id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources, source_seq TEXT, case_no TEXT,
  lane TEXT NOT NULL,
  reason TEXT NOT NULL CHECK(reason NOT GLOB '*eval*' AND reason NOT GLOB '*bar[0-9]*' AND reason NOT GLOB '*오답*'),
  priority REAL NOT NULL, status TEXT NOT NULL DEFAULT 'queued'
    CHECK(status IN ('queued','stored','retry','not_found_404','not_found_empty','gave_up','rejected')),
  tries INTEGER NOT NULL DEFAULT 0, burst_404 INTEGER NOT NULL DEFAULT 0,
  last_http INTEGER, last_error TEXT, next_try_at TEXT, last_run_id INTEGER REFERENCES fetch_runs, raw_sha256 TEXT,
  CHECK(source_seq IS NOT NULL OR case_no IS NOT NULL), UNIQUE(source_id, source_seq), UNIQUE(source_id, case_no)) STRICT;
CREATE INDEX fetch_queue_next ON fetch_queue(status, priority DESC, queue_id);

CREATE TABLE statutes(
  statute_id INTEGER PRIMARY KEY, law_id TEXT UNIQUE,
  name TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, tier INTEGER NOT NULL DEFAULT 1, repealed_on TEXT) STRICT;
CREATE TABLE statute_names(
  alias_key TEXT PRIMARY KEY, statute_id INTEGER NOT NULL REFERENCES statutes, valid_from TEXT, valid_to TEXT) STRICT, WITHOUT ROWID;

CREATE TABLE statute_versions(
  version_id INTEGER PRIMARY KEY, statute_id INTEGER NOT NULL REFERENCES statutes, article TEXT NOT NULL, sort INTEGER NOT NULL,
  title TEXT, body TEXT NOT NULL, body_sha256 TEXT NOT NULL,
  promulgated_on TEXT, law_no TEXT, revision_kind TEXT,
  effective_from TEXT NOT NULL, effective_to TEXT, raw_sha256 TEXT NOT NULL,
  CHECK(effective_to IS NULL OR effective_from < effective_to), UNIQUE(statute_id, article, effective_from)) STRICT;
CREATE INDEX statute_versions_asof ON statute_versions(statute_id, article, effective_from, effective_to);

CREATE TABLE article_lineage(
  statute_id INTEGER NOT NULL REFERENCES statutes, article TEXT NOT NULL, valid_until TEXT NOT NULL,
  new_statute_id INTEGER NOT NULL REFERENCES statutes, new_article TEXT NOT NULL,
  basis TEXT NOT NULL, verified INTEGER NOT NULL DEFAULT 0 CHECK(verified IN (0,1)),
  PRIMARY KEY(statute_id, article, valid_until, new_statute_id, new_article)) STRICT, WITHOUT ROWID;

CREATE TABLE decisions(
  decision_id INTEGER PRIMARY KEY, court TEXT NOT NULL CHECK(court IN ('대법원','헌법재판소')),
  case_no TEXT NOT NULL, case_name TEXT, decision_date TEXT NOT NULL CHECK(decision_date GLOB '[12][0-9][0-9][0-9]-[01][0-9]-[0-3][0-9]'),
  decision_type TEXT, panel TEXT CHECK(panel IN ('전원합의체','소부','전원재판부','지정재판부') OR panel IS NULL),
  is_en_banc INTEGER NOT NULL DEFAULT 0 CHECK(is_en_banc IN (0,1)), disposition TEXT,
  in_gazette INTEGER CHECK(in_gazette IN (0,1)), gazette_basis TEXT CHECK(gazette_basis IN ('cited_tail','summary_proxy') OR gazette_basis IS NULL),
  in_reporter INTEGER CHECK(in_reporter IN (0,1)), reporter_basis TEXT, gazette_ref TEXT,
  opinion_structure TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(opinion_structure)),
  issues TEXT, holdings TEXT, reasoning TEXT, referenced_articles TEXT, referenced_cases TEXT, target_articles TEXT,
  body TEXT NOT NULL, source_url TEXT NOT NULL, raw_sha256 TEXT NOT NULL, fetched_at TEXT NOT NULL, parser_version TEXT NOT NULL,
  UNIQUE(court, case_no, decision_date),
  CHECK((in_gazette IS NULL) = (gazette_basis IS NULL)), CHECK(in_reporter IS NULL OR reporter_basis IS NOT NULL)) STRICT;
CREATE INDEX decisions_day ON decisions(decision_date, decision_id);
CREATE TABLE decision_case_nos(
  case_no TEXT NOT NULL, decision_id INTEGER NOT NULL REFERENCES decisions ON DELETE CASCADE, PRIMARY KEY(case_no, decision_id)) STRICT, WITHOUT ROWID;

CREATE TABLE decision_opinions(
  decision_id INTEGER NOT NULL REFERENCES decisions ON DELETE CASCADE, ord INTEGER NOT NULL,
  opinion_type TEXT NOT NULL CHECK(opinion_type IN ('법정의견','다수의견','별개의견','보충의견','반대의견','소수의견')),
  about TEXT, authors TEXT, label_raw TEXT, start INTEGER NOT NULL, stop INTEGER NOT NULL CHECK(start < stop),
  is_law INTEGER NOT NULL CHECK(is_law = (opinion_type IN ('법정의견','다수의견'))),
  PRIMARY KEY(decision_id, ord)) STRICT, WITHOUT ROWID;

CREATE TABLE issue_units(
  issue_id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL REFERENCES decisions ON DELETE CASCADE, item_no INTEGER NOT NULL,
  question TEXT NOT NULL, holding TEXT, polarity TEXT CHECK(polarity IN ('적극','소극','혼합') OR polarity IS NULL), polarity_raw TEXT,
  opinion_type TEXT NOT NULL DEFAULT '법정의견', aligned INTEGER NOT NULL CHECK(aligned IN (0,1)),
  UNIQUE(decision_id, item_no, opinion_type)) STRICT;
CREATE TABLE issue_articles(
  issue_id INTEGER NOT NULL REFERENCES issue_units ON DELETE CASCADE, statute_key TEXT NOT NULL,
  statute_id INTEGER REFERENCES statutes, article TEXT NOT NULL, old_law_before TEXT, raw TEXT NOT NULL,
  PRIMARY KEY(issue_id, statute_key)) STRICT, WITHOUT ROWID;

CREATE TABLE citation_edges(
  src_id INTEGER NOT NULL REFERENCES decisions ON DELETE CASCADE, dst_case_no TEXT NOT NULL,
  edge_type TEXT NOT NULL CHECK(edge_type IN ('cites','overrules','modifies','distinguishes','affirms')),
  item_no INTEGER NOT NULL DEFAULT 0, opinion_type TEXT NOT NULL DEFAULT '법정의견',
  basis TEXT NOT NULL CHECK(basis IN ('참조판례','본문','변경표시','변경문장','구별문장','사람확인')),
  start INTEGER, stop INTEGER, scope_note TEXT, verified INTEGER NOT NULL DEFAULT 0 CHECK(verified IN (0,1)),
  PRIMARY KEY(src_id, dst_case_no, edge_type, item_no, basis),
  CHECK(edge_type NOT IN ('overrules','modifies') OR opinion_type IN ('법정의견','다수의견'))) STRICT, WITHOUT ROWID;
CREATE INDEX citation_edges_dst ON citation_edges(dst_case_no, edge_type);

CREATE TABLE citation_contexts(
  src_id INTEGER NOT NULL REFERENCES decisions ON DELETE CASCADE, dst_case_no TEXT NOT NULL, start INTEGER NOT NULL, stop INTEGER NOT NULL,
  proposition TEXT NOT NULL, opinion_type TEXT NOT NULL, PRIMARY KEY(src_id, dst_case_no, start)) STRICT, WITHOUT ROWID;
CREATE INDEX citation_contexts_dst ON citation_contexts(dst_case_no);

CREATE TABLE formal_rules(
  rule_id TEXT PRIMARY KEY, kind TEXT NOT NULL, domain TEXT NOT NULL, statute_key TEXT, question TEXT, readings_json TEXT NOT NULL CHECK(json_valid(readings_json)),
  text_reading TEXT, precedent_reading TEXT, standing TEXT, case_no TEXT, quote TEXT, quote_checked INTEGER NOT NULL DEFAULT 0 CHECK(quote_checked IN (0,1)),
  conditions TEXT, theorems TEXT, source TEXT NOT NULL) STRICT;
"""
TABLES = ("sources", "fetch_runs", "raw_documents", "catalog", "catalog_slices", "fetch_queue", "statutes", "statute_names", "statute_versions", "article_lineage",
          "decisions", "decision_case_nos", "decision_opinions", "issue_units", "issue_articles", "citation_edges", "citation_contexts", "formal_rules")
DRF = "https://www.law.go.kr/DRF/"
OPEN_LICENSE = "국가법령정보센터 Open API(공공저작물)"
HF_REVISIONS = {"hf/prec": "0e2049bf3f3bae288b40e95a0553923d8d5246c0", "hf/detc": "18db5e910df7d214d549a72d7b58505027afa0a8"}
SOURCES = {
    "law.go.kr/prec": (DRF[:-4], OPEN_LICENSE), "law.go.kr/prec-list": (DRF[:-4], OPEN_LICENSE), "law.go.kr/detc": (DRF[:-4], OPEN_LICENSE),
    "law.go.kr/detc-list": (DRF[:-4], OPEN_LICENSE), "law.go.kr/law": (DRF[:-4], OPEN_LICENSE), "law.go.kr/law-list": (DRF[:-4], OPEN_LICENSE),
    "legacy/base/prec": (None, "옛 자료 DB precedents"), "legacy/base/law": (None, "옛 자료 DB statutes"),
    "legacy/base/rule": (None, "옛 자료 DB formal_rules"), "legacy/sc_bulk": (None, "옛 대법원 수집 DB precedents"),
    "legacy/cc_bulk": (None, "옛 헌재 수집 DB cc_decisions"), "legacy/extra/law": (None, "옛 추가 법령 DB statutes"),
    "hf/prec": ("https://huggingface.co/datasets/joonhok-exo-ai/korean_law_open_data_precedents", f"rev {HF_REVISIONS['hf/prec']} · HF 메타데이터 표기는 openrail. 재배포 조건을 확인하지 못해 재배포하지 않는다"),
    "hf/detc": ("https://huggingface.co/datasets/mosshoon/korean-constitutional-decisions", f"rev {HF_REVISIONS['hf/detc']} · CC-BY-4.0")}
# (출처, 폴더, 판의 날짜, {파일: SHA-256}). 해시가 다르면 읽지 않는다
HF_SETS = (
    ("hf/prec", "joonhok-exo-ai__korean_law_open_data_precedents/data", "2026-10-11T00:00:00+09:00", {
        "train-00000-of-00005.parquet": "c8f294b33ff2bc04f7645f2bf0a8d973a48a6fee961181baddd149dfa1993489",
        "train-00001-of-00005.parquet": "21fde1aa8b622deb3035c2aeacc07cd6109b171787409f6e68cfc0de4ba87700",
        "train-00002-of-00005.parquet": "dd543900c75d8589992f76febfee17e9d378b1405c1d373c2a751246d3cf64af",
        "train-00003-of-00005.parquet": "3783a7520b1d9f37527d289735e9066156b16d94718b434abb8c1ffa78748999",
        "train-00004-of-00005.parquet": "05aff2a46d138fdcc1f13aef6ad5dcbb2837c5ebca842bdc70b784906699de34"}),
    ("hf/detc", "mosshoon__korean-constitutional-decisions/data", "2025-09-29T00:00:00+09:00", {
        "train-00000-of-00001.parquet": "cbed38fa5d87d3ed11797c0d60abd60050f8e6fa941cb8d2b2e1c7dd09f2d6f0"}))
HF_COLLECTOR = "oyer_harness.archive ingest-hf"
# 같은 일련번호를 쓰는 출처 묶음
FAMILY = {"law.go.kr/prec": ("law.go.kr/prec", "legacy/base/prec", "legacy/sc_bulk", "hf/prec"), "law.go.kr/detc": ("law.go.kr/detc", "legacy/cc_bulk", "hf/detc")}
RANK = {"hf_parquet": 0, "legacy_parsed": 1, "api_response": 2}
MAIN = ("법정의견", "다수의견")
SC, CC = "대법원", "헌법재판소"


class ArchiveError(ValueError):
    """아카이브가 아니거나, 넣으면 안 되는 것이다."""


# ---------- 열기와 원문 ----------


def tables(db) -> set[str]:
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}


def open_archive(path, *, create: bool = True) -> sqlite3.Connection:
    """아카이브를 연다. 다른 구조의 DB(기존 수집 DB 등)는 거절한다."""
    path = pathlib.Path(path)
    fresh = not path.exists()
    if fresh and not create:
        raise ArchiveError(f"아카이브가 없다: {path.name}")
    if not fresh:
        with open(path, "rb") as f:
            head = f.read(16)
        db = ro(path) if head == b"SQLite format 3\0" else None
        ok = db is not None and "raw_documents" in tables(db)
        if db is not None:
            db.close()
        if not ok:
            raise ArchiveError(f"아카이브가 아닌 파일이다: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path))
    if fresh:
        db.executescript("BEGIN;" + DDL + "PRAGMA user_version=1; COMMIT;")
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA cache_size=-262144")
    return db


def source_id(db, code: str) -> int:
    row = db.execute("SELECT source_id FROM sources WHERE code=?", (code,)).fetchone()
    if row:
        return row[0]
    return db.execute("INSERT INTO sources(code, base_url, license_note) VALUES(?,?,?)", (code, *SOURCES[code])).lastrowid


LEAK_RE = re.compile(rb"\bOC=(?!\*\*\*)[^&\s\"'<>]+", re.I)


def scrub(raw: bytes, secrets=()) -> bytes:
    """인증값을 가리고, 목록에 든 인증 주소(…상세링크)는 뺀다. 나머지 바이트는 그대로다."""
    for v in sorted((s for s in secrets if s), key=len, reverse=True):
        raw = raw.replace(v, b"***")
    raw = re.sub(rb"(OC=)[^&\s\"'<>]*", rb"\1***", raw, flags=re.I)
    tag = rb"((?:[\xea-\xed][\x80-\xbf]{2})+" + "상세링크".encode() + rb")"
    return re.sub(rb"<" + tag + rb">.*?</\1>", rb"", raw, flags=re.S)


def pack(raw: bytes) -> tuple[str, bytes, int]:
    """(SHA-256, zlib, 바이트 수). 인증값이 남은 글은 거절한다."""
    if not isinstance(raw, bytes) or not raw:
        raise ArchiveError("빈 원문")
    if LEAK_RE.search(raw):
        raise ArchiveError("인증값이 남은 원문은 저장하지 않는다")
    return hashlib.sha256(raw).hexdigest(), zlib.compress(raw, 6), len(raw)


def store_raw(db, code: str, seq: str, raw, *, fetched_at: str, run_id: int | None = None, provenance: str = "api_response") -> tuple[str, bool]:
    """(raw_sha256, 새로 넣었는가). 같은 (출처, 일련번호, 해시)는 다시 넣지 않는다. raw 는 바이트이거나 pack() 의 결과다."""
    digest, blob, size = raw if isinstance(raw, tuple) else pack(raw)
    n = db.execute("INSERT OR IGNORE INTO raw_documents(source_id, source_seq, raw_sha256, raw_zlib, raw_bytes, fetched_at, run_id, provenance) VALUES(?,?,?,?,?,?,?,?)",
                   (source_id(db, code), str(seq), digest, blob, size, fetched_at, run_id, provenance)).rowcount
    if n != 1 and db.execute("SELECT 1 FROM raw_documents WHERE source_id=? AND source_seq=? AND raw_sha256=?", (source_id(db, code), str(seq), digest)).fetchone() is None:
        raise ArchiveError("원문을 넣지 못했다(제약 위반)")  # OR IGNORE 가 CHECK 위반까지 삼키지 않게
    return digest, n == 1


def load_raw(db, code: str, seq: str) -> bytes | None:
    """그 일련번호의 가장 나중 원문."""
    row = db.execute("SELECT raw_zlib FROM raw_documents r JOIN sources s USING(source_id) WHERE s.code=? AND source_seq=? ORDER BY raw_id DESC LIMIT 1", (code, str(seq))).fetchone()
    return zlib.decompress(row[0]) if row else None


# ---------- 원문 → 판결 한 건 ----------


class _Offline:
    """이미 받은 원문을 클라이언트의 파서로 읽는다. 망을 쓰지 않는다(글은 저장할 때 이미 가렸다)."""

    _oc = ""

    def __init__(self, root):
        self.root = root

    def redact(self, s):
        return s


class _PrecParser(_Offline, LawClient):
    def _get(self, endpoint, params):
        return self.root


class _DetcParser(_Offline):
    ITEM_ROOTS = ("DetcService",)

    def fetch(self, endpoint, params, roots):
        return self.root

    def decision(self, seq: str) -> dict:
        """상세 한 건. 거르지 않고 돌려준다(거르기는 수집기의 refuse). 글은 모두 가린 뒤다."""
        el = self.fetch("lawService.do", {"target": "detc", "ID": seq}, self.ITEM_ROOTS)
        clean = lambda k: self.redact(v) if (v := _clean(el.findtext(k))) else None  # noqa: E731
        no = _case_no(html.unescape(el.findtext("사건번호") or ""))
        return {"detc_seq": str(seq), "case_no": self.redact(no), "case_name": clean("사건명") or no, "decided_on": _iso(el.findtext("종국일자")),
                "case_type": clean("사건종류명"), "panel": clean("재판부구분코드"), "issues": clean("판시사항"), "holding": clean("결정요지"),
                "body": clean("전문"), "ref_articles": clean("참조조문"), "ref_cases": clean("참조판례"), "target_articles": clean("심판대상조문"),
                "source_url": detc_url(seq)}


def norm_sc(r: dict) -> dict:
    """대법원 판례 한 건(LawClient.precedent 와 precedents 표가 같은 꼴) → decisions 칸. 옛 이름 holdings 는 판시사항, summary 는 판결요지다."""
    head = r["body"].split("\n", 1)[0]
    m = re.search(re.escape(r["case_no"]) + r"\s+([^\]]+)\]\s*$", head)
    eb = ix.is_en_banc(r["body"])
    return {"court": r["court"], "case_no": r["case_no"], "case_name": r["case_name"], "decision_date": r["decided_on"], "decision_type": m[1].strip() if m else None,
            "panel": "전원합의체" if eb else "소부", "is_en_banc": int(eb), "disposition": None, "issues": r["holdings"], "holdings": r["summary"],
            "referenced_articles": r["ref_articles"], "referenced_cases": r["ref_cases"], "target_articles": None, "body": r["body"], "source_url": r["source"]}


CC_PANEL = {"430201": "전원재판부", "430202": "지정재판부"}
ORDER_RE = re.compile(r"[【\[]\s*주\s*문\s*[】\]]|^[ \t]*주[ \t]*문[ \t]*$", re.M)
ORDER_END_RE = re.compile(r"[【\[]\s*이\s*유\s*[】\]]|^[ \t]*이[ \t]*유[ \t]*$", re.M)
DISPOSITIONS = (("헌법불합치", r"합치되지\s*(?:아니|않)"), ("한정위헌", r"(?:하는|되는|보는|한도)\s*(?:한|에서|내에서)[^.]{0,40}헌법에\s*위반된다"),
                ("한정합헌", r"(?:하는|되는|보는)\s*한[^.]{0,40}헌법에\s*위반되지"), ("위헌", r"헌법에\s*위반된다|위헌임을\s*확인"), ("합헌", r"헌법에\s*위반되지\s*(?:아니|않)"),
                ("인용", r"침해한\s*것(?:임을|이므로)|침해하였음을|취소한다|파면한다|인용한다|무효임을\s*확인"), ("기각", r"기각한다"), ("각하", r"각하한다"))


def cc_disposition(text: str) -> str | None:
    """주문에서 읽은 결론. 여럿이면 '위헌·각하' 처럼 잇는다. 읽지 못하면 None."""
    m = ORDER_RE.search(text or "")
    if not m:
        return None
    end = ORDER_END_RE.search(text, m.end())
    order = " ".join(text[m.end():end.start() if end else m.end() + 3000].split())
    got = [name for name, pat in DISPOSITIONS if re.search(pat, order)]
    if "한정위헌" in got and not re.search(r"헌법에\s*위반된다", re.sub(DISPOSITIONS[1][1], "", order)):
        got = [g for g in got if g != "위헌"]
    if "한정합헌" in got and not re.search(r"헌법에\s*위반되지", re.sub(DISPOSITIONS[2][1], "", order)):
        got = [g for g in got if g != "합헌"]
    return "·".join(got) or None


def norm_cc(r: dict) -> dict:
    """헌재 결정 한 건(DetcClient.decision 과 cc_decisions 표가 같은 꼴) → decisions 칸. in_reporter 는 읽지 않는다."""
    url = detc_url(r["detc_seq"])
    return {"court": CC, "case_no": r["case_no"], "case_name": r["case_name"], "decision_date": r["decided_on"], "decision_type": "결정",
            "panel": CC_PANEL.get(r["panel"] or "") or ix.cc_panel(r["body"] or ""), "is_en_banc": 0, "disposition": cc_disposition(r["body"]), "issues": r["issues"],
            "holdings": r["holding"], "referenced_articles": r["ref_articles"], "referenced_cases": r["ref_cases"], "target_articles": r["target_articles"],
            "body": ix.cc_body(r, url), "source_url": url}


def parse_api(code: str, seq: str, raw: bytes) -> dict:
    """응답 원문 → decisions 칸. 쓸 수 없는 응답이면 까닭을 담은 ArchiveError."""
    root = ET.fromstring(raw)
    if code == "law.go.kr/prec":
        r = _PrecParser(root).precedent(seq, cutoff=NO_CUTOFF)
        if r is None:
            raise ArchiveError("대법원 판결이 아니거나 선고일·전문이 없다")
        return norm_sc(r)
    r = _DetcParser(root).decision(seq)
    if not is_day(r["decided_on"]) or not is_cc_no(r["case_no"]):
        raise ArchiveError("헌재 사건번호가 아니거나 종국일이 없다")
    if not (r["body"] or r["holding"]):
        raise ArchiveError("전문도 결정요지도 없다")
    return norm_cc(r)


HF_COLS = {"hf/prec": {"판례정보일련번호", "사건명", "사건번호", "선고일자", "법원명", "판결유형", "판시사항", "판결요지", "참조조문", "참조판례", "전문"},
           "hf/detc": {"헌재결정례ID", "헌재결정례본문"}}


def hf_prec(r: dict, seq: str) -> dict:
    """HF 판례 한 줄. '전문' 이 응답의 '판례내용' 이고 나머지 칸 이름은 응답과 같으므로 같은 파서로 읽는다."""
    root = ET.Element("PrecService")
    for k, v in r.items():
        ET.SubElement(root, "판례내용" if k == "전문" else k).text = None if v is None else str(v)
    row = _PrecParser(root).precedent(seq, cutoff=NO_CUTOFF)
    if row is None:
        raise ArchiveError("선고일이나 전문이 없다")
    return norm_sc(row)


HF_CC_KEYS = ("헌재결정례일련번호", "종국일자", "사건번호", "사건명", "사건종류명", "사건종류코드", "재판부구분", "판시사항", "결정요지", "전문", "참조조문", "참조판례", "심판대상조문")
HF_CC_RE = re.compile(r"^(" + "|".join(HF_CC_KEYS) + r"):[ \t]*", re.M)


def hf_cc_fields(text: str) -> dict[str, str]:
    """'이름: 값' 꼴의 칸들. 전문 안에 같은 이름의 줄이 또 있어도 첫 번째만 칸으로 본다(칸의 순서는 늘 같다)."""
    out: dict[str, str] = {}
    marks, last = [], -1
    for m in HF_CC_RE.finditer(text):
        i = HF_CC_KEYS.index(m[1])
        if i > last:
            marks.append(m)
            last = i
    for m, end in zip(marks, [*(m.start() for m in marks[1:]), len(text)]):
        out[m[1]] = text[m.end():end].strip()
    return out


def hf_cc(r: dict, seq: str) -> dict:
    f = hf_cc_fields(r["헌재결정례본문"])
    day, no = _iso(f.get("종국일자")), re.sub(r"\s+", "", f.get("사건번호") or "")
    if f.get("헌재결정례일련번호") != seq:
        raise ArchiveError("일련번호가 맞지 않는다")
    if not day or not is_cc_no(no):
        raise ArchiveError("종국일이나 헌재 사건번호가 없다")
    if not (f.get("전문") or f.get("결정요지")):
        raise ArchiveError("전문도 결정요지도 없다")
    get = lambda k: f.get(k) or None  # noqa: E731
    rec = norm_cc({"detc_seq": seq, "case_no": no, "case_name": get("사건명"), "decided_on": day, "panel": None, "issues": get("판시사항"), "holding": get("결정요지"), "body": get("전문"),
                   "ref_articles": get("참조조문"), "ref_cases": get("참조판례"), "target_articles": get("심판대상조문")})
    return {**rec, "panel": f["재판부구분"] if f.get("재판부구분") in CC_PANEL.values() else rec["panel"], "flat": True}


def parse_raw(code: str, seq: str, raw: bytes) -> dict:
    """raw_documents 한 줄 → decisions 칸. 응답 원문이든 옛 행 JSON 이든 HF 한 줄이든 여기로 온다."""
    if code.startswith("law.go.kr/"):
        return parse_api(code, seq, raw)
    r = json.loads(raw)
    if code.startswith("hf/"):
        return hf_prec(r, seq) if code == "hf/prec" else hf_cc(r, seq)
    return norm_cc(r) if code == "legacy/cc_bulk" else norm_sc(r)


# ---------- 판결 → 의견·쟁점·조문·인용 ----------

POLAR = re.compile(r"\([^()]{0,40}?(적극|소극)[^()]{0,40}\)")
KO = "가나다라마바사아자차카타파하"
MARK_RE = re.compile(r"^(?:[가-하]\s?\.\s*)+")
SAME_RE = re.compile(r"^(?:같은|동)\s?(법|시행령|시행규칙)(\s?시행령|\s?시행규칙)?$")
OLD_RE = re.compile(r"(\d{4})\.\s*(\d{1,2})\.\s*(\d{1,2})\.?[^()]*?되기\s*전")
ITEMS_RE = re.compile(r"(?:\[\d{1,2}\][\s,]*)+")
AUTHOR_RE = re.compile(r"(?:재판관|대법관)\s*([가-힣]{2,4}?(?:\s*,\s*[가-힣]{2,4}?)*)(?=\s*(?:의|,\s*(?:재판관|대법관)|$|\())")
PHANTOM_RE = re.compile(r"(?:전도|감도|보도|치도|전노|감노|보노|초기|전고|감고)\d")


def cases_in(text: str) -> list[tuple[str, int, int]]:
    """[(사건번호, 시작, 끝)]. find_cases 와 같되 '2010도16448,2010전도153' 의 둘째 연도를 '2010도2010' 으로 읽지 않는다."""
    flat = unicodedata.normalize("NFC", text)
    if len(flat) != len(text):  # 길이가 달라지면 위치를 믿을 수 없으므로 원래 글에서 찾는다
        flat = text
    out = []
    for m in _CASE_GROUP_RE.finditer(flat):
        s = m[0]
        if PHANTOM_RE.match(flat, m.end()):
            s = re.sub(r"\s*[,，、·ㆍ/]\s*\d{2,4}$", "", s)
        out += [(c, m.start(), m.start() + len(s)) for c in case_list(s)]
    return out


def items(text: str) -> dict[int, str]:
    """판시사항·요지의 항목: [1]·[2] 또는 가.·나. 없으면 0 하나. 같은 번호가 되풀이되면 이어 붙인다."""
    t = text or ""
    ms = list(re.finditer(r"(?:^|\s)\[(\d{1,2})\]", t))
    num = lambda m: int(m[1])  # noqa: E731
    if not ms:
        ms = list(re.finditer(rf"(?:^|\s)([{KO}])\.\s", t))
        if not ms or ms[0].start() > 2 or ms[0][1] != "가":
            return {0: t.strip()} if t.strip() else {}
        num = lambda m: KO.index(m[1]) + 1  # noqa: E731
    out: dict[int, str] = {}
    for i, m in enumerate(ms):
        s = t[m.end():(ms[i + 1].start() if i + 1 < len(ms) else len(t))].strip()
        out[num(m)] = f"{out[num(m)]}\n{s}" if num(m) in out else s
    return out


class LawNames:
    """옛 표기를 지금 법령 이름으로: 항목 표지('가. '), '구 ', 띄어쓰기 없는 이름, '같은법'."""

    def __init__(self, names):
        self.by = {ix.squash(n): n for n in sorted(names)}

    def __call__(self, raw: str, prev: str | None) -> str | None:
        name = re.sub(r"^구\s+", "", MARK_RE.sub("", raw).strip())
        m = SAME_RE.match(name)
        if m or not name:
            tail = (m[2] or ("" if m[1] == "법" else m[1])).strip() if m else ""
            return f"{prev} {tail}" if prev and tail else prev
        return self.by.get(ix.squash(name)) or self.by.get(ix.squash(canon_law(name))) or canon_law(name)


def numbered(text: str) -> list[tuple[list[int], str]]:
    """'[1][2] …' 처럼 이어진 번호는 그 글이 두 항목 모두에 걸린다. 번호가 없으면 [0]."""
    ms = list(ITEMS_RE.finditer(text or ""))
    out = [([0], text[:ms[0].start()] if ms else text or "")]
    for i, m in enumerate(ms):
        out.append((sorted({int(x) for x in re.findall(r"\d+", m[0])}), text[m.end():ms[i + 1].start() if i + 1 < len(ms) else len(text)]))
    return [(n, t) for n, t in out if t.strip()]


def article_refs(text: str, names: LawNames) -> list[tuple[int, str, str, str | None, str]]:
    """참조조문 → [(항목, 법, 조, 구법 시점, 원래 글)]. '구 ○○법(2002. 1. 26. … 개정되기 전의 것)' 의 날짜를 버리지 않는다. 부칙의 조는 넣지 않는다."""
    out, seen = [], set()
    for nums, part in numbered(text):
        notes: list[str] = []

        def hide(m):
            notes.append(m[0])
            return chr(0xE000 + len(notes) - 1)

        while len(notes) < 6000 and (flat := re.sub(r"\([^()]*\)|\[[^\[\]]*\]", hide, part)) != part:
            part = flat
        def show(s):  # noqa: E306
            while re.search("[\ue000-\uf8ff]", s):
                s = re.sub("[\ue000-\uf8ff]", lambda m: notes[ord(m[0]) - 0xE000] if ord(m[0]) - 0xE000 < len(notes) else "", s)
            return s

        law = old = None
        for piece in re.split(r"[,/;\n]", part):
            m = re.match(r"\s*(?P<law>[^\d]*?)\s*제\s?(?P<n>\d{1,4})\s?조(?:\s?의\s?(?P<b>\d{1,2}))?", piece)
            if not m:
                continue
            name = " ".join(re.sub("[\ue000-\uf8ff]", " ", m["law"]).split())
            if name.endswith("부칙"):
                law = old = None if name != "부칙" else law
                continue
            if name and name != "및":
                law = names(name, law)
                if not SAME_RE.match(MARK_RE.sub("", name).strip()):
                    d = OLD_RE.search(show(m["law"]))
                    old = _iso(f"{d[1]}.{d[2]}.{d[3]}") if d else None
            if law:
                art = article_label(int(m["n"]), int(m["b"] or 0))
                for n in nums:
                    if (n, law, art) not in seen:
                        seen.add((n, law, art))
                        out.append((n, law, art, old, show(piece).strip()[:400]))
    return out


def cc_opinion(kind: str, label: str, disposition: str | None) -> str:
    """'합헌의견'·'위헌의견' 처럼 결론으로 이름 붙인 의견. 결론과 다르면 반대의견, 같고 다섯 명 이상이면 다수의견, 같지만 소수면 별개의견(판례로 인용하지 못한다)."""
    if kind in ("법정의견", "다수의견", "별개의견", "보충의견", "반대의견", "소수의견"):
        return kind
    k = kind[:-2]
    done = set((disposition or "").split("·"))
    same = k in done or (k in ("단순위헌", "일부위헌") and "위헌" in done)
    return "반대의견" if not same else "다수의견" if len(re.findall("재판관", label)) >= 5 else "별개의견"


def structure(rec: dict, names: LawNames) -> dict:
    """정규화 표의 행들. DB 를 만지지 않는 순수 함수다. 줄바꿈이 사라진 글(flat)이면 사건번호만 편다."""
    body, cc, me = rec["body"], rec["court"] == CC, set(case_list(rec["case_no"])) or {rec["case_no"]}
    if rec.get("flat"):
        return {"cases": sorted(me), "opinions": [], "issues": [], "refs": [], "edges": {}, "contexts": []}
    sec = ix.sections(body)
    segs: list[tuple[str, str, int, int]] = []
    opinions = []
    if "이유" in sec:
        a, b = sec["이유"]
        segs = ix.split_reasoning_cc(body, a, b) if cc else ix.split_reasoning(body, a, b, bool(rec["is_en_banc"]))
        starts = [a, *(s for _, _, s, _ in segs[1:])]
        for i, (kind, name, _, _) in enumerate(segs):
            s, e = starts[i], starts[i + 1] if i + 1 < len(starts) else b
            line = body[s:e].split("\n", 1)[0].strip()[:300]
            titled = kind not in MAIN
            op = cc_opinion(kind, line, rec["disposition"]) if cc else kind
            about = m[1] if (m := re.match(r"(.+의견)에 대한 ", name)) else None
            who = [x.strip() for m in AUTHOR_RE.finditer(line) for x in m[1].split(",")] if titled else []
            opinions.append((op, about, ", ".join(dict.fromkeys(who)) or None, line if titled else None, s, e))

    def opinion_at(pos: int) -> str:
        return next((o[0] for o in opinions if o[4] <= pos < o[5]), "다수의견" if any(o[0] == "다수의견" for o in opinions) else "법정의견")

    # 쟁점 항목
    hold = items(rec["holdings"])
    main = "법정의견" if cc else "다수의견" if rec["is_en_banc"] and (len({o[0] for o in opinions}) > 1 or ix.OPINION_TAG_RE.search(rec["holdings"] or "")) else "법정의견"
    issues = []
    for n, q in items(rec["issues"]).items():
        parts: dict[str, list[str]] = {}
        h = hold.get(n) or ""
        for _, op, label, s, e in ix.split_summary_cc(h, 0, len(h)) if cc else ix.split_summary(h, 0, len(h), main):
            op = cc_opinion(op, h[s:e].split("]", 1)[0], rec["disposition"]) if cc else op
            parts.setdefault(op, []).append(h[s:e])
        p = [m[1] for m in POLAR.finditer(q)]
        polarity = None if not p else "혼합" if len(set(p)) > 1 else p[0]
        issues.append((n, q, "\n".join(parts.pop(main, [])) or None, polarity, " ".join(m[0] for m in POLAR.finditer(q)) or None, main, int(n in hold)))
        issues += [(n, q, "\n".join(v), None, None, op, 1) for op, v in sorted(parts.items())]
    # 참조조문
    refs = article_refs(rec["referenced_articles"], names) + [(0, *r[1:]) for r in article_refs(rec["target_articles"], names)]
    # 인용
    edges: dict[tuple, tuple] = {}
    for nums, part in numbered(rec["referenced_cases"]):
        for c, *_ in cases_in(part):
            for n in nums:
                if c not in me:
                    edges.setdefault((c, "cites", n, "참조판례"), (main, None, None, None))
    skip = [(0, body.find("【")), sec.get("참조판례", (0, 0))]
    for c, s, e in cases_in(body):
        if c not in me and not any(x <= s < y for x, y in skip):
            edges.setdefault((c, "cites", 0, "본문"), (opinion_at(s), s, e, None))
    changed = (ix.cc_changed_cases if cc else ix.changed_cases)(body, rec["referenced_cases"], segs, me)
    if changed:
        verb = lambda t: "overrules" if "폐기" in t and "변경" not in t else "modifies"  # noqa: E731
        lines = [(s, e) for op, _, x, y in segs if op in MAIN for s, e, _ in ix.sentences(body, x, y) if (ix.CC_CHANGE_RE if cc else ix.CHANGE_RE).search(body, s, e)]
        for c, how in changed.items():
            if ix.CASE_RE.fullmatch(c) is None:
                continue
            if "표시" in how:
                t = next((x for x in re.split(r"(?=(?:대법원|헌재|헌법재판소)\s)", rec["referenced_cases"]) if c in {k for k, *_ in cases_in(x)}), "")
                edges[c, verb(t), 0, "변경표시"] = (main, None, None, " ".join(t.split())[:300] or None)
            if "문장" in how:
                s, e = next(((s, e) for s, e in lines if c in {k for k, *_ in cases_in(body[s:e])}), (None, None))
                if s is not None:
                    edges[c, verb(body[s:e]), 0, "변경문장"] = (opinion_at(s) if opinion_at(s) in MAIN else main, s, e, body[s:e][:300])
    # 대리 판시: 인용한 판결이 옮겨 적은 법리
    contexts = []
    i = max(body.find("【전문】"), 0)
    for s, e, _ in ix.sentences(body, i, len(body)):
        x = body[s:e]
        if "참조" not in x or not re.search(r"대법원|헌재|헌법재판소", x):
            continue
        prop = re.split(r"\((?:대법원|헌재|헌법재판소)", x)[0]
        if len(prop) >= 30:
            contexts += [(c, s, e, prop.strip(), opinion_at(s)) for c in dict.fromkeys(k for k, *_ in cases_in(x)) if c not in me]
    return {"cases": sorted(me), "opinions": opinions, "issues": issues, "refs": refs, "edges": edges, "contexts": contexts}


DECISION_COLS = ("court", "case_no", "case_name", "decision_date", "decision_type", "panel", "is_en_banc", "disposition", "opinion_structure", "issues", "holdings",
                 "referenced_articles", "referenced_cases", "target_articles", "body", "source_url", "raw_sha256", "fetched_at", "parser_version")


def law_names(db) -> LawNames:
    known = {n for (n,) in db.execute("SELECT name FROM statutes")}
    fix = LawNames(known)
    fix.by.update({k: n for k, n in db.execute("SELECT alias_key, name FROM statute_names JOIN statutes USING(statute_id)")})
    return fix


def parser_version(provenance: str) -> str:
    return f"{PARSER_VERSION}/{provenance}"


def put_decision(db, rec: dict, *, raw_sha256: str, fetched_at: str, names: LawNames, provenance: str, st: dict | None = None) -> tuple[int, str]:
    """(decision_id, new|same|kept|replaced). 더 나은 출처(RANK)와 새 응답 원문만 옛 행을 밀어낸다. 바뀔 때도 decision_id 는 그대로다."""
    if not is_day(rec["decision_date"]):
        raise ArchiveError("달력에 없는 날")
    old = db.execute("SELECT decision_id, raw_sha256, parser_version FROM decisions WHERE court=? AND case_no=? AND decision_date=?",
                     (rec["court"], rec["case_no"], rec["decision_date"])).fetchone()
    if old is None and provenance == "api_response":  # 병합 번호의 표기만 다른 같은 판결(HF·옛 DB)을 두 줄로 만들지 않는다
        for c in case_list(rec["case_no"]):
            old = old or db.execute("SELECT d.decision_id, d.raw_sha256, d.parser_version FROM decision_case_nos n JOIN decisions d USING(decision_id) WHERE n.case_no=? AND d.court=? AND d.decision_date=?"
                                    " AND d.parser_version NOT LIKE '%/api_response'", (c, rec["court"], rec["decision_date"])).fetchone()
    version = parser_version(provenance)
    if old and old[1:] == (raw_sha256, version):
        return old[0], "same"
    if old and old[1] != raw_sha256:
        mine, theirs = RANK[provenance], RANK[old[2].rsplit("/", 1)[1]]
        if mine < theirs or (mine == theirs and provenance != "api_response"):
            return old[0], "kept"
    st = st or structure(rec, names)
    row = {**rec, "opinion_structure": canon_json([o[0] for o in st["opinions"]]), "raw_sha256": raw_sha256, "fetched_at": fetched_at, "parser_version": version}
    vals = [row[k] for k in DECISION_COLS]
    if old:
        did = old[0]
        for t, k in (("decision_case_nos", "decision_id"), ("decision_opinions", "decision_id"), ("issue_units", "decision_id"), ("citation_edges", "src_id"), ("citation_contexts", "src_id")):
            db.execute(f"DELETE FROM {t} WHERE {k}=?", (did,))
        db.execute(f"UPDATE decisions SET {', '.join(k + '=?' for k in DECISION_COLS)} WHERE decision_id=?", (*vals, did))
    else:
        did = db.execute(f"INSERT INTO decisions({', '.join(DECISION_COLS)}) VALUES({','.join('?' * len(vals))})", vals).lastrowid
    db.executemany("INSERT INTO decision_case_nos VALUES(?,?)", [(c, did) for c in st["cases"]])
    db.executemany("INSERT INTO decision_opinions VALUES(?,?,?,?,?,?,?,?,?)",
                   [(did, i, op, about, who, label, s, e, int(op in MAIN)) for i, (op, about, who, label, s, e) in enumerate(st["opinions"])])
    ids: dict[int, int] = {}
    for n, q, h, pol, pr, op, al in st["issues"]:
        iid = db.execute("INSERT INTO issue_units(decision_id, item_no, question, holding, polarity, polarity_raw, opinion_type, aligned) VALUES(?,?,?,?,?,?,?,?)",
                         (did, n, q, h, pol, pr, op, al)).lastrowid
        ids.setdefault(n, iid)  # 항목마다 첫 줄이 법정(다수)의견이다
    sid = {}
    for n, law, art, before, raw in st["refs"]:
        if law not in sid:
            row = db.execute("SELECT statute_id FROM statutes WHERE name=?", (law,)).fetchone()
            sid[law] = row[0] if row else None
        # 번호 없는 참조조문은 모든 항목에 걸린다. 항목 번호가 판시사항에 없으면 항목 0 에 단다
        for iid in ([ids[n]] if n in ids else list(ids.values()) if n == 0 else [ids[0]] if 0 in ids else []):
            db.execute("INSERT OR IGNORE INTO issue_articles VALUES(?,?,?,?,?,?)", (iid, f"{law} {art}", sid[law], art, before, raw))
    db.executemany("INSERT INTO citation_edges(src_id, dst_case_no, edge_type, item_no, basis, opinion_type, start, stop, scope_note) VALUES(?,?,?,?,?,?,?,?,?)",
                   [(did, *k, *v) for k, v in st["edges"].items()])
    db.executemany("INSERT INTO citation_contexts VALUES(?,?,?,?,?,?)", [(did, *c) for c in st["contexts"]])
    return did, "replaced" if old else "new"


def numbers(db) -> dict[int, list[str]]:
    """decision_id → 사건번호들. 표의 열쇠가 사건번호부터라 한 건씩 찾으면 매번 표 전체를 훑는다."""
    out: dict[int, list[str]] = collections.defaultdict(list)
    for c, did in db.execute("SELECT case_no, decision_id FROM decision_case_nos ORDER BY case_no, decision_id"):
        out[did].append(c)
    return out


def mark_gazette(db) -> int:
    """게재 표시. 다른 판결의 참조판례 꼬리 '(공2019하, 1234)'·'(집…)' 이 있으면 1(cited_tail), 판결요지가 없으면 0(summary_proxy), 둘 다 아니면 모름(NULL)."""
    votes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for (refs,) in db.execute("SELECT referenced_cases FROM decisions WHERE referenced_cases IS NOT NULL ORDER BY decision_id"):
        for m in ix.REF_CASE_RE.finditer(refs):
            if g := ix.GAZETTE_RE.search(m["notes"] or ""):
                for c, *_ in cases_in(m[0][:m.start("notes") - m.start()]):
                    votes[c][g[1]] += 1
    n = 0
    mine = numbers(db)
    rows = db.execute("SELECT decision_id, holdings IS NOT NULL, in_gazette, gazette_basis, gazette_ref FROM decisions WHERE court=? ORDER BY decision_id", (SC,)).fetchall()
    for did, has, *old in rows:
        v = collections.Counter()
        for c in mine.get(did, ()):
            v.update(votes.get(c, {}))
        new = [1, "cited_tail", min(v, key=lambda k: (-v[k], k))] if v else [None, None, None] if has else [0, "summary_proxy", None]
        if new != old:
            db.execute("UPDATE decisions SET in_gazette=?, gazette_basis=?, gazette_ref=? WHERE decision_id=?", (*new, did))
            n += 1
    return n


# ---------- 법령: 판 → 시행 구간 ----------


def kind_of(name: str) -> str:
    return next((k for tail, k in (("시행령", "대통령령"), ("시행규칙", "부령"), ("헌법", "헌법"), ("규칙", "규칙"), ("령", "대통령령")) if name.endswith(tail)), "법률")


def ensure_statute(db, name: str, *, law_id: str | None = None, kind: str | None = None, tier: int = 1) -> int:
    """법령ID → 이름(별칭) 순서로 찾고, 없으면 만든다. 이름이 바뀐 법은 옛 이름을 별칭으로 남긴다."""
    name = canon_law(name)
    key = ix.squash(name)
    row = db.execute("SELECT statute_id, law_id FROM statutes WHERE law_id=?", (law_id,)).fetchone() if law_id else None
    if row is None:
        got = db.execute("SELECT s.statute_id, s.law_id FROM statute_names n JOIN statutes s USING(statute_id) WHERE alias_key=?", (key,)).fetchone()
        if got and (not law_id or got[1] in (None, law_id)):
            row = got
    if row is None:
        taken = db.execute("SELECT 1 FROM statutes WHERE name=?", (name,)).fetchone()  # 이름은 같고 법령ID 가 다른 법
        sid = db.execute("INSERT INTO statutes(law_id, name, kind, tier) VALUES(?,?,?,?)", (law_id, f"{name}({law_id})" if taken else name, kind or kind_of(name), tier)).lastrowid
    else:
        sid = row[0]
        if law_id and row[1] is None:
            db.execute("UPDATE statutes SET law_id=? WHERE statute_id=?", (law_id, sid))
        if kind:
            db.execute("UPDATE statutes SET kind=? WHERE statute_id=?", (kind, sid))
    db.execute("INSERT OR IGNORE INTO statute_names(alias_key, statute_id) VALUES(?,?)", (key, sid))
    for a, b in LAW_ALIASES.items():
        if b == name:
            db.execute("INSERT OR IGNORE INTO statute_names(alias_key, statute_id) VALUES(?,?)", (ix.squash(a), sid))
    return sid


def parse_law_api(raw: bytes, effective_on: str | None = None) -> dict:
    """법령 본문 응답 → 한 판. 같은 조가 시행일을 달리해 두 번 오면 둘 다 담는다. 부기를 지우지 않는다."""
    root = ET.fromstring(raw)
    info, jo = root.find("기본정보"), root.find("조문")
    t = lambda el, *ks: next((v for k in ks if (v := (el.findtext(k) or "").strip())), None)  # noqa: E731
    name = t(info, "법령명_한글") if info is not None else None
    if not name or jo is None:
        raise ArchiveError("법령 응답에 이름이나 조문이 없다")
    eff = effective_on or _iso(t(info, "시행일자"))
    if not eff:
        raise ArchiveError("법령 응답에 시행일자가 없다")
    arts: dict[str, list[tuple]] = {}
    for u in jo.findall("조문단위"):
        num, br = t(u, "조문번호") or "", t(u, "조문가지번호") or "0"
        if t(u, "조문여부") != "조문" or not num.isdigit() or not br.isdigit():
            continue
        body = article_body(u)
        if body:
            v = (_iso(t(u, "조문시행일자")), t(u, "조문제목"), body, int(num) * 100 + int(br))
            if v not in arts.setdefault(article_label(int(num), int(br)), []):
                arts[article_label(int(num), int(br))].append(v)
    if not arts:
        raise ArchiveError("법령 응답에 조문이 없다")
    return {"name": name, "law_id": t(info, "법령ID"), "kind": t(info, "법종구분"), "eff": eff, "promulgated_on": _iso(t(info, "공포일자")), "law_no": t(info, "공포번호"),
            "revision_kind": t(info, "제개정구분", "제개정구분명"), "arts": arts, "api": True, "partial": False}


def parse_law_legacy(raw: bytes) -> dict:
    r = json.loads(raw)
    arts = {x["article"]: [(x["effective_on"], x["title"], x["body"], x["sort"])] for x in r["rows"]}
    return {"name": r["law"], "law_id": r.get("law_id"), "kind": r.get("kind"), "eff": max(x["effective_on"] for x in r["rows"]), "promulgated_on": None, "law_no": None, "revision_kind": None,
            "arts": arts, "api": False, "partial": all(x["tier"] == 2 for x in r["rows"])}


KNOWN_BLOCKED: frozenset = frozenset()  # 옛 자료 DB 가 막아 둔 사건번호. 날짜가 없는 부기까지 견주어야 할 때 부르는 쪽이 채운다


def same_text(a: str, b: str) -> bool:
    """띄어쓰기·구두점 모양만 다른 글. 옛 DB 는 상한 뒤 결정 부기를 지웠으므로 부기를 뺀 꼴끼리도 견준다."""
    strip = lambda s: textnorm(strip_late_notes(s, blocked=KNOWN_BLOCKED)[0])  # noqa: E731
    return textnorm(a) == textnorm(b) or strip(a) == strip(b)


def intervals(docs: list[dict], known=()) -> list[tuple[str, dict, tuple, str, str | None]]:
    """[(조, 판, (시행일, 제목, 글, 정렬), 시작, 끝)]. 구간은 [시작, 끝).

    known 은 목록이 알려 준 모든 판의 시행일(폐지일 포함)이다. 글을 받지 않은 판이 시작되는 날부터는 그 글이 유효하다고 말하지 않는다.
    다만 앞뒤로 받은 두 판의 글이 같으면 사이도 같다고 본다. 조문시행일자가 판의 시행일보다 늦으면 그날까지는 앞 글이 산다.
    """
    full, partial = {}, [d for d in docs if d["partial"]]
    for d in sorted((d for d in docs if not d["partial"]), key=lambda d: d["api"]):  # 같은 날이면 응답 원문이 이긴다
        full[d["eff"]] = d
    line = [full[k] for k in sorted(full)]
    days = sorted({*known, *full})
    after = lambda day: next((x for x in days if x > day), None)  # noqa: E731
    out = []
    labels = {a: v[0][3] for d in line for a, v in d["arts"].items()}
    for art in sorted(labels, key=lambda a: (labels[a], a)):
        cur = None  # [판, 글, 시작, 마지막으로 확인한 날]
        rows = []

        def close(stop):
            if stop is None or cur[2] < stop:
                rows.append((art, cur[0], cur[1], cur[2], stop))

        for i, d in enumerate(line):
            variants = sorted(d["arts"].get(art, ()), key=lambda v: v[0] or "")
            if not variants and cur:
                close(after(cur[3]))
                cur = None
            for v in variants:
                start = v[0] if v[0] and (v[0] > d["eff"] or i == 0 or v[0] > line[i - 1]["eff"]) else d["eff"]
                if cur and same_text(cur[1][2], v[2]):
                    cur[3] = d["eff"]
                    continue
                if cur:
                    gap = after(cur[3])
                    close(max(start, d["eff"]) if cur[3] == d["eff"] or gap == d["eff"] else gap)
                    start = max(start, d["eff"]) if start <= cur[2] else start
                cur = [d, v, start, d["eff"]]
        if cur:
            stop = after(cur[3])
            close(stop if stop is None or stop > cur[2] else after(cur[2]))
        out += rows
    for d in partial:  # 몇 조만 실린 자료는 전문이 없는 조에만 쓴다
        out += [(a, d, v[0], v[0][0] or d["eff"], None) for a, v in sorted(d["arts"].items()) if a not in labels]
    return out


def law_docs(db, statute_id: int) -> list[dict]:
    """그 법의 모든 판(원문에서 다시 읽는다)."""
    keys = {k for (k,) in db.execute("SELECT alias_key FROM statute_names WHERE statute_id=?", (statute_id,))}
    law_id = db.execute("SELECT law_id FROM statutes WHERE statute_id=?", (statute_id,)).fetchone()[0]
    docs = []
    found = db.execute("SELECT s.code, r.source_seq, r.raw_sha256, r.raw_id FROM raw_documents r JOIN sources s USING(source_id)"
                       " WHERE s.code IN ('legacy/base/law','legacy/extra/law','law.go.kr/law') ORDER BY raw_id").fetchall()
    for code, seq, digest, raw_id in found:
        if code.startswith("legacy/") and ix.squash(seq) not in keys:
            continue
        if code == "law.go.kr/law" and seq.split("@")[0] != str(law_id):
            continue
        raw = zlib.decompress(db.execute("SELECT raw_zlib FROM raw_documents WHERE raw_id=?", (raw_id,)).fetchone()[0])
        d = parse_law_legacy(raw) if code.startswith("legacy/") else parse_law_api(raw, seq.split("@")[2] or None)
        docs.append({**d, "raw_sha256": digest})
    return docs


def rebuild_statute(db, statute_id: int, known=()) -> int:
    """한 법의 statute_versions 를 원문에서 다시 만든다. 조문 수가 아니라 (조, 구간) 수를 돌려준다."""
    rows = intervals(law_docs(db, statute_id), known)
    db.execute("DELETE FROM statute_versions WHERE statute_id=?", (statute_id,))
    db.executemany("INSERT INTO statute_versions(statute_id, article, sort, title, body, body_sha256, promulgated_on, law_no, revision_kind, effective_from, effective_to, raw_sha256)"
                   " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                   [(statute_id, a, v[3], v[1], v[2], hashlib.sha256(v[2].encode()).hexdigest(), d["promulgated_on"], d["law_no"], d["revision_kind"], s, e, d["raw_sha256"])
                    for a, d, v, s, e in rows])
    return len(rows)


def link_statutes(db) -> int:
    """법령이 나중에 들어온 참조조문에 statute_id 를 단다."""
    n = 0
    for sid, name in db.execute("SELECT statute_id, name FROM statutes").fetchall():
        n += db.execute("UPDATE issue_articles SET statute_id=? WHERE statute_id IS NULL AND statute_key = ? || ' ' || article", (sid, name)).rowcount
    return n


# ---------- 시점 조회 ----------


def asof_statute(db, law: str, article: str, day: str):
    """day 에 시행 중인 문언 하나 (글, 시작, 끝). 시행 예정 문언과 모르는 구간은 None."""
    return db.execute("SELECT v.body, v.effective_from, v.effective_to FROM statute_versions v JOIN statutes s USING(statute_id) WHERE s.name=? AND v.article=? AND v.effective_from<=?"
                      " AND (v.effective_to IS NULL OR ?<v.effective_to)", (law, article, day, day)).fetchone()


def asof_decisions(db, cutoff: str, *, panels: bool = True) -> list[str]:
    """색인에 넣을 판결 번호: 선고일 < cutoff(반열린 구간). panels 면 지정재판부 결정을 뺀다. 막은 번호 목록은 쓰지 않는다."""
    return [no for (no,) in db.execute("SELECT case_no FROM decisions WHERE decision_date<? AND (?=0 OR panel IS NOT '지정재판부') ORDER BY decision_date, decision_id", (cutoff, int(panels)))]


def weekday(day: str) -> int:
    return datetime.date.fromisoformat(day).weekday()


# ---------- HF Parquet ----------


_NAMES: LawNames | None = None


def _hf_init(by: dict) -> None:
    global _NAMES
    _NAMES = LawNames(())
    _NAMES.by = by


def _hf_work(job: tuple[str, dict]) -> tuple:
    """(일련번호, 눌러 담은 원문, 목록 칸, 판결 칸, 정규화 행, 거절 까닭). 다른 프로세스에서 돈다."""
    code, r = job
    if code == "hf/prec":
        seq, day, no, name = str(r["판례정보일련번호"]), _iso(str(r["선고일자"])), re.sub(r"\s+", "", r["사건번호"] or ""), r["사건명"]
    else:
        f = hf_cc_fields(r["헌재결정례본문"])
        seq, day, no, name = str(r["헌재결정례ID"]), _iso(f.get("종국일자")), re.sub(r"\s+", "", f.get("사건번호") or ""), f.get("사건명")
    raw = canon_json(r).encode()
    listed = (no, name, day) if day and no else None
    try:
        rec = parse_raw(code, seq, raw)
        return seq, pack(raw), listed, rec, structure(rec, _NAMES), None
    except ArchiveError as e:
        return seq, pack(raw), listed, None, None, str(e)


def _hf_rows(files, code: str):
    import pyarrow.parquet as pq  # 이 명령에서만 쓴다
    for p in files:
        f = pq.ParquetFile(p)
        if lack := HF_COLS[code] - set(f.schema_arrow.names):
            raise ArchiveError(f"Parquet 에 있어야 할 칸이 없다: {p.name} {sorted(lack)}")
        for b in f.iter_batches(batch_size=500):
            for r in b.to_pylist():
                if code != "hf/prec" or r["법원명"] == SC:  # 하급심은 싣지 않는다
                    yield code, r


def hf_policy(sets) -> str:
    return hashlib.sha256(canon_json([[c, s] for c, _, _, s in sets]).encode()).hexdigest()


def hf_ingested(path, sets=HF_SETS) -> bool:
    """이 Parquet 묶음을 끝까지 실은 기록이 있는가(적재는 한 트랜잭션이라 반쯤 실린 상태는 없다)."""
    if not pathlib.Path(path).is_file():
        return False
    with contextlib.closing(ro(path)) as db:
        return "fetch_runs" in tables(db) and db.execute("SELECT 1 FROM fetch_runs WHERE collector=? AND policy_sha256=? AND ended_at IS NOT NULL", (HF_COLLECTOR, hf_policy(sets))).fetchone() is not None


def ingest_hf(path, sets=HF_SETS, *, root, workers: int = 4, log=lambda s: print(s, file=sys.stderr, flush=True)) -> dict:
    """HF Parquet 두 벌의 대법원 판결·헌재 결정을 원천에 싣는다. 한 트랜잭션이고, 두 번째부터는 아무것도 쓰지 않는다.

    원문은 모두 raw_documents 에, 날짜가 있는 것은 catalog 에, 날짜와 글이 있는 것은 decisions 에 들어간다. 공식 API 로 받은 판결은 그대로 둔다.
    """
    files = {code: [pathlib.Path(root) / folder / f for f in shas] for code, folder, _, shas in sets}
    for code, folder, _, shas in sets:
        for p, want in zip(files[code], shas.values()):
            if sha256_file(p) != want:
                raise ArchiveError(f"Parquet 의 SHA-256 이 다르다: {p.name}")
    db = open_archive(path, create=False)
    n: collections.Counter = collections.Counter()
    why: collections.Counter = collections.Counter()
    try:
        db.execute("BEGIN IMMEDIATE")
        run_id = db.execute("INSERT INTO fetch_runs(started_at, collector, code_sha256, policy_sha256, call_budget, stopped_reason) VALUES(?,?,?,?,0,'done')",
                            (now(), HF_COLLECTOR, sha256_file(__file__), hf_policy(sets))).lastrowid
        names = law_names(db)
        same_day = {(court, day, c) for court, day, c in db.execute("SELECT court, decision_date, n.case_no FROM decisions JOIN decision_case_nos n USING(decision_id)")}
        ctx = multiprocessing.get_context("spawn")
        with (ctx.Pool(workers, _hf_init, (names.by,)) if workers > 1 else contextlib.nullcontext()) as pool:
            for code, _, at, _ in sets:
                cc = code == "hf/detc"
                family = "law.go.kr/detc" if cc else "law.go.kr/prec"
                cat, court, tag = source_id(db, family), CC if cc else SC, "cc" if cc else "sc"
                old = [c for c in FAMILY[family] if c.startswith("legacy/")]
                held = {seq for (seq,) in db.execute(f"SELECT source_seq FROM raw_documents JOIN sources USING(source_id) WHERE code IN ({','.join('?' * len(old))})", old)}
                have = {seq for (seq,) in db.execute("SELECT source_seq FROM raw_documents WHERE source_id=?", (source_id(db, code),))}
                rows = _hf_rows(files[code], code)
                if pool is None:
                    _hf_init(names.by)
                for seq, packed, listed, rec, st, reason in (pool.imap(_hf_work, rows, chunksize=100) if pool else map(_hf_work, rows)):
                    n[f"{tag}_rows_read"] += 1
                    if n[f"{tag}_rows_read"] % 10000 == 0:
                        log(f"[HF {tag}] {n[f'{tag}_rows_read']}")
                    if seq in have and not store_raw(db, code, seq, packed, fetched_at=at, run_id=run_id, provenance="hf_parquet")[1]:
                        continue
                    if seq not in have:
                        store_raw(db, code, seq, packed, fetched_at=at, run_id=run_id, provenance="hf_parquet")
                    n[f"{tag}_raw"] += 1
                    if listed:
                        no, name, day = listed
                        n[f"{tag}_catalog_new"] += db.execute(
                            "INSERT INTO catalog VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING", (cat, seq, no, name, court, day, weekday(day), at, at, run_id)).rowcount
                        db.execute("UPDATE catalog SET case_name=? WHERE source_id=? AND source_seq=? AND case_name IS NULL", (name, cat, seq))
                    if rec is None:
                        why[f"{tag}: {reason}" + ("" if listed else " (날짜 없음)")] += 1
                        continue
                    if seq in held or any((court, rec["decision_date"], c) in same_day for c in st["cases"]):
                        n[f"{tag}_official_kept"] += seq in held
                        n[f"{tag}_same_day_kept"] += seq not in held
                        continue
                    how = put_decision(db, rec, raw_sha256=packed[0], fetched_at=at, names=names, provenance="hf_parquet", st=st)[1]
                    same_day |= {(court, rec["decision_date"], c) for c in st["cases"]}
                    n[f"{tag}_decisions_{how}"] += 1
        wrote = sum(v for k, v in n.items() if not k.endswith("_read"))
        if wrote:
            n["gazette_marked"] = mark_gazette(db)
            db.execute("UPDATE fetch_runs SET ended_at=? WHERE run_id=?", (now(), run_id))
            db.execute("COMMIT")
        else:
            db.execute("ROLLBACK")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    finally:
        db.close()
    return {"archive": str(path), "wrote": wrote, "counts": dict(sorted(n.items())), "raw_only": dict(why.most_common())}


# ---------- 검증과 현황 ----------


def table_counts(db) -> dict:
    return {t: db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES}


def digest(db) -> str:
    """시각이 든 fetch_runs 를 뺀 모든 표의 내용 해시. 같은 입력으로 새로 만든 두 아카이브는 같아야 한다."""
    h = hashlib.sha256()
    for t in TABLES:
        if t != "fetch_runs":
            cols = "raw_id, source_id, source_seq, raw_sha256, raw_bytes, fetched_at, run_id, provenance" if t == "raw_documents" else "*"
            width = len(db.execute(f"SELECT {cols} FROM {t} LIMIT 0").description)
            for r in db.execute(f"SELECT {cols} FROM {t} ORDER BY {', '.join(str(i + 1) for i in range(width))}"):
                h.update(repr(r).encode())
    return h.hexdigest()


def verify(path) -> dict:
    """무결성, 원문 해시, 의견 구간. problems 가 비어야 통과다."""
    with contextlib.closing(ro(path)) as db:
        return _verify(db)


def _verify(db) -> dict:
    bad: list[str] = []
    check = lambda ok, what: None if ok else bad.append(what)  # noqa: E731
    check(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "integrity_check")
    check(not db.execute("PRAGMA foreign_key_check").fetchall(), "foreign_key_check")
    seen = collections.Counter()
    for code, seq, want, blob, size, prov in db.execute("SELECT s.code, r.source_seq, r.raw_sha256, r.raw_zlib, r.raw_bytes, r.provenance FROM raw_documents r JOIN sources s USING(source_id)"):
        raw = zlib.decompress(blob)
        seen[code] += 1
        check(hashlib.sha256(raw).hexdigest() == want and len(raw) == size, f"원문 해시 {code} {seq}")
        check(not LEAK_RE.search(raw) and b"sealed/" not in raw, f"원문에 있어서는 안 되는 글 {code} {seq}")
        check(prov == {"legacy": "legacy_parsed", "hf": "hf_parquet"}.get(code.split("/")[0], "api_response"), f"출처 표시 {code} {seq}")
    unsplit = 0
    for did, court, body, version in db.execute("SELECT decision_id, court, body, parser_version FROM decisions"):
        ops = db.execute("SELECT start, stop FROM decision_opinions WHERE decision_id=? ORDER BY ord", (did,)).fetchall()
        if court == CC and version.endswith("/hf_parquet"):
            check(not ops, f"줄바꿈 없는 글을 의견으로 갈랐다 {did}")
            unsplit += 1
            continue
        why = ix.sections(body).get("이유")
        check((ops[0][0], ops[-1][1]) == why if ops else why is None, f"의견 구간이 이유를 덮지 않는다 {did}")
        check(all(x[1] == y[0] for x, y in zip(ops, ops[1:])), f"의견 구간이 겹치거나 빈다 {did}")
    out = {"tables": table_counts(db), "raw_by_source": dict(sorted(seen.items())), "digest": digest(db), "cc_opinions_unknown": unsplit,
           "decisions_by_provenance": dict(db.execute("SELECT court||' '||substr(parser_version, ?), count(*) FROM decisions GROUP BY 1", (len(PARSER_VERSION) + 2,)))}
    check(db.execute("SELECT count(*) FROM decisions WHERE in_reporter IS NOT NULL").fetchone()[0] == 0, "근거 없는 in_reporter")
    return {**out, "problems": bad[:50], "ok": not bad}


def status(path) -> dict:
    with contextlib.closing(ro(path)) as db:
        return _status(db)


def _status(db) -> dict:
    q = lambda s: db.execute(s).fetchall()  # noqa: E731
    return {"tables": table_counts(db),
            "catalog": {f"{c} {y}": n for c, y, n in q("SELECT court, substr(decision_date,1,3)||'0년대', count(*) FROM catalog GROUP BY 1,2 ORDER BY 1,2")},
            "decisions": {f"{c} {y}": n for c, y, n in q("SELECT court, substr(decision_date,1,3)||'0년대', count(*) FROM decisions GROUP BY 1,2 ORDER BY 1,2")},
            "queue": {f"{lane} {st}": n for lane, st, n in q("SELECT lane, status, count(*) FROM fetch_queue GROUP BY 1,2 ORDER BY 1,2")},
            "runs": [dict(zip(("run_id", "started_at", "collector", "call_budget", "calls", "stopped_reason"), r))
                     for r in q("SELECT run_id, started_at, collector, call_budget, calls, stopped_reason FROM fetch_runs ORDER BY run_id DESC LIMIT 10")]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oyer_harness.archive", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("ingest-hf", help="공개 Parquet 두 벌의 대법원·헌재 자료를 싣는다(망을 쓰지 않는다, 두 번 돌려도 같다)")
    h.add_argument("--root", type=pathlib.Path, required=True, help="Parquet 폴더들이 든 곳")
    h.add_argument("--workers", type=int, default=4)
    v = sub.add_parser("verify", help="무결성·원문 해시·의견 구간")
    s = sub.add_parser("status", help="표마다 건수")
    for x in (h, v, s):
        x.add_argument("--archive", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "ingest-hf":
            out = ingest_hf(a.archive, root=a.root, workers=a.workers)
        else:
            out = verify(a.archive) if a.cmd == "verify" else status(a.archive)
    except (ArchiveError, sqlite3.OperationalError, FileNotFoundError) as e:
        print(e, file=sys.stderr)
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
