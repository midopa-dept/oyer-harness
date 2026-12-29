"""검색 색인: 정본 아카이브(legal_archive.db)에서 시점과 선별 기준을 걸어 legal_search_<cutoff>.db 를 만든다. 망·모델을 쓰지 않는다.

  python -m oyer_harness.indexer --archive legal_archive.db --exam bar15 --out legal_search_20260101.db

시점
- 판결은 선고일 < cutoff(반열린 구간)만 읽는다. 게재 표시·피인용·판례변경·본문 없는 판결 목록도 그 판결들이 적은 것에서만 센다.
  아카이브의 in_gazette 칸은 cutoff 뒤 판결의 인용까지 보고 붙인 것이라 쓰지 않고 다시 센다.
  한 사건번호가 상한 앞뒤 두 날짜로 실려 있으면 앞 날짜의 것도 싣지 않는다(출처가 같은 상고심을 두 날짜로 올린 일이 있다).
- 조문은 effective_from <= law_as_of < effective_to 인 문언만 싣는다. 시행 구간을 모르는 조문은 statute_gaps 에 이름만 남기고 보고서에서 경고한다(지어내지 않는다).
선별
- 두 선반(option_c). 본선반(1)은 전원합의체·공보 게재를 확인한 것·최근 편집 요지·헌재 결정이고 이유까지 청크로 싣는다.
  둘째 선반(2)은 게재를 확인하지 못한 옛 편집 요지다. 판시사항과 판결요지만 청크로 싣고 조문 지도에 넣지 않으며, 다른 판결의 말을 옮긴 문장도 뽑지 않는다.
  본선반 판결의 번호가 모두 앞에 있어 판결·쟁점·청크가 선반마다 한 구간이다(meta.shelf2_first_chunk).
- 기준은 출처의 성질(재판부·게재·요지·날짜)만 본다. 문항·정답·사건번호 목록을 읽지 않는다. 빠진 판결은 known_absent 에 남아 사건번호로 아카이브에서 바로 읽을 수 있다.
구조
- 줄바꿈이 사라진 헌재 글(HF)은 '…다.재판관 ○○○의 반대의견' 같은 제목 자리에서 의견을 가른다. 의견이 갈린 것은 알지만 자리를 못 찾은 나머지 글은
  '의견미분리'(is_law=0)로 둔다. 판례로 잘못 인용하는 것보다 순위가 내려가는 쪽을 고른다.
- 전부개정 전의 조문은 '구 민사소송법 제202조' 열쇠에 싣고, 판결문이 '(현행 제216조 참조)' 라고 적은 대응이 있으면 지금 조문에도 '옛번호' 로 잇는다.
결정론: 삽입 순서를 모두 고정하고 시각·경로를 적지 않는다. 같은 아카이브·인자·분석기 판이면 파일의 SHA-256 이 같다.

종료 코드: 0 정상(경고는 보고서의 warnings) · 2 설정 오류
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import datetime
import hashlib
import json
import multiprocessing
import os
import pathlib
import re
import sqlite3
import sys
import tempfile
import threading
import time
import unicodedata

from . import archive as ar
from . import textindex as ix
from .common import LAW_ALIASES, article_label, canon_json, case_list, find_cases, in_time, names_late_case, sha256_file, strip_late_notes
from .corpus import assert_clean, check_path, is_day, ro
from .profile import load_exam

VERSIONS = {"option_b": "v0.3b-1", "option_c": "v0.3c-1"}
SC, CC, MAIN = ar.SC, ar.CC, ar.MAIN
UNSPLIT = "의견미분리"
KIND = {"판시사항": "issue", "판결요지": "holding", "결정요지": "holding", "이유": "reasoning"}
WEIGHTS = {"법정의견": 1.0, "다수의견": 1.0, "별개의견": 0.6, "보충의견": 0.6, "반대의견": 0.3, "소수의견": 0.3, UNSPLIT: 0.3}
# 지금 있는 벡터를 만든 모델과 글 규칙. 글이 같고 이 값이 같으면 embed_key 가 같다
EMBED = {"model": "nlpai-lab/KURE-v1", "revision": "713cb98d202144a8b153da9fe023a4304a7fd097", "pooling": "cls", "prompt": "", "max_chars": 1800}
EMBED_FIELDS = ("model", "revision", "pooling", "prompt", "max_chars")
RECENT_FROM = "2020-01-01"
# option_b 는 앞 판과 견주는 데만 쓴다
PROFILES = {
    "option_b": {"sc": ["전원합의체 전부", "공보 게재 확인 + 판시사항·판결요지", f"{RECENT_FROM} 이후 + 판결요지"],
                 "cc": ["결정요지 있음", "전원재판부 본안(재판부를 모르면 목요일이거나 헌가·헌나·헌다·헌라)"], "cc_drop": ["지정재판부", "요지 없는 각하", "요지 없는 헌사·헌아"]},
    "option_c": {"shelf1": ["전원합의체 전부", "공보 게재 확인 + 판시사항이나 판결요지", f"{RECENT_FROM} 이후 + 판시사항과 판결요지"], "shelf2": ["그 앞 + 판시사항과 판결요지(게재 미확인)"], "sc_drop": ["판결요지만 있음"],
                 "cc": ["결정요지 있음", "전원재판부 본안(재판부를 모르면 목요일이거나 헌가·헌나·헌다·헌라)"], "cc_drop": ["지정재판부", "요지 없는 각하", "요지 없는 헌사·헌아"]}}
# 전부개정의 공포일과 시행일이 다른 법. 그 사이에 선고된 판결은 옛 번호를 쓴다. 나머지 법은 공포일로 가른다
FULL_REVISION_EFFECTIVE = {("민사소송법", "2002-01-26"): "2002-07-01", ("국제사법", "2022-01-04"): "2022-07-05", ("지방자치법", "2021-01-12"): "2022-01-13",
                           ("도시 및 주거환경정비법", "2017-02-08"): "2018-02-09"}
FULL_REVISION_MIN = 3  # 이만큼의 판결이 같은 날짜로 '전부 개정되기 전' 이라 적어야 전부개정으로 본다

DDL = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT, WITHOUT ROWID;
CREATE TABLE statutes(
  id INTEGER PRIMARY KEY, statute_key TEXT NOT NULL UNIQUE, law TEXT NOT NULL, article TEXT NOT NULL, sort INTEGER NOT NULL, title TEXT,
  body TEXT NOT NULL, effective_from TEXT NOT NULL) STRICT;
CREATE TABLE statute_gaps(
  statute_key TEXT PRIMARY KEY, law TEXT NOT NULL, article TEXT NOT NULL, reason TEXT NOT NULL CHECK(reason IN ('시행 전 문언뿐','구간을 모름')), next_from TEXT) STRICT, WITHOUT ROWID;
CREATE TABLE law_aliases(alias_key TEXT PRIMARY KEY, law TEXT NOT NULL) STRICT, WITHOUT ROWID;
CREATE TABLE precedents(
  id INTEGER PRIMARY KEY, case_no TEXT NOT NULL UNIQUE, court TEXT NOT NULL, case_name TEXT, decided_on TEXT NOT NULL,
  en_banc INTEGER NOT NULL, authority INTEGER NOT NULL CHECK(authority BETWEEN 0 AND 3),
  cited_by INTEGER NOT NULL, overruled_by TEXT, body TEXT NOT NULL, source TEXT NOT NULL) STRICT;
CREATE TABLE case_nos(case_no TEXT PRIMARY KEY, prec_id INTEGER NOT NULL REFERENCES precedents) STRICT, WITHOUT ROWID;

CREATE TABLE issue_units(
  id INTEGER PRIMARY KEY, prec_id INTEGER NOT NULL REFERENCES precedents, item_no INTEGER NOT NULL, question TEXT NOT NULL, holding TEXT,
  polarity TEXT, opinion_type TEXT NOT NULL) STRICT;
CREATE INDEX issue_units_prec ON issue_units(prec_id, item_no);
CREATE TABLE chunks(
  id INTEGER PRIMARY KEY, prec_id INTEGER NOT NULL REFERENCES precedents, kind TEXT NOT NULL CHECK(kind IN ('issue','holding','reasoning')),
  opinion_type TEXT NOT NULL, is_law INTEGER NOT NULL CHECK(is_law = (opinion_type IN ('법정의견','다수의견'))), rank_weight REAL NOT NULL, ord INTEGER NOT NULL,
  start INTEGER NOT NULL, stop INTEGER NOT NULL CHECK(start < stop), header TEXT NOT NULL, embed_key TEXT NOT NULL) STRICT;
CREATE INDEX chunks_prec ON chunks(prec_id, kind, ord);
CREATE VIRTUAL TABLE chunks_fts USING fts5(header, body, content='', tokenize='unicode61');
CREATE VIRTUAL TABLE issue_fts USING fts5(question, holding, content='', tokenize='unicode61');

CREATE TABLE statute_precedent_map(
  statute_key TEXT NOT NULL, rank INTEGER NOT NULL, issue_id INTEGER NOT NULL REFERENCES issue_units, prec_id INTEGER NOT NULL REFERENCES precedents,
  score REAL NOT NULL, via TEXT NOT NULL CHECK(via IN ('참조조문','심판대상조문','옛번호')), PRIMARY KEY(statute_key, rank)) STRICT, WITHOUT ROWID;
CREATE TABLE cites(src INTEGER NOT NULL, dst_case TEXT NOT NULL, dst INTEGER, edge_type TEXT NOT NULL, PRIMARY KEY(src, dst_case, edge_type)) STRICT, WITHOUT ROWID;
CREATE INDEX cites_dst ON cites(dst_case, edge_type);

CREATE TABLE proxy_holdings(
  id INTEGER PRIMARY KEY, dst_case TEXT NOT NULL, src INTEGER NOT NULL REFERENCES precedents, start INTEGER NOT NULL, stop INTEGER NOT NULL) STRICT;
CREATE INDEX proxy_holdings_dst ON proxy_holdings(dst_case);
CREATE VIRTUAL TABLE proxy_fts USING fts5(body, content='', tokenize='unicode61');
CREATE TABLE known_absent(
  case_no TEXT PRIMARY KEY, court TEXT NOT NULL, decided_on TEXT, case_name TEXT, source_seq TEXT, cited_by INTEGER NOT NULL, not_found INTEGER NOT NULL,
  in_archive INTEGER NOT NULL CHECK(in_archive IN (0,1))) STRICT, WITHOUT ROWID;
CREATE TABLE absent_articles(statute_key TEXT NOT NULL, case_no TEXT NOT NULL, PRIMARY KEY(statute_key, case_no)) STRICT, WITHOUT ROWID;
CREATE TABLE formal_rules(rule_id TEXT PRIMARY KEY, statute_key TEXT, question TEXT, readings_json TEXT NOT NULL, standing TEXT, quote_checked INTEGER NOT NULL) STRICT;

CREATE VIEW coverage_by_year AS SELECT court, substr(decided_on,1,4) AS year, count(*) AS n, sum(en_banc) AS en_banc, sum(authority>=2) AS gazette_grade FROM precedents GROUP BY 1,2;
CREATE VIEW coverage_absent_by_year AS SELECT court, substr(decided_on,1,4) AS year, count(DISTINCT coalesce(source_seq, case_no)) AS absent, sum(not_found) AS not_on_server, sum(in_archive) AS in_archive FROM known_absent GROUP BY 1,2;
CREATE VIEW coverage_statute_gap AS SELECT s.law, s.article, s.title, count(m.issue_id) AS issues, EXISTS(SELECT 1 FROM formal_rules f WHERE f.statute_key=s.statute_key) AS has_rule
  FROM statutes s LEFT JOIN statute_precedent_map m USING(statute_key) GROUP BY s.id;
CREATE VIEW missing_cited_top AS SELECT case_no, court, decided_on, cited_by, (SELECT count(*) FROM proxy_holdings p WHERE p.dst_case=k.case_no) AS proxies
  FROM known_absent k WHERE cited_by>=2 AND not_found=0 AND in_archive=0 ORDER BY cited_by DESC, case_no;
CREATE VIEW coverage_audit AS
  SELECT 'year_low' AS kind, court||' '||year AS what, n AS value FROM coverage_by_year WHERE n<100
  UNION ALL SELECT 'statute_zero_with_rule', law||' '||article, 0 FROM coverage_statute_gap WHERE issues=0 AND has_rule=1
  UNION ALL SELECT 'missing_cited', case_no, cited_by FROM missing_cited_top
  UNION ALL SELECT 'en_banc_one_opinion', case_no, 1 FROM precedents p WHERE en_banc=1 AND (SELECT count(DISTINCT opinion_type) FROM chunks c WHERE c.prec_id=p.id)=1
  UNION ALL SELECT 'opinion_unsplit', case_no, 1 FROM precedents p WHERE EXISTS(SELECT 1 FROM chunks c WHERE c.prec_id=p.id AND c.opinion_type='의견미분리')
  UNION ALL SELECT 'statute_no_text_asof', law, count(*) FROM statute_gaps GROUP BY law;
"""
_SOURCE = "body TEXT NOT NULL, source TEXT NOT NULL) STRICT;"
DDL_C = DDL.replace(_SOURCE, "body TEXT NOT NULL, source TEXT NOT NULL, shelf INTEGER NOT NULL CHECK(shelf IN (1,2))) STRICT;") + """
CREATE VIRTUAL TABLE statutes_fts USING fts5(title, body, content='', tokenize='unicode61');
"""


class BuildError(ValueError):
    """인자나 입력이 맞지 않는다."""


def in_force(start: str, stop: str | None, day: str) -> bool:
    return start <= day and (stop is None or day < stop)


def day_before(day: str) -> str:
    return (datetime.date.fromisoformat(day) - datetime.timedelta(days=1)).isoformat()


# ---------- 벡터 열쇠 ----------


def passage(header: str, text: str, max_chars: int = EMBED["max_chars"]) -> str:
    """부호화할 글. v0.3a 의 '머리글 + 본문, 앞 1,800자' 를 NFC 로 고른 것."""
    return unicodedata.normalize("NFC", header + "\n" + text)[:max_chars]


def embed_key(text: str, spec: dict = EMBED) -> str:
    """sha256(모델 | 커밋 | pooling | 머리말 | 최대 글자 | 고른 글). 하나라도 다르면 다른 열쇠다."""
    norm = unicodedata.normalize("NFC", text)[:spec["max_chars"]]
    return hashlib.sha256("|".join([*(str(spec[k]) for k in EMBED_FIELDS), norm]).encode()).hexdigest()


# ---------- 줄바꿈이 사라진 헌재 글 ----------

_K = ix.CC_KINDS
_END = r"(?<=[.다)\]】」』요음함례부])"
_NAMES = r"재판관\s?[가-힣○\s,·ㆍ]{2,200}?의\s?"
# 문장이 끝난 자리에 붙은 의견 제목: '…않는다.재판관 목영준의 반대의견해양…' · '7. 이 사건 등록조항에 대한 재판관 …의 반대의견우리는…'
FLAT_HEAD_RE = re.compile(
    _END + r"\s*(?:\d{1,2}\s?\.\s*(?P<about>[^.\[\]]{0,160}?(?:에 대한|에 관한)\s)??|[가-힣]\s?\.\s*)?[\[［(（〔【]?\s*"
    r"(?P<label>(?:" + _K + r"의견(?:\s?\d)?에\s*대한\s*)?" + _NAMES + r"[^.\[\]]{0,120}?" + _K + r"?의견)"
    r"(?!을|를|과\s|에\s|에서|으로|도\s|\s?참조|들|이\s?(?:있|없|다|며)|은\s(?!다음)|의\s)")
FLAT_NOT_HEAD = re.compile(r"전원|일치|관여|\d\s*인의|나머지")
FLAT_WHY_RE = re.compile(r"[【\[]\s*이\s*유\s*[】\]]|이\s{2,}유")
# '이 결정은 … 반대의견이 있는 외에는 … 일치된 의견에 의한 것이다.' 뒤에는 다른 의견이 온다
CLOSING_RE = re.compile(r"의견이\s*(?:있는|있어|있으므로)[^.]{0,120}?(?:일치|따른|의한|의하여)[^.]{0,60}다\s?\.")
# 그 의견이 스스로 다수의견에 반대한다고 적은 글. 제목을 놓쳤어도 이런 토막은 법정의견일 수 없다
SELF_DISSENT_RE = re.compile(r"(?:나는|우리는|본인은|이상의 이유로|이상과 같은 이유로)[^.]{0,80}(?:다수의견|법정의견)(?:에|에 대하여|과|과는)\s[^.]{0,20}(?:반대|견해를 달리|의견을 달리|찬성할 수 없|동의할 수 없)")
REPORT_HEAD_RE = re.compile(r"\s*헌재\s*\d{4}\.\s*\d{1,2}\.\s*\d{1,2}\.\s*")  # 판시사항 앞에 붙은 '헌재 2002. 4. 25. 2002헌사129'
TAIL_MIN = 200  # 맺음말 뒤가 이보다 짧으면 서명뿐이다


def cc_named(label: str, disposition: str | None) -> str:
    """제목의 의견을 아카이브의 여섯 이름으로. 이름만 다섯 명 이상 적은 '…의 의견' 은 법정 다수다."""
    if not re.search(_K + "의견", label):
        return "다수의견" if label.count("재판관") >= 5 else "별개의견"
    return ar.cc_opinion(ix.cc_opinion_of(label), label, disposition)


def tail_after_closing(body: str, a: int, b: int) -> int | None:
    """의견이 갈렸다고 적은 맺음말 뒤에 글이 남아 있으면 그 시작."""
    last = None
    for m in CLOSING_RE.finditer(body, a, b):
        last = m
    return last.end() if last and b - last.end() >= TAIL_MIN else None


def not_law(chunk: ix.Chunk, body: str) -> ix.Chunk:
    """법정의견이라고 짐작한 이유 토막이 스스로 반대의견이라고 적으면 의견미분리로 내린다."""
    return chunk._replace(opinion=UNSPLIT) if chunk.kind == "이유" and chunk.opinion in MAIN and SELF_DISSENT_RE.search(body, chunk.start, chunk.stop) else chunk


def flat_heads(body: str, a: int, b: int) -> list[tuple[int, str]]:
    return [(m.start("label"), m["label"]) for m in FLAT_HEAD_RE.finditer(body, a, b) if not FLAT_NOT_HEAD.search(m["label"])]


def flat_opinions(body: str, a: int, b: int, disposition: str | None) -> list[tuple[str, str, int, int]]:
    """[(의견, 머리글 이름, 시작, 끝)]. 구간은 [a, b) 를 빈틈없이 덮는다."""
    cuts = [(a, "법정의견", "법정의견")] + [(i, cc_named(label, disposition), ix.cc_opinion_label(label)) for i, label in flat_heads(body, a, b) if i > a]
    if len(cuts) == 1 and (t := tail_after_closing(body, a, b)) is not None:
        cuts.append((t, UNSPLIT, UNSPLIT))
    return [(op, name, i, j) for (i, op, name), j in zip(cuts, [*(c[0] for c in cuts[1:]), b]) if body[i:j].strip()]


_GLUE = r"(?<=[가-힣).”’\"'】」』\]])"


def flat_items(text: str) -> list[tuple[int, int, int]]:
    """[(항목 번호, 시작, 끝)]. '1. …(소극)2. …' · '가. …나. …' · '[1] …[2] …'. 번호가 차례로 이어질 때만 나눈다.

    의견 제목 뒤에서 번호가 처음부터 다시 시작하면 그 뒤의 번호는 그 의견의 것이므로 항목으로 보지 않는다.
    """
    m = re.match(r"\s*(?:\[(?P<b>1)\]|(?P<n>1)\s?\.|(?P<k>가)\s?\.)\s*", text)
    if not m:
        return [(0, 0, len(text))] if text.strip() else []
    if m["b"]:
        pat = lambda n: re.compile(rf"\[{n}\]\s*")  # noqa: E731
    elif m["n"]:
        pat = lambda n: re.compile(rf"{_GLUE}{n}\s?\.\s?(?=[^\d\s])")  # noqa: E731
    else:
        pat = lambda n: re.compile(rf"(?<![하거이으]){_GLUE}{ar.KO[n - 1]}\s?\.\s?(?=\D)")  # noqa: E731
    cuts, heads = [(1, m.end())], [i for i, _ in flat_heads(text, 0, len(text))]
    ends = []
    while cuts[-1][0] < (len(ar.KO) if m["k"] else 40):
        n, at = cuts[-1]
        x = pat(n + 1).search(text, at)
        if not x:
            break
        h = next((h for h in heads if at <= h < x.start()), None)
        if h is not None and pat(1).search(text, h, x.start()):
            break
        ends.append(x.start())
        cuts.append((n + 1, x.end()))
    return [(n, i, j) for (n, i), j in zip(cuts, [*ends, len(text)]) if text[i:j].strip()]


_ART = re.compile(r"제\s?(\d{1,4})\s?조(?:\s?의\s?(\d{1,2})(?!\d|항|호))?")
_NOTE_TAIL = re.compile(r"\((?:[^()]|\([^()]*\))*\)\s*$")


def flat_refs(text: str | None, names: ar.LawNames) -> list[tuple[str, str, str | None, str]]:
    """줄바꿈 없는 참조조문 → [(법, 조, 구법 시점, 원래 글)]. 조문의 글까지 이어 붙어 있어, 아는 법 이름 바로 뒤이거나 앞 조문에 쉼표로 이어진 것만 받는다."""
    out, seen, law, old, end = [], set(), None, None, 0
    for m in _ART.finditer(text or ""):
        pre = text[end:m.start()]
        if law and end and re.fullmatch(r"(?:\s?제\s?\d+\s?항|\s?제\s?\d+\s?호|\s?[가-하]목|\s?(?:본문|단서|전문|후문|전단|후단|각\s?호))*\s*,\s*", pre):
            pass
        else:
            law = old = None
            note = _NOTE_TAIL.search(pre)
            head = (pre[:note.start()] if note else pre).rstrip()[-60:]
            for i in range(len(head)):
                got = names.by.get(ix.squash(head[i:])) if head[i] not in " \t" else None
                before = re.sub(r"구\s*$", "", head[:i]).rstrip()
                if got and (not before or not re.match(r"[가-힣]", before[-1]) or re.search(r"(?:\d[조항호]|목|본문|단서|생략|다)$", before)):
                    law = got
                    d = ar.OLD_RE.search(note[0]) if note else None
                    old = ar._iso(f"{d[1]}.{d[2]}.{d[3]}") if d else None
                    break
        end = m.end()
        if law:
            art = article_label(int(m[1]), int(m[2] or 0))
            if (law, art) not in seen:
                seen.add((law, art))
                out.append((law, art, old, text[max(0, m.start() - 60):m.end() + 40]))
    return out


def polarity_of(question: str) -> str | None:
    p = {m[1] for m in ar.POLAR.finditer(question)}
    return None if not p else "혼합" if len(p) > 1 else p.pop()


def changes_precedent(after: str) -> bool:
    """인용 바로 뒤의 글이 그 선례를 바꾼다는 말인가."""
    m = re.search(r"(?:변경|폐기)(?:한|하|함|되)", after)
    before = after[:m.start()] if m else ""
    return bool(m and re.search(r"견해|판시|의견|선례|결정|저촉|배치", before) and not re.search(r"(?:심판(?:의\s*)?대상|청구취지)[^.]{0,80}$|직권(?:으로)?\s*$", before))


def flat_changed(body: str, referenced: str | None, opinions: list, me: set[str]) -> list[str]:
    """이 결정이 변경한 헌재 사건번호. 줄바꿈이 없으면 문장이 길게 이어져 '심판대상을 직권 변경한다' 가 앞의 인용에 걸리므로, 인용 뒤 가까이에 선례를 바꾼다는 말이 있을 때만 받는다."""
    out = []
    for c, basis in ix.cc_changed_cases(body, referenced, opinions, me).items():
        after = [body[m.end():m.end() + 1500] for m in re.finditer(r"\s?".join(map(re.escape, c)), body)]
        if "표시" in basis or not after or any(changes_precedent(t) for t in after):  # 번호가 줄여 적혀 자리를 못 찾으면 앞 판정을 따른다
            out.append(c)
    return out


def flat_structure(rec: dict, names: ar.LawNames) -> dict:
    """줄바꿈이 사라진 헌재 결정의 의견·쟁점·조문·청크·인용. archive_db.structure 가 비워 둔 것을 색인에서만 채운다(원천은 고치지 않는다)."""
    body, me = rec["body"], set(case_list(rec["case_no"])) or {rec["case_no"]}
    sec = ix.sections(body)
    chunks: list[ix.Chunk] = []
    issues: list[dict] = []
    if "판시사항" in sec:
        a, b = sec["판시사항"]
        chunks.append(ix.Chunk("판시사항", "법정의견", "법정의견", 0, a, b))
        holds: dict[int, dict[str, list[str]]] = {}
        if "판결요지" in sec:
            for n, op, _, s, e in flat_summary(body, *sec["판결요지"], rec["disposition"]):
                holds.setdefault(n, {}).setdefault(op, []).append(body[s:e])
        if (m := REPORT_HEAD_RE.match(body, a, b)) and body.startswith(rec["case_no"], m.end()):
            a = m.end() + len(rec["case_no"])
        qs = [(n, *ix.trim(body, a + i, a + j)) for n, i, j in flat_items(body[a:b])]
        for n, s, e in qs:
            q = body[s:e]
            h = dict(holds.get(n) or (holds.get(0) if len(qs) == 1 else None) or {})
            main = "\n".join(h.pop("법정의견", []) + h.pop("다수의견", [])) or None
            issues.append({"item_no": n, "question": q, "holding": main, "polarity": polarity_of(q), "opinion_type": "법정의견"})
            issues += [{"item_no": n, "question": q, "holding": "\n".join(v), "polarity": None, "opinion_type": op} for op, v in sorted(h.items())]
    if "판결요지" in sec:
        chunks += [ix.Chunk("결정요지", op, label, n, i, j) for n, op, label, s, e in flat_summary(body, *sec["판결요지"], rec["disposition"]) for i, j in pack_long(body, s, e)]
    opinions: list[tuple[str, str, int, int]] = []
    if "이유" in sec:
        a, b = sec["이유"]
        full = max(body.find("【전문】"), 0)
        if a <= full + 10 and (w := FLAT_WHY_RE.search(body, a, b)):
            a = ix.trim(body, w.end(), b)[0]
        if a < b:
            opinions = flat_opinions(body, a, b, rec["disposition"])
        chunks += [ix.Chunk("이유", op, label, 0, i, j) for op, label, s, e in opinions for i, j in ix.pack(body, s, e)]
    refs = [(0, *r, "참조조문") for r in flat_refs(rec["referenced_articles"], names)]
    refs += [(0, *r, "심판대상조문") for r in flat_refs(rec["target_articles"], names) if (r[0], r[1]) not in {(x[1], x[2]) for x in refs}]
    edges = {(c, "cites") for c, *_ in ar.cases_in(rec["referenced_cases"] or "")}
    start = max(body.find("【전문】"), 0)
    edges |= {(c, "cites") for c, *_ in ar.cases_in(body[start:])}
    edges |= {(c, "modifies") for c in flat_changed(body, rec["referenced_cases"], opinions, me)}
    contexts = []
    for op, _, s0, e0 in opinions:
        if op in MAIN:
            contexts += proxies_in(body, s0, e0)
    chunks = [not_law(c, body) for c in chunks]
    return {"chunks": chunks, "issues": issues, "refs": refs, "edges": sorted(x for x in edges if x[0] not in me), "contexts": [c for c in contexts if c[0] not in me]}


def pack_long(body: str, a: int, b: int) -> list[tuple[int, int]]:
    """줄바꿈 없는 요지 한 항목이 청크보다 길면 문장에서 나눈다."""
    return [(a, b)] if b - a <= ix.CHUNK_MAX else ix.pack(body, a, b)


def flat_summary(body: str, a: int, b: int, disposition: str | None) -> list[tuple[int, str, str, int, int]]:
    """결정요지 → [(항목, 의견, 머리글 이름, 시작, 끝)]."""
    out = []
    for n, i, j in flat_items(body[a:b]):
        for op, label, s, e in flat_opinions(body, a + i, a + j, disposition):
            s, e = ix.trim(body, s, e)
            if s < e:
                out.append((n, op, label, s, e))
    return out


def proxies_in(body: str, a: int, b: int) -> list[tuple[str, int, int]]:
    """[(인용된 번호, 문장 시작, 끝)]: '…라고 할 것이다(헌재 … 참조)' 꼴. archive.structure 와 같은 규칙."""
    out = []
    for s, e, _ in ix.sentences(body, a, b):
        x = body[s:e]
        if "참조" in x and re.search(r"대법원|헌재|헌법재판소", x) and len(re.split(r"\((?:대법원|헌재|헌법재판소)", x)[0]) >= 30:
            out += [(c, s, e) for c in dict.fromkeys(k for k, *_ in ar.cases_in(x))]
    return out


# ---------- 선별 ----------


def keep(d: dict, curation: str) -> tuple[str, int] | None:
    """(색인에 싣는 까닭, 선반). None 이면 싣지 않는다. 출처의 성질(재판부·게재·요지·날짜)만 본다."""
    if d["court"] == CC:
        if d["panel"] == "지정재판부":
            return None
        if d["has_holdings"]:
            return "헌재 요지", 1
        if d["dismissed"] or re.search(r"헌(?:사|아)", d["case_no"]):
            return None
        plenary = d["panel"] == "전원재판부" or datetime.date.fromisoformat(d["day"]).weekday() == 3 or bool(re.search(r"헌[가나다라]", d["case_no"]))
        return ("헌재 전원", 1) if plenary else None
    if d["en_banc"]:
        return "전원합의체", 1
    if d["gazette"] and (d["has_holdings"] or d["has_issues"]):
        return "공보" if curation == "option_b" else "공보 게재", 1
    recent = d["day"] >= RECENT_FROM
    if curation == "option_b":
        return ("최근 요지", 1) if recent and d["has_holdings"] else None
    if d["has_holdings"] and d["has_issues"]:
        return ("최근 편집 요지", 1) if recent else ("편집 요지", 2)
    return None  # 판결요지만 있는 판결은 넣지 않는다


DISMISSED_RE = re.compile(r"주\s*문\s*[】\]]?.{0,200}?(?:청구|제청|신청)[^.]{0,30}?각하한다", re.S)


def late_numbers(db, cutoff: str) -> set[str]:
    """상한 뒤 날짜로도 실린 사건번호. 출처가 한 사건을 두 날짜로 적으면 앞 날짜의 글도 뒤 판결의 것일 수 있다."""
    return {c for c, day in db.execute("SELECT n.case_no, d.decision_date FROM decision_case_nos n JOIN decisions d USING(decision_id)") if not in_time(day, cutoff)}


def load_heads(db, cutoff: str) -> list[dict]:
    """상한 안의 판결 전부(본문 없이). 게재·피인용은 상한 안 판결이 적은 것에서 다시 센다."""
    nos = ar.numbers(db)
    votes: set[str] = set()
    for refs, day in db.execute("SELECT referenced_cases, decision_date FROM decisions WHERE referenced_cases IS NOT NULL"):
        if in_time(day, cutoff):
            for m in ix.REF_CASE_RE.finditer(refs):
                if ix.GAZETTE_RE.search(m["notes"] or ""):
                    votes.update(c for c, *_ in ar.cases_in(m[0][:m.start("notes") - m.start()]))
    twice = late_numbers(db, cutoff)
    out = []
    for did, court, no, day, panel, eb, disp, hold, iss, ver in db.execute(
            "SELECT decision_id, court, case_no, decision_date, panel, is_en_banc, disposition, holdings IS NOT NULL, issues IS NOT NULL, parser_version FROM decisions"
            " ORDER BY decision_date, case_no, court"):
        if not in_time(day, cutoff):
            continue
        cases = nos.get(did) or [no]
        if any(c in twice for c in cases):  # 선고일을 믿을 수 없는 판결은 시점 밖으로 본다
            continue
        flat = court == CC and ver.endswith("/hf_parquet")
        dismissed = disp == "각하"
        if court == CC and disp is None and not hold:
            text = db.execute("SELECT substr(body, instr(body, '【전문】'), 3000) FROM decisions WHERE decision_id=?", (did,)).fetchone()[0]
            dismissed = bool(DISMISSED_RE.search(text))
        out.append({"did": did, "court": court, "case_no": no, "day": day, "panel": panel, "en_banc": int(eb), "dismissed": dismissed, "has_holdings": bool(hold), "has_issues": bool(iss),
                    "official": not ver.endswith("/hf_parquet"), "flat": flat, "cases": cases, "gazette": court == SC and any(c in votes for c in cases)})
    return out


# ---------- 본문 보조 색인. 본 색인의 ID·어휘 통계·벡터를 공유하지 않는다 ----------

SHELF3_DDL = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT;
CREATE TABLE cases(id INTEGER PRIMARY KEY, case_no TEXT UNIQUE, day TEXT NOT NULL, in_gazette INTEGER,
  overruled_before_cutoff TEXT NOT NULL, source_key TEXT UNIQUE, case_name TEXT, body TEXT NOT NULL,
  body_sha256 TEXT NOT NULL, excluded TEXT NOT NULL) STRICT;
CREATE TABLE sentences(id INTEGER PRIMARY KEY, pid INTEGER NOT NULL, start INTEGER, stop INTEGER, opinion TEXT) STRICT;
CREATE VIRTUAL TABLE body_fts USING fts5(words, content='');
"""


def _shelf3_cases(src, cutoff):
    heads = load_heads(src, cutoff)
    main = {no for d in heads if keep(d, "option_c") for no in d["cases"]}
    by_id = {d["did"]: d for d in heads}
    cited, changed = set(), collections.defaultdict(set)
    for did, no, edge in src.execute("SELECT DISTINCT src_id,dst_case_no,edge_type FROM citation_edges"):
        d = by_id.get(did)
        if not d or no in d["cases"]:
            continue
        cited.add(no)
        if edge in ("overrules", "modifies"):
            changed[no].add((d["day"], d["case_no"]))
    # 먼저 편집 요지·공식 원문·최근 선고 순으로 택하고 병합 번호도 모두 차지한다.
    for d in sorted(heads, key=lambda d: (d["has_holdings"], d["official"], d["day"]), reverse=True):
        if d["court"] != SC or keep(d, "option_c"):
            continue
        nos = set(d["cases"]) | set(find_cases(d["case_no"]))
        if not nos or nos & main:
            continue
        rec = read_rec(src, d["did"])
        body = rec["body"]
        if not (d["has_issues"] or d["has_holdings"] or d["gazette"] or nos & cited or (d["day"] >= "2010-01-01" and len(body) >= 1200)):
            continue
        compact = re.sub(r"\s+", "", body)
        if ("심리불속행" in compact or "상고심절차에관한특례법제4조" in compact) and "기각" in compact and "파기" not in compact:
            continue
        main.update(nos)
        changes = sorted({pair for no in nos for pair in changed[no] if pair[0] > d["day"]})
        yield d, rec, [no for _, no in changes]


def build_shelf3(archive, cutoff, out_path):
    """별도 파일만 새로 만든다. 본 색인과 무관한 규칙 어간으로 문장마다 한 행을 싣는다."""
    src_path, out = check_path(archive), pathlib.Path(out_path).absolute()
    if not is_day(cutoff) or not src_path.is_file() or out.exists():
        raise BuildError("상한·아카이브를 확인하고 새 본문 색인 경로를 지정한다")
    wal = src_path.with_name(src_path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise BuildError("아카이브 수집이 끝나고 WAL 이 합쳐져야 한다")
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = ix.Tokenizer(use_kiwi=False)
    cases = count = 0
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, contextlib.closing(ro(src_path)) as src:
        path = pathlib.Path(tmp) / "body.db"
        with contextlib.closing(sqlite3.connect(path)) as db, db:
            db.executescript(SHELF3_DDL)
            db.execute("INSERT INTO meta VALUES('cutoff',?)", (cutoff,))
            names = ar.law_names(src)
            for d, rec, changes in _shelf3_cases(src, cutoff):
                body, no = rec["body"], d["case_no"]
                chunks = sc_structure(src, rec, d["did"], names)["chunks"]
                excluded = [(c.start, c.stop, c.opinion) for c in chunks if c.opinion not in MAIN]
                spans = [(a, b, c.opinion) for c in chunks if c.opinion in MAIN for a, b, _ in ix.sentences(body, c.start, c.stop)]
                if not spans:
                    continue
                cases += 1
                db.execute("INSERT INTO cases VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (cases, no, d["day"], d["gazette"], canon_json(changes), f"precedent:{no}", rec["case_name"], body,
                            hashlib.sha256(body.encode()).hexdigest(), canon_json(excluded)))
                for a, b, op in spans:
                    count += 1
                    db.execute("INSERT INTO sentences VALUES(?,?,?,?,?)", (count, cases, a, b, op))
                    db.execute("INSERT INTO body_fts(rowid,words) VALUES(?,?)", (count, " ".join(tok(body[a:b]))))
        assert_clean(path)
        os.link(path, out)  # 원자적 공개. 빌드 중 다른 파일이 생겼어도 덮지 않는다.
    return {"cutoff": cutoff, "precedents": cases, "sentences": count, "sha256": sha256_file(out)}


def curate(heads: list[dict], curation: str) -> tuple[list[dict], collections.Counter, list[str]]:
    """(실을 판결, 까닭별 건수, 번호가 겹쳐 뺀 판결). 같은 번호가 두 날짜로 있으면 요지 있는 것·공식 출처·늦은 날 순서로 하나만 싣는다."""
    best: dict[tuple, dict] = {}
    why, dropped = collections.Counter(), []
    for d in heads:
        if not (why_kept := keep(d, curation)):
            continue
        d["reason"], d["shelf"] = why_kept
        key = (d["court"], d["case_no"])
        rank = lambda x: (x["has_holdings"], x["official"], x["day"])  # noqa: E731
        if key in best:
            lose = min(best[key], d, key=rank)
            dropped.append(f"{lose['case_no']} {lose['day']}")
            d = max(best[key], d, key=rank)
        best[key] = d
    core = sorted(best.values(), key=lambda d: (d["shelf"], d["day"], d["case_no"], d["court"]))
    why.update(d["reason"] for d in core)
    return core, why, dropped


# ---------- 조문 열쇠: 전부개정과 옛 번호 ----------

_FULL_RE = re.compile(r"(\d{4})\.\s*(\d{1,2})\.\s*(\d{1,2})\.?[^()]{0,40}?(?:전부|전문)\s*개정되기\s*전")
_NOW_RE = re.compile(r"제\s?(\d{1,4})\s?조(?:\s?의\s?(\d{1,2}))?[^()]*\(현행\s*([^()]*?)\s*참조\)")
_NOW_ITEM = re.compile(r"\s*(?P<law>[가-힣ㆍ·\s]*?)\s*제\s?(?P<n>\d{1,4})\s?조(?:\s?의\s?(?P<b>\d{1,2}))?")


class Lineage:
    """판결문이 스스로 적은 전부개정 날짜와 '(현행 제○조 참조)' 로 옛 번호를 가른다. 상한 안 판결의 표기만 본다."""

    def __init__(self, rows, names: ar.LawNames, table=()):
        """rows: [(법, 조, 구법 시점, 원래 글, decision_id)]. table: article_lineage 의 (법, 조, 그 번호를 쓴 마지막 날, 새 법, 새 조)."""
        self.table: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
        for law, art, until, new_law, new_art in table:
            self.table.setdefault((law, art), []).append((until, new_law, new_art))
        seen: dict[tuple[str, str], set[int]] = collections.defaultdict(set)
        rows = list(rows)
        for law, _, _, raw, did in rows:
            for m in _FULL_RE.finditer(raw):
                if day := ar._iso(f"{m[1]}.{m[2]}.{m[3]}"):
                    seen[law, day].add(did)
        self.full: dict[str, str] = {}
        for (law, day), who in sorted(seen.items()):
            if len(who) >= FULL_REVISION_MIN:
                self.full[law] = max(day, self.full.get(law, ""))
        self.now: dict[tuple[str, str], list[tuple[str, str]]] = {}
        for law, art, old, raw, _ in rows:
            if not self.is_old(law, old, "9999-12-31", raw):
                continue
            for m in _NOW_RE.finditer(raw):
                if article_label(int(m[1]), int(m[2] or 0)) != art:
                    continue
                cur = law
                for piece in m[3].split(","):
                    if x := _NOW_ITEM.match(piece):
                        cur = names(x["law"], cur) if x["law"].strip() else cur
                        to = (cur, article_label(int(x["n"]), int(x["b"] or 0)))
                        if to not in self.now.setdefault((law, art), []):
                            self.now[law, art].append(to)

    def is_old(self, law: str, old: str | None, day: str, raw: str = "") -> bool:
        """마지막 전부개정 전의 조문 번호인가."""
        last = self.full.get(law)
        if not last:
            return False
        if old:
            return old <= last
        if re.search(r"개정된\s*것", raw):
            return False
        return day < FULL_REVISION_EFFECTIVE.get((law, last), last)

    def keys(self, law: str, art: str, old: str | None, day: str, raw: str = "") -> list[tuple[str, bool]]:
        """[(조문 열쇠, 옛 번호에서 이은 것인가)]."""
        if moved := [(f"{w} {a}", True) for until, w, a in self.table.get((law, art), ()) if (old or day) <= until]:
            return [(f"구 {law} {art}", False), *moved]
        if not self.is_old(law, old, day, raw):
            return [(f"{law} {art}", False)]
        return [(f"구 {law} {art}", False)] + [(f"{w} {a}", True) for w, a in self.now.get((law, art), [])]


# ---------- 만들기 ----------


def map_score(en_banc: int, holding, cited_by: int, n_articles: int) -> float:
    """3·전합 + 1.5·판결요지 + 0.2·min(피인용, 10) + 2/그 항목의 조문 수."""
    return round(3 * en_banc + 1.5 * bool(holding) + 0.2 * min(cited_by, 10) + 2 / max(1, n_articles), 6)


def map_order(row: dict) -> tuple:
    """변경된 판결은 맨 뒤, 변경한 판결은 앞. 그 안에서 점수, 늦은 선고일, 쟁점 번호 순."""
    return (row["overruled"], not row["overruler"], -row["score"], -int(row["day"].replace("-", "")), row["issue_id"])


def opinion_weight(op: str) -> float:
    return WEIGHTS.get(op, 0.3)


def clean_law(law: str, names: ar.LawNames) -> str:
    """'헌법 전문 나. 헌법' 처럼 앞 항목의 꼬리가 붙은 법 이름에서 마지막 이름만 남긴다."""
    tail = re.split(r"(?:^|\s)[가-하]\.\s*", law)[-1]
    return names.by.get(ix.squash(tail), tail) if tail != law and tail.strip() else law


def sc_structure(db, rec: dict, did: int, names: ar.LawNames) -> dict:
    """줄바꿈이 있는 글(대법원 전부, 공식 수집 헌재): 아카이브의 정규화 표와 v0.3a 의 청크를 그대로 쓴다."""
    body, cc = rec["body"], rec["court"] == CC
    spans = db.execute("SELECT opinion_type, start, stop FROM decision_opinions WHERE decision_id=? ORDER BY ord", (did,)).fetchall()
    parts = ix.chunk_cc(body) if cc else ix.chunk(body, bool(rec["is_en_banc"]))
    tail = tail_after_closing(body, spans[0][1], spans[-1][2]) if len(spans) == 1 and (cc or rec["is_en_banc"]) else None
    chunks = []
    for c in parts:
        if c.kind == "이유":
            op = next((o for o, s, e in spans if s <= c.start < e), c.opinion)
            if tail is not None and c.stop > tail:
                op = UNSPLIT
            elif op in MAIN:
                op = c.opinion if c.opinion in MAIN else op
        else:
            op = ar.cc_opinion(c.opinion, body[c.start:c.stop].split("]", 1)[0], rec["disposition"]) if cc else c.opinion
        chunks.append(not_law(c._replace(opinion=op), body))
    issues, refs = [], []
    target = {(law, art) for _, law, art, *_ in ar.article_refs(rec["target_articles"], ar.LawNames(()))} if rec["target_articles"] else set()
    listed = {(law, art) for _, law, art, *_ in ar.article_refs(rec["referenced_articles"], ar.LawNames(()))} if target else set()
    for iid, n, q, h, pol, op in db.execute("SELECT issue_id, item_no, question, holding, polarity, opinion_type FROM issue_units WHERE decision_id=? ORDER BY issue_id", (did,)).fetchall():
        issues.append({"item_no": n, "question": q, "holding": h, "polarity": pol, "opinion_type": op})
        for key, art, old, raw in db.execute("SELECT statute_key, article, old_law_before, raw FROM issue_articles WHERE issue_id=? ORDER BY statute_key", (iid,)):
            law = clean_law(key[:-len(art) - 1], names)
            refs.append((len(issues) - 1, law, art, old, raw, "심판대상조문" if (law, art) in target and (law, art) not in listed else "참조조문"))
    edges = sorted({(c, t) for c, t in db.execute("SELECT dst_case_no, edge_type FROM citation_edges WHERE src_id=?", (did,))})
    contexts = [(c, s, e) for c, s, e, op in db.execute("SELECT dst_case_no, start, stop, opinion_type FROM citation_contexts WHERE src_id=? ORDER BY start, dst_case_no", (did,)) if op in MAIN]
    if tail is not None:
        contexts = [c for c in contexts if c[1] < tail]
    return {"chunks": chunks, "issues": issues, "refs": refs, "edges": edges, "contexts": contexts}


REC_COLS = ("court", "case_no", "case_name", "decision_date", "panel", "is_en_banc", "disposition", "issues", "holdings", "referenced_articles", "referenced_cases", "target_articles", "body", "source_url")


def read_rec(db, did: int) -> dict:
    return dict(zip(REC_COLS, db.execute(f"SELECT {', '.join(REC_COLS)} FROM decisions WHERE decision_id=?", (did,)).fetchone()))


def headers(rec: dict, parts: list, refs: list, flat: bool) -> list[str]:
    """v0.3a 와 글자까지 같은 머리글. 참조조문도 그때의 parse_articles 로 적는다(고친 조문 연결은 statute_precedent_map 에만 쓴다)."""
    if flat:
        by, every = {}, [(law, art) for _, law, art, *_ in refs]
    else:
        by = ix.parse_articles(rec["referenced_articles"])
        every = list(dict.fromkeys([*(a for v in by.values() for a in v), *(a for v in ix.parse_articles(rec["target_articles"]).values() for a in v)]))
    total = collections.Counter(c.kind for c in parts)
    nth: collections.Counter = collections.Counter()
    seat = ("헌법재판소", rec["panel"]) if rec["court"] == CC else ("전원합의체" if rec["is_en_banc"] else "일반",)
    out = []
    for c in parts:
        nth[c.kind] += 1
        refs_ = ix.short_articles(by.get(c.item) or every)
        out.append("[" + " · ".join(filter(None, (rec["case_no"], rec["decision_date"], *seat, c.label, f"{c.kind} {nth[c.kind]}/{total[c.kind]}", refs_))) + "]")
    return out


def put_statutes(db, src, notes_from: str, law_as_of: str, late: frozenset) -> dict:
    """그날 시행 중인 문언만. notes_from 부터의 결정 부기와 상한 뒤 번호(late)를 든 부기는 지운다. 없는 조문은 statute_gaps 에 남긴다."""
    chosen: dict[tuple, tuple] = {}
    seen: dict[tuple, list] = {}
    for law, art, sort, title, body, start, stop in src.execute(
            "SELECT s.name, v.article, v.sort, v.title, v.body, v.effective_from, v.effective_to FROM statute_versions v JOIN statutes s USING(statute_id) ORDER BY s.name, v.sort, v.article, v.effective_from"):
        seen.setdefault((law, art), []).append((start, stop))
        if in_force(start, stop, law_as_of):
            chosen[law, art] = (sort, title, body, start)
    notes = 0
    for i, ((law, art), (sort, title, body, start)) in enumerate(chosen.items(), 1):
        body, cut = strip_late_notes(body, notes_from, blocked=late)
        notes += len(cut)
        db.execute("INSERT INTO statutes VALUES(?,?,?,?,?,?,?,?)", (i, f"{law} {art}", law, art, sort, title, body, start))
    gaps = []
    for (law, art), v in seen.items():
        if (law, art) not in chosen:
            later = [s for s, _ in v if s > law_as_of]
            gaps.append((f"{law} {art}", law, art, "시행 전 문언뿐" if len(later) == len(v) else "구간을 모름", min(later, default=None)))
    db.executemany("INSERT INTO statute_gaps VALUES(?,?,?,?,?)", sorted(gaps))
    by_law = collections.Counter(g[1] for g in gaps)
    first = {}
    for g in gaps:
        first[g[1]] = min(filter(None, (first.get(g[1]), g[4])), default=None)
    whole = sorted(law for law in by_law if not any(k[0] == law for k in chosen))
    return {"articles": len(chosen), "laws": len({k[0] for k in chosen}), "missing_articles": len(gaps), "missing_laws": len(by_law), "laws_without_any_text": len(whole), "late_notes_removed": notes,
            "missing_by_law": {law: {"articles": n, "first_from": first[law]} for law, n in sorted(by_law.items(), key=lambda x: (-x[1], x[0]))}}


def tokenizer(db, *, use_kiwi: bool, workers: int, laws: set[str], last: int) -> ix.Tokenizer:
    """사용자 사전은 색인에 실린 조문 제목·판시사항과 그 판결들이 참조한 법 이름으로만 만든다. 판시사항은 last 번 판결(본선반의 끝)까지만 본다: 둘째 선반이 본선반의 낱말 나누기를 바꾸지 않게."""
    if not use_kiwi:
        return ix.Tokenizer(use_kiwi=False)
    tmp = sqlite3.connect(":memory:")
    tmp.executescript("CREATE TABLE statutes(id INTEGER PRIMARY KEY, law TEXT, title TEXT); CREATE TABLE precedents(id INTEGER PRIMARY KEY, holdings TEXT);")
    tmp.executemany("INSERT INTO statutes(law, title) VALUES(?,?)", db.execute("SELECT law, title FROM statutes ORDER BY id"))
    tmp.executemany("INSERT INTO statutes(law) VALUES(?)", ((x,) for x in sorted(laws)))
    tmp.executemany("INSERT INTO precedents(holdings) VALUES(?)", db.execute("SELECT question FROM issue_units WHERE opinion_type IN ('법정의견','다수의견') AND prec_id<=? ORDER BY id", (last,)))
    words = ix.user_words(tmp)
    tmp.close()
    return ix.Tokenizer(words=words, workers=workers)


def build(archive, out, *, cutoff: str, law_as_of: str, curation: str = "option_c", use_kiwi: bool = True, workers: int = 4, embed: dict = EMBED,
          log=lambda s: print(s, file=sys.stderr, flush=True)) -> dict:
    archive, out = pathlib.Path(archive), pathlib.Path(out).resolve()
    if not is_day(cutoff) or not is_day(law_as_of):
        raise BuildError("--cutoff 와 --law-as-of 는 YYYY-MM-DD 여야 한다")
    if curation not in PROFILES:
        raise BuildError(f"모르는 선별 기준: {curation}")
    if not archive.is_file():
        raise BuildError(f"아카이브가 없다: {archive.name}")
    if out == archive.resolve():
        raise BuildError("아카이브에 덮어쓰지 않는다")
    wal = archive.with_name(archive.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise BuildError("아카이브에 아직 합쳐지지 않은 WAL 이 있다. 수집을 끝내고 다시 만든다")
    shelved = curation == "option_c"
    notes_from = cutoff if shelved else day_before(cutoff)  # 앞 판은 상한 전날을 넘겼다. 견주는 쪽은 그대로 둔다
    clock = time.perf_counter
    t0, took = clock(), {}
    archive_sha = sha256_file(archive)
    src = ro(archive)
    if "decisions" not in ar.tables(src) or "raw_documents" not in ar.tables(src):
        src.close()
        raise BuildError(f"정본 아카이브가 아니다: {archive.name}")
    src.execute("PRAGMA cache_size=-262144")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".building")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp.as_uri(), uri=True)
    try:
        db.executescript("PRAGMA page_size=4096; PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-262144;" + (DDL_C if shelved else DDL))
        twice = frozenset(late_numbers(src, cutoff))
        statutes = put_statutes(db, src, notes_from, law_as_of, twice)
        heads = load_heads(src, cutoff)
        core, why, dropped = curate(heads, curation)
        took["select"] = clock() - t0
        log(f"[색인] 상한 안 {len(heads):,}건 가운데 {len(core):,}건을 싣는다 {dict(why)}")

        t = clock()
        pid_of = {d["did"]: i for i, d in enumerate(core, 1)}
        case_ids: dict[str, int] = {}
        for i, d in enumerate(core, 1):
            for c in d["cases"]:
                case_ids.setdefault(c, i)
        names = ar.law_names(src)
        rows = src.execute("SELECT ia.statute_key, ia.article, ia.old_law_before, ia.raw, i.decision_id, d.decision_date FROM issue_articles ia JOIN issue_units i USING(issue_id)"
                           " JOIN decisions d USING(decision_id) ORDER BY i.decision_id, ia.issue_id, ia.statute_key")
        lineage = Lineage(((k[:-len(a) - 1], a, old, raw, did) for k, a, old, raw, did, day in rows if in_time(day, cutoff)), names,
                          src.execute("SELECT o.name, l.article, l.valid_until, n.name, l.new_article FROM article_lineage l JOIN statutes o ON o.statute_id=l.statute_id JOIN statutes n ON n.statute_id=l.new_statute_id"
                                      " WHERE l.verified=1 AND l.valid_until<=? ORDER BY 1, 2, 3, 4, 5", (law_as_of,)))  # 아직 시행되지 않은 이동은 옮기지 않는다

        # 피인용: 상한 안 판결 전부(색인에 싣지 않은 것도)가 인용한 횟수
        by_did = {d["did"]: d for d in heads}
        citing: dict[str, set[int]] = collections.defaultdict(set)
        for did, c in src.execute("SELECT DISTINCT src_id, dst_case_no FROM citation_edges"):
            if did in by_did:
                citing[c].add(did)
        chunk_rows, issue_rows, map_rows, cite_rows, proxy_rows = [], [], [], [], []
        precs, changed, laws, n_flat = [], collections.defaultdict(set), set(), collections.Counter()
        issue_len = last_main = last_chunk = 0
        for pid, d in enumerate(core, 1):
            rec = read_rec(src, d["did"])
            st = flat_structure(rec, names) if d["flat"] else sc_structure(src, rec, d["did"], names)
            n_flat["flat" if d["flat"] else "lines"] += 1
            body, main = rec["body"], d["shelf"] == 1
            if not main:
                st = {**st, "chunks": [c for c in st["chunks"] if KIND[c.kind] != "reasoning"], "contexts": []}
            for (c, head) in zip(st["chunks"], headers(rec, st["chunks"], st["refs"], d["flat"])):
                chunk_rows.append((len(chunk_rows) + 1, pid, KIND[c.kind], c.opinion, int(c.opinion in MAIN), opinion_weight(c.opinion), int(re.search(r" (\d+)/\d+", head)[1]), c.start, c.stop, head,
                                   embed_key(passage(head, body[c.start:c.stop], embed["max_chars"]), embed)))
            if main:
                last_main, last_chunk = pid, len(chunk_rows)
            first = issue_len + 1
            for u in st["issues"]:
                issue_len += 1
                issue_rows.append((issue_len, pid, u["item_no"], u["question"], u["holding"], u["polarity"], u["opinion_type"]))
            # 조문 지도: 법정의견 항목만. 번호 없는 참조조문은 모든 항목에 걸린다(대법원·공식 헌재는 아카이브가 이미 항목에 달아 두었다)
            per: dict[int, list] = collections.defaultdict(list)
            for n, law, art, old, raw, via in st["refs"]:
                laws.add(law)
                if d["flat"]:
                    for k, u in enumerate(st["issues"]):
                        if u["opinion_type"] in MAIN:
                            per[k].append((law, art, old, raw, via))
                else:
                    per[n].append((law, art, old, raw, via))
            for k, arts in sorted(per.items()) if main else ():
                u = st["issues"][k]
                if u["opinion_type"] not in MAIN:
                    continue
                got: dict[str, str] = {}
                for law, art, old, raw, via in arts:
                    for key, lifted in lineage.keys(law, art, old, d["day"], raw):
                        if key not in got or got[key] == "옛번호":
                            got[key] = "옛번호" if lifted else via
                for key, via in got.items():
                    map_rows.append({"key": key, "issue_id": first + k, "prec_id": pid, "via": via, "holding": u["holding"], "n": len(arts), "day": d["day"], "en_banc": d["en_banc"]})
            for c, edge in st["edges"]:
                cite_rows.append((pid, c, case_ids.get(c), edge))
                citing[c].add(d["did"])
                if edge in ("overrules", "modifies"):
                    changed[c].add(pid)
            proxy_rows += [(c, pid, s, e) for c, s, e in st["contexts"] if c not in case_ids and c not in twice and is_top_court(c)]
            d["cited_by"] = 0
            precs.append((pid, d["case_no"], d["court"], rec["case_name"], d["day"], d["en_banc"], body, rec["source_url"]))
            if pid % 10000 == 0:
                log(f"[색인] 구조 {pid:,}/{len(core):,}")
        overruled: dict[int, list[int]] = collections.defaultdict(list)
        for c, who in changed.items():
            if (dst := case_ids.get(c)) is not None:
                for s in who:
                    if (core[s - 1]["day"], s) > (core[dst - 1]["day"], dst) and s != dst and s not in overruled[dst]:
                        overruled[dst].append(s)
        for pid, no, court, name, day, eb, body, url in precs:
            d = core[pid - 1]
            d["cited_by"] = len(set().union(*(citing.get(c, ()) for c in d["cases"])) - {d["did"]})
            by = ", ".join(core[s - 1]["case_no"] for s in sorted(overruled.get(pid, ()), key=lambda s: (core[s - 1]["day"], s))) or None
            db.execute(f"INSERT INTO precedents VALUES(?,?,?,?,?,?,?,?,?,?,?{',?' if shelved else ''})",
                       (pid, no, court, name, day, eb, 3 if eb or d["panel"] == "전원재판부" else 2 if d["gazette"] else 1, d["cited_by"], by, body, url, *([d["shelf"]] if shelved else [])))
        precs.clear()
        db.executemany("INSERT INTO case_nos VALUES(?,?)", sorted(case_ids.items()))
        db.executemany("INSERT INTO issue_units VALUES(?,?,?,?,?,?,?)", issue_rows)
        db.executemany("INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?,?,?,?)", chunk_rows)
        db.executemany("INSERT INTO cites VALUES(?,?,?,?)", sorted(cite_rows))
        proxy_rows.sort(key=lambda r: (r[0], r[1], r[2]))
        db.executemany("INSERT INTO proxy_holdings VALUES(?,?,?,?,?)", [(i, *r) for i, r in enumerate(proxy_rows, 1)])
        by_key: dict[str, list[dict]] = collections.defaultdict(list)
        for r in map_rows:
            r |= {"score": map_score(r["en_banc"], r["holding"], core[r["prec_id"] - 1]["cited_by"], r["n"]), "overruled": r["prec_id"] in overruled}
            by_key[r["key"]].append(r)
        for key in sorted(by_key):
            # 변경한 판결을 앞세우는 것은 이 조문에 걸린 판례를 바꾼 때뿐이다. 다른 조문의 법리를 바꾼 판결까지 올리지 않는다
            here = {s for r in by_key[key] for s in overruled.get(r["prec_id"], ())}
            for r in by_key[key]:
                r["overruler"] = r["prec_id"] in here
            db.executemany("INSERT INTO statute_precedent_map VALUES(?,?,?,?,?,?)",
                           [(key, i, r["issue_id"], r["prec_id"], r["score"], r["via"]) for i, r in enumerate(sorted(by_key[key], key=map_order), 1)])
        took["structure"] = clock() - t

        t = clock()
        absent = put_absent(db, src, heads, pid_of, case_ids, citing, cutoff, lineage)
        rules = put_rules(db, src, cutoff, notes_from)
        with_text = {r[0] for r in db.execute("SELECT DISTINCT law FROM statutes")}
        ok_laws = laws | with_text
        n_law = collections.Counter(r["key"].rsplit(" ", 1)[0] for r in map_rows)
        alias = law_alias_table(ok_laws, with_text, n_law, names.by)
        db.executemany("INSERT INTO law_aliases VALUES(?,?)", sorted(alias.items()))
        db.commit()
        took["absent_rules"] = clock() - t

        t = clock()
        tok = tokenizer(db, use_kiwi=use_kiwi, workers=workers, laws=ok_laws, last=last_main)
        took["dictionary"] = clock() - t
        t = clock()
        chars = fill_fts(db, archive, [d["did"] for d in core], tok, chunk_rows, issue_rows, proxy_rows, log, workers)
        if shelved:
            fill_statutes(db, tok, workers)
        took["tokenize_and_index"] = clock() - t

        t = clock()
        kinds = collections.Counter((r[2], r[3]) for r in chunk_rows)
        profile = {"name": curation, "rules": PROFILES[curation], "recent_from": RECENT_FROM, "selected": dict(sorted(why.items())), "same_number_dropped": sorted(dropped)}
        meta = {"cutoff": cutoff, "law_as_of": law_as_of, "archive_sha256": archive_sha, "curation_profile": canon_json(profile), "builder_version": VERSIONS[curation],
                "tokenizer_version": tok.name, "kiwi": str(int(use_kiwi)), "user_words": canon_json(tok.words), "embed_spec": canon_json({k: embed[k] for k in EMBED_FIELDS}),
                "chunker_version": ix.VERSION, "sqlite_version": sqlite3.sqlite_version, "opinion_weights": canon_json(WEIGHTS), "full_revisions": canon_json(lineage.full),
                "statute_warning": canon_json({k: statutes[k] for k in ("missing_articles", "missing_laws", "laws_without_any_text")})}
        if shelved:
            meta["shelf2_first_chunk"] = str(last_chunk + 1)
        db.executemany("INSERT INTO meta VALUES(?,?)", sorted(meta.items()))
        db.commit()
        check(db, cutoff, law_as_of)
        one = lambda q: db.execute(q).fetchone()[0]  # noqa: E731
        stats = {"precedents": dict(db.execute("SELECT court, count(*) FROM precedents GROUP BY 1")), "selected": dict(sorted(why.items())), "same_number_dropped": len(dropped), "in_time": len(heads),
                 "flat_cc": n_flat["flat"], "shelves": {str(n): sum(d["shelf"] == n for d in core) for n in (1, 2)}, "shelf_chunks": {"1": last_chunk, "2": len(chunk_rows) - last_chunk}, "en_banc": one("SELECT sum(en_banc) FROM precedents"), "overruled": len(overruled), "issue_units": len(issue_rows),
                 "issue_polarity": dict(db.execute("SELECT coalesce(polarity,'없음'), count(*) FROM issue_units GROUP BY 1")),
                 "issue_main": one("SELECT count(*) FROM issue_units WHERE opinion_type IN ('법정의견','다수의견')"), "chunks": len(chunk_rows),
                 "chunks_by_kind": dict(db.execute("SELECT kind, count(*) FROM chunks GROUP BY 1")), "chunks_by_opinion": dict(db.execute("SELECT opinion_type, count(*) FROM chunks GROUP BY 1")),
                 "chunks_kind_opinion": {f"{k}/{o}": n for (k, o), n in sorted(kinds.items())}, "distinct_embed_keys": one("SELECT count(DISTINCT embed_key) FROM chunks"),
                 "statute_precedent_map": one("SELECT count(*) FROM statute_precedent_map"), "map_keys": len(by_key), "map_via": dict(db.execute("SELECT via, count(*) FROM statute_precedent_map GROUP BY 1")),
                 "full_revision_laws": len(lineage.full), "lineage_articles": len(lineage.now), "cites": dict(db.execute("SELECT edge_type, count(*) FROM cites GROUP BY 1")),
                 "proxy_holdings": len(proxy_rows), "proxy_cases": one("SELECT count(DISTINCT dst_case) FROM proxy_holdings"), "known_absent": absent, "formal_rules": rules,
                 "statutes": statutes, "decided_on_max": one("SELECT max(decided_on) FROM precedents"), "decided_on_or_after_cutoff": db.execute("SELECT count(*) FROM precedents WHERE decided_on>=?", (cutoff,)).fetchone()[0],
                 "statutes_after_law_as_of": db.execute("SELECT count(*) FROM statutes WHERE effective_from>?", (law_as_of,)).fetchone()[0],
                 "coverage_audit": dict(db.execute("SELECT kind, count(*) FROM coverage_audit GROUP BY 1"))}
        db.execute("VACUUM")
        db.close()
        assert_clean(tmp)
        src.close()
        if sha256_file(archive) != archive_sha:
            raise BuildError("만드는 동안 아카이브가 바뀌었다. 수집을 끝내고 다시 만든다")
        os.replace(tmp, out)
        took["finish"] = clock() - t
    except BaseException:
        db.close()
        src.close()
        tmp.unlink(missing_ok=True)
        raise
    warnings = []
    if statutes["missing_articles"]:
        top = ", ".join(f"{k} {v['articles']}조({v['first_from']}~)" for k, v in list(statutes["missing_by_law"].items())[:6])
        warnings.append(f"{law_as_of} 에 시행 중인 문언을 모르는 조문 {statutes['missing_articles']:,}개({statutes['missing_laws']}개 법)를 싣지 않았다. 글이 하나도 없는 법 {statutes['laws_without_any_text']}개. 예: {top}")
    if stats["precedents"].get(CC, 0) and n_flat["flat"]:
        warnings.append(f"헌재 결정 {n_flat['flat']:,}건은 줄바꿈이 없는 글이라 의견 경계를 문장 끝의 제목으로 짐작했다")
    for w in warnings:
        log("[경고] " + w)
    return {"out": out.name, "sha256": sha256_file(out), "bytes": out.stat().st_size, "cutoff": cutoff, "law_as_of": law_as_of, "archive_sha256": archive_sha, "tokenizer": tok.name, **stats,
            "warnings": warnings, "chars_tokenized": chars, "seconds": {k: round(v, 1) for k, v in took.items()}, "seconds_total": round(clock() - t0, 1)}


def is_top_court(case_no: str) -> bool:
    return bool(ar.SC_CASE_RE.fullmatch(case_no) or ar.CC_CASE_RE.fullmatch(case_no))


def law_alias_table(ok_laws, with_text, n_law, known: dict) -> dict[str, str]:
    """붙여 쓴 이름 → 법 이름. 붙여 쓰면 같아지는 이름이 여럿이면 조문이 실린 것, 지도에 많이 걸린 것, 이름순으로 고른다(집합의 순서는 실행마다 달라 기대지 않는다)."""
    worst_first = sorted(ok_laws, key=lambda x: (x not in with_text, -n_law.get(x, 0), x), reverse=True)
    alias = {k: n for k, n in known.items() if n in ok_laws} | {ix.squash(a): b for a, b in LAW_ALIASES.items() if b in ok_laws} | {ix.squash(x): x for x in worst_first}
    alias.pop("", None)
    return alias


def _has_table(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def put_absent(db, src, heads, pid_of, case_ids, citing, cutoff: str, lineage: Lineage) -> dict:
    """있다는 것은 알지만 색인에 없는 판결: 목록(catalog)·아카이브 본문·인용된 번호. 상한 뒤에 선고된 것은 번호도 남기지 않는다."""
    rows: dict[str, list] = {}
    late = late_numbers(src, cutoff)
    nf = {c for (c,) in src.execute("SELECT case_no FROM fetch_queue WHERE status='not_found_empty' AND case_no IS NOT NULL")} if _has_table(src, "fetch_queue") else set()
    held: set[str] = set()
    for d in heads:
        if d["did"] not in pid_of:
            held.update(d["cases"])
    listing = src.execute("SELECT c.case_no, c.court, c.decision_date, c.case_name, c.source_seq FROM catalog c ORDER BY c.decision_date, c.case_no, c.source_seq") if _has_table(src, "catalog") else ()
    for no, court, day, name, seq in listing:
        if not in_time(day, cutoff):
            late.update(case_list(no) or [no])
            continue
        for c in case_list(no) or [no]:
            if c not in case_ids and c not in late:
                rows.setdefault(c, [court, day, name, seq])
    names = {d["did"]: d for d in heads}
    for d in heads:
        if d["did"] not in pid_of:
            for c in d["cases"]:
                if c not in case_ids:
                    rows.setdefault(c, [d["court"], d["day"], None, None])
    for c in sorted(citing):
        if c not in case_ids and c not in rows and c not in late and is_top_court(c) and not (re.match(r"20\d\d", c) and c[:4] >= cutoff[:4]):
            rows[c] = [CC if "헌" in c else SC, None, None, None]
    db.executemany("INSERT INTO known_absent VALUES(?,?,?,?,?,?,?,?)", [(c, *rows[c], len(citing.get(c, ())), int(c in nf), int(c in held)) for c in sorted(rows)])
    arts = set()
    for did, key, art, old, raw in src.execute("SELECT i.decision_id, ia.statute_key, ia.article, ia.old_law_before, ia.raw FROM issue_articles ia JOIN issue_units i USING(issue_id)"):
        d = names.get(did)
        if d and did not in pid_of and d["cases"][0] in rows:
            arts.update((k, d["cases"][0]) for k, _ in lineage.keys(key[:-len(art) - 1], art, old, d["day"], raw))
    db.executemany("INSERT INTO absent_articles VALUES(?,?)", sorted(arts))
    one = lambda q: db.execute(q).fetchone()[0]  # noqa: E731
    return {"rows": len(rows), "with_source_seq": one("SELECT count(*) FROM known_absent WHERE source_seq IS NOT NULL"), "in_archive": one("SELECT sum(in_archive) FROM known_absent"),
            "cited_only": one("SELECT count(*) FROM known_absent WHERE source_seq IS NULL AND in_archive=0"), "not_found": one("SELECT sum(not_found) FROM known_absent"),
            "by_court": dict(db.execute("SELECT court, count(*) FROM known_absent GROUP BY 1")), "missing_cited_2plus": one("SELECT count(*) FROM missing_cited_top")}


def put_rules(db, src, cutoff: str, notes_from: str) -> dict:
    """형식규칙. 상한 뒤 판결을 든 규칙은 싣지 않는다."""
    if not _has_table(src, "formal_rules"):
        return {}
    late = {c for no, day in src.execute("SELECT case_no, decision_date FROM decisions") if not in_time(day, cutoff) for c in case_list(no)}
    n = collections.Counter()
    for r in src.execute("SELECT rule_id, statute_key, question, readings_json, standing, quote_checked, text_reading, precedent_reading, case_no, quote, conditions, theorems FROM formal_rules ORDER BY rule_id"):
        if names_late_case("\n".join(str(x) for x in r if x), frozenset(late), notes_from):
            n["late_dropped"] += 1
            continue
        db.execute("INSERT INTO formal_rules VALUES(?,?,?,?,?,?)", r[:6])
        n["kept"] += 1
    return dict(n)


POOL_MIN = 20_000  # 청크가 이보다 적으면 프로세스를 나누지 않는다
_TOK: ix.Tokenizer | None = None


def _pool_init(use_kiwi: bool, words: dict) -> None:
    global _TOK
    _TOK = ix.Tokenizer(use_kiwi=use_kiwi, words=words, workers=1)


def _pool_run(texts: list[str]) -> list[str]:
    return [" ".join(x) for x in _TOK.many(texts)]


def batches(texts, chars: int = 200_000):
    buf, n = [], 0
    for x in texts:
        buf.append(x)
        n += len(x) + 20
        if n >= chars:
            yield buf
            buf, n = [], 0
    if buf:
        yield buf


@contextlib.contextmanager
def word_maker(tok: ix.Tokenizer, workers: int, total: int):
    """글들 → 띄어 쓴 낱말들. 글이 많으면 프로세스를 나눈다. 순서는 지켜지고, 글마다 따로 나누므로 결과는 일꾼 수와 상관없다."""
    if workers <= 1 or total < POOL_MIN:
        yield lambda texts: (" ".join(x) for x in tok.many(texts))
        return
    pool = multiprocessing.get_context("spawn").Pool(workers, _pool_init, (tok.kiwi is not None, tok.words))
    room = threading.BoundedSemaphore(workers * 4)  # 읽는 쪽이 앞서 나가 본문을 메모리에 쌓지 않게 한다

    def run(texts):
        def feed():
            for b in batches(texts):
                room.acquire()
                yield b
        for got in pool.imap(_pool_run, feed()):
            room.release()
            yield from got
    try:
        yield run
        pool.close()
    finally:
        pool.terminate()
        pool.join()


def fill_fts(db, archive, dids: list[int], tok: ix.Tokenizer, chunk_rows, issue_rows, proxy_rows, log, workers: int = 1) -> int:
    """형태소로 나눈 낱말을 세 FTS 표에 넣는다. 본문은 판결마다 한 번만 읽는다."""
    chars = 0

    order = sorted(range(len(proxy_rows)), key=lambda i: proxy_rows[i][1])  # 본문을 판결마다 한 번만 읽으려고 묶는다

    def spans(rows):
        """rows: (판결, 시작, 끝). 일꾼에게 글을 대는 스레드에서 돌므로 아카이브를 읽기 전용으로 따로 연다(본문은 색인에 넣은 것과 같은 칸이다)."""
        con = ro(archive)
        last, body = None, ""
        try:
            for pid, a, b in rows:
                if pid != last:
                    last, body = pid, con.execute("SELECT body FROM decisions WHERE decision_id=?", (dids[pid - 1],)).fetchone()[0]
                yield body[a:b]
        finally:
            con.close()

    def counted(texts):
        nonlocal chars
        for x in texts:
            chars += len(x)
            yield x

    with word_maker(tok, workers, len(chunk_rows)) as words:
        # 한 흐름씩 끝낸다: 머리글을 다 나눈 뒤 본문을 나누며 넣는다
        heads = list(words(counted(r[9] for r in chunk_rows)))
        for i, (r, head, body) in enumerate(zip(chunk_rows, heads, words(counted(spans((r[1], r[7], r[8]) for r in chunk_rows)))), 1):
            db.execute("INSERT INTO chunks_fts(rowid, header, body) VALUES(?,?,?)", (r[0], head, body))
            if i % 50000 == 0:
                log(f"[색인] 낱말 {i:,}/{len(chunk_rows):,} 청크")
        qs = list(words(r[3] for r in issue_rows))
        for r, q, h in zip(issue_rows, qs, words(r[4] or "" for r in issue_rows)):
            db.execute("INSERT INTO issue_fts(rowid, question, holding) VALUES(?,?,?)", (r[0], q, h))
        for i, body in zip(order, words(spans((proxy_rows[i][1], proxy_rows[i][2], proxy_rows[i][3]) for i in order))):
            db.execute("INSERT INTO proxy_fts(rowid, body) VALUES(?,?)", (i + 1, body))
    for f in ("chunks_fts", "issue_fts", "proxy_fts"):
        db.execute(f"INSERT INTO {f}({f}) VALUES('optimize')")
    db.commit()
    return chars


def fill_statutes(db, tok: ix.Tokenizer, workers: int = 1) -> None:
    """조문 검색용 낱말. 제목 칸에는 법 이름도 넣는다('상법 이사'처럼 법을 함께 적은 질의)."""
    rows = db.execute("SELECT id, law || ' ' || coalesce(title, ''), body FROM statutes ORDER BY id").fetchall()
    with word_maker(tok, workers, len(rows)) as words:
        titles = list(words(r[1] for r in rows))
        for r, title, body in zip(rows, titles, words(r[2] for r in rows)):
            db.execute("INSERT INTO statutes_fts(rowid, title, body) VALUES(?,?,?)", (r[0], title, body))
    db.execute("INSERT INTO statutes_fts(statutes_fts) VALUES('optimize')")
    db.commit()


def check(db, cutoff: str, law_as_of: str) -> None:
    """다 만든 뒤 한 번 더 본다. 어긋나면 파일을 남기지 않는다."""
    n = lambda q, *a: db.execute(q, a).fetchone()[0]  # noqa: E731
    shelved = any(r[1] == "shelf" for r in db.execute("PRAGMA table_info(precedents)"))
    bad = {"상한 뒤 판결": n("SELECT count(*) FROM precedents WHERE decided_on>=?", cutoff), "상한 뒤 부재 목록": n("SELECT count(*) FROM known_absent WHERE decided_on>=?", cutoff),
           "시행 전 조문": n("SELECT count(*) FROM statutes WHERE effective_from>?", law_as_of),
           "본문을 벗어난 청크": n("SELECT count(*) FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE c.stop>length(p.body)"),
           "선고일 순서가 아닌 번호": n(f"SELECT count(*) FROM precedents a JOIN precedents b ON b.id=a.id+1 WHERE a.decided_on>b.decided_on{' AND a.shelf=b.shelf' if shelved else ''}"),
           "반대의견이 법으로 표시됨": n("SELECT count(*) FROM chunks WHERE is_law=1 AND opinion_type NOT IN ('법정의견','다수의견')"),
           "외래키": len(db.execute("PRAGMA foreign_key_check").fetchall())}
    if shelved:
        edge = int(dict(db.execute("SELECT key, value FROM meta"))["shelf2_first_chunk"])
        bad |= {"선반이 섞인 번호": n("SELECT count(*) FROM precedents a JOIN precedents b ON b.id=a.id+1 WHERE a.shelf>b.shelf"),
                "선반 경계를 넘은 청크": n("SELECT count(*) FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE (c.id>=?) <> (p.shelf=2)", edge),
                "둘째 선반의 이유 청크": n("SELECT count(*) FROM chunks c JOIN precedents p ON p.id=c.prec_id WHERE p.shelf=2 AND c.kind='reasoning'"),
                "조문 지도에 든 둘째 선반": n("SELECT count(*) FROM statute_precedent_map m JOIN precedents p ON p.id=m.prec_id WHERE p.shelf=2")}
    if any(bad.values()):
        raise RuntimeError(f"색인 검사 실패: { {k: v for k, v in bad.items() if v} }")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oyer_harness.indexer", description=__doc__.split("\n")[0])
    ap.add_argument("--archive", type=pathlib.Path, required=True)
    ap.add_argument("--exam", required=True, help="회차. 시점 상한과 법령 기준일을 여기서 읽는다")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--curation", choices=sorted(PROFILES), default="option_c", help="option_b 는 앞 판과 견줄 때만 쓴다")
    ap.add_argument("--no-kiwi", action="store_true", help="형태소 분석기 없이 규칙 어간만 쓴다(빠른 시험용)")
    ap.add_argument("--workers", type=int, default=6, help="낱말 나누기에 쓰는 프로세스 수(결과는 같다)")
    ap.add_argument("--report", type=pathlib.Path, help="결과 JSON 을 이 파일에도 쓴다")
    a = ap.parse_args(argv)
    try:
        exam = load_exam(a.exam)
        r = build(a.archive, a.out, cutoff=exam.cutoff, law_as_of=exam.law_as_of, curation=a.curation, use_kiwi=not a.no_kiwi, workers=a.workers)
    except (ValueError, sqlite3.DatabaseError) as e:
        print(e, file=sys.stderr)
        return 2
    text = json.dumps(r, ensure_ascii=False, indent=1)
    if a.report:
        a.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
