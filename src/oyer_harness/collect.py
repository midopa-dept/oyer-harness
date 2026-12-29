"""법령정보센터 증분 수집: 목록, 판결·결정 본문, 법령의 시점별 문언을 정본 아카이브(legal_archive.db)에 싣는다.

  python -m oyer_harness.collect --archive legal_archive.db --exam bar16 laws --set core urgent
  python -m oyer_harness.collect --archive legal_archive.db --exam bar16 catalog --court sc --year-from 2026
  python -m oyer_harness.collect --archive legal_archive.db --exam bar16 plan
  python -m oyer_harness.collect --archive legal_archive.db --exam bar16 fetch --court cc --select plenary --max-calls 1000

- 수집 상한은 회차의 cutoff 다. '선고일 < cutoff' 인 것만 목록에 적고 받는다. 목록과 본문의 날짜가 다르면 본문을 따르고, 상한 뒤의 글은 원문도 담지 않는다.
- 무엇을 어떤 순서로 받을지는 policy/collection.json 이 정한다. 출처의 성질(재판부·날짜·인용 수·법령 이름)만 보고 문항은 보지 않는다.
- 실행 하나가 fetch_runs 한 줄이다. 커밋할 때마다 그때까지의 호출 수를 적으므로 하루 예산(--day-budget)은 오늘 시작한 모든 실행을 합쳐 센다.
- 목록은 쪽마다, 본문은 건마다 한 트랜잭션이다(원문·정규화·상태가 함께 남거나 함께 남지 않는다). 어디서 끊겨도 같은 명령으로 이어 간다.
- 상세 조회의 404 가 몰리면(최근 20건 가운데 5건) 글이 없는 것이 아니라 서버가 막는 것으로 보고 멈춘다. 그 404 는 시도 횟수에서 뺀다.
- 인증값은 환경변수 LAW_GO_KR_OC 로만 받고 로그·예외·DB 에 남기지 않는다. 끝낼 때 이번에 쓴 글을 다시 훑어 확인한다.

종료 코드: 0 다 끝남 · 3 상한·신호·오류로 멈춤(같은 명령으로 이어 간다) · 1 인증 실패나 인증값이 남음 · 2 설정 오류
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import datetime
import hashlib
import html
import json
import pathlib
import re
import signal
import sqlite3
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET

from . import archive as ar
from .common import canon_law, in_time, sha256_file, textnorm
from .corpus import is_day
from .lawapi import AUTH_RE, LawApiAuthError, LawApiError, LawClient, NotFound404, _case_no, _iso, load_oc, plain
from .profile import load_exam

POLICY = pathlib.Path(__file__).resolve().parent / "policy" / "collection.json"
RATE = 0.5  # 초당 1.8번으로 부르다 600건쯤에서 404 가 몰린 일이 있다
MAX_TRIES = 3  # 한 건을 이만큼 읽지 못하면 포기한다(실행을 넘겨 합쳐 센다)
MAX_ERRORS = 5  # 잇따른 오류가 이만큼이면 멈춘다
BURST_WINDOW, BURST_404 = 20, 5
FRESH_DAYS = 30  # 구간이 끝나고 이만큼 지난 뒤에 받은 목록만 완결로 본다(늦게 올라오는 판결)
LIST_DAYS = 7  # 법령 목록을 다시 부르지 않는 날수
RULE_SAMPLE, RULE_MAX = 40, 0.5  # 앞 40건 가운데 지정재판부가 절반을 넘으면 고르는 규칙이 틀린 것으로 보고 멈춘다
DISPLAY = 100
SERVICE_ROOTS = ("법령", "Law", "LawService")
OPINION_MARK = re.compile(r"의 (?:반대|보충|별개|위헌|헌법불합치)의견")
SELECTS = ("queue", "plenary", "hf-opinions")
COURTS = {
    "sc": {"code": "law.go.kr/prec", "court": ar.SC, "target": {"target": "prec", "curt": ar.SC}, "days": "prncYd", "list": ("PrecSearch",), "item": ("PrecService",),
           "row": "prec", "keys": ("판례일련번호", "사건번호", "선고일자", "사건명"), "first": 1960, "params": {"curt": ar.SC, "display": DISPLAY}},
    "cc": {"code": "law.go.kr/detc", "court": ar.CC, "target": {"target": "detc"}, "days": "edYd", "list": ("DetcSearch",), "item": ("DetcService",),
           "row": "detc", "keys": ("헌재결정례일련번호", "사건번호", "종국일자", "사건명"), "first": 1988, "params": {"display": DISPLAY}}}


class Stop(Exception):
    """상한·신호·잇따른 오류로 멈춘다. 이어 갈 수 있다."""


class NotFoundEmpty(LawApiError):
    """200 으로 왔지만 '일치하는 … 없습니다' 뿐인 응답."""


# ---------- 작은 함수 ----------


def policy() -> dict:
    return json.loads(POLICY.read_text(encoding="utf-8"))


def code_sha() -> str:
    here = pathlib.Path(__file__).resolve().parent
    return hashlib.sha256("".join(sha256_file(here / n) for n in ("archive.py", "collect.py", "lawapi.py")).encode()).hexdigest()


def today() -> str:
    return datetime.date.today().isoformat()


def day_after(day: str, n: int = 1) -> str:
    return (datetime.date.fromisoformat(day) + datetime.timedelta(n)).isoformat()


def year_slices(year_from: int, last: str) -> list[tuple[str, str]]:
    """[(첫날, 끝날)] 최신 해부터 한 해씩. 끝은 last 를 넘지 않는다."""
    return [(f"{y}-01-01", min(f"{y}-12-31", last)) for y in range(int(last[:4]), year_from - 1, -1)]


def recent_from(cutoff: str) -> str:
    """'최근' 의 첫날: 정책에 적힌 날과 상한 한 해 앞 가운데 이른 쪽. 이른 회차에서도 최근 칸이 비지 않는다."""
    return min(policy()["sc_queue"]["recent_from"], f"{int(cutoff[:4]) - 1}-01-01")


def secrets_of(oc: str) -> list[bytes]:
    return sorted({v.encode() for v in (oc, urllib.parse.quote(oc, safe=""), urllib.parse.quote_plus(oc))}) if oc else []


def same_name(a: str, b: str) -> bool:
    """띄어쓰기와 가운뎃점 모양만 무시하고 같은 법령 이름인가."""
    return textnorm(canon_law(a)) == textnorm(canon_law(b))


def is_supreme_no(case_no: str) -> bool:
    return bool(ar.SC_CASE_RE.fullmatch(case_no))


def is_plenary(day: str, case_no: str, rule: dict) -> bool:
    """전원재판부로 볼 것: 목요일에 끝났거나 헌가·헌나·헌다·헌라 사건."""
    return ar.weekday(day) == rule["weekday"] or bool(set(rule["signs"]) & set(re.findall(r"헌[가-힣]", case_no)))


def collectable(day, cutoff: str) -> bool:
    """수집 상한: 달력에 있는 날이고 cutoff 앞이어야 한다."""
    return is_day(day) and in_time(day, cutoff)


def list_is_final(complete: int, seen_at: str | None, date_to: str) -> bool:
    """이 구간의 목록을 다시 부르지 않아도 되는가. 아직 끝나지 않은 구간의 목록은 받은 그날에만 믿는다."""
    return bool(complete and seen_at) and (seen_at[:10] == today() or seen_at[:10] >= day_after(date_to, FRESH_DAYS))


def law_specs(groups, exam, laws=None, as_of=None) -> list[tuple[dict, list[str]]]:
    """[(법, 시점들)]. 시점은 회차의 법령 기준일과, 정책이 그 묶음에 적은 날 가운데 기준일 앞의 것이다. 이름을 주면 그 법만."""
    p = policy()["statutes"]
    if bad := set(groups) - set(p["groups"]):
        raise ValueError(f"없는 묶음: {sorted(bad)} (있는 것: {', '.join(p['groups'])})")
    days = lambda g: as_of or sorted({d for d in p["as_of"].get(g, p["as_of"]["default"]) if d < exam.law_as_of} | {exam.law_as_of})  # noqa: E731
    every = {s["name"]: (s, days(g)) for g in reversed(list(p["groups"])) for s in p["groups"][g]}
    if laws:
        return [every.get(n, ({"name": n}, days("default"))) for n in dict.fromkeys(laws)]
    return [every[n] for n in dict.fromkeys(s["name"] for g in groups for s in p["groups"][g])]


# ---------- 클라이언트 ----------


class XmlClient(LawClient):
    """LawClient 의 간격·재시도·가림을 그대로 쓰고, 루트 이름을 고르고, 받은 바이트를 남기고, 호출 예산을 지킨다."""

    last_raw: bytes = b""  # 마지막으로 받은 응답. 인증값을 가린 뒤에 원문으로 담는다
    call_budget: int | None = None  # calls(재시도 포함)가 여기에 닿으면 더 부르지 않는다

    def _before_call(self) -> None:
        if self.call_budget is not None and self.calls >= self.call_budget:
            raise Stop("max_calls")

    def fetch(self, endpoint: str, params: dict, roots: tuple[str, ...]) -> ET.Element:
        self.last_raw = b""
        raw = self._send(endpoint, params)
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            root = None
        if root is not None and root.tag in roots and (len(root) or "없습니다" not in plain(raw)):
            self.last_raw = raw
            return root
        text = plain(raw)
        if root is not None and len(root) == 0 and "없습니다" in text and not AUTH_RE.search(text):
            raise NotFoundEmpty("결과 없음 응답")
        if AUTH_RE.search(text):
            raise LawApiAuthError("인증 실패로 보이는 응답")
        raise LawApiError("예상하지 못한 응답")


# ---------- 실행 하나 ----------


class Run:
    """fetch_runs 한 줄 · 호출 예산 · 멈춤 조건 · 목록과 본문."""

    def __init__(self, path, client: XmlClient, *, cutoff: str, collector: str, max_calls: int = 0, day_budget: int = 0, max_hours: float = 6.0,
                 clock=time.monotonic, log=lambda s: print(s, file=sys.stderr, flush=True)):
        if not is_day(cutoff):
            raise ValueError("cutoff 는 YYYY-MM-DD 여야 한다")
        if max_calls < 0 or day_budget < 0 or max_hours <= 0:
            raise ValueError("--max-calls·--day-budget 은 0 이상, --max-hours 는 0 초과여야 한다")
        self.path, self.client, self.cutoff, self.clock, self.say = pathlib.Path(path), client, cutoff, clock, log
        self.t0, self.max_seconds, self.signal, self.in_a_row = clock(), max_hours * 3600, None, 0
        self.n: collections.Counter = collections.Counter()
        self.lanes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        self.recent: collections.deque = collections.deque(maxlen=BURST_WINDOW)
        self.short: list[str] = []
        self.laws: dict[str, dict] = {}
        self.wrote: list[tuple[str, str]] = []
        self.lists_404 = 0
        self.db = ar.open_archive(self.path, create=False)
        try:
            budgets = [max_calls] if max_calls else []
            if day_budget:
                used = self.db.execute("SELECT coalesce(sum(calls),0) FROM fetch_runs WHERE substr(started_at,1,10)=?", (today(),)).fetchone()[0]
                budgets.append(max(0, day_budget - used))
            self.base = client.calls
            client.call_budget = self.base + min(budgets) if budgets else None
            with self.db:
                self.run_id = self.db.execute("INSERT INTO fetch_runs(started_at, collector, code_sha256, policy_sha256, call_budget) VALUES(?,?,?,?,?)",
                                              (ar.now(), collector, code_sha(), sha256_file(POLICY), min(budgets) if budgets else 0)).lastrowid
            self.names = ar.law_names(self.db)
        except BaseException:
            self.db.close()
            raise

    @contextlib.contextmanager
    def tx(self):
        with self.db:
            self.db.execute("UPDATE fetch_runs SET calls=? WHERE run_id=?", (self.client.calls - self.base, self.run_id))
            yield self.db

    def check_limits(self) -> None:
        if self.signal:
            raise Stop(f"signal {self.signal}")
        if self.clock() - self.t0 >= self.max_seconds:
            raise Stop("max_hours")
        if self.in_a_row >= MAX_ERRORS:
            raise Stop("errors")

    def failed(self, e: Exception, where: str) -> str:
        text = self.client.redact(str(e))[:120]
        self.n["errors"] += 1
        self.in_a_row += 1
        self.say(f"[오류] {where}: {text}")
        return text

    def raw(self) -> bytes:
        """방금 받은 응답에서 인증값과 인증 주소를 뺀 것."""
        return ar.scrub(self.client.last_raw, secrets_of(self.client._oc))

    def store(self, code: str, seq: str, raw: bytes) -> str:
        self.wrote.append((code, seq))
        return ar.store_raw(self.db, code, seq, raw, fetched_at=ar.now(), run_id=self.run_id)[0]

    # ---------- 목록 ----------

    def list_page(self, court: str, a: str, b: str, page: int) -> dict:
        """목록 한 쪽. rows 는 [(일련번호, 사건번호, 선고일, 사건명)] 이고 구간 밖·상한 뒤·읽지 못한 줄은 뺀다."""
        c = COURTS[court]
        try:
            root = self.client.fetch("lawSearch.do", {**c["target"], "display": DISPLAY, "page": page, c["days"]: f"{a}~{b}".replace("-", "")}, c["list"])
        except NotFoundEmpty:
            return {"total": 0, "raw": 0, "rows": []}
        els = [el for el in root if el.tag.lower() == c["row"]]
        total = (root.findtext("totalCnt") or "").strip()
        rows = []
        for el in els:
            seq, no, day, name = (html.unescape(el.findtext(k) or "").strip() for k in c["keys"])
            if seq and no and (day := _iso(day)) and a <= day <= b and collectable(day, self.cutoff):
                rows.append((seq, _case_no(no), day, name or None))
        return {"total": int(total) if total.isdigit() else None, "raw": len(els), "rows": rows}

    def slice_state(self, sid: int, a: str, b: str, params: str):
        return self.db.execute("SELECT total, listed, complete FROM catalog_slices WHERE source_id=? AND date_from=? AND date_to=? AND params_json=?", (sid, a, b, params)).fetchone()

    def list_slice(self, court: str, a: str, b: str, *, refresh: bool = False, restarted: bool = False) -> bool:
        """날짜 구간 하나의 목록을 끝까지. 받다 만 구간은 다음 쪽부터 잇는다."""
        c = COURTS[court]
        code, params = c["code"], ar.canon_json(c["params"])
        sid = ar.source_id(self.db, code)
        old = self.slice_state(sid, a, b, params)
        seen_at = self.db.execute("SELECT max(last_seen_at) FROM catalog WHERE court=? AND decision_date BETWEEN ? AND ?", (c["court"], a, b)).fetchone()[0]
        if old and not refresh and list_is_final(old[2], seen_at, b):
            self.n["slices_skipped"] += 1
            return True
        go_on = old and not refresh and not old[2] and old[1] % DISPLAY == 0
        listed, total = (old[1], old[0]) if go_on else (0, None)
        page = listed // DISPLAY
        while True:
            self.check_limits()
            page += 1
            try:
                got = self.list_page(court, a, b, page)
            except LawApiAuthError:
                raise
            except LawApiError as e:
                gone = isinstance(e, NotFound404)
                deep = gone and page > 1 and a < b
                self.n["list_404"] += gone
                self.lists_404 += gone
                if deep and self._halves(court, a, b, sid, params, refresh=refresh):
                    return True  # 나눠서 다 받았으므로 오류로 남기지 않는다
                self.failed(e, f"목록 {a}–{b} {page}쪽")
                if deep:
                    self.in_a_row -= 1  # 잇따른 오류로는 나눈 쪽에서 이미 셌다
                elif gone and self.lists_404 >= 2:  # 첫 쪽부터 404 면 막힌 것이다. 깊은 쪽의 404 는 나눠 보기 전에는 모른다
                    raise Stop("list_404") from None
                return False
            self.in_a_row = self.lists_404 = 0
            self.n["list_pages"] += 1
            if total is not None and got["total"] != total and not restarted:  # 받는 사이에 목록이 바뀌었다. 쪽이 밀렸을 수 있으므로 처음부터 한 번 다시
                self.n["slices_restarted"] += 1
                return self.list_slice(court, a, b, refresh=True, restarted=True)
            total = got["total"]
            listed += got["raw"]
            done = total is not None and listed >= total
            with self.tx() as db:
                if self.client.last_raw:
                    self.store(code + "-list", f"{a}~{b}|d{DISPLAY}|p{page:04d}", self.raw())
                at = ar.now()
                for seq, no, day, name in got["rows"]:
                    self.n["catalog_new"] += db.execute("SELECT 1 FROM catalog WHERE source_id=? AND source_seq=?", (sid, seq)).fetchone() is None
                    db.execute("INSERT INTO catalog VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(source_id, source_seq) DO UPDATE SET case_no=excluded.case_no,"
                               " case_name=coalesce(excluded.case_name, case_name), decision_date=excluded.decision_date, weekday=excluded.weekday,"
                               " last_seen_at=excluded.last_seen_at, list_run_id=excluded.list_run_id", (sid, seq, no, name, c["court"], day, ar.weekday(day), at, at, self.run_id))
                self.n["catalog_seen"] += len(got["rows"])
                self.n["list_rows_outside"] += got["raw"] - len(got["rows"])
                db.execute("INSERT OR REPLACE INTO catalog_slices VALUES(?,?,?,?,?,?,?)", (sid, a, b, params, total, listed, int(done)))
            if done:
                self.n["slices_done"] += 1
                return True
            if not got["raw"]:
                self.short.append(f"{a}–{b}: {listed}/{total}")
                return True

    def _halves(self, court: str, a: str, b: str, sid: int, params: str, *, refresh: bool) -> bool:
        """둘째 쪽부터 404 인 구간을 날짜로 반씩 나눈다. 두 쪽이 다 끝나면 이 구간도 끝난 것이다."""
        self.n["slices_split"] += 1
        x, y = (datetime.date.fromisoformat(d) for d in (a, b))
        mid = (x + (y - x) // 2).isoformat()
        parts = [(a, mid), (day_after(mid), b)]
        if not all([self.list_slice(court, *p, refresh=refresh) for p in parts]):
            return False
        got = [self.slice_state(sid, *p, params) for p in parts]
        with self.tx() as db:
            db.execute("INSERT OR REPLACE INTO catalog_slices VALUES(?,?,?,?,?,?,?)", (sid, a, b, params, sum(g[0] or 0 for g in got), sum(g[1] for g in got), min(g[2] for g in got)))
        return True

    def catalog(self, court: str, *, year_from: int | None = None, refresh: bool = False) -> bool:
        """목록 API 만 부른다(본문 0건). 최신 해부터 한 해씩."""
        years = year_slices(year_from or COURTS[court]["first"], day_after(self.cutoff, -1))
        if court == "sc" and year_from is None:
            years.append(("1900-01-01", "1959-12-31"))
        return all([self.list_slice(court, a, b, refresh=refresh) for a, b in years])

    # ---------- 본문 한 건 ----------

    def have(self, court: str, *, only_better_than_hf: bool = False) -> tuple[set, set]:
        """이미 글을 가진 (일련번호들, (선고일, 사건번호)들)."""
        skip, c = "/hf_parquet" if only_better_than_hf else "\0", COURTS[court]
        rows = [(d, day, sha) for d, day, sha, v in self.db.execute("SELECT decision_id, decision_date, raw_sha256, parser_version FROM decisions WHERE court=?", (c["court"],)) if not v.endswith(skip)]
        shas, days = {sha for *_, sha in rows}, {d: day for d, day, _ in rows}
        family = ar.FAMILY[c["code"]]
        seqs = {seq for seq, sha in self.db.execute(f"SELECT source_seq, raw_sha256 FROM raw_documents JOIN sources USING(source_id) WHERE code IN ({','.join('?' * len(family))})", family) if sha in shas}
        return seqs, {(days[d], no) for no, d in self.db.execute("SELECT case_no, decision_id FROM decision_case_nos") if d in days}

    def state(self, sid: int, seq: str) -> tuple:
        return self.db.execute("SELECT status, tries FROM fetch_queue WHERE source_id=? AND source_seq=?", (sid, seq)).fetchone() or (None, 0)

    def note(self, sid: int, seq: str, status: str, *, lane: str, tries: int, http=None, error=None, sha=None) -> None:
        self.db.execute("INSERT INTO fetch_queue(source_id, source_seq, lane, reason, priority, status, tries, last_http, last_error, last_run_id, raw_sha256) VALUES(?,?,?,?,0,?,?,?,?,?,?)"
                        " ON CONFLICT(source_id, source_seq) DO UPDATE SET status=excluded.status, tries=excluded.tries, last_http=excluded.last_http, last_error=excluded.last_error,"
                        " last_run_id=excluded.last_run_id, raw_sha256=excluded.raw_sha256", (sid, seq, lane, f"rule:{lane}", status, tries, http, error, self.run_id, sha))

    def burst(self, sid: int, seq: str, tries: int, gone: bool) -> None:
        """404 가 몰리면 서버가 막는 것이다. 그 404 는 횟수에서 빼고 멈춘다."""
        self.recent.append((sid, seq, tries, gone))
        lost = [(t, s, q) for s, q, t, g in self.recent if g]
        if len(lost) >= BURST_404:
            with self.tx() as db:
                db.executemany("UPDATE fetch_queue SET status='retry', tries=?, burst_404=burst_404+1 WHERE source_id=? AND source_seq=?", lost)
            raise Stop("not_found_burst")

    def fetch_one(self, court: str, seq: str, *, lane: str) -> dict | None:
        """본문 1콜 → 원문·정규화·상태를 한 트랜잭션으로. 실은 판결의 칸을 돌려준다."""
        self.check_limits()
        c = COURTS[court]
        sid = ar.source_id(self.db, c["code"])
        tries, before = self.state(sid, seq)[1], self.client.calls
        try:
            self.client.fetch("lawService.do", {"target": c["target"]["target"], "ID": seq}, c["item"])
        except LawApiAuthError:
            raise
        except LawApiError as e:
            gone = "not_found_404" if isinstance(e, NotFound404) else "not_found_empty" if isinstance(e, NotFoundEmpty) else None
            text = self.client.redact(str(e))[:120] if gone else self.failed(e, f"{c['court']} {seq}")
            status = gone or ("gave_up" if tries + 1 >= MAX_TRIES else "retry")
            with self.tx():
                self.note(sid, seq, status, lane=lane, tries=tries + 1, http=int(m[1]) if (m := re.search(r"HTTP (\d{3})", text)) else None, error=text)
            self._count(lane, status, before)
            if gone:
                self.burst(sid, seq, tries, gone == "not_found_404")
            return None
        self.in_a_row = 0
        rec = why = sha = None
        status = "stored"
        with self.tx() as db:
            raw = self.raw()
            try:
                rec = ar.parse_api(c["code"], seq, raw)
            except ValueError as e:  # ArchiveError 도 여기로 온다
                why = str(e)[:120]
            if rec and not collectable(rec["decision_date"], self.cutoff):
                rec, why, status = None, "수집 상한 뒤의 선고일", "rejected"
            else:
                sha = self.store(c["code"], seq, raw)
                if rec is None:
                    status = "rejected"  # 읽지 못해도 원문은 남긴다. 파서를 고치면 다시 부르지 않고 읽는다
                else:
                    self.n["decisions_" + ar.put_decision(db, rec, raw_sha256=sha, fetched_at=ar.now(), names=self.names, provenance="api_response")[1]] += 1
            self.note(sid, seq, status, lane=lane, tries=tries + 1, http=200, error=why, sha=sha)
        self._count(lane, status, before)
        self.burst(sid, seq, tries, False)
        if status == "stored" and self.n["stored"] % 50 == 0:
            self.say(f"[{c['court']}] 저장 {self.n['stored']} · 404 {self.n['not_found_404']} · 호출 {self.client.calls - self.base} · {(self.clock() - self.t0) / 60:.1f}분")
        return rec

    def _count(self, lane: str, status: str, before: int) -> None:
        self.n[status] += 1
        self.lanes[lane][status] += 1
        self.lanes[lane]["calls"] += self.client.calls - before

    # ---------- 헌재: 규칙으로 골라 받기 ----------

    def candidates(self, court: str, select: str, *, since: str | None = None) -> list[tuple[str, str, str]]:
        """[(일련번호, 사건번호, 종국일)] 최신부터. 이미 글이 있는 것은 뺀다."""
        rule = policy()["cc_plenary"]
        seqs, days = self.have(court, only_better_than_hf=select == "hf-opinions")
        want = None
        if select == "hf-opinions":  # HF 본문은 줄바꿈이 없어 의견을 가르지 못한다. 의견 표시가 있는 전원재판부 결정만 원문으로 다시 받는다
            nos = ar.numbers(self.db)
            want = {(day, no) for did, day, body in self.db.execute("SELECT decision_id, decision_date, body FROM decisions WHERE court=? AND panel='전원재판부' AND parser_version LIKE '%/hf_parquet'", (ar.CC,)).fetchall()
                    if OPINION_MARK.search(body) for no in nos[did]}
        out = []
        for seq, no, day in self.db.execute("SELECT source_seq, case_no, decision_date FROM catalog WHERE source_id=? AND decision_date<? AND decision_date>=? ORDER BY decision_date DESC, CAST(source_seq AS INTEGER) DESC",
                                            (ar.source_id(self.db, COURTS[court]["code"]), self.cutoff, since or "0000")):
            mine = {(day, x) for x in ar.cases_of(no) | {no}}
            if seq not in seqs and not mine & days and (bool(mine & want) if want is not None else is_plenary(day, no, rule)):
                out.append((seq, no, day))
        return out

    def fetch_selected(self, court: str, select: str, *, since: str | None = None, retry_404: bool = False, rule_check: bool = True) -> None:
        sid = ar.source_id(self.db, COURTS[court]["code"])
        todo = lambda status, tries: status in (None, "queued", "retry") or (retry_404 and status == "not_found_404" and tries < MAX_TRIES)  # noqa: E731
        jobs = [x for x in self.candidates(court, select, since=since) if todo(*self.state(sid, x[0]))]
        self.n["targets"] += len(jobs)
        panels: list = []
        for seq, _, _ in jobs:
            rec = self.fetch_one(court, seq, lane=f"{court}_{select.replace('-', '_')}")
            if rec and select == "plenary" and len(panels) < RULE_SAMPLE:
                panels.append(rec["panel"])
                if rule_check and len(panels) == RULE_SAMPLE and panels.count("지정재판부") > RULE_MAX * RULE_SAMPLE:
                    raise Stop("plenary_rule_low")

    # ---------- 대법원: 대기열 ----------

    def plan_queue(self) -> dict:
        """대법원 대기열을 다시 짠다. 망을 쓰지 않는다. 순서: 최근 → 미보유 전원합의체 → (여러 번 인용 ↔ 정해진 연도 역순)."""
        p, sid = policy()["sc_queue"], ar.source_id(self.db, COURTS["sc"]["code"])
        since = recent_from(self.cutoff)
        seqs, days = self.have("sc")
        held = {c for _, c in days}
        listed = {seq: (no, day) for seq, no, day in self.db.execute("SELECT source_seq, case_no, decision_date FROM catalog WHERE source_id=?", (sid,))}
        by_no: dict[str, list[str]] = collections.defaultdict(list)
        for seq, (no, _) in listed.items():
            for c in ar.cases_of(no) | {no}:
                by_no[c].append(seq)

        def missing(seq: str) -> bool:
            no, day = listed[seq]
            return seq not in seqs and not {(day, c) for c in ar.cases_of(no) | {no}} & days

        newest = sorted((s for s in listed if missing(s) and collectable(listed[s][1], self.cutoff)), key=lambda s: (listed[s][1], int(s) if s.isdigit() else 0), reverse=True)
        en_banc: collections.Counter = collections.Counter()
        for (refs,) in self.db.execute("SELECT referenced_cases FROM decisions WHERE decision_date<? AND referenced_cases LIKE '%전원합의체%'", (self.cutoff,)):
            for m in re.finditer(r"선고\s*((?:(?!선고)[^()\[\]]){4,80}?)\s*전원합의체", refs):
                en_banc.update({c for c, *_ in ar.cases_in(m[1]) if is_supreme_no(c) and c not in held})
        cited = [(c, n) for c, n in self.db.execute("SELECT dst_case_no, count(DISTINCT src_id) n FROM citation_edges JOIN decisions ON decision_id=src_id WHERE edge_type='cites' AND decision_date<?"
                                                    " GROUP BY 1 HAVING n>=? ORDER BY n DESC, 1", (self.cutoff, p["min_cites"])) if is_supreme_no(c) and c not in held]
        plan: dict[tuple[str, str], tuple[str, str, float]] = {}  # {(열쇠 종류, 일련번호나 사건번호): (줄, 까닭, 순서값)}

        def by_case(lane, reason, no, priority):
            hits = [("source_seq", s) for s in by_no.get(no, ()) if missing(s) and collectable(listed[s][1], self.cutoff)]
            for key in hits or [("case_no", no)]:
                plan.setdefault(key, (lane, reason, priority))

        for i, s in enumerate(s for s in newest if listed[s][1] >= since):
            plan.setdefault(("source_seq", s), ("sc_recent", f"recent>={since}", 4000 - i / 1e4))
        for i, (no, k) in enumerate(sorted(en_banc.items(), key=lambda x: (-x[1], x[0]))):
            by_case("sc_en_banc", f"en-banc cited {k}", no, 3000 - i / 1e4)
        years = [s for s in newest if f"{p['cross_year_to']}-01-01" <= listed[s][1] <= f"{p['cross_year_from']}-12-31"]
        a = b = 0
        for rank in range(len(cited) + len(years)):  # 두 줄을 정한 비율로 번갈아 놓는다
            if b >= len(years) or (a < len(cited) and a <= p["cited_share"] * rank):
                by_case("sc_cited2", f"cited {cited[a][1]}", cited[a][0], 1000 - rank / 1e4)
                a += 1
            else:
                plan.setdefault(("source_seq", years[b]), ("sc_year", f"year {listed[years[b]][1][:4]}", 1000 - rank / 1e4))
                b += 1
        out: collections.Counter = collections.Counter()
        with self.tx() as db:
            for qid, seq, no in db.execute("SELECT queue_id, source_seq, case_no FROM fetch_queue WHERE source_id=? AND status IN ('queued','retry')", (sid,)).fetchall():
                if (seq in seqs or (seq in listed and not missing(seq))) if seq else no in held:
                    db.execute("UPDATE fetch_queue SET status='stored', last_error='다른 출처로 이미 가짐' WHERE queue_id=?", (qid,))
                    out["already_held"] += 1
                elif not seq and any(missing(s) for s in by_no.get(no, ())):  # 목록에서 일련번호를 찾았다
                    db.execute("DELETE FROM fetch_queue WHERE queue_id=?", (qid,))
                    out["number_resolved"] += 1
            for (col, key), (lane, reason, priority) in plan.items():
                new = db.execute(f"INSERT INTO fetch_queue(source_id, {col}, lane, reason, priority) VALUES(?,?,?,?,?) ON CONFLICT DO NOTHING", (sid, key, lane, reason, priority)).rowcount
                if not new:
                    db.execute(f"UPDATE fetch_queue SET lane=?, reason=?, priority=? WHERE source_id=? AND {col}=? AND status='queued'", (lane, reason, priority, sid, key))
                out[lane + ("" if col == "source_seq" else "_number_only")] += 1
                out["inserted"] += new
        return dict(sorted(out.items()))

    def fetch_queue(self, court: str, *, lanes=None, retry_404: bool = False) -> None:
        """대기열을 우선순위대로. 일련번호로 바로 부르고 번호 검색은 하지 않는다. 한 실행에서 한 건은 한 번만."""
        sid = ar.source_id(self.db, COURTS[court]["code"])
        listed = dict(self.db.execute("SELECT source_seq, decision_date FROM catalog WHERE source_id=?", (sid,)))
        rows = self.db.execute("SELECT queue_id, source_seq, lane FROM fetch_queue WHERE source_id=? AND source_seq IS NOT NULL AND (status IN ('queued','retry') OR (? AND status='not_found_404' AND tries<?))"
                               " ORDER BY priority DESC, queue_id", (sid, int(retry_404), MAX_TRIES)).fetchall()
        seqs, _ = self.have(court)
        self.n["queue_number_only"] = self.db.execute("SELECT count(*) FROM fetch_queue WHERE source_id=? AND source_seq IS NULL AND status IN ('queued','retry')", (sid,)).fetchone()[0]
        for qid, seq, lane in rows:
            if (lanes and lane not in lanes) or (seq in listed and not collectable(listed[seq], self.cutoff)):
                self.n["queue_passed_over"] += 1
            elif seq in seqs:
                with self.tx() as db:
                    db.execute("UPDATE fetch_queue SET status='stored', last_error='다른 출처로 이미 가짐' WHERE queue_id=?", (qid,))
                self.n["already_held"] += 1
            else:
                self.fetch_one(court, seq, lane=lane)

    # ---------- 법령: 판 목록과 시점별 본문 ----------

    def law_list(self, name: str, *, refresh: bool = False) -> list[dict]:
        """연혁·시행 예정까지 든 판 목록. 며칠 안에 받은 목록이 있으면 부르지 않는다. 열 쪽까지만 받고, 모자라면 그렇다고 적는다."""
        out, code, total = [], "law.go.kr/law-list", ""
        for page in range(1, 11):
            key = f"query={name}|p{page}"
            old = self.db.execute("SELECT max(fetched_at) FROM raw_documents WHERE source_id=? AND source_seq=?", (ar.source_id(self.db, code), key)).fetchone()[0]
            if old and not refresh and old[:10] >= day_after(today(), -LIST_DAYS):
                root = ET.fromstring(ar.load_raw(self.db, code, key))
                self.n["law_lists_cached"] += 1
            else:
                self.check_limits()
                try:
                    root = self.client.fetch("lawSearch.do", {"target": "eflaw", "query": name, "nw": "1,2,3", "display": DISPLAY, "page": page}, ("LawSearch",))
                except NotFoundEmpty:
                    break
                self.in_a_row = 0
                with self.tx():
                    self.store(code, key, self.raw())
                self.n["law_lists"] += 1
            t = lambda el, k: html.unescape(el.findtext(k) or "").strip()  # noqa: E731
            rows = [{"mst": t(el, "법령일련번호"), "law_id": t(el, "법령ID"), "name": t(el, "법령명한글"), "status": t(el, "현행연혁코드"), "eff": _iso(t(el, "시행일자")),
                     "revision": t(el, "제개정구분명"), "kind": t(el, "법령구분명")} for el in root.findall("law")]
            out += rows
            total = (root.findtext("totalCnt") or "").strip()
            if not rows or not total.isdigit() or page * DISPLAY >= int(total):
                break
        if total.isdigit() and len(out) < int(total):
            self.n["law_lists_short"] += 1
            self.short.append(f"법령 목록 '{name}': {len(out)}/{total}")
        return out

    @staticmethod
    def _same_law(rows: list[dict], spec: dict) -> list[dict]:
        """이름이 같은 줄. 새 법의 정식 이름을 모를 때는 검색어로 시작하는 '…법'·'…법률' 이 하나뿐이면 그것."""
        same = [r for r in rows if any(same_name(r["name"], x) for x in (spec["name"], *spec.get("aliases", ())))]
        if same or not spec.get("query"):
            return same
        tops = {r["law_id"] for r in rows if r["name"].replace(" ", "").startswith(spec["query"].replace(" ", "")) and re.search(r"법률?$", r["name"])}
        return [r for r in rows if r["law_id"] in tops] if len(tops) == 1 else []

    def statute(self, spec: dict, as_of: list[str], *, refresh: bool = False) -> dict:
        """한 법: 판 목록 1콜, 날마다 시행 중인 판 1콜씩. 받은 판의 글과 목록의 시행일로 조문별 시행 구간을 다시 만든다."""
        rows = [r for r in self.law_list(spec.get("query") or spec["name"], refresh=refresh) if r["mst"].isdigit() and r["law_id"] and r["eff"]]
        same = self._same_law(rows, spec)
        if not same:
            return {"status": "not_found", "note": f"이름이 같은 법령 없음(목록 {len(rows)}줄)", "near": sorted({r["name"] for r in rows})[:5]}
        alive = [r for r in same if r["status"] in ("현행", "시행예정")]
        law_id = max(alive or same, key=lambda r: (r["status"] == "현행", r["eff"]))["law_id"]  # 같은 이름의 다른 법이 있으면 살아 있는 쪽
        line = {r["eff"]: r for r in sorted((r for r in rows if r["law_id"] == law_id), key=lambda r: int(r["mst"]))}  # 같은 날 시행이 둘이면 나중에 공포된 판
        newest = line[max(line)]
        dropped = newest["eff"] if newest["revision"].endswith("폐지") else None  # '폐지제정' 은 새 법이다
        picks, notes = [], []
        for day in as_of:
            eff = max((e for e in line if e <= day), default=None)
            if eff is None or (dropped and eff >= dropped):
                notes.append(f"{day}: " + ("시행 전" if eff is None else "폐지됨"))
            elif line[eff] not in picks:
                picks.append(line[eff])
        fetched, missing = 0, []
        for r in picks:
            got = self._law_body(law_id, r, spec, refresh=refresh)
            fetched += got is True
            missing += [got] if isinstance(got, str) else []
        known = set(line)
        with self.tx() as db:
            current = next((r for r in line.values() if r["status"] == "현행"), newest)
            sid = ar.ensure_statute(db, current["name"], law_id=law_id, kind=current["kind"] or None)
            for r in same:
                db.execute("INSERT OR IGNORE INTO statute_names(alias_key, statute_id) VALUES(?,?)", (ar.ix.squash(canon_law(r["name"])), sid))
            if not dropped and not alive and spec.get("replaced_by"):
                heir = db.execute("SELECT min(effective_from) FROM statute_versions JOIN statute_names USING(statute_id) WHERE alias_key=?", (ar.ix.squash(canon_law(spec["replaced_by"])),)).fetchone()[0]
                if heir and heir > newest["eff"]:
                    dropped = heir
                    known.add(heir)
                else:
                    notes.append(f"현행이 아닌데 폐지일을 알 수 없다({spec['replaced_by']} 시행일 모름)")
            db.execute("UPDATE statutes SET repealed_on=? WHERE statute_id=?", (dropped, sid))
            n = ar.rebuild_statute(db, sid, sorted(known))
        self.names = ar.law_names(self.db)
        return {"status": "partial" if missing else "stored", "name": current["name"], "versions_listed": len(line), "fetched": fetched, "as_of": [r["eff"] for r in picks], "articles": n,
                **({"repealed_on": dropped} if dropped else {}), **({"note": " · ".join(notes)} if notes else {}), **({"missing": missing} if missing else {})}

    def _law_body(self, law_id: str, r: dict, spec: dict, *, refresh: bool) -> bool | str:
        """한 판의 본문. True 새로 받음 · False 이미 있음 · 글이면 받지 못한 까닭."""
        code, seq = "law.go.kr/law", f"{law_id}@{r['mst']}@{r['eff']}"
        if not refresh and self.db.execute("SELECT 1 FROM raw_documents WHERE source_id=? AND source_seq=?", (ar.source_id(self.db, code), seq)).fetchone():
            self.n["law_bodies_cached"] += 1
            return False
        self.check_limits()
        try:
            self.client.fetch("lawService.do", {"target": "eflaw", "MST": r["mst"], "efYd": r["eff"].replace("-", "")}, SERVICE_ROOTS)
        except (NotFound404, NotFoundEmpty):
            self.n["law_not_found"] += 1
            return f"{r['eff']} 본문이 없다고 답함"
        self.in_a_row = 0
        raw = self.raw()
        try:
            doc = ar.parse_law_api(raw, r["eff"])
        except ValueError as e:
            return f"{r['eff']} {e}"
        if doc["law_id"] not in (None, law_id) or not any(same_name(doc["name"], x) for x in (r["name"], spec["name"])):
            return f"{r['eff']} 다른 법이 왔다: {doc['name']}"
        with self.tx():
            self.store(code, seq, raw)
        self.n["law_bodies"] += 1
        return True

    def statutes(self, specs: list[tuple[dict, list[str]]], *, refresh: bool = False) -> dict:
        try:
            for i, (spec, as_of) in enumerate(sorted(specs, key=lambda x: "replaced_by" in x[0]), 1):  # 뒤를 이은 법을 먼저 받아야 폐지일을 안다
                self.check_limits()
                try:
                    self.laws[spec["name"]] = self.statute(spec, as_of, refresh=refresh)
                except LawApiAuthError:
                    raise
                except LawApiError as e:
                    self.laws[spec["name"]] = {"status": "error", "note": self.failed(e, spec["name"])}
                self.n[f"law_{self.laws[spec['name']]['status']}"] += 1
                if i % 20 == 0:
                    self.say(f"[법령] {i}/{len(specs)} · 호출 {self.client.calls - self.base} · {(self.clock() - self.t0) / 60:.1f}분")
        finally:
            with self.tx() as db:
                self.n["articles_linked"] += ar.link_statutes(db)
        return self.laws

    # ---------- 끝 ----------

    def leaks(self) -> list[str]:
        """이번 실행이 쓴 원문·상태에 인증값이 남았는가."""
        keys = secrets_of(self.client._oc)
        bad = [f"원문 {seq}" for code, seq in dict.fromkeys(self.wrote) if (raw := ar.load_raw(self.db, code, seq)) and (ar.LEAK_RE.search(raw) or any(k in raw for k in keys))]
        return bad + [f"대기열 {q}" for q, e in self.db.execute("SELECT queue_id, last_error FROM fetch_queue WHERE last_run_id=? AND last_error IS NOT NULL", (self.run_id,)) if any(k in e.encode() for k in keys)]

    def close(self, stopped: str | None) -> dict:
        try:
            if self.n["stored"]:
                with self.tx() as db:
                    self.n["gazette_marked"] = ar.mark_gazette(db)
            leaks = self.leaks()
            with self.tx() as db:
                db.execute("UPDATE fetch_runs SET ended_at=?, stopped_reason=? WHERE run_id=?", (ar.now(), "leak" if leaks else stopped or "done", self.run_id))
        finally:
            self.db.close()
        return {"run_id": self.run_id, "archive": self.path.name, "cutoff": self.cutoff, "complete": stopped is None, "stopped": stopped, "calls": self.client.calls - self.base,
                "counts": dict(sorted(self.n.items())), "lanes": {k: dict(v) for k, v in self.lanes.items()}, "list_shorter_than_total": self.short,
                "clean": not leaks, "leaks": leaks[:5], "minutes": round((self.clock() - self.t0) / 60, 2), **({"laws": self.laws} if self.laws else {})}


# ---------- 잠그고 돌리기 ----------


@contextlib.contextmanager
def locked(path):
    """같은 아카이브에 두 수집기가 쓰지 못하게 한다."""
    path = pathlib.Path(path)
    with open(path.with_name(path.name + ".lock"), "a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt
                # Lock byte zero even on an empty file. Closing releases the lock.
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ar.ArchiveError("다른 수집기가 이 아카이브를 쓰고 있다") from None
        yield


@contextlib.contextmanager
def polite_signals(run: Run):
    """Ctrl-C 를 받으면 하던 한 건은 마치고 멈춘다. 끝나면 앞의 처리기를 되돌린다."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    old = {s: signal.signal(s, lambda n, _: setattr(run, "signal", signal.Signals(n).name)) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def collect(path, client: XmlClient, work, *, cutoff: str, collector: str, **limits) -> dict:
    """work(run) 을 잠금 안에서 돌리고 보고를 돌려준다. 읽지 못하고 남은 것이 있으면 stopped='errors' 다."""
    if not pathlib.Path(path).is_file():
        raise ar.ArchiveError(f"아카이브가 없다: {pathlib.Path(path).name}")
    with locked(path):
        run = Run(path, client, cutoff=cutoff, collector=collector, **limits)
        stopped = None
        try:
            with polite_signals(run):
                work(run)
            stopped = "errors" if run.n["errors"] else None
        except Stop as e:
            stopped = str(e)
        except LawApiAuthError as e:
            stopped = f"auth: {client.redact(str(e))[:120]}"
        except BaseException:
            run.db.close()
            raise
        return run.close(stopped)


def exit_code(out: dict) -> int:
    return 1 if not out["clean"] or str(out["stopped"]).startswith("auth") else 3 if out["stopped"] else 0


def main(argv=None, client: XmlClient | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oyer_harness.collect", description=__doc__.split("\n")[0])
    ap.add_argument("--archive", type=pathlib.Path, required=True)
    ap.add_argument("--exam", required=True, help="회차. 수집 상한과 법령 기준일을 여기서 읽는다")
    ap.add_argument("--max-calls", type=int, default=0, help="이번 실행의 HTTP 요청 상한(재시도 포함). 0 은 무제한")
    ap.add_argument("--day-budget", type=int, default=0, help="오늘 시작한 모든 실행을 합친 HTTP 요청 상한. 0 은 무제한")
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--rate-per-sec", type=float, default=RATE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("catalog", help="목록만 받는다(본문 0건)")
    c.add_argument("--year-from", type=int, help="이 해부터. 없으면 처음부터")
    c.add_argument("--refresh", action="store_true", help="끝난 구간의 목록도 다시 받는다")
    sub.add_parser("plan", help="대법원 대기열을 다시 짠다(망을 쓰지 않는다)")
    f = sub.add_parser("fetch", help="본문을 받는다")
    f.add_argument("--select", choices=SELECTS, default="queue")
    f.add_argument("--lanes", nargs="*", help="대기열 가운데 이 줄만")
    f.add_argument("--since", help="이 날부터 선고된 것만(plenary·hf-opinions)")
    f.add_argument("--retry-404", action="store_true")
    f.add_argument("--no-rule-check", action="store_true", help="지정재판부가 많이 섞여도 멈추지 않는다")
    for x in (c, f):
        x.add_argument("--court", choices=sorted(COURTS), required=True)
    s = sub.add_parser("laws", help="법령의 시점별 문언을 받는다")
    s.add_argument("--set", nargs="*", default=["core", "urgent"], help="정책의 묶음 이름")
    s.add_argument("--laws", nargs="*", help="이 이름의 법령만")
    s.add_argument("--as-of", nargs="*", help="그날 시행 중인 문언을 받을 날들. 없으면 회차의 법령 기준일")
    s.add_argument("--refresh", action="store_true", help="받은 판도 다시 받는다")
    a = ap.parse_args(argv)
    if not 0 < a.rate_per_sec <= 5:
        ap.error("--rate-per-sec 는 0 초과 5 이하여야 한다")
    for name in ("since", "as_of"):
        v = getattr(a, name, None)
        if bad := [d for d in ([v] if isinstance(v, str) else v or ()) if not is_day(d)]:
            ap.error(f"--{name.replace('_', '-')} 는 YYYY-MM-DD 여야 한다: {bad}")
    if a.cmd == "fetch" and a.select != "queue" and a.court != "cc":
        ap.error("--select plenary·hf-opinions 는 헌재(--court cc)에만 쓴다")
    try:
        exam = load_exam(a.exam)
        extra: dict = {}
        if a.cmd == "catalog":
            work = lambda run: run.catalog(a.court, year_from=a.year_from, refresh=a.refresh)  # noqa: E731
        elif a.cmd == "plan":
            work = lambda run: extra.update(plan=run.plan_queue())  # noqa: E731
        elif a.cmd == "laws":
            specs = law_specs(a.set, exam, a.laws, a.as_of)
            work = lambda run: run.statutes(specs, refresh=a.refresh)  # noqa: E731
        elif a.select == "queue":
            work = lambda run: run.fetch_queue(a.court, lanes=a.lanes, retry_404=a.retry_404)  # noqa: E731
        else:
            work = lambda run: run.fetch_selected(a.court, a.select, since=a.since, retry_404=a.retry_404, rule_check=not a.no_rule_check)  # noqa: E731
        client = client or XmlClient("offline" if a.cmd == "plan" else load_oc(), rate_per_sec=a.rate_per_sec)
        out = collect(a.archive, client, work, cutoff=exam.cutoff, collector=f"{a.cmd}:{a.exam}", max_calls=a.max_calls, day_budget=a.day_budget, max_hours=a.max_hours)
    except (LawApiAuthError, ValueError, sqlite3.DatabaseError) as e:  # ArchiveError·ProfileError 도 ValueError 다
        print(e, file=sys.stderr)
        return 2
    print(json.dumps({**out, **extra}, ensure_ascii=False, indent=1))
    return exit_code(out)


if __name__ == "__main__":
    sys.exit(main())
