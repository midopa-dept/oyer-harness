"""oyer donate: 사용자가 원할 때만 실행 결과나 한 줄 제보를 기여물로 만든다.

  oyer donate <결과 폴더 | arm_b.jsonl> [--ids 1,5]                    틀린 풀이의 궤적
  oyer donate --tip "내용" [--case-no 2021다12345] [--law "민법 제750조"]   판례변경·개정법·반례 제보

- 스스로 보내는 일은 없다. 기본은 미리보기뿐이다. --pack 은 파일을 만들고 --issue-url 은 주소를 찍기만 한다.
- 밖으로 나가는 길은 --submit-gh(gh 로 이슈를 연다)와 --open(브라우저로 이슈 쓰기 화면을 연다) 둘이고, 보낼 글을 그대로 보여 준 뒤 y 를 받아야 간다.
  터미널이 아니면 물을 수 없으므로 --yes 가 없는 한 보내지 않는다.
- 정한 칸만 옮긴다. 도구가 돌려준 원문의 글, 검사 문구에 딸린 원문, 오류 글, 시각, 세션 번호는 빠진다.
- 개인 자료(SourcePlugin)를 연 결과는 가리지 않고 통째로 거부한다. 정답 파일과 봉인 경로도 받지 않는다.
- 꼴이 정해진 것만 가릴 수 있다. 사람 이름이나 사건의 사실관계는 찾지 못하므로 보내기 전에 사람이 읽어야 한다.
"""

from __future__ import annotations

import gzip
import json
import os
import pathlib
import re
import subprocess
import sys
import unicodedata
import urllib.parse

from . import __version__
from .common import find_cases
from .corpus import ForbiddenPath, check_path
from .harness_v03 import PLUGIN_HEAD
from .run_ab import parse_ids, read_rows

SCHEMA = 1
LICENSE = "CC0-1.0"
DEFAULT_REPO = "midopa-dept/oyer-harness"
LABELS = {"run": "donation,trajectory", "tip": "donation,tip"}
URL_LIMIT = 7000  # 이보다 긴 주소는 브라우저나 GitHub 이 받지 않을 수 있다
BODY_LIMIT = 60000  # GitHub 이슈 본문의 상한 65,536자 안쪽
TIP_MAX, LAW_MAX = 2000, 100
GH_TIMEOUT = 120.0


class DonateError(ValueError):
    """기여물을 만들 수 없는 입력."""


class PrivateSource(DonateError):
    """개인 자료가 든 결과. 가려서 쓰지 않고 거부한다."""


def say(s: str) -> None:
    print(s, file=sys.stderr, flush=True)


# ---------- 가리기 ----------

_DASH = r"\-‐‑‒–—−"
_STOP = "\\s\"'`<>|"
# 폴더 이름에는 빈칸이 들 수 있다. 같은 줄의 마지막 빗금이나 확장자까지 가린다. 많이 가리는 쪽이 낫다
_PATH_TAIL = rf"(?:(?:[^\n\"'`<>|]|(?<=\w)'(?=\w))*(?:[/\\][^{_STOP}]*|\.[A-Za-z][A-Za-z0-9]{{1,4}}(?![A-Za-z0-9]))|[^{_STOP}]*)"
_NOT_WORD = r"(?<![A-Za-z0-9])"
SHAPES = (  # 차례가 있다. 인증값과 경로가 메일·숫자를 품을 수 있어 먼저 가린다
    ("인증값", re.compile(
        r"-----BEGIN[^-]{0,40}PRIVATE KEY-----.*?(?:-----END[^-]{0,40}-----|\Z)"
        rf"|{_NOT_WORD}(?:(?:sk|pk|rk)[-_][A-Za-z0-9_-]{{8,}}|gh[pousr]_[A-Za-z0-9]{{8,}}|github_pat_\w{{8,}}|hf_[A-Za-z0-9]{{8,}}|glpat-[\w-]{{8,}}|AKIA[0-9A-Z]{{12,}}|AIza[\w-]{{20,}}|xox[a-z]-[\w-]{{8,}}|eyJ[\w-]{{8,}}(?:\.[\w-]+){{1,2}})"
        rf"|{_NOT_WORD}(?i:bearer\s+[^{_STOP},]{{6,}}|basic\s+[A-Za-z0-9+/=]{{12,}})"
        rf"|{_NOT_WORD}OC=[^{_STOP}&]+"
        rf"|(?i:api[_-]?key|access[_-]?token|auth[_-]?token|{_NOT_WORD}token|secret|passw(?:or)?d|비밀번호)[\\\"']*\s*[=:]\s*[\\\"']*[^{_STOP},}}\\]{{4,}}"
        r"|(?<=://)[^\s/@\"]+:[^\s/@\"]+@", re.S)),
    ("경로", re.compile(
        r"(?:file://)?(?:(?<![A-Za-z0-9.])/(?i:Users|Volumes|home|root|private|tmp|var|mnt|media|opt|srv|etc)(?=/)"
        rf"|{_NOT_WORD}[A-Za-z]:(?:\\{{1,2}}|/)(?=\S)|\\\\[\w.-]+\\|(?<![\w~/])~[\w.-]*/(?=\S)){_PATH_TAIL}")),
    ("이메일", re.compile(r"(?<![\w.%+-])[\w.%+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("주민등록번호", re.compile(
        rf"(?<!\d)(?:\d{{6}}\s?[{_DASH}]\s?\d[\d*xX●]{{6}}|\d{{2}}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\s?[1-8]\d{{6}})(?!\d)")),
    ("전화번호", re.compile(
        rf"(?<!\d)(?:(?:\+\s?82[\s.{_DASH}]?|82[{_DASH}])\(?0?\)?|\(?0)(?:1[016789]|2|[3-6][1-5]|70|50\d?|80)[\s.){_DASH}]{{0,2}}\d{{3,4}}[\s.{_DASH}]?\d{{4}}(?!\d)")),
)
# 눈에 보이지 않는 글자를 끼워 검사를 비켜 가거나 미리보기의 모양을 바꾸는 것을 막는다
_UNSEEN_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")
_SHA_RE = re.compile(r"[0-9a-f]{64}")


def scrub_text(s: str, counts: dict[str, int]) -> str:
    s = _UNSEEN_RE.sub("", unicodedata.normalize("NFC", s))
    for kind, pat in SHAPES:
        s, n = pat.subn(f"[REDACTED:{kind}]", s)
        counts[kind] += n
    return s


def scrub(x, counts: dict[str, int], key: str = ""):
    """안의 글을 모두 가린다. 해시 칸의 64자리 해시만 그대로 둔다."""
    if isinstance(x, str):
        return x if key.endswith("sha256") and _SHA_RE.fullmatch(x) else scrub_text(x, counts)
    if isinstance(x, dict):
        return {scrub_text(str(k), counts): scrub(v, counts, str(k)) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [scrub(v, counts, key) for v in x]
    if isinstance(x, int) and abs(x) >= 10**9:  # 따옴표 없이 적은 번호
        s = scrub_text(str(x), counts)
        return x if s == str(x) else s
    return x


def no_counts() -> dict[str, int]:
    return {kind: 0 for kind, _ in SHAPES}


# ---------- 개인 자료 ----------

PUBLIC = frozenset({"statute", "precedent", "rule"})
_KEY_RE = re.compile(r"\W*([^\s:：]{1,40})\s*[:：]")
_SAID_KEY_RE = re.compile(r"source_key\\*[\"']\s*:\s*\\*[\"']([^\"'\\]+)")
# 조문의 '[시행일:2012.1.1]' 같은 부기와 헷갈리지 않게, 글 속에서는 로마자 접두사만 본다. 한글 접두사는 sources_shown 과 source_key 가 잡는다
_BRACKET_RE = re.compile(r"\[([A-Za-z][\w.-]{0,39})[:：](?=[^\s/])")
_BARE_RE = re.compile(r"(?<![\w.-])(book|note|client|memo|file|doc|case|matter|private|personal)[:：](?=[^\s/\"'\\])", re.I)


def _prefix(key) -> str | None:
    """열쇠의 접두사. 쌍점이 없으면(모델이 이름만 적은 것) None."""
    m = _KEY_RE.match(unicodedata.normalize("NFKC", str(key)))
    return m[1].lower() if m else None


def shown_private(row: dict) -> str | None:
    """모델에게 보인 원문 가운데 공공 자료가 아닌 것의 접두사. 하네스가 적은 칸이라 조금만 달라도 개인 자료로 본다."""
    for k in row.get("sources_shown") or ():
        p = _prefix(k)
        if p not in PUBLIC or not str(k).startswith(p + ":"):
            return p or "(접두사 없음)"
    return None


def claimed_private(x, key: str = "") -> str | None:
    """인용, 도구 인자와 결과, 모델의 글 어디든 든 공공 자료 밖의 접두사."""
    if isinstance(x, dict):
        return next((p for k, v in x.items() if (p := claimed_private(v, str(k)) or claimed_private(str(k)))), None)
    if isinstance(x, (list, tuple)):
        return next((p for v in x if (p := claimed_private(v, key))), None)
    if not isinstance(x, str):
        return None
    if PLUGIN_HEAD in x:
        return PLUGIN_HEAD
    keys = [_prefix(k) for k in (*([x] if key == "source_key" else ()), *_SAID_KEY_RE.findall(x))]
    return next((p for p in (*keys, *(m.lower() for r in (_BRACKET_RE, _BARE_RE) for m in r.findall(x))) if p and p not in PUBLIC), None)


def refuse_private(rows: list[dict], picked: list[dict]) -> None:
    why = "의뢰인 자료나 개인 기록이 섞였을 수 있어 기여물을 만들지 않는다"
    for r in rows:  # 개인 자료를 연 실행은 고른 문항이 아니어도 통째로 받지 않는다
        if p := shown_private(r):
            raise PrivateSource(f"문 {r['q_num']} 에 공공 자료가 아닌 출처 '{scrub_text(p, no_counts())}' 가 쓰였다. {why}")
    bad = {r["q_num"]: p for r in picked if (p := claimed_private(r))}
    if bad:
        named = ", ".join(sorted({f"'{scrub_text(p, no_counts())}'" for p in bad.values()}))
        raise PrivateSource(f"문 {', '.join(map(str, sorted(bad)))} 의 인용이나 도구 기록에 공공 자료가 아닌 출처 {named} 가 있다. {why}. 모델이 지어낸 이름이 확실하면 --ids 로 그 문항을 뺀다")


# ---------- 실행 결과 ----------

CONFIG_KEYS = ("harness_version", "code_sha256", "questions_sha256", "exam", "exam_cutoff", "law_as_of", "exams_sha256", "profile", "profile_sha256", "harness_mode", "retrieval", "excerpt_mode", "shelf2_tail", "shelf2_binary",
               "evidence_gate", "auto_borrowed", "shelf2_preview", "shelf3_sha256", "db_sha256", "index_sha256", "vectors_sha256", "archive_sha256", "prompt_sha256", "model", "temperature", "seed", "max_tokens", "max_turns", "allow_live_law_api", "mock")
ROW_KEYS = ("q_num", "arm", "attempt", "subject", "sub_area", "polarity", "status", "transient", "model", "final_choice", "first_choice", "second_choice", "parse_fallback", "turns", "self_corrected", "length_retry",
            "combo_kind", "polarity_understood", "option_checks", "statement_checks", "ledger", "ledger_differs", "evidence", "flip_rejected", "sources_shown", "vexations_hits", "recall_chars",
            "prompt_tokens", "completion_tokens", "elapsed_s", "reasoning_chars", "finish_reasons", "phase_tokens", "responses")
PARTS = {"tool_calls": ("name", "args", "ok", "chars", "sha256"), "verified_quotes": ("unit", "source_key", "level", "secondary"), "unverified_quotes": ("unit", "source_key", "quote", "reason"),
         "authority_flags": ("unit", "source_key", "code", "opinion", "overruled_by")}
GOLD_KEYS = {"answer", "answers", "gold", "correct_answer", "정답"}
EXAM_RE = re.compile(r"제\d+회 변호사시험")


def allowed_path(path: pathlib.Path) -> pathlib.Path:
    """정답·봉인 경로를 거부한다. 링크는 제 이름과 가리키는 곳을 모두 본다."""
    real = check_path(path)
    if any("answer" in n.lower() or "정답" in n for n in map(lambda n: unicodedata.normalize("NFC", n), (path.name, real.name))):
        raise ForbiddenPath(f"읽지 않는 경로: {path.name}")
    return real


def load_run(path: pathlib.Path) -> tuple[list[dict], dict | None]:
    """(결과 행, 실행 설정). 설정 파일이 없으면 None."""
    path = pathlib.Path(path)
    allowed_path(path)
    file = path / "arm_b.jsonl" if path.is_dir() else path
    real = allowed_path(file)
    if file.suffix != ".jsonl" or not real.is_file():
        raise DonateError(f"실행 결과가 아니다: {file.name}. 결과 폴더나 그 안의 arm_b.jsonl 을 준다")
    rows = read_rows(real)
    for i, r in enumerate(rows, 1):
        if not isinstance(r, dict) or type(r.get("q_num")) is not int or GOLD_KEYS & set(r):
            raise DonateError(f"{file.name}:{i} 실행 결과의 꼴이 아니거나 정답이 들어 있다")
        if r.get("arm") not in ("A", "B") or "status" not in r:  # 문항 파일에도 q_num 은 있다
            raise DonateError(f"{file.name}:{i} 실행 결과의 행이 아니다(arm·status 칸이 없다)")
        shown = r.get("sources_shown")
        if not isinstance(shown, list) and (shown is not None or r.get("tool_calls") or r.get("verified_quotes") or r.get("unverified_quotes")):
            raise DonateError(f"{file.name}:{i} 어떤 원문을 보였는지 적은 칸(sources_shown)이 없어 개인 자료가 섞였는지 알 수 없다")
    if not rows:
        raise DonateError(f"{file.name} 에 결과가 없다")
    conf = real.parent / "run_config.json"
    config = json.loads(allowed_path(conf).read_text(encoding="utf-8")) if conf.is_file() else None
    if config is not None and not isinstance(config, dict):
        raise DonateError("run_config.json 의 꼴이 다르다")
    return rows, config


def slim(r: dict) -> dict:
    """정한 칸만. 검사 결과는 코드만 남긴다(문구에는 원문이 딸려 있다)."""
    out = {k: r[k] for k in ROW_KEYS if k in r}
    out["exam"] = r["exam"] if isinstance(r.get("exam"), str) and EXAM_RE.fullmatch(r["exam"]) else None
    items = lambda k: [x for x in r.get(k) or () if isinstance(x, dict)]  # noqa: E731
    out |= {k: [{f: x[f] for f in fields if f in x} for x in items(k)] for k, fields in PARTS.items() if k in r}
    return out | {k: [x.get("code") for x in items(k)] for k in ("gate_first", "gate_final") if k in r}


def run_bundle(path, ids: str | None) -> tuple[dict, list[dict], list[str]]:
    """(머리, 행, 알릴 것)."""
    rows, config = load_run(path)
    try:
        want = parse_ids(ids)
    except ValueError:
        raise DonateError(f"문항 번호를 읽지 못했다: {ids}. 1,5,10-12 처럼 적는다") from None
    if lost := sorted(set(want or ()) - {r["q_num"] for r in rows}):
        raise DonateError(f"결과에 없는 문항 번호: {lost}")
    picked = [r for r in rows if want is None or r["q_num"] in want]
    refuse_private(rows, picked)
    counts = no_counts()
    slimmed = [slim(r) for r in picked]
    out = scrub(slimmed, counts)
    conf = scrub({k: config[k] for k in CONFIG_KEYS if k in config}, counts) if config else None
    notices = [] if config else ["run_config.json 이 없어 어떤 설정의 결과인지 적지 못했다"]
    if any(r["exam"] is None for r in slimmed):
        notices.append("변호사시험 공개 기출이 아닌 문항이 있다. 실제 사건의 내용이 들어 있으면 보내지 않는다")
    return head("run", counts, config=conf, q_nums=list(dict.fromkeys(r["q_num"] for r in picked)), rows=len(out)), out, notices


# ---------- 한 줄 제보 ----------


def tip_bundle(tip: str, case_no: str | None, law: str | None) -> tuple[dict, list[dict], list[str]]:
    if not tip.strip():
        raise DonateError("제보 내용이 비었다")
    if len(tip) > TIP_MAX or len(law or "") > LAW_MAX:
        raise DonateError(f"제보는 {TIP_MAX}자, 조문은 {LAW_MAX}자까지 쓴다")
    cases = find_cases(case_no) if case_no else []
    if case_no and (len(case_no) > LAW_MAX or not cases):
        raise DonateError("사건번호를 읽지 못했다. 2021다12345 처럼 적는다")
    if p := claimed_private([tip, law or "", case_no or ""]):
        raise PrivateSource(f"제보에 공공 자료가 아닌 출처 '{scrub_text(p, no_counts())}' 가 있다. 의뢰인 자료나 개인 기록은 받지 않는다")
    counts = no_counts()
    row = scrub({"tip": tip.strip(), "case_no": cases or None, "law": " ".join(law.split()) or None if law else None}, counts)
    return head("tip", counts, rows=1), [row], []


def head(kind: str, counts: dict[str, int], **more) -> dict:
    return {"license": LICENSE, "opt_in": True, "redactions": counts, "tool_version": __version__, "schema": SCHEMA, "kind": kind, **more}


# ---------- 꾸러미와 이슈 글 ----------


def dump(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def write_pack(path: pathlib.Path, header: dict, rows: list[dict]) -> int:
    """첫 줄이 머리, 다음 줄부터 행. 파일 이름과 시각은 압축 머리에 남기지 않는다."""
    data = gzip.compress("".join(dump(x) + "\n" for x in (header, *rows)).encode("utf-8"), mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)
    return len(data)


def title_of(header: dict, rows: list[dict]) -> str:
    if header["kind"] == "tip":
        about = [*(rows[0]["case_no"] or ()), *([rows[0]["law"]] if rows[0]["law"] else [])]
        return "[기여] 판례변경·개정법·반례 제보" + (f": {', '.join(about)}"[:120] if about else "")
    c = header["config"] or {}
    return f"[기여] 실행 결과 {len(header['q_nums'])}문항" + "".join(f" · {str(c[k])[:60]}" for k in ("exam", "harness_mode", "model") if c.get(k))


def redaction_text(counts: dict[str, int]) -> str:
    return f"{sum(counts.values())}건" + (f" ({', '.join(f'{k} {n}' for k, n in counts.items() if n)})" if any(counts.values()) else "")


def issue_body(header: dict, rows: list[dict], size, limit: int) -> str:
    """이슈에 실을 글. size(글)가 limit 를 넘지 않게 뒤쪽 줄부터 뺀다. 첫 행도 다 들지 않으면 그 행을 자른다."""
    intro = (f"`oyer donate` 로 만든 자발적 기여입니다. 기여자는 아래 내용을 {LICENSE} 로 공개하는 데 동의했습니다.\n\n"
             f"- 종류: {'한 줄 제보' if header['kind'] == 'tip' else '실행 결과'}\n- 자동으로 가린 것: {redaction_text(header['redactions'])}\n")
    lines = [dump(r) for r in rows]

    def make(kept: list[str], cut: bool) -> str:
        note = f"\n길이 상한 때문에 {len(lines)}행 가운데 {len(kept)}행만 실었습니다{'(마지막 행은 잘림)' if cut else ''}.\n" if cut or len(kept) < len(lines) else ""
        return intro + "\n```json\n" + "\n".join([dump(header), *kept]) + "\n```\n" + note

    def longest(n: int, build) -> int:
        """build(k) 가 들어가는 가장 큰 k. 0 은 들어간다고 본다."""
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if size(build(mid)) <= limit else (lo, mid - 1)
        return lo

    k = longest(len(lines), lambda n: make(lines[:n], False))
    body = make(lines[:k], False)
    if k == 0 and lines:
        n = longest(len(lines[0]), lambda n: make([lines[0][:n]], True))
        body = make([lines[0][:n]], True) if n else body
    if size(body) > limit:
        raise DonateError("머리만으로도 길이 상한을 넘는다. --ids 로 문항을 줄이거나 --pack 을 쓴다")
    return body


def issue_url(repo: str, kind: str, title: str, body: str) -> str:
    q = urllib.parse.urlencode({"labels": LABELS[kind], "title": title, "body": body}, quote_via=urllib.parse.quote)
    return f"https://github.com/{repo}/issues/new?{q}"


# ---------- 밖으로 나가는 두 길 ----------


def run_gh(argv: list[str], body: str) -> subprocess.CompletedProcess:
    return subprocess.run(argv, input=body, capture_output=True, text=True, encoding="utf-8", timeout=GH_TIMEOUT, env={**os.environ, "GH_PROMPT_DISABLED": "1"})


def open_browser(url: str) -> bool:
    import webbrowser
    return webbrowser.open(url)


def consent(yes: bool, stdin, where: str) -> bool:
    """미리보기를 찍은 뒤에만 부른다. y 가 아니면, 물을 수 없으면 아니오다."""
    if yes:
        return True
    if not stdin.isatty():
        say("터미널이 아니라 확인을 받을 수 없다. 보내지 않았다. 보내려면 미리보기를 읽고 --yes 를 붙인다")
        return False
    sys.stdout.flush()  # 미리보기가 물음보다 늦게 보이면 안 된다
    print(f"위의 글을 {where} 에 공개로 보낸다. 되돌리기 어렵다. 보내려면 y: ", end="", file=sys.stderr, flush=True)
    try:
        return stdin.readline().strip().lower() == "y"
    except KeyboardInterrupt:
        return False


def submit(repo: str, title: str, body: str, runner) -> tuple[bool, str]:
    """(보냈는가, 이슈 주소나 까닭)."""
    try:
        # 라벨은 붙이지 않는다. 저장소에 권한이 없는 사람이 라벨을 주면 gh 가 이슈를 만들지 않을 수 있다
        r = runner(["gh", "issue", "create", "--repo", repo, "--title", title, "--body-file", "-"], body)
    except FileNotFoundError:
        raise DonateError("gh 가 없다. GitHub CLI 를 깔거나 --issue-url 로 주소를 받아 직접 연다") from None
    except subprocess.TimeoutExpired:
        return False, "gh 가 제때 끝나지 않았다. 보내졌는지 알 수 없으니 저장소의 이슈 목록을 먼저 본다"
    if r.returncode:
        return False, f"gh 가 실패했다({r.returncode}): {scrub_text((r.stderr or '').strip()[:300], no_counts())}"
    m = re.search(r"https://github\.com/\S+/issues/\d+", r.stdout or "")
    return True, m[0] if m else "이슈를 만들었다"


# ---------- 명령 ----------

ADVICE = ("이름, 사건의 사실관계, 회사 이름처럼 꼴이 정해지지 않은 것은 가리지 못한다. 위의 글을 끝까지 읽는다",
          f"보내면 {LICENSE} 로 공개되어 누구나 조건 없이 쓸 수 있고 거둬들일 수 없다")


def check_args(a) -> None:
    if (a.run is None) == (a.tip is None):
        raise DonateError("실행 결과의 경로와 --tip 가운데 하나만 준다")
    if a.tip is not None and a.ids:
        raise DonateError("--ids 는 실행 결과에만 쓴다")
    if a.tip is None and (a.case_no or a.law):
        raise DonateError("--case-no 와 --law 는 --tip 과 함께 쓴다")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.][A-Za-z0-9_.-]*", a.repo):
        raise DonateError("--repo 는 소유자/저장소 꼴이다")
    if a.pack and (not a.pack.name.endswith(".jsonl.gz") or a.pack.exists()):
        raise DonateError(f"--pack 은 아직 없는 .jsonl.gz 파일이어야 한다: {a.pack.name}")


def cmd(a, *, runner=None, browser=None, stdin=None) -> tuple[dict, int]:
    """만들고, 보여 주고, 시킨 것만 한다. runner·browser·stdin 은 시험이 끼운다."""
    check_args(a)
    header, rows, notices = tip_bundle(a.tip, a.case_no, a.law) if a.tip is not None else run_bundle(a.run, a.ids)
    title = title_of(header, rows)
    by_url = a.issue_url or a.open
    long_body = issue_body(header, rows, len, BODY_LIMIT)
    short_body = issue_body(header, rows, lambda b: len(issue_url(a.repo, header["kind"], title, b)), URL_LIMIT) if by_url else None
    body = long_body if a.submit_gh or not by_url else short_body
    echo = say if a.json else print
    echo(f"----- 미리보기: 보낼 글 그대로 -----\n제목: {title}\n\n{body}----- 미리보기 끝 -----")
    out = {"kind": header["kind"], "license": LICENSE, "rows": len(rows), "redactions": header["redactions"], "pack": None, "issue_url": None, "sent": None, "notices": [*notices, *ADVICE]}
    for n in out["notices"]:
        echo(f"※ {n}")
    if a.pack:
        out["pack"] = {"file": a.pack.name, "bytes": write_pack(a.pack, header, rows)}
        if len(rows) > 1 or dump(rows[0]) not in body:
            out["notices"].append("파일에는 모든 행이 온전히 들어 있다. 미리보기에서 빠지거나 잘린 행이 있으면 남에게 주기 전에 gzip -dc 로 읽는다")
            echo(f"※ {out['notices'][-1]}")
    if by_url:
        out["issue_url"] = issue_url(a.repo, header["kind"], title, short_body)
    if not (a.submit_gh or a.open):
        return out, 0
    if not consent(a.yes, stdin or sys.stdin, a.repo):
        return out | {"sent": False}, 0
    if a.open:
        ok = bool((browser or open_browser)(out["issue_url"]))
        return out | {"sent": ok, "result": "브라우저에 이슈 쓰기 화면을 열었다. 거기서 올려야 끝난다" if ok else "브라우저를 열지 못했다. 위의 주소를 직접 연다"}, int(not ok)
    ok, said = submit(a.repo, title, long_body, runner or run_gh)
    return out | {"sent": ok, "result": said}, int(not ok)


def show(out: dict) -> str:
    lines = [f"가린 것: {redaction_text(out['redactions'])}", f"라이선스: {out['license']}(공개 기여)"]
    if out["pack"]:
        lines.append(f"파일: {out['pack']['file']} ({out['pack']['bytes']:,}바이트, {out['rows']}행 모두)")
    if out["issue_url"]:
        lines.append(f"이슈 쓰기 주소:\n{out['issue_url']}")
    lines.append(out.get("result") or ("보내지 않았다" if out["sent"] is False else "아무 데도 보내지 않았다. 파일은 --pack, 주소는 --issue-url, 바로 보내기는 --submit-gh"))
    return "\n".join(lines)


def add_arguments(s) -> None:
    s.add_argument("run", nargs="?", type=pathlib.Path, help="run_ab 의 결과 폴더나 arm_b.jsonl")
    s.add_argument("--ids", help="문항 번호: 1,5,10-12")
    s.add_argument("--tip", help="판례변경·개정법·반례 한 줄 제보")
    s.add_argument("--case-no", help="제보에 붙일 사건번호")
    s.add_argument("--law", help="제보에 붙일 조문")
    s.add_argument("--pack", type=pathlib.Path, help="기여물을 이 .jsonl.gz 파일로 만든다")
    s.add_argument("--issue-url", action="store_true", help="내용을 채운 GitHub 이슈 쓰기 주소를 찍는다(열지 않는다)")
    way = s.add_mutually_exclusive_group()
    way.add_argument("--open", action="store_true", help="그 주소를 브라우저로 연다(확인을 받는다)")
    way.add_argument("--submit-gh", action="store_true", help="gh 로 이슈를 만든다(확인을 받는다)")
    s.add_argument("--repo", default=DEFAULT_REPO, help=f"이슈를 낼 저장소(기본 {DEFAULT_REPO})")
    s.add_argument("--yes", action="store_true", help="확인을 묻지 않는다. 미리보기는 그대로 찍는다")
