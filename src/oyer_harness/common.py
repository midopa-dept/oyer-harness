"""여러 모듈이 함께 쓰는 순수 함수: 정규화·인용 대조, 조문·사건번호 추출, 발문 극성, 용어 추출, 문항 안전 읽기.

표준 라이브러리만 쓴다. 정답 파일은 여기서도 읽지 않는다(읽는 곳은 score_ab.py 하나뿐).
"""

import functools
import hashlib
import json
import os
import pathlib
import re
import unicodedata

EXAM_CUTOFF = "2026-01-01"  # 회차를 고르지 않았을 때의 상한(제15회). 이 날 앞에 선고된 것만 근거로 쓴다


def in_time(day: str | None, cutoff: str) -> bool:
    """상한은 반열린 구간이다: 선고일 < cutoff. 상한 당일과 날짜를 모르는 것은 넣지 않는다."""
    return bool(day) and day < cutoff


# ---------- 해시 ----------


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def canon_json(obj) -> str:
    """열쇠 순서를 고정한 JSON 한 줄(해시·비교용)."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_text(path, text: str) -> None:
    """같은 폴더의 임시 파일에 쓰고 바꿔치기한다."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


# ---------- 데이터 폴더 ----------

ROOT_ENV = "OYER_DATA_ROOT"
ROOT_FILE = ".oyer-data-root"  # 저장소 최상위의 한 줄짜리 로컬 파일(git 에 넣지 않는다)


def find_data_root() -> pathlib.Path | None:
    """raw/·data/·corpus/·runs/ 가 든 폴더. 환경변수 → 저장소 최상위 로컬 파일 순서로 찾고, 없으면 None."""
    env = os.environ.get(ROOT_ENV)
    if env:
        return pathlib.Path(env).expanduser()
    f = pathlib.Path(__file__).resolve().parents[2] / ROOT_FILE
    if f.is_file():
        line = f.read_text(encoding="utf-8").strip()
        return pathlib.Path(line).expanduser() if line else None
    return None


def default_path(*parts: str) -> pathlib.Path:
    """데이터 폴더 아래 기본 경로. 데이터 폴더를 모르면 현재 폴더 기준."""
    return (find_data_root() or pathlib.Path(".")).joinpath(*parts)


# ---------- 정규화와 인용 대조 ----------


def ws_norm(s: str) -> str:
    return " ".join(str(s).split())


# 같은 구두점의 다른 글자만 하나로 모은다. 글자를 지우거나 숫자·한글을 바꾸지 않는다.
_PUNCT = str.maketrans({
    "“": '"', "”": '"', "„": '"', "＂": '"', "‘": "'", "’": "'", "‚": "'", "＇": "'", "`": "'", "´": "'",
    "·": "ㆍ", "‧": "ㆍ", "・": "ㆍ", "•": "ㆍ", "∙": "ㆍ", "⋅": "ㆍ", "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-",
    "∼": "~", "～": "~", "〜": "~", "｢": "「", "｣": "」", "，": ",", "．": ".", "：": ":", "；": ";", "（": "(", "）": ")", "…": "...",
})
_TRIM = " \"'「」『』.,"
QUOTE_MIN = 8  # 정규화한 인용이 이보다 짧으면 어디에나 있을 수 있어 근거로 치지 않는다


def textnorm(s: str) -> str:
    """NFC → 구두점 통일 → 공백 제거."""
    return "".join(unicodedata.normalize("NFC", str(s)).translate(_PUNCT).split())


def _norm_map(s: str) -> tuple[str, list[int]]:
    out, pos = [], []
    for i, ch in enumerate(s):
        for c in ch.translate(_PUNCT):
            if not c.isspace():
                out.append(c)
                pos.append(i)
    return "".join(out), pos


def quote_check(body: str, quote: str) -> dict:
    """quote 가 body 의 연속 부분문자열인지. ok 이면 span 은 (NFC 로 맞춘) body 의 [시작, 끝).

    level: exact(공백 차이만) · normalized(구두점 모양까지 맞춤) · mismatch · too_short · empty
    """
    b = unicodedata.normalize("NFC", str(body))
    q = unicodedata.normalize("NFC", str(quote or ""))
    nq = textnorm(q).strip(_TRIM)
    if not nq:
        return {"ok": False, "level": "empty", "span": None}
    if len(nq) < QUOTE_MIN:
        return {"ok": False, "level": "too_short", "span": None}
    nb, pos = _norm_map(b)
    i = nb.find(nq)
    if i < 0:
        return {"ok": False, "level": "mismatch", "span": None}
    level = "exact" if ws_norm(q).strip(_TRIM) in ws_norm(b) else "normalized"
    return {"ok": True, "level": level, "span": [pos[i], pos[i + len(nq) - 1] + 1]}


# ---------- 사건번호 ----------

_CASE_TYPES = sorted(
    {"가합", "가단", "가소", "나", "다", "다카", "라", "마", "그", "카", "카합", "카단", "카기", "머", "차", "자",
     "타경", "타기", "회합", "회단", "하합", "하단", "드", "드합", "드단", "르", "므", "므카", "브", "스", "으",
     "즈합", "즈단", "느합", "느단", "고합", "고단", "고정", "고약", "노", "도", "로", "모", "오", "보", "초", "초기",
     "구합", "구단", "누", "두", "허", "후", "아", "헌가", "헌나", "헌다", "헌라", "헌마", "헌바", "헌사", "헌아",
     "민상", "민공", "민재", "민항", "형상", "형공", "행상"}, key=lambda s: (-len(s), s))
_TYPES = "|".join(_CASE_TYPES)
# 사건번호 하나. 번호 안의 띄어쓰기('2025 다 32')는 연도가 네 자리일 때만 받는다(두 자리까지 받으면 '10 나 3' 같은 글도 걸린다)
_CASE = (r"(?:(?:19|20)\d\d\s*(?:" + _TYPES + r")\s*\d{1,7}|4[23]\d\d(?:" + _TYPES + r")\d{1,7}|(?<![가-힣])\d\d(?:" + _TYPES + r")\d{1,7})(?!\d)")
_CASE_TAG = r"(?:\s*[(（][가-힣ㆍ·,\s]{1,20}[)）])?"  # (병합)·(본소) 따위
# 앞 번호의 연도·부호를 줄인 병합 번호. 날짜·소수·금액·개수로 이어지는 수는 아니다
_CASE_BARE = (r"(?!(?:19|20)?\d\d\s*[.\-]\s*\d{1,2}(?!\d))\d{1,7}(?!\d|\.\d)"
              r"(?!(?:,\d{3})*(?:년|월|일|번|조|항|호|목|개|명|인의|만|억|천|원(?!심|고)|%|세|건|차|회|쪽|면|분의|배))")
_CASE_GROUP = (r"(?<!\d)" + _CASE + _CASE_TAG + r"(?:\s*(?:[,，、·ㆍ/]|및|와|과)\s*" + _CASE + _CASE_TAG
               + r"|\s*[,，、·ㆍ/]\s*" + _CASE_BARE + _CASE_TAG + ")*")
_CASE_GROUP_RE = re.compile(_CASE_GROUP)


def _nfc(s) -> str:
    return unicodedata.normalize("NFC", str(s or ""))


def _bundles(case_no: str) -> list[list[str]]:
    """사건번호 묶음. 연도·부호를 줄여 이은 번호는 앞 번호와 한 묶음(한 판결)이다."""
    out: list[list[str]] = []
    prefix = ""
    for part in re.split(r"[,，、·ㆍ/()（）]|및|와|과", re.sub(r"\s+", "", _nfc(case_no))):
        m = re.match(r"(\d{2,4}[가-힣]+)?(\d{1,7})(?!\d)", part)
        if m and m.group(1):
            prefix = m.group(1)
            out.append([prefix + m.group(2)])
        elif m and prefix:
            out[-1].append(prefix + m.group(2))
    return out


def case_list(case_no: str) -> list[str]:
    """병합 표기까지 편 사건번호. '2005다22701,22718' → ['2005다22701', '2005다22718']."""
    return list(dict.fromkeys(c for b in _bundles(case_no) for c in b))


def find_cases(text: str) -> list[str]:
    """글 속의 사건번호(중복 제거, 나온 순서). 띄어 쓴 번호는 붙이고 병합 약식은 편다: '2025 다 10, 30' → 2025다10·2025다30."""
    return list(dict.fromkeys(c for m in _CASE_GROUP_RE.finditer(_nfc(text)) for c in case_list(m[0])))


def joined_cases(text: str, known) -> set[str]:
    """known 의 번호와 병합 약식으로 묶여 있어 같은 날 선고된 것이 드러난 번호."""
    return {c for m in _CASE_GROUP_RE.finditer(_nfc(text)) for b in _bundles(m[0]) if len(b) > 1 and not known.isdisjoint(b) for c in b}


def case_pattern(cases) -> re.Pattern | None:
    """사건번호 가운데 하나라도 든 글을 찾는 식. 번호 안의 띄어쓰기는 무시하고 더 긴 번호의 일부와는 맞지 않는다."""
    alts = [r"\s*".join(map(re.escape, re.findall(r"\d+|[^\d]+", c))) for c in sorted(cases)]
    return re.compile(r"(?<!\d)(?:" + "|".join(alts) + r")(?!\d)") if alts else None


_cached_pattern = functools.lru_cache(maxsize=16)(case_pattern)


def names_late_case(text: str, blocked: frozenset = frozenset(), cutoff: str = EXAM_CUTOFF) -> bool:
    """상한 뒤에 선고된 사건번호가 든 글인가: 막은 번호, 글이 스스로 밝힌 선고일, 상한이 든 해부터 접수된 번호."""
    text = _nfc(text)
    found = find_cases(text)
    if not blocked.isdisjoint(found) or any(re.match(r"20\d\d", c) and c[:4] >= cutoff[:4] for c in found) or late_cases(text, cutoff):
        return True
    p = _cached_pattern(blocked)
    return bool(p and p.search(text))


_DAY = r"(?<!\d)(\d{4})\s*[.\-년]\s*(\d{1,2})\s*[.\-월]\s*(\d{1,2})(?!\d)"
_CASE_DAY_RE = re.compile("(" + _CASE_GROUP + r")(?:\s*등)?" + _CASE_TAG + r"(?:[\s,(]*|\s*(?:전원합의체\s*)?(?:판결|결정|사건)\s*\(\s*)" + _DAY)
_DAY_CASE_RE = re.compile(_DAY + r"\s*[.일]?\s*(?:선고|자|전원재판부)?\s*\(?\s*(" + _CASE_GROUP + ")")


def _late_day(y, m, d, cutoff: str) -> bool:
    return not in_time(f"{int(y):04d}-{int(m):02d}-{int(d):02d}", cutoff)


def late_cases(text: str, cutoff: str = EXAM_CUTOFF) -> set[str]:
    """글이 상한 뒤에 선고됐다고 적은 사건번호: '2020헌마1 등, 2026. 1. 29.' · '2026. 4. 10.자 2025마1' · '2026. 1. 29. 2020헌마1,2'."""
    text = _nfc(text)
    found = [(m[1], m[2], m[3], m[4]) for m in _CASE_DAY_RE.finditer(text)]
    found += [(m[4], m[1], m[2], m[3]) for m in _DAY_CASE_RE.finditer(text)]
    return {c for no, *day in found if _late_day(*day, cutoff) for c in case_list(no)}


# ---------- 조문에 붙은 결정 부기 ----------

_RULING = r"(?:위헌|헌법불합치|합헌|무효)"
# 사건번호 없이 적은 결정일: '[단순위헌, 2026. 1. 29., …]' · '2026. 1. 29. 헌법재판소에서 위헌 결정된'
_RULING_DAY_RES = (re.compile(_RULING + r"[^\d\[\]]{0,12}" + _DAY), re.compile(_DAY + r"\s*[.일]?\s*,?\s*(?:헌법재판소|헌재|대법원|선고|자\s|[가-힣]{0,2}" + _RULING + ")"))


def _late_note(text: str, blocked: frozenset, cutoff: str) -> bool:
    text = _nfc(text)
    return names_late_case(text, blocked, cutoff) or any(_late_day(*m.groups()[:3], cutoff) for p in _RULING_DAY_RES for m in p.finditer(text))


def _bracket_spans(text: str) -> list[tuple[int, int]]:
    """가장 바깥 대괄호 구간. 닫히지 않은 것은 그 줄 끝까지로 본다."""
    stack, spans = [], []
    for i, ch in enumerate(text):
        if ch in "[［〔":
            stack.append(i)
        elif ch in "]］〕" and stack:
            spans.append((stack.pop(), i + 1))
    spans += [(i, (text + "\n").index("\n", i)) for i in stack]
    out: list[tuple[int, int]] = []
    for a, b in sorted(spans, key=lambda s: (s[0], -s[1])):
        if not out or a >= out[-1][1]:
            out.append((a, b))
    return out


def strip_late_notes(text: str, cutoff: str = EXAM_CUTOFF, blocked: frozenset = frozenset()) -> tuple[str, list[str]]:
    """(상한 뒤 결정 부기를 뺀 조문, 뺀 토막들). 선고일이 상한 안인 부기와 개정 이력은 그대로 둔다.

    '[단순위헌, 2020헌마1,2024헌마2(병합), 2026. 1. 29, …]' 처럼 대괄호로 묶인 것은 통째로, 묶이지 않은 것은 그 문장을 뺀다.
    """
    if not any(y >= cutoff[:4] for y in re.findall(r"(?<!\d)\d{4}(?!\d)", text)) and not names_late_case(text, blocked, cutoff):
        return text, []
    removed: list[str] = []
    for a, b in reversed(_bracket_spans(text)):
        if _late_note(text[a:b], blocked, cutoff):
            removed.append(text[a:b])
            text = text[:a].rstrip() + text[b:]

    def sentence(m) -> str:
        if not _late_note(m[2], blocked, cutoff):
            return m[0]
        removed.append(m[2].strip())
        return m[1]

    # 문장 앞에 붙은 <개정 …>·[전문개정 …] 은 문장이 아니므로 남긴다
    text = re.sub(r"((?:[ \t]*[\[<［〔][^\n\[\]<>]*[\]>］〕])*)([^\n]+?(?:다\.(?=\s|$)|$))", sentence, text, flags=re.M)
    return (text.strip() if removed else text), removed[::-1]


# ---------- 법령 이름과 조문 인용 ----------

LAW_ALIASES = {
    "제조물책임법": "제조물 책임법",
    "부동산실명제법": "부동산 실권리자명의 등기에 관한 법률",
    "주임법": "주택임대차보호법",
    "상임법": "상가건물 임대차보호법",
    "민소법": "민사소송법",
    "민집법": "민사집행법",
    "형소법": "형사소송법",
    "동산채권담보법": "동산ㆍ채권 등의 담보에 관한 법률",
    "가족관계등록법": "가족관계의 등록 등에 관한 법률",
    "부동산실명법": "부동산 실권리자명의 등기에 관한 법률",
    "부동산 실명법": "부동산 실권리자명의 등기에 관한 법률",
    "부동산실권리자명의등기에관한법률": "부동산 실권리자명의 등기에 관한 법률",
    "집합건물법": "집합건물의 소유 및 관리에 관한 법률",
    "상가임대차법": "상가건물 임대차보호법",
    "상가건물임대차보호법": "상가건물 임대차보호법",
    "가등기담보법": "가등기담보 등에 관한 법률",
    "약관규제법": "약관의 규제에 관한 법률",
    "채무자회생법": "채무자 회생 및 파산에 관한 법률",
    "자동차손배법": "자동차손해배상 보장법",
    "자동차손해배상보장법": "자동차손해배상 보장법",
    "인지법": "민사소송 등 인지법",
    "소송촉진법": "소송촉진 등에 관한 특례법",
    "헌법": "대한민국헌법",
    "청소년성보호법": "아동ㆍ청소년의 성보호에 관한 법률",
    "성폭력처벌법": "성폭력범죄의 처벌 등에 관한 특례법",
}
KNOWN_LAWS = [
    "민법", "민사소송법", "상법", "민사집행법", "주택임대차보호법", "상가건물 임대차보호법",
    "부동산 실권리자명의 등기에 관한 법률", "집합건물의 소유 및 관리에 관한 법률", "가등기담보 등에 관한 법률",
    "이자제한법", "약관의 규제에 관한 법률", "어음법", "수표법", "가사소송법", "채무자 회생 및 파산에 관한 법률",
    "국가배상법", "자동차손해배상 보장법", "제조물 책임법", "신원보증법", "부동산등기법", "공탁법",
    "민사소송 등 인지법", "소송촉진 등에 관한 특례법", "법원조직법", "민사조정법", "형법", "형사소송법", "대한민국헌법",
    "헌법재판소법", "행정소송법", "행정심판법", "행정절차법", "행정기본법", "지방자치법", "국가재정법", "국가공무원법",
    "질서위반행위규제법", "주민투표법", "주민소환에 관한 법률", "행정조사기본법", "공직선거법", "국회법", "정당법",
    "근로기준법", "근로기준법 시행령", "노동조합 및 노동관계조정법", "국세기본법", "국민건강보험법",
    "근로자퇴직급여 보장법", "주택임대차보호법 시행령", "상가건물 임대차보호법 시행령", "도로교통법",
    "교통사고처리 특례법", "폭력행위 등 처벌에 관한 법률", "특정범죄 가중처벌 등에 관한 법률",
    "특정경제범죄 가중처벌 등에 관한 법률", "성폭력범죄의 처벌 등에 관한 특례법",
    "아동ㆍ청소년의 성보호에 관한 법률", "조세특례제한법", "변호사법", "외국법자문사법", "신탁법",
    "국제사법", "동산ㆍ채권 등의 담보에 관한 법률", "보증인 보호를 위한 특별법", "실화책임에 관한 법률",
    "가족관계의 등록 등에 관한 법률",
]
SUBJECT_LAWS = {
    "형사법": frozenset({"형법", "형사소송법", "도로교통법", "교통사고처리 특례법", "폭력행위 등 처벌에 관한 법률",
                     "특정범죄 가중처벌 등에 관한 법률", "특정경제범죄 가중처벌 등에 관한 법률",
                     "성폭력범죄의 처벌 등에 관한 특례법", "아동ㆍ청소년의 성보호에 관한 법률"}),
    "공법": frozenset({"대한민국헌법", "헌법재판소법", "국회법", "정당법", "공직선거법", "행정소송법", "행정심판법",
                    "행정절차법", "행정기본법", "지방자치법", "국가재정법", "국가공무원법", "질서위반행위규제법",
                    "주민투표법", "주민소환에 관한 법률", "행정조사기본법", "국민투표법", "정부조직법", "감사원법", "계엄법"}),
}


def law_domain(law: str) -> str:
    """형사법·공법으로 뚜렷한 법이 아니면 민사법."""
    return next((s for s, names in SUBJECT_LAWS.items() if law in names), "민사법")


_LAW_NAMES = sorted(set(KNOWN_LAWS) | set(LAW_ALIASES), key=lambda s: (-len(s), s))
_REF_RE = re.compile(
    r"(?P<skip>(?:정관|규약|약관|계약서?|단체협약|취업규칙)\s?제\s?\d{1,4}\s?조(?:\s?의\s?\d{1,2})?)"  # 법령이 아닌 문서의 조
    r"|[｢「](?P<quoted>[^｣」\n]{2,60})[｣」]"
    r"|(?P<same>(?:같은|동)\s?법)(?![가-힣]*률)"
    r"|(?<![가-힣])(?P<law>" + "|".join(re.escape(x) for x in _LAW_NAMES) + r")(?![가-힣]*법)"
    r"|제\s?(?P<list>\d{1,4}(?:\s?[·ㆍ,]\s?\d{1,4})+)\s?조"
    r"|제\s?(?P<num>\d{1,4})\s?조(?:\s?의\s?(?P<br>\d{1,2}))?(?!\s?원)"
    r"(?:\s*[–\-~∼]\s*(?:제\s?)?(?P<to>\d{1,4})\s?조)?"
    r"(?P<para>\s?제\s?\d{1,2}\s?항|\s?[①-⑳])?"
)


def canon_law(name: str) -> str:
    n = ws_norm(name).replace("·", "ㆍ")
    return LAW_ALIASES.get(n, n)


def article_label(num: int, branch: int = 0) -> str:
    return f"제{num}조" + (f"의{branch}" if branch else "")


def statute_refs(text: str, default_law: str | None = None) -> list[dict]:
    """조문 인용 목록 [{law, article, paragraph}] — 법 이름이 앞에 없으면 가장 가까운 앞 법(없으면 default_law)."""
    law = default_law
    out: list[dict] = []
    seen = set()

    def add(num, branch, para):
        art = article_label(num, branch)
        key = (law, art, para)
        if key not in seen:
            seen.add(key)
            out.append({"law": law, "article": art, "paragraph": para})

    skipped: set[str] = set()
    for m in _REF_RE.finditer(text or ""):
        if m.group("skip"):
            skipped.add(re.sub(r"\s", "", m.group("skip"))[len(re.match(r"[가-힣]+?(?=\s?제)", m.group("skip")).group(0)):])
        elif m.group("quoted"):
            law = canon_law(m.group("quoted"))
        elif m.group("law"):
            law = canon_law(m.group("law"))
        elif m.group("list"):
            for n in re.findall(r"\d+", m.group("list")):
                add(int(n), 0, None)
        elif m.group("num"):
            n, b = int(m.group("num")), int(m.group("br") or 0)
            para = m.group("para")
            if para:
                para = para.strip()
                if "①" <= para <= "⑳":
                    para = f"제{ord(para) - ord('①') + 1}항"
                para = re.sub(r"\s", "", para)
            add(n, b, para or None)
            if m.group("to") and n < int(m.group("to")) <= n + 40:
                for k in range(n + 1, int(m.group("to")) + 1):
                    add(k, 0, None)
    return [r for r in out if r["article"] not in skipped]


def format_ref(r: dict) -> str:
    return " ".join(x for x in (r["law"] or "(법령 미상)", r["article"], r["paragraph"]) if x)


def law_mentions(text: str) -> list[str]:
    """조문 번호 없이 이름만 나온 법령까지."""
    out = []
    for m in _REF_RE.finditer(text or ""):
        n = m.group("quoted") or m.group("law")
        if n:
            out.append(canon_law(n))
    return list(dict.fromkeys(out))


# ---------- 발문 극성 ----------

_BOX_TITLE = r"(?:보\s*기|자\s*료|사\s*례)"
_BOX_OPEN = rf"[\[<〈]\s*{_BOX_TITLE}\s*[\]>〉]"
_BOX_RE = re.compile(rf"{_BOX_OPEN}(?:(?!{_BOX_OPEN}).)*?[\[<〈]\s*/\s*{_BOX_TITLE}\s*[\]>〉]", re.S)
_QUOTED = re.compile(r'''"[^"]*"|'[^']*'|“[^”]*”|‘[^’]*’|「[^」]*」''')


def ask_sentence(stem_text: str) -> str:
    """'…것은?' 발문 한 문장."""
    outside = _BOX_RE.sub("\n", stem_text)
    outside = _QUOTED.sub(lambda m: " " if "?" in m[0] else m[0], outside)
    # 닫는 표지가 없는 상자. '다음 <보기> 중'처럼 문장 안에 든 말은 남긴다.
    first, *boxes = re.split(rf"(?m)^[ \t]*{_BOX_OPEN}[ \t]*\r?$|(?<=\?)\s*{_BOX_OPEN}", outside)
    kept = [first]
    for box in boxes:
        # 공통지문 다음 빈 줄부터 발문이 올 수 있다. 항목·참조 조문은 단락 전체를 뺀다.
        rest = re.split(r"\r?\n[ \t]*\r?\n", box)[1:]
        kept.extend(p for p in rest if not re.match(r"\s*(?:[ㄱ-ㅎ]\s*\.|\*\s*참조)", p))
    outside = re.sub(r"(?m)^[ \t]*[ㄱ-ㅎ]\.[ \t]+.*$", "", "\n".join(kept))
    asks = re.findall(r'''[^?\n]*\?(?!["”’」'])''', outside)
    if not asks:
        raise ValueError(f"발문을 찾지 못했다: {stem_text[:60]!r}")
    words = r"것|고르|개수|경우|사례|설명|입장|견해|내용|죄책|효력|결과|연결|짝|조합|자는|무엇|몇"
    return next((a.strip() for a in reversed(asks) if re.search(words, a)), asks[-1].strip())


def classify_ask(stem_text: str) -> tuple[str, str | None]:
    """(극성, 조합형 세부). 극성은 correct·incorrect·combo, 세부는 ox_matrix·select_*·count_*."""
    ask = ask_sentence(stem_text)
    if re.search(r"\(○\).*\(×\)", ask):
        return "combo", "ox_matrix"
    neg = re.search(r"(?:옳|타당하|적절하)지\s*(?:않은|아니한)|(?:부합하|맞)지\s*(?:않는|아니하는)"
                    r"|않는\s*것|아닌\s*것|틀린|잘못된|없는\s*것", ask)
    if re.search(r"모두\s*(고른|고르)", ask) or (re.search(r"만으로\s*(?:올?바르게\s*)?(묶은|짝지은|고른|연결한)", ask) and statements(stem_text)):
        return "combo", "select_incorrect" if neg else "select_correct"
    if re.search(r"올바르게\s*조합|바르게\s*(조합|연결|짝)", ask):
        return "combo", "ox_matrix"
    if re.search(r"개수|몇\s*개", ask):
        return "combo", "count_incorrect" if neg else "count_correct"
    return ("incorrect" if neg else "correct"), None


def combo_option(text: str, kind: str):
    """조합형 선지를 읽는다: ox_matrix → {'ㄱ': 'O', …}, select_* → 집합, count_* → 수. 읽지 못하면 None."""
    if kind == "ox_matrix":
        pairs = re.findall(r"([ㄱ-ㅎ])\s*[(（]\s*([○OoＯ〇×XxＸ✕])\s*[)）]", text)
        return {k: "O" if v in "○OoＯ〇" else "X" for k, v in pairs} or None
    if kind.startswith("select"):
        return frozenset(re.findall(r"[ㄱ-ㅎ]", text)) or None
    m = re.search(r"\d+", text)
    return int(m.group()) if m else (0 if "없" in text else None)


# ---------- 용어 추출(형태소 분석기 없이: 어절에서 조사·어미를 떼어 낸다) ----------

_SUFFIXES = sorted({
    "으로부터", "에게서", "에서는", "에서의", "에게는", "으로서", "으로써", "이라고", "이라는", "라고", "라는", "에서", "에게",
    "부터", "까지", "으로", "로서", "로써", "에는", "에도", "에의", "과의", "와의", "이나", "이고", "이며", "이라", "마다", "조차",
    "하는", "하여", "하고", "하지", "하게", "하면", "하더라도", "하였다면", "하였다", "하였더라도", "하였고", "하였으나", "한다면", "한다",
    "된다", "되는", "되어", "되었다", "되었다면", "되지", "되고", "되면", "됨에", "된", "되었더라도", "하기로", "하기", "하도록",
    "하므로", "하였는데", "하려는", "하려면", "할", "한", "함", "해", "인", "임", "적", "을", "를", "이", "가", "은", "는", "의", "에",
    "도", "로", "와", "과", "만", "나",
}, key=lambda s: (-len(s), s))
_STOP = frozenset("""
경우 있다 없다 있는 없는 대한 대하여 관한 관하여 위하여 위한 따라 따른 의하여 의한 때에 때에는 때 것 것은 것이 것을 설명 옳은 옳지 않은
않는 않는다 않다 다툼 판례 지문 독립적 모두 고른 올바르게 조합 그 이 위 및 또는 그러나 그리고 다만 만약 해당 특별 사정 이상 이하 이후
이전 당시 사실 이유 청구 주장 제기 가능 여부 아니 아니다 아니하 수 있 없 한다 된다 하여야 하여도 한하여 관계 상대방 이러 그러 어떠 각각
경우에 경우에는 경우에도 있어서 있으며 있고 있으나 없으며 없고 대해 통해 통하여 특별한 사정이 볼 보아 보아야 본다 말하 인정 포함 갑 을 병 정
에게 인한 인하여 하는 하여 하고 하지 이를 소를 소가 소의 것으 사이 자신 자기 하더라 전에 후에 내에 없이 않고 이는 이에 그에 그와 못한 못한다 부분 내용 되어 되지
되는 등의 등을 조의 항에 알지 마쳐 마친 으로 로부터 대해서 받은 함께 다음 기하여 이루어진 주었고 수는 아니라 아닌 있다고 위해서 자에게 자가 간의 있는데 당연히 구할 구하 정한
갖추지 나머지 날로 것처럼 있었고 있었던 가서야 비로소 사정만 시에 가지고 알면서 어떤 직접 이미 계속 같은 다른 사람 원을 미친다 심판결 구체 상당 사건 필요 특정 각자 전원
""".split())


# 끝 글자가 조사처럼 보이지만 떼면 안 되는 명사
_NOUN_END = tuple("""양도 매도 인도 한도 정도 제도 책임 위임 선임 해임 담임 대가 인가 허가 평가 정관 자의 이의 합의 결의 고의 선의 악의 명의 동의 주의 협의
분할 관할 제한 권한 기한 확인 승인 부인 상인 법인 본인 타인 추인 대리인 관리인 발기인 인수인 상속인 보증인 매수인 매도인 임차인 임대인 양수인 양도인 목적 사의 행위
이자 이행 이전 이익 하자 하도 경과 효과 결과 부과 통과 의사 의무
손해 피해 침해 방해 화해 상해 오해 재해 이해""".split())


def stem(token: str) -> str:
    """조사·어미를 최대 두 번 떼되 두 글자는 남긴다."""
    for _ in range(2):
        if token.endswith(_NOUN_END):
            break
        for suf in _SUFFIXES:
            if token.endswith(suf) and len(token) - len(suf) >= 2:
                token = token[: -len(suf)]
                break
        else:
            break
    return token


# 활용형 동사·형용사는 검색어로 쓰지 않는다
_VERB_RE = re.compile(r"하였|되었|했|았|었|였|겠|하여|되어|하고|되고|받고|다고|다면|라면|라고|하게|하거|되거|이거|인데|는데|는바|지만|어야|여야|아야|는다|이란|처럼|없|있|않|못"
                      r"|하면|되면|지고|하던|려고|면서|므로|므$|이므|려면|도록|뿐$|수록|지는|지도|기로")


def terms(text: str, limit: int = 24) -> list[str]:
    """검색어: 어간(2글자 이상)을 나온 순서로 모은 뒤, 자주 나온 것·긴 것부터 limit 개."""
    count: dict[str, int] = {}
    first: dict[str, int] = {}
    for i, tok in enumerate(re.findall(r"[가-힣]{2,}", text or "")):
        if tok in _STOP or _VERB_RE.search(tok):
            continue
        s = stem(tok)
        if s in _STOP or len(s) < 2:
            continue
        count[s] = count.get(s, 0) + 1
        first.setdefault(s, i)
    return sorted(count, key=lambda s: (-min(len(s), 6), -count[s], first[s]))[:limit]


# ---------- 문항 안전 읽기 ----------

QUESTION_KEYS = frozenset({"q_num", "exam", "subject", "sub_area", "stem", "options", "polarity", "cited_statutes", "cited_cases"})


class LeakError(ValueError):
    """정답이 섞였을 수 있는 입력."""


def load_questions(path) -> list[dict]:
    """문항 JSONL. 허용한 칸만 받는다 — 모르는 칸(정답 등)이 하나라도 있으면 읽지 않고 멈춘다."""
    p = pathlib.Path(path)
    if "answer" in p.name.lower() or "정답" in p.name:
        raise LeakError(f"정답 파일로 보이는 이름은 읽지 않는다: {p.name}")
    out = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        q = json.loads(line)
        extra = set(q) - QUESTION_KEYS
        if extra:
            raise LeakError(f"{p.name}:{i} 허용하지 않은 칸: {sorted(extra)}")
        if set(q["options"]) != {"1", "2", "3", "4", "5"}:
            raise ValueError(f"{p.name}:{i} 선지가 1..5 가 아니다")
        out.append(q)
    return out


STATEMENT_RE = re.compile(r"^\s*([ㄱ-ㅎ])\s*\.\s*(.+)$")


def statements(stem_text: str) -> dict[str, str]:
    """<보기>의 ㄱ·ㄴ·ㄷ 지문."""
    out: dict[str, str] = {}
    cur = None
    for line in stem_text.split("\n"):
        m = STATEMENT_RE.match(line)
        if m:
            cur = m.group(1)
            out[cur] = m.group(2).strip()
        elif line.startswith("["):
            cur = None
        elif cur and line.strip():
            out[cur] += " " + line.strip()
    return out
