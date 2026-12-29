"""판결문의 구조와 낱말: 절·의견·문장 나누기, 청크, 참조조문·판례변경 읽기, 형태소 토큰. DB 를 만들지 않고 모델을 부르지 않는다.

청크는 본문을 복사하지 않고 [start, stop) 만 적는다. 인용 대조는 본문 전체에 한다.
형태소 분석기는 kiwipiepy(Apache-2.0). 없이 쓰면 저장소의 규칙 어간만 쓴다. 어느 쪽으로 만들었는지 색인에 적고, 조회할 때 같은 것을 쓴다.
"""

import collections
import itertools
import re
import typing

from .common import _CASE_GROUP_RE, LAW_ALIASES, canon_law, find_cases, stem

VERSION = "v0.3a-2"

# ---------- 형태소 분석 ----------

# 판결문 어디에나 있어 뜻을 가르지 못하는 말. 색인과 질의에서 똑같이 뺀다
STOP = frozenset("""대법원 판결 결정 선고 참조 경우 때 것 수 등 이 그 저 바 위 자 점 중 뿐 데 말 하다 되다 있다 없다 않다 대하다 관하다 따르다 의하다 위하다 보다 같다 이르다
통하다 들다 아니다 이러하다 그러하다 가지다 받다 이유 상고 상고이유 원심 원심판결 사건 사안 판단 법리 취지 여부 사정 부분 내용 이하 이상 해당 관련 각 및 또는 그러므로 따라서""".split())
CASE_RE = _CASE_GROUP_RE
ARTICLE_RE = re.compile(r"제\s?(\d{1,4})\s?조(?:\s?의\s?(\d{1,2})(?!\d|항|호))?")
WORD_RE = re.compile(r"[가-힣]{2,}|\d+[가-힣]+|[A-Za-z][A-Za-z0-9]+")
RUN_TAGS = frozenset({"NNG", "NNP", "NNB", "NR", "SN", "SL", "SH", "XPN", "XSN", "XR"})
NOUN_TAGS = frozenset({"NNG", "NNP", "XR", "SL", "SH"})
LOOSE_SUFFIXES = frozenset("적 성 화 상 간 별 당 들 분 측".split())
RUN_MAX = 14  # 이보다 긴 합성어는 붙인 꼴을 만들지 않는다

squash = lambda s: re.sub(r"[^가-힣A-Za-z0-9]", "", s)  # noqa: E731


def specials(text: str) -> tuple[str, list[str]]:
    """사건번호와 조문 번호는 분석기에 맡기지 않고 한 낱말로 뽑는다. (나머지 글, 낱말)."""
    out: list[str] = []

    def case(m):
        out.extend(find_cases(m[0]))
        return " " * len(m[0])

    def article(m):
        out.append(f"제{int(m[1])}조" + (f"의{int(m[2])}" if m[2] else ""))
        return " " * len(m[0])

    return ARTICLE_RE.sub(article, CASE_RE.sub(case, text)), out


class Tokenizer:
    """글 → 색인 낱말. kiwi 는 형태소와 붙은 명사를, 규칙 어간은 어절마다 조사·어미를 뗀 꼴을 낸다."""

    def __init__(self, *, use_kiwi: bool = True, words: dict[str, list[str]] | None = None, workers: int = 4):
        self.words = dict(words or {})  # 사용자 사전: 낱말 → 그 낱말의 조각
        self.kiwi = None
        self.name = "rule-stem"
        if use_kiwi:
            import kiwipiepy
            self.kiwi = kiwipiepy.Kiwi(num_workers=workers)
            self.name = f"kiwipiepy {kiwipiepy.__version__}"
            for w in self.words:
                self.kiwi.add_user_word(w, "NNP" if w in LAW_ALIASES or re.search(r"[ㆍ\s]", w) else "NNG")
        self._law = {squash(k): squash(v) for k, v in LAW_ALIASES.items()}
        self._parts = {squash(w): p for w, p in self.words.items()}

    def _runs(self, toks) -> typing.Iterator[list]:
        """띄어쓰기 없이 이어진 명사류 묶음."""
        run: list = []
        for t in toks:
            if t.tag in RUN_TAGS and (not run or run[-1].start + run[-1].len == t.start):
                run.append(t)
                continue
            if run:
                yield run
            run = [t] if t.tag in RUN_TAGS else []
        if run:
            yield run

    @staticmethod
    def _units(run) -> list[str]:
        """묶음 속의 명사. 접두사·접미사는 붙인다: 소유+권 → 소유권. 뜻이 그대로인 접미사(적·성·화…)면 뗀 꼴도 함께 낸다."""
        out: list[str] = []
        prefix = ""
        noun = False  # 바로 앞이 명사인가
        for t in run:
            w = squash(t.form)
            if t.tag == "XPN":
                prefix, noun = w, False
            elif t.tag == "XSN" and noun:
                if w in LOOSE_SUFFIXES:
                    out.append(out[-1])
                out[-1] += w
            elif t.tag in NOUN_TAGS:
                out.append(prefix + w)
                prefix, noun = "", True
            else:
                prefix, noun = "", False
        return out

    def _kiwi_tokens(self, text: str, toks) -> list[str]:
        out: list[str] = []
        covered: set[str] = set()
        for t in toks:
            tag = t.tag.split("-")[0]
            if tag in ("VV", "VA"):
                out.append(t.form + "다")
        for run in self._runs(toks):
            for w in self._units(run):
                out += [self._law.get(w, w), *self._parts.get(w, ())]
                covered.add(w)
            if len(run) > 1 and any(t.tag in NOUN_TAGS or t.tag == "SN" for t in run):
                w = squash("".join(t.form for t in run))
                if 2 <= len(w) <= RUN_MAX and w not in covered:
                    out.append(w)
                    covered.add(w)
        # 원형 어절 병기: 분석기가 명사로 살리지 못한 어절도 조사만 뗀 꼴로 남긴다
        for m in re.finditer(r"[가-힣]{3,}", text):
            w = stem(m[0])
            if len(w) >= 3 and w not in covered and not re.search(r"[다고며여어서면지은는을를]$", w):
                out.append(w)
        return out

    def _rule_tokens(self, text: str) -> list[str]:
        out = []
        for m in WORD_RE.finditer(text):
            w = stem(m[0])
            out.append(self._law.get(w, w))
        return out

    def many(self, texts: typing.Iterable[str]) -> typing.Iterator[list[str]]:
        """차례를 지켜 하나씩 낸다. 몇 만 건도 한꺼번에 올리지 않는다."""
        it = iter(texts)
        while batch := list(itertools.islice(it, 1000)):
            pre = [specials(t) for t in batch]
            analyzed = self.kiwi.tokenize([p for p, _ in pre]) if self.kiwi else [None] * len(pre)
            for (plain, special), toks in zip(pre, analyzed):
                words = self._kiwi_tokens(plain, toks) if self.kiwi else self._rule_tokens(plain)
                yield special + [w for w in words if len(w) > 1 and w not in STOP]

    def __call__(self, text: str) -> list[str]:
        return next(self.many([text]))


def user_words(db) -> dict[str, list[str]]:
    """사용자 사전을 DB 에서 만든다: 법령 이름과 약칭, 그리고 조문 제목이나 판시사항에 되풀이되는 합성 명사. {낱말: 조각}."""
    laws = {r[0] for r in db.execute("SELECT DISTINCT law FROM statutes")} | set(LAW_ALIASES) | set(LAW_ALIASES.values())
    base = Tokenizer()
    titles: collections.Counter = collections.Counter()
    holdings: collections.Counter = collections.Counter()
    for sql, n in (("SELECT title FROM statutes WHERE title IS NOT NULL ORDER BY id", titles), ("SELECT holdings FROM precedents WHERE holdings IS NOT NULL ORDER BY id", holdings)):
        texts = (specials(r[0])[0] for r in db.execute(sql))
        for toks in base.kiwi.tokenize(texts):
            n.update({(squash("".join(t.form for t in run)), tuple(w for w in base._units(run) if len(w) > 1))
                      for run in base._runs(toks) if len(run) > 1 and all(t.tag in NOUN_TAGS | {"XPN", "XSN"} for t in run)})
    nouns: dict[str, list[str]] = {}
    for (w, parts), k in sorted((titles + holdings).items(), key=lambda x: (-x[1], x[0])):
        if re.fullmatch(r"[가-힣]{3,10}", w) and (holdings[w, parts] >= 5 or titles[w, parts] and k >= 3):
            nouns.setdefault(w, [p for p in parts if p != w and p not in STOP])
    return {**{w: [] for w in sorted(laws)}, **{w: nouns[w] for w in sorted(nouns) if w not in laws}}


# ---------- 판결문 구조 ----------

SEC_RE = re.compile(r"^【\s*(판시사항|판결요지|결정요지|참조조문|참조판례|전\s*문)\s*】[ \t]*$", re.M)
WHY_RE = re.compile(r"【\s*이\s*유\s*】")
ITEM_RE = re.compile(r"^\s*\[(\d{1,2})\]", re.M)
TITLE_RE = re.compile(r"\A#[^\n]*\[[^\]\n]*전원합의체[^\]\n]*\]\s*$", re.M)
_OP = r"(?:반대|별개|보충|다수|소수)?의견"
_NOTE = r"(?:\s*\([^\n]{0,80}\))?"
# 이유 안에서 다른 의견이 시작하는 제목 줄. '…반대의견이 있는 외에는' 같은 문장과 '가. 반대의견의 요지' 같은 소제목은 아니다
OPINION_LINE_RE = re.compile(
    r"^[ \t]*(?:\d{1,2}\s*\.\s*|[가-힣]\.\s*)?(?P<label>[^\n]{0,200}?대법관[^\n]{0,200}?" + _OP + r"|(?<=\.\s)(?:(?:다수|반대|별개)의견에 대한 )?(?:반대|별개|보충)의견)"
    + _NOTE + r"\s*(?:은 다음과 같다|이다|은)?\s*[.:]?[ \t]*$", re.M)
# 요지 안의 의견 표시: [다수의견] · [대법관 …의 반대의견] · (소수의견1)
OPINION_TAG_RE = re.compile(r"[\[［(（]\s*(?P<label>(?:다수|반대|별개|보충|소수)의견\s?\d?|(?:[^\[\]［］()\n]{0,120}?대법관)[^\[\]［］()\n]{0,200}?의견\s?\d?)\s*[\]］)）]")
CHUNK_MIN, CHUNK_MAX = 600, 1200
# 헌법재판소 결정. 대법원 판결에는 쓰지 않는다(머리 줄로 가른다)
CC_SEC_RE = re.compile(r"^【\s*(판시사항|판결요지|결정요지|참조조문|참조판례|심판대상조문|전\s*문)\s*】[ \t]*$", re.M)
CC_WHY_RE = re.compile(r"【\s*이\s*유\s*】|^[ \t]*이[ \t]*유[ \t]*$", re.M)
CC_KINDS = r"(?:법정|다수|반대|별개|보충|소수|헌법불합치|한정위헌|한정합헌|단순위헌|일부위헌|위헌|합헌|인용|기각|각하)"
CC_OPINION_LINE_RE = re.compile(
    r"^[ \t]*(?:\d{1,2}\s*\.\s*|[가-힣]\.\s*)?[\[［]?(?P<label>[^\n\[\]]{0,200}?재판관[^\n\[\]]{0,200}?" + CC_KINDS + r"?의견"
    r"|(?<=\.\s)(?:" + CC_KINDS + r"의견에 대한 )?" + CC_KINDS + r"의견)" + _NOTE + r"[\]］]?\s*(?:은 다음과 같다|이다|은)?\s*[.:]?[ \t]*$", re.M)
CC_OPINION_TAG_RE = re.compile(r"[\[［(（]\s*(?P<label>" + CC_KINDS + r"의견\s?\d?|(?:[^\[\]［］()\n]{0,120}?재판관)[^\[\]［］()\n]{0,200}?의견\s?\d?)\s*[\]］)）]")
CC_NOT_HEADING = re.compile(r"전원|일치|관여")  # '재판관 전원의 일치된 의견이다' 는 의견 제목이 아니다
CC_MAIN = ("법정의견", "다수의견")


def trim(body: str, a: int, b: int) -> tuple[int, int]:
    while a < b and body[a].isspace():
        a += 1
    while b > a and body[b - 1].isspace():
        b -= 1
    return a, b


def sections(body: str) -> dict[str, tuple[int, int]]:
    """{판시사항·판결요지·참조조문·참조판례·이유: (시작, 끝)}. 구역 표시가 없는 글은 통째로 이유로 본다.

    헌재 결정(머리 줄이 '[헌법재판소 …]')이면 【심판대상조문】도 구역으로 읽고, 【이 유】 대신 홀로 선 '이 유' 줄도 이유의 시작으로 본다.
    """
    cc = is_cc_body(body)
    marks = list((CC_SEC_RE if cc else SEC_RE).finditer(body))
    out: dict[str, tuple[int, int]] = {}
    full = (0, len(body))
    for i, m in enumerate(marks):
        name = re.sub(r"\s", "", m[1]).replace("결정요지", "판결요지")
        if name == "전문":  # 전문이 마지막 구역이다
            full = (m.end(), len(body))
            break
        a, b = trim(body, m.end(), marks[i + 1].start() if i + 1 < len(marks) else len(body))
        if a < b:
            out.setdefault(name, (a, b))
    why = (CC_WHY_RE if cc else WHY_RE).search(body, *full)
    a, b = trim(body, why.end() if why else full[0], full[1])
    if a < b:
        out["이유"] = (a, b)
    return out


def opinion_of(label: str) -> str:
    """제목에서 마지막에 나온 의견이 그 부분의 의견이다: '반대의견에 대한 보충의견' → 보충의견."""
    kinds = re.findall(r"(반대|별개|보충|다수|소수)의견", label)
    last = kinds[-1] if kinds else "별개"  # '대법관 …의 의견' 은 결론을 같이하는 별개의견이다
    return {"소수": "반대"}.get(last, last) + "의견"


def opinion_label(label: str) -> str:
    """머리글에 적을 이름. 대법관 이름과 쟁점 설명은 빼고 무엇에 대한 의견인지만 남긴다."""
    m = re.search(r"(다수|반대|별개)의견(?:\s*\d)?에 대한", label)
    op = opinion_of(label)
    return f"{m[1]}의견에 대한 {op}" if m and op == "보충의견" else op


def split_reasoning(body: str, a: int, b: int, en_banc: bool) -> list[tuple[str, str, int, int]]:
    """[(의견, 머리글 이름, 시작, 끝)]. 전원합의체가 아니면 통째로 법정의견이다."""
    heads = [(m.start(), m["label"]) for m in OPINION_LINE_RE.finditer(body, a, b)] if en_banc else []
    heads = [(i, label) for i, label in heads if opinion_of(label) != "다수의견"]
    if not heads:
        return [("법정의견", "법정의견", a, b)]
    out = [("다수의견", "다수의견", a, heads[0][0])] if heads[0][0] > a else []
    for (i, label), j in zip(heads, [*(h[0] for h in heads[1:]), b]):
        out.append((opinion_of(label), opinion_label(label), i, j))
    return [(o, n, *trim(body, i, j)) for o, n, i, j in out if body[i:j].strip()]


def split_summary(body: str, a: int, b: int, main: str) -> list[tuple[int, str, str, int, int]]:
    """[(항목 번호, 의견, 머리글 이름, 시작, 끝)]. [1]·[2] 마다 나누고, 한 항목 안에 여러 의견이 있으면 다시 나눈다."""
    marks = [(m.start() + len(m[0]) - len(m[0].lstrip()), int(m[1])) for m in ITEM_RE.finditer(body, a, b)]
    items = [(n, i, j) for (i, n), j in zip(marks, [*(i for i, _ in marks[1:]), b])]
    if not marks or marks[0][0] > a:
        items.insert(0, (0, a, marks[0][0] if marks else b))
    out = []
    for n, i, j in items:
        tags = [m for m in OPINION_TAG_RE.finditer(body, i, j) if m.start() == i or body[m.start() - 1] in " \n\t]"]
        cuts = [(m.start(), m["label"]) for m in tags]
        if not cuts or body[i:cuts[0][0]].strip(" \n\t[]0123456789"):
            cuts.insert(0, (i, main))
        else:
            cuts[0] = (i, cuts[0][1])  # '[1] [다수의견]' 의 번호는 뒤 의견에 붙인다
        for (s, label), e in zip(cuts, [*(c[0] for c in cuts[1:]), j]):
            s, e = trim(body, s, e)
            if s < e:
                out.append((n, main if label == main else opinion_of(label), main if label == main else opinion_label(label), s, e))
    return out


def sentences(body: str, a: int, b: int) -> list[tuple[int, int, bool]]:
    """[(시작, 끝, 문단 끝인가)]. 문장은 '…다.' 나 '…참조).' 에서 끊는다. 한 문장이 CHUNK_MAX 를 넘으면 띄어쓰기에서 자른다."""
    out = []
    for line in re.compile(r"[^\n]+").finditer(body, a, b):
        i, end = trim(body, line.start(), line.end())
        cuts = [m.end() for m in re.compile(r"(?:다|\))[.]\s+").finditer(body, i, end)] + [end]
        for j in cuts:
            while j - i > CHUNK_MAX:
                k = body.rfind(" ", i + CHUNK_MIN, i + CHUNK_MAX)
                k = k + 1 if k > 0 else i + CHUNK_MAX
                out.append((*trim(body, i, k), False))
                i = k
            s, e = trim(body, i, j)
            if s < e:
                out.append((s, e, j == end))
            i = j
    return out


def pack(body: str, a: int, b: int) -> list[tuple[int, int]]:
    """문장을 600–1,200자 청크로 묶는다. 600자를 넘기면 문단 끝에서 끊고, 1,200자를 넘기 전에는 문장 끝에서 끊는다."""
    out: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    for s, e, para in sentences(body, a, b):
        if cur and e - cur[0] > CHUNK_MAX:
            out.append(cur)
            cur = None
        cur = (cur[0] if cur else s, e)
        if para and cur[1] - cur[0] >= CHUNK_MIN:
            out.append(cur)
            cur = None
    if cur:
        if out and cur[1] - out[-1][0] <= CHUNK_MAX:
            out[-1] = (out[-1][0], cur[1])
        else:
            out.append(cur)
    return out


def is_en_banc(body: str) -> bool:
    return bool(TITLE_RE.search(body.split("\n", 1)[0]))


def is_cc_body(body: str) -> bool:
    """머리 줄이 '# … [헌법재판소 …]' 인 글(cc_body 가 만든 헌재 결정)."""
    first = body[:400].split("\n", 1)[0]
    return first.startswith("# ") and "[헌법재판소 " in first


class Chunk(typing.NamedTuple):
    kind: str
    opinion: str
    label: str
    item: int  # 요지의 [n]. 없으면 0
    start: int
    stop: int


def chunk(body: str, en_banc: bool) -> list[Chunk]:
    sec = sections(body)
    why = split_reasoning(body, *sec["이유"], en_banc) if "이유" in sec else []
    main = "다수의견" if en_banc and (len({o for o, *_ in why}) > 1 or OPINION_TAG_RE.search(body, *sec.get("판결요지", (0, 0)))) else "법정의견"
    out = []
    if "판시사항" in sec:
        out.append(Chunk("판시사항", main, main, 0, *sec["판시사항"]))
    if "판결요지" in sec:
        out += [Chunk("판결요지", o, label, n, s, e) for n, o, label, s, e in split_summary(body, *sec["판결요지"], main)]
    for o, label, s, e in why:
        o, label = (main, main) if o == "법정의견" else (o, label)
        out += [Chunk("이유", o, label, 0, i, j) for i, j in pack(body, s, e)]
    return out


# ---------- 헌법재판소 결정의 구조 ----------


def cc_opinion_of(label: str) -> str:
    """제목에서 마지막에 나온 의견: '법정의견에 대한 보충의견' → 보충의견, '헌법불합치의견' → 헌법불합치의견. 이름만 있으면 별개의견."""
    kinds = re.findall(CC_KINDS + "의견", label)
    return {"소수의견": "반대의견"}.get(kinds[-1], kinds[-1]) if kinds else "별개의견"


def cc_opinion_label(label: str) -> str:
    m = re.search(r"(" + CC_KINDS + r")의견(?:\s*\d)?에 대한", label)
    op = cc_opinion_of(label)
    return f"{m[1]}의견에 대한 {op}" if m and op == "보충의견" else op


def _cc_heads(body: str, a: int, b: int) -> list[tuple[int, str]]:
    return [(m.start(), m["label"]) for m in CC_OPINION_LINE_RE.finditer(body, a, b) if not CC_NOT_HEADING.search(m["label"])]


def split_reasoning_cc(body: str, a: int, b: int) -> list[tuple[str, str, int, int]]:
    """[(의견, 머리글 이름, 시작, 끝)]. 첫 재판관 의견 제목 앞은 법정의견이다."""
    heads = [(i, label) for i, label in _cc_heads(body, a, b) if cc_opinion_of(label) not in CC_MAIN]
    if not heads:
        return [("법정의견", "법정의견", a, b)]
    out = [("법정의견", "법정의견", a, heads[0][0])] if heads[0][0] > a else []
    for (i, label), j in zip(heads, [*(h[0] for h in heads[1:]), b]):
        out.append((cc_opinion_of(label), cc_opinion_label(label), i, j))
    return [(o, n, *trim(body, i, j)) for o, n, i, j in out if body[i:j].strip()]


def split_summary_cc(body: str, a: int, b: int) -> list[tuple[int, str, str, int, int]]:
    """[(항목 번호, 의견, 머리글 이름, 시작, 끝)]. [1]·[2] 마다 나누고, 그 안의 [재판관 …의 반대의견] 꼬리표나 의견 제목 줄에서 다시 나눈다."""
    marks = [(m.start() + len(m[0]) - len(m[0].lstrip()), int(m[1])) for m in ITEM_RE.finditer(body, a, b)]
    items = [(n, i, j) for (i, n), j in zip(marks, [*(i for i, _ in marks[1:]), b])]
    if not marks or marks[0][0] > a:
        items.insert(0, (0, a, marks[0][0] if marks else b))
    out = []
    for n, i, j in items:
        tags = [(m.start(), m["label"]) for m in CC_OPINION_TAG_RE.finditer(body, i, j) if (m.start() == i or body[m.start() - 1] in " \n\t]")
                and not CC_NOT_HEADING.search(m["label"])]
        cuts = sorted(dict(tags + [x for x in _cc_heads(body, i, j) if x[0] > i]).items())
        if not cuts or body[i:cuts[0][0]].strip(" \n\t[]0123456789"):
            cuts.insert(0, (i, "법정의견"))
        else:
            cuts[0] = (i, cuts[0][1])
        for (s, label), e in zip(cuts, [*(c[0] for c in cuts[1:]), j]):
            s, e = trim(body, s, e)
            if s < e:
                op = cc_opinion_of(label)
                out.append((n, op, "법정의견" if op == "법정의견" else cc_opinion_label(label), s, e))
    return out


def chunk_cc(body: str) -> list[Chunk]:
    """판시사항 · 결정요지(항목·의견별) · 이유(법정의견과 재판관 의견별 600–1,200자)."""
    sec = sections(body)
    out = []
    if "판시사항" in sec:
        out.append(Chunk("판시사항", "법정의견", "법정의견", 0, *sec["판시사항"]))
    if "판결요지" in sec:  # sections 는 결정요지를 판결요지 이름으로 돌려준다
        out += [Chunk("결정요지", o, label, n, s, e) for n, o, label, s, e in split_summary_cc(body, *sec["판결요지"])]
    for o, label, s, e in split_reasoning_cc(body, *sec["이유"]) if "이유" in sec else ():
        out += [Chunk("이유", o, label, 0, i, j) for i, j in pack(body, s, e)]
    return out


# ---------- 참조조문·인용·변경 ----------


def parse_articles(text: str) -> dict[int, list[tuple[str, str]]]:
    """참조조문 → {항목 번호: [(법, 조)]}. 번호가 없으면 0. '구 ○○법(… 개정되기 전의 것)' 은 ○○법으로 적는다."""
    text = text or ""
    marks = [(m.start(), int(m[1])) for m in re.finditer(r"\[(\d{1,2})\]", text)] or [(0, 0)]
    out: dict[int, list[tuple[str, str]]] = {}
    for (i, n), j in zip(marks, [*(i for i, _ in marks[1:]), len(text)]):
        part = text[i:j]
        while (flat := re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", part)) != part:
            part = flat
        law = None
        got = out.setdefault(n, [])
        for piece in re.split(r"[,/;\n]", part):
            m = re.match(r"\s*(?:구\s+)?(?P<law>[^\d]*?)\s*제\s?(?P<n>\d{1,4})\s?조(?:\s?의\s?(?P<b>\d{1,2}))?", piece)
            if not m:
                continue
            name = " ".join(m["law"].split())
            if name and not re.fullmatch(r"(?:같은|동)\s?법|및|부칙", name):
                law = canon_law(name)
            if law:
                pair = (law, f"제{int(m['n'])}조" + (f"의{int(m['b'])}" if m["b"] else ""))
                if pair not in got:
                    got.append(pair)
    return out


def short_articles(pairs: list[tuple[str, str]], limit: int = 4) -> str:
    """민법 제1000조, 제1003조 외 2 꼴."""
    out, law = [], None
    for name, art in pairs[:limit]:
        out.append(art if name == law else f"{name} {art}")
        law = name
    return ", ".join(out) + (f" 외 {len(pairs) - limit}" if len(pairs) > limit else "")


REF_CASE_RE = re.compile(r"(?:대법원|당원)\s(?:[^()\n]|\((?:병합|본소|반소|참가|독립)[^()]*\))*?(?:판결|결정|명령)(?P<notes>(?:\s*\([^()]*\))*)")
CHANGE_RE = re.compile(r"(?:변경|폐기)(?:하기로\s*(?:한다|하고|하며|하되|하여|하였다)|한다)")
GAZETTE_RE = re.compile(r"\(((?:공|집)\s?\d[^()]*)\)")


def changed_cases(body: str, ref_cases: str, opinions: list[tuple[str, str, int, int]], me: set[str]) -> dict[str, str]:
    """이 전원합의체가 변경한 사건번호 → 근거(표시·문장·표시+문장).

    표시: 참조판례의 '(변경)'·'(폐기)'. 문장: 다수의견의 '… 판결은 … 변경하기로 한다'. 다른 의견의 글은 보지 않는다.
    """
    by: dict[str, set[str]] = {}
    for m in REF_CASE_RE.finditer(ref_cases or ""):
        if re.search(r"\((?:변경|폐기)\)", m["notes"]):
            for c in find_cases(m[0]):
                by.setdefault(c, set()).add("표시")
    for op, _, a, b in opinions:
        if op not in ("다수의견", "법정의견"):
            continue
        for s, e, _ in sentences(body, a, b):
            m = CHANGE_RE.search(body, s, e)
            if m and re.search(r"판결|판례|견해|결정", body[s:m.start()]):
                for c in find_cases(body[s:m.start()]):
                    by.setdefault(c, set()).add("문장")
    return {c: "+".join(sorted(v, reverse=True)) for c, v in by.items() if c not in me}


CC_NO_RE = re.compile(r"\d{2,4}헌(?:가|나|다|라|마|바|사|아)\d+")
CC_REF_SPLIT_RE = re.compile(r"(?=(?:헌재|헌법재판소|대법원)\s*\d{4}\s*\.)")
# '종전 결정 변경'·'종래 견해 변경': '…라고 판시한 우리 재판소 결정은 … 이를 변경한다' · '종래의 견해를 변경하기로 한다'
CC_CHANGE_RE = re.compile(r"(?:변경|폐기)(?:하기로\s*(?:한다|하고|하며|하되|하여|하였다)|한다|하고자\s*한다)")
CC_CHANGE_SUBJECT_RE = re.compile(r"결정|견해|판례|선례")


def cc_changed_cases(body: str, ref_cases: str, opinions: list[tuple[str, str, int, int]], me: set[str]) -> dict[str, str]:
    """이 헌재 결정이 변경한 헌재 사건번호 → 근거(표시·문장·표시+문장). 법정의견(다수의견)의 문장만 보고, 대법원 번호는 넣지 않는다."""
    by: dict[str, set[str]] = {}
    for part in CC_REF_SPLIT_RE.split(ref_cases or ""):
        if re.search(r"\((?:변경|폐기)\)", part):
            for c in find_cases(part):
                if CC_NO_RE.fullmatch(c):
                    by.setdefault(c, set()).add("표시")
    for op, _, a, b in opinions:
        if op not in CC_MAIN:
            continue
        for s, e, _ in sentences(body, a, b):
            m = CC_CHANGE_RE.search(body, s, e)
            if m and CC_CHANGE_SUBJECT_RE.search(body[s:m.start()]):
                for c in find_cases(body[s:m.start()]):
                    if CC_NO_RE.fullmatch(c):
                        by.setdefault(c, set()).add("문장")
    return {c: "+".join(sorted(v, reverse=True)) for c, v in by.items() if c not in me}


def cc_body(r: dict, url: str) -> str:
    """헌재 결정 한 건을 판례 원문과 같은 꼴로: 머리 줄 · 출처 · 【판시사항】【결정요지】【참조조문】【참조판례】【심판대상조문】【전문】."""
    y, m, d = (int(x) for x in r["decided_on"].split("-"))
    blocks = [f"# {r['case_name'] or r['case_no']} [헌법재판소 {y}. {m}. {d}. 선고 {r['case_no']} 결정]", f"출처: {url}"]
    for label, k in (("판시사항", "issues"), ("결정요지", "holding"), ("참조조문", "ref_articles"), ("참조판례", "ref_cases"), ("심판대상조문", "target_articles"), ("전문", "body")):
        if r.get(k):
            blocks += [f"【{label}】", r[k]]
    return "\n\n".join(blocks) + "\n"


def cc_panel(body: str) -> str | None:
    head = body[:3000]
    return "지정재판부" if "지정재판부" in head else "전원재판부" if "전원재판부" in head else None
