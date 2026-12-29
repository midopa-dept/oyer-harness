"""시험 시점, 발췌, 조합 검증. 모형 응답이나 정답에 의존하지 않는 규칙."""
import re
from itertools import combinations

from .common import _CASE_GROUP_RE, find_cases, late_cases, quote_check, terms, textnorm

TOOLS = {
    "statute_lookup": ("법령명과 조 번호 또는 검색어", {"law_name": str, "article": str, "query": str}, []),
    "precedent_search": ("판례 검색 또는 사건번호 조회", {"query": str, "case_no": str}, []),
    "read_source": ("질의 관련 부분과 결론 열람", {"source_key": str, "query": str, "offset": int}, ["source_key"]),
}
NATIVE = [{"type": "function", "function": {"name": name, "description": desc, "parameters": {
    "type": "object", "required": required, "additionalProperties": False,
    "properties": {k: {"type": "integer" if v is int else "string"} for k, v in fields.items()}}}}
          for name, (desc, fields, required) in TOOLS.items()]
DOC = "\n".join(f"- {n}({', '.join(f)}) {d}" for n, (d, f, _) in TOOLS.items())
LOW = "저덮개율 경고. 검색 누락을 반증으로 쓰거나 기존 답을 바꾸지 않는다."


def date_note(cutoff, law_as_of):
    return f"판례 선고일 < {cutoff} (당일 제외), 법령 시행 기준일 {law_as_of}."


def redact(text, cutoff, allowed=None, *, blocked=None, indexed=None, edits=None):
    """Missing from the index is not proof of a late ruling. Accept the old lookup argument for callers."""
    late = late_cases(text, cutoff)
    year = int(cutoff[:4])

    def mask(match):
        if indexed and text[:match.start()].endswith("precedent:") and indexed(match[0]):
            return match[0]
        numbers = find_cases(match[0])
        kept = []
        for no in numbers:
            y = int(re.match(r"\d+", no)[0])
            if y < 100:
                y += 2000 if y < 45 else 1900
            if no in late or 1900 <= year <= y < 2100 or (blocked and blocked(no)):
                kept.append("[시점 미확인]")
            else:
                kept.append(no)
        if kept == numbers:
            return match[0]
        replacement = ",".join(kept)
        if edits is not None:
            edits.append((match.start(), match.end(), len(replacement)))
        return replacement
    return _CASE_GROUP_RE.sub(mask, text)


def merge_shelves(query, primary, extra, tokenize, limit, *, additive=False):
    """Compare actual excerpts on a common token basis. Never demote an explicit case match."""
    wanted = set(tokenize(query))
    named = set(find_cases(query))
    for item in [*primary, extra]:
        visible = " ".join(x["text"] for x in item["excerpts"] if x["is_law"])
        item["excerpt_cover"] = len(wanted.intersection(tokenize(visible))) / max(1, len(wanted))
    direct = bool(named.intersection(find_cases(extra["case_no"])))
    strength = extra["excerpt_cover"]
    if not direct and (extra["cover"] < .45 or strength < .45):
        return primary
    pos = len(primary)
    for i, row in enumerate(primary):
        if named.intersection(find_cases(row["case_no"])):
            continue
        if direct or (strength >= .65 and strength >= row["excerpt_cover"] + .10) or (
                extra["cover"] > row["cover"] and strength > row["excerpt_cover"]):
            pos = i
            break
    wins_slot = pos < limit and (direct or len(primary) < limit or strength > primary[limit - 1]["excerpt_cover"])
    if additive and (wins_slot or direct or strength >= .65):
        return primary[:pos] + [extra] + primary[pos:]
    if wins_slot:
        return (primary[:pos] + [extra] + primary[pos:])[:limit]
    return primary


def window(body, query, width, offset=0):
    """원문 좌표로 질의 밀집 구간을 고른다. 동점은 뒤쪽을 선호한다."""
    offset = max(0, min(offset, len(body)))
    if not query or len(body) - offset <= width:
        return offset
    hits = []
    for word in terms(query, 18):
        hits.extend((m.start(), word) for m in re.compile(re.escape(word)).finditer(body, offset))
    if not hits:
        return max(offset, len(body) - width)
    counts, best, left = {}, (-1, offset), 0
    hits.sort()
    for pos, word in hits:
        counts[word] = counts.get(word, 0) + 1
        while hits[left][0] < pos - int(width * .75):
            old = hits[left][1]
            counts[old] -= 1
            if not counts[old]:
                del counts[old]
            left += 1
        best = max(best, (sum(map(len, counts)), (hits[left][0] + pos) // 2))
    return min(len(body) - width, max(offset, best[1] - width // 2))


def paragraph(body, query, limit=900, *, preserve_header=True):
    if limit < 3:
        return body[:max(0, limit)]
    if preserve_header:
        # Display metadata for untitled articles. Never synthesize a legal title
        # or change the source body used by quote_check.
        body = re.sub(r"^(제\d+조(?:의\d+)?)(?=[ \t]*\n(?!\s*\())", r"\1(원문 제목 없음)", body, count=1)
    if len(body) <= limit:
        return body
    parts = [x.strip() for x in re.split(r"(?=[①-⑳])|\n(?=\s*\d{1,3}\.\s)", body) if x.strip()]
    if not parts:
        return ""
    words = terms(query)
    score = lambda x: sum(len(w) for w in words if w in x)
    i = max(range(len(parts)), key=lambda i: score(parts[i]))
    chosen = parts[i]
    if preserve_header:
        # Keep the article and the governing paragraph of a numbered subclause.
        title = re.match(r"제\s*\d+\s*조(?:의\s*\d+)?\s*(?:\([^\n]*?\))?", body.lstrip())
        header = title[0].strip() if title else ""
        if header and chosen.startswith(header):
            chosen = chosen[len(header):].lstrip()
        lead = ""
        if re.match(r"\d{1,3}\.\s", chosen):
            lead = next((part for part in reversed(parts[:i]) if not re.match(r"\d{1,3}\.\s", part)), "")
            lead = lead.removeprefix(header).strip()
        prefix = header + (" " if header else "")
        if lead:
            prefix += (lead if len(lead) <= limit // 3 else lead[:limit // 3] + "…") + "\n"
        room = limit - len(prefix)
        if room < 4:
            return prefix[:limit]
        if len(chosen) > room:
            start = min(60, room // 4)
            width = room - start - 2
            a = window(chosen, query, width, start)
            chosen = chosen[:start] + "…" + chosen[a:a + width] + "…"
        for j in (i - 1, i + 1):
            if 0 <= j < len(parts) and len(chosen) + len(parts[j]) < room:
                part = parts[j].removeprefix(header).strip()
                if part and part != lead:
                    chosen = "\n".join((part, chosen) if j < i else (chosen, part))
        return (prefix + chosen).rstrip()
    if len(chosen) > limit:
        a = window(chosen, query, limit - 2)
        return "…" + chosen[a:a + limit - 2] + "…"
    for j in (i - 1, i + 1):
        if 0 <= j < len(parts) and len(chosen) + len(parts[j]) < limit:
            chosen = "\n".join((parts[j], chosen) if j < i else (chosen, parts[j]))
    return chosen


def grade(cover):
    return ("직접 일치" if cover >= .70 else "관련") + (f" · {LOW}" if cover < .45 else "")


def pivots(plan, checks=None):
    """최소 거리 후보 쌍을 모두 구분하는 최소 지문 집합. 개수형은 임의 한 지문도 수를 바꾼다."""
    if not plan["combo"]:
        return []
    keys = list(plan["units"])
    kind = plan["kind"]
    if kind.startswith("count"):
        return keys
    target = "X" if kind.endswith("_incorrect") else "O"
    rows = [v if kind == "ox_matrix" else {k: target if k in v else ("O" if target == "X" else "X") for k in keys}
            for v in plan["combo"].values()]
    known = {k: c["verdict"] for k, c in (checks or {}).items() if c["verdict"] in ("O", "X")}
    dist = [sum(row[k] != v for k, v in known.items()) for row in rows]
    if len(rows) < 2:
        return []
    pairs = [(a, b) for a, b in combinations(range(len(rows)), 2) if min(dist[a], dist[b]) == min(dist)
             and max(dist[a], dist[b]) == sorted(dist)[1]]
    diffs = [{k for k in keys if rows[a][k] != rows[b][k]} for a, b in pairs]
    for n in range(1, min(len(keys), len(rows) - 1) + 1):
        for group in combinations(keys, n):
            if all(d.intersection(group) for d in diffs):
                return list(group)
    return []


# Extract conditions before dropping particles. Longer negative forms consume their positive suffix.
_CONDITION = re.compile(r"(?<![가-힣])(?:비상장회사|상장회사|선의|악의|고의|중과실|미성년자|공동상속인|단독상속인)"
                        r"(?=$|[^가-힣]|의|인|이|가|은|는|도|에|을|를|로|라|와|과|만|였|임)")
_NUM = re.compile(r"\d+분의\d+|\d+(?:천|백|만|억|십)*(?:년|개월|일|회|원|%|명|인)")
_PAIRS = (
    (r"추정", r"간주|로본다|으로본다"),
    (r"하여야|해야|의무가있", r"할수있|재량"),
    (r"무효", r"취소"),
    (r"무효|효력이없", r"유효|효력이있"),
    (r"포함", r"제외"),
    (r"가능|할수있", r"불가능|불가|할수없"),
    (r"인정", r"부정|인정하지않|인정되지않|인정되지아니"),
    (r"성립", r"불성립|성립하지않|성립하지아니"),
    (r"해당한다|해당하는", r"해당하지않|해당하지아니"),
    (r"있다", r"없다"),
    (r"서면", r"묵시적"),
)
_MODAL = [re.compile(f"(?P<minus>{b})|(?P<plus>{a})") for a, b in _PAIRS]


_OPPOSITES = ({"선의", "악의"}, {"상장회사", "비상장회사"}, {"공동상속인", "단독상속인"})


def _measure(n):
    # Compare fractions with the same denominator and quantities with the same unit.
    return n.partition("분의")[0] + "분의" if "분의" in n else n[-1]


def relation(unit, quote):
    """Return +1 for agreement, -1 for contradiction, 0 for no unambiguous signal."""
    left, right = (set(_CONDITION.findall(s)) for s in (unit, quote))
    if any(pair & (left - right) and pair & (right - left) for pair in _OPPOSITES):
        return -1
    nums, cited = (set(_NUM.findall(textnorm(s))) for s in (unit, quote))
    if {_measure(n) for n in nums - cited} & {_measure(n) for n in cited - nums}:
        return -1
    a, b = re.sub(r"\s+", "", unit), re.sub(r"\s+", "", quote)
    signals = []
    for pattern in _MODAL:
        wanted, found = ({m.lastgroup for m in pattern.finditer(s)} for s in (a, b))
        if not wanted or not found:
            continue
        if len(found) > 1 or len(wanted) > 1:
            continue
        signals.append(1 if wanted == found else -1)
    if not signals:
        return 0
    if -1 in signals:
        return -1
    return 1


def coverage(unit, quote):
    words = terms(unit, 14)
    return sum(w in quote for w in words) / max(1, len(words))


def authoritative(evidence, lib):
    key, quote = evidence["source_key"], evidence["quote"]
    if key.startswith("precedent:"):
        no = key.split(":", 1)[1]
        r = lib.precedent(no)
        if not r or not r["decided_on"] or r["decided_on"] >= lib.cutoff or r["overruled_by"] or lib._hidden(no) or lib.is_blocked(no):
            return False
        if lib.dissent_of(no, quote):
            return False
    elif key.startswith("statute:"):
        _, law, art = key.split(":", 2)
        r = lib.statute(law, art)
        if not r or r["timing"] != "ok":
            return False
    else:
        return False
    return True


def relevant(unit, evidence, lib, verdict="O"):
    if not authoritative(evidence, lib):
        return False
    quote = evidence["quote"]
    words = terms(unit, 10)
    if not words or sum(w in quote for w in words) < min(2, len(words)):
        return False
    signal = relation(unit, quote)
    if (not set(_CONDITION.findall(unit)) <= set(_CONDITION.findall(quote))
            or not set(_NUM.findall(textnorm(unit))) <= set(_NUM.findall(textnorm(quote)))):
        return verdict == "X" and signal == -1 and coverage(unit, quote) >= .45
    return signal == 0 or signal == (1 if verdict == "O" else -1)


def flip_reasons(unit, before, after, evidence, lib, previous, retrieved):
    """All reasons the strict v0.5 gate would reject a proposed change."""
    if not evidence or after not in ("O", "X") or before == after:
        return ["no_verified_change"]
    key, quote = evidence["source_key"], evidence["quote"]
    source = lib.source(key)
    reasons = []
    if not source or source[0] != key or not quote_check(source[1], quote)["ok"]:
        reasons.append("quote_check")
    if not relevant(unit, evidence, lib, after):
        reasons.append("not_relevant")
    if coverage(unit, quote) < .45:
        reasons.append("low_coverage")
    if relation(unit, quote) != (1 if after == "O" else -1):
        reasons.append("relation")
    if any(textnorm(quote) in textnorm(body) for body in previous):
        reasons.append("already_shown")
    if not any(k == key and cover >= .45 and textnorm(quote) in textnorm(text)
               for k, cover, text in retrieved):
        reasons.append("no_new_passage")
    return reasons


def allow_flip(unit, before, after, evidence, lib, previous, retrieved):
    return not flip_reasons(unit, before, after, evidence, lib, previous, retrieved)


def verify_pivots(plan, checks, good, lib):
    axes = pivots(plan, checks)
    verified = {g["unit"] for g in good if g["unit"] in axes and relevant(plan["units"][g["unit"]], g, lib, checks[g["unit"]]["verdict"])
                and coverage(plan["units"][g["unit"]], g["quote"]) >= .45 and g.get("cover", 1) >= .45}
    missing = [k for k in axes if k not in verified or checks[k]["verdict"] not in ("O", "X")
               or not (checks[k].get("note") or "").strip()
               or not (checks[k].get("counterexample") or "").strip()]
    return axes, missing
