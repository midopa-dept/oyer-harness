"""법무부 공개 변호사시험 선택형 HWP5 → 문항 JSONL·정답 JSON(결정론).

HWP5 는 OLE 복합 파일이다. FileHeader 의 압축 플래그를 보고 BodyText/Section* 를 raw deflate 로 푼 뒤 레코드를 차례로 읽는다.
글은 HWPTAG_PARA_TEXT(67) 에, 표의 칸은 표 컨트롤 아래 HWPTAG_LIST_HEADER(72) 로 들어 있다.
머리말·꼬리말 안의 글은 버리고, 표 안의 글(<보기>, 정답표)은 칸 좌표와 함께 살린다.

쓰기: 문항 파일에는 정답이 없다. 정답은 따로 <subject>_answers.json 에만 쓴다.
"""

import argparse
import json
import pathlib
import re
import struct
import sys
import zlib

import olefile

from .common import (
    QUESTION_KEYS, classify_ask, default_path, find_cases, format_ref, law_mentions, sha256_file, statute_refs, write_text)

SUBJECTS = {
    "civil": {"name": "민사법", "count": 70},
    "public": {"name": "공법", "count": 40},
    "criminal": {"name": "형사법", "count": 40},
}
EXAM = "bar15"
NOTICE_REF = "moj-603464"  # 제15회 확정정답 공지: 정답가안과 같다

PARA_HEADER, PARA_TEXT, CTRL_HEADER, LIST_HEADER = 66, 67, 71, 72
CHAR_CTRL = {0, 10, 13, 24, 25, 26, 27, 28, 29, 30, 31}  # 1글자짜리 제어문자. 나머지 0–31 은 8글자를 차지한다
CIRCLED = "①②③④⑤"
DINGBATS = str.maketrans("➀➁➂➃➄", CIRCLED)  # 같은 번호를 딩뱃 글자(U+2780–2784)로 적은 회차가 있다


class ParseError(ValueError):
    pass


def exam_title(exam: str) -> str:
    """bar14 → 제14회 변호사시험. 실행기가 문항의 회차와 --exam 을 이 이름으로 맞춰 본다."""
    m = re.fullmatch(r"bar([1-9][0-9]?)", exam)
    if not m:
        raise ParseError(f"회차는 bar14 꼴이다: {exam!r}")
    return f"제{m[1]}회 변호사시험"


# ---------- HWP5 읽기 ----------


def section_streams(path) -> list[bytes]:
    with olefile.OleFileIO(str(path)) as ole:
        head = ole.openstream("FileHeader").read()
        if not head.startswith(b"HWP Document File"):
            raise ParseError("HWP5 파일이 아니다")
        flags = struct.unpack_from("<I", head, 36)[0]
        if flags & 0b110:
            raise ParseError("암호·배포용 문서는 읽지 않는다")
        names = [e for e in ole.listdir() if len(e) == 2 and e[0] == "BodyText" and re.fullmatch(r"Section\d+", e[1])]
        out = []
        for name in sorted(names, key=lambda e: int(e[1][7:])):
            data = ole.openstream(name).read()
            out.append(zlib.decompress(data, -15) if flags & 1 else data)
    if not out:
        raise ParseError("BodyText 가 없다")
    return out


def records(data: bytes):
    """(태그, 깊이, 내용)."""
    i = 0
    while i < len(data):
        head = struct.unpack_from("<I", data, i)[0]
        i += 4
        size = head >> 20
        if size == 0xFFF:
            size = struct.unpack_from("<I", data, i)[0]
            i += 4
        if i + size > len(data):
            raise ParseError("레코드가 스트림보다 길다")
        yield head & 0x3FF, (head >> 10) & 0x3FF, data[i:i + size]
        i += size


def decode_para(payload: bytes) -> tuple[str, bool]:
    """(글, 표 같은 개체가 끼어 있는가). 탭·고정폭 빈칸은 빈칸으로, 줄바꿈은 \\n 으로 바꾼다."""
    out = bytearray()
    has_obj = False
    i = 0
    while i + 1 < len(payload):
        w = payload[i] | payload[i + 1] << 8
        if w >= 32:
            out += payload[i:i + 2]
            i += 2
            continue
        if w == 10:
            out += "\n".encode("utf-16le")
        elif w == 24:
            out += "-".encode("utf-16le")
        elif w in (9, 30, 31):
            out += " ".encode("utf-16le")
        if w == 11:
            has_obj = True
        i += 2 if w in CHAR_CTRL else 16
    text = out.decode("utf-16le").replace("\u00a0", " ").replace("\u2009", " ").translate(DINGBATS)
    lines = [re.sub(r" {2,}", " ", x).strip() for x in text.split("\n")]
    return "\n".join(x for x in lines if x), has_obj


def blocks(path) -> list[dict]:
    """본문 순서대로 {"kind": "para", "text"} 또는 {"kind": "table", "cells": [{row, col, paras}]}."""
    out: list[dict] = []
    for data in section_streams(path):
        stack: list[dict] = []  # 열려 있는 컨트롤 {level, id, table}
        for tag, level, payload in records(data):
            while stack and stack[-1]["level"] >= level:
                stack.pop()
            if tag == CTRL_HEADER:
                cid = payload[:4][::-1].decode("latin-1")
                entry = {"level": level, "id": cid, "table": None}
                hidden = any(s["id"] in ("head", "foot") for s in stack) or cid in ("head", "foot")
                if cid == "tbl " and not hidden:
                    outer = next((s["table"] for s in reversed(stack) if s["table"] is not None), None)
                    if outer is not None:
                        entry["table"] = outer  # 표 안의 표는 바깥 칸에 이어 붙인다
                    else:
                        entry["table"] = {"kind": "table", "cells": []}
                        out.append(entry["table"])
                stack.append(entry)
            elif tag == LIST_HEADER:
                if stack and stack[-1]["id"] == "tbl " and stack[-1]["table"] is not None and len(payload) >= 12:
                    col, row = struct.unpack_from("<HH", payload, 8)
                    stack[-1]["table"]["cells"].append({"row": row, "col": col, "paras": []})
            elif tag == PARA_TEXT:
                if any(s["id"] in ("head", "foot") for s in stack):
                    continue
                text, has_obj = decode_para(payload)
                table = next((s["table"] for s in reversed(stack) if s["table"] is not None), None)
                if not text:
                    continue
                if table is not None:
                    if not table["cells"]:
                        raise ParseError("칸이 없는 표 글")
                    table["cells"][-1]["paras"].append(text)
                elif not stack:
                    out.append({"kind": "para", "text": text, "has_obj": has_obj})
                else:
                    raise ParseError(f"모르는 개체 안의 글({stack[-1]['id']!r}): {text[:40]!r}")
    return out


# ---------- 문항 ----------

_Q_RE = re.compile(r"문\s*(\d{1,2})\s*\.")
_OPT_RE = re.compile(r"\s*([①②③④⑤])\s*")


def render_table(tbl: dict) -> str:
    """표를 줄글로. ㄱ. 으로 시작하는 상자는 <보기>, 나머지는 <자료>로 표시한다(표시는 이 파서가 붙인 것)."""
    cells = tbl["cells"]
    if len(cells) == 1:
        body = "\n".join(cells[0]["paras"])
    else:
        rows: dict[int, list] = {}
        for c in cells:
            rows.setdefault(c["row"], []).append(c)
        body = "\n".join(" | ".join(" ".join(c["paras"]) for c in sorted(rows[r], key=lambda c: c["col"])) for r in sorted(rows))
    if not body.strip():
        return ""
    mark = "보기" if re.match(r"\s*ㄱ\s*\.", body) else "자료"
    return f"[{mark}]\n{body}\n[/{mark}]"


def table_options(tbl: dict) -> dict[str, str] | None:
    """선지를 담은 표면 {"1": 글, …}, 아니면 None. 첫 열이 ①–⑤ 인 다섯 행이고, 그 위에 머리글 행이 하나 있을 수 있다."""
    rows: dict[int, list[tuple[int, str]]] = {}
    for c in sorted(tbl["cells"], key=lambda c: (c["row"], c["col"])):
        rows.setdefault(c["row"], []).append((c["col"], " ".join(c["paras"]).strip()))
    grid = list(rows.values())
    if len(grid) not in (5, 6) or [r[0] for r in grid[-5:]] != [(0, m) for m in CIRCLED]:
        return None
    cols = [[c for c, _ in r] for r in grid[-5:]]
    if any(x != cols[0] or len(set(x)) != len(x) for x in cols):  # 합친 칸이나 표 안의 표. 어느 선지의 값인지 알 수 없다
        raise ParseError(f"선지 표의 칸이 행마다 다르다: {cols}")
    head = dict(grid[0]) if len(grid) == 6 else {}
    names = [v for v in head.values() if v]
    if head and ([c for c, _ in grid[0]] not in (cols[0], cols[0][1:]) or len(set(names)) != len(names)):  # 번호 칸 위는 비워 두기도 한다
        raise ParseError(f"선지 표의 머리글이 칸과 맞지 않거나 겹친다: {grid[0]}")
    return {str(i): (", " if head else " / ").join(f"{head[c]}: {v}" if head.get(c) else v for c, v in r[1:] if v) for i, r in enumerate(grid[-5:], 1)}


def split_questions(blks: list[dict], expected: int) -> list[dict]:
    qs: list[dict] = []
    cur = None
    for b in blks:
        if b["kind"] == "para":
            m = _Q_RE.fullmatch(b["text"])
            if m:
                cur = {"q_num": int(m.group(1)), "stem": [], "options": {}}
                qs.append(cur)
                continue
            if cur is None:
                continue
            marks = list(_OPT_RE.finditer(b["text"]))
            if marks and marks[0].start() == 0 and int(CIRCLED.index(marks[0].group(1))) == len(cur["options"]):
                # 한 줄에 여러 선지가 놓일 수 있다. 다음 번호가 이어지는 표시에서만 자른다.
                cuts = []
                nxt = len(cur["options"])
                for mk in marks:
                    if nxt < 5 and mk.group(1) == CIRCLED[nxt]:
                        cuts.append(mk)
                        nxt += 1
                for i, mk in enumerate(cuts):
                    end = cuts[i + 1].start() if i + 1 < len(cuts) else len(b["text"])
                    cur["options"][str(len(cur["options"]) + 1)] = b["text"][mk.end():end].strip()
            elif cur["options"]:
                last = str(len(cur["options"]))
                if len(cur["options"]) == 5:
                    raise ParseError(f"문 {cur['q_num']}: 선지 5 뒤에 글이 더 있다: {b['text'][:40]!r}")
                cur["options"][last] += "\n" + b["text"]
            else:
                cur["stem"].append(b["text"])
        elif cur is not None:
            if not cur["options"] and (opts := table_options(b)):
                cur["options"] = opts
                continue
            t = render_table(b)
            if not t or "이하부터는 여백" in t:
                continue
            if cur["options"]:
                raise ParseError(f"문 {cur['q_num']}: 선지 뒤에 표가 있다: {t[:60]!r}")
            cur["stem"].append(t)
    nums = [q["q_num"] for q in qs]
    if nums != list(range(1, expected + 1)):
        raise ParseError(f"문항 번호가 1..{expected} 로 이어지지 않는다: {nums}")
    for q in qs:
        q["stem"] = "\n".join(q["stem"])
        if len(q["options"]) != 5 or not all(v.strip() for v in q["options"].values()):
            raise ParseError(f"문 {q['q_num']}: 선지 5개가 다 차 있지 않다")
        if not q["stem"].strip():
            raise ParseError(f"문 {q['q_num']}: 지문이 비었다")
        bad = re.findall(r"[\x00-\x09\x0b-\x1f\x7f-\x9f\ufffd\ud800-\udfff\ue000-\uf8ff]", q["stem"] + "".join(q["options"].values()))
        if bad:
            raise ParseError(f"문 {q['q_num']}: 제어문자·깨진 글자 {bad[:5]!r}")
    return qs


# 세부 과목 추정: 문항 안의 낱말만 본다(문항 번호·정답은 쓰지 않는다).
_AREA_WORDS = {
    "민사소송법": r"소송|항소|상고|상소|제1심|변론|기판력|기일|재판상|소장|소의 이익|소를 제기|소의 취하|청구취지|당사자적격|당사자능력|판결이 확정|확정판결|"
              r"송달|관할|이송|자백|재판상 화해|화해조서|소송상|공동소송|참가|준비서면|소송계속|반소|독립당사자|지급명령|법원은|증거|처분권주의",
    "상법": r"주식|주주|이사회|대표이사|회사|상인|상행위|어음|수표|보험|운송|감사|사채|상업사용인|지배인|영업양도|위탁매매|신주|배당|상호|배서|상사|자본금|자본감소|감자|환어음|인수인|주권|이사의|설립|만기|소지인|발행인|지급인",
    "민법": r"채권|채무|소유권|저당권|전세권|유치권|임대차|임차|매매|상속|유언|친권|이혼|혼인|대리|소멸시효|취득시효|불법행위|부당이득|"
          r"의사표시|취소할|무효|해제|변제|상계|보증|점유|등기|법정지상권|공유|조합|손해배상|명의신탁|동시이행|유류분|증여|도급",
}
_AREA_OTHER = {
    "공법": {"헌법": r"헌법|기본권|국회|대통령|위헌|탄핵|법률유보|과잉금지|평등원칙|자유|헌법재판소",
           "행정법": r"행정|처분|재결|취소소송|항고소송|조례|국가배상|수용|인허가|과징금|제재|허가|정보공개"},
    "형사법": {"형법": r"죄|고의|과실범|공동정범|교사|방조|미수|위법성|책임|정당방위|구성요건",
            "형사소송법": r"공소|공판|증거|영장|압수|수색|구속|체포|피의자|피고인|검사|사법경찰관|상소|항소|자백|재심"},
}


def sub_area_of(subject: str, stem: str, options: dict) -> tuple[str, str]:
    """(추정, 근거). 두 과목의 낱말이 모두 뚜렷하면 '복합'."""
    text = stem + "\n" + "\n".join(options.values())
    first = stem.split("\n", 1)[0]
    table = _AREA_WORDS if subject == "민사법" else _AREA_OTHER[subject]
    score = {}
    for area, pat in table.items():
        kinds = set(re.findall(pat, text))
        score[area] = len(kinds) + 3 * len(set(re.findall(pat, first)))
    for law in law_mentions(first):
        for area, names in (("민법", ("민법",)), ("민사소송법", ("민사소송법", "민사집행법")), ("상법", ("상법", "어음법", "수표법"))):
            if area in score and law in names:
                score[area] += 6
    rank = sorted(score, key=lambda a: (-score[a], a))
    basis = "추정(낱말 점수 " + "·".join(f"{a} {score[a]}" for a in rank) + ")"
    top, second = score[rank[0]], score[rank[1]]
    if top == 0:
        return "미상", basis
    return ("복합" if second >= 5 and second * 10 >= top * 7 else rank[0]), basis


def build_questions(path, subject: str, exam: str = EXAM) -> list[dict]:
    conf, title = SUBJECTS[subject], exam_title(exam)
    out = []
    for q in split_questions(blocks(path), conf["count"]):
        whole = q["stem"] + "\n" + "\n".join(q["options"].values())
        out.append({
            "q_num": q["q_num"], "exam": title, "subject": conf["name"],
            "sub_area": sub_area_of(conf["name"], q["stem"], q["options"])[0],
            "stem": q["stem"], "options": q["options"], "polarity": classify_ask(q["stem"])[0],
            "cited_statutes": [format_ref(r) for r in statute_refs(whole)], "cited_cases": find_cases(whole),
        })
        if set(out[-1]) != QUESTION_KEYS:
            raise ParseError("문항 칸이 정한 것과 다르다")
    return out


# ---------- 정답 ----------


def build_answers(path, subject: str, exam: str = EXAM, notice_ref: str = NOTICE_REF) -> dict:
    """정답표: 머리 행이 '문번 | 정답'으로 되풀이되는 표에서 짝을 읽는다."""
    conf = SUBJECTS[subject]
    found: dict[int, int] = {}
    titles = " ".join(b["text"] for b in blocks(path) if b["kind"] == "para")
    if conf["name"] not in titles.replace(" ", ""):
        raise ParseError(f"정답 파일의 과목이 {conf['name']} 이 아니다: {titles[:80]!r}")
    for b in blocks(path):
        if b["kind"] != "table":
            continue
        grid = {(c["row"], c["col"]): " ".join(c["paras"]).strip() for c in b["cells"]}
        heads = [c for (r, c), v in sorted(grid.items()) if r == 0 and v == "문번"]
        for c in heads:
            if grid.get((0, c + 1)) != "정답":
                raise ParseError("정답표 머리가 '문번|정답' 꼴이 아니다")
            for r in range(1, max(k[0] for k in grid) + 1):
                num, ans = grid.get((r, c), ""), grid.get((r, c + 1), "")
                if not num and not ans:
                    continue
                if not re.fullmatch(r"\d{1,2}", num) or not re.fullmatch(r"[1-5]", ans):
                    raise ParseError(f"정답표 칸을 읽지 못했다: {num!r} {ans!r}")
                if int(num) in found:
                    raise ParseError(f"문번 {num} 이 두 번 나온다")
                found[int(num)] = int(ans)
    if sorted(found) != list(range(1, conf["count"] + 1)):
        raise ParseError(f"정답이 {conf['count']}개가 아니다: {sorted(found)}")
    return {"exam": f"{exam}-{subject}", "notice_ref": notice_ref, "answers": {str(k): found[k] for k in sorted(found)}}


# ---------- 쓰기 ----------


def audit_sample(parts: list[tuple]) -> str:
    """parts: [(과목 이름, 문항, 정답, 고른 번호, {입력 파일: sha256})]."""
    out = ["# 파싱 육안 검수표", "",
           "사람만 보는 파일이다. 정답이 들어 있으므로 하네스·코퍼스·프롬프트는 이 파일을 읽지 않는다.",
           "`[보기]`·`[자료]` 표시는 원문의 상자(표)를 나타내려고 파서가 붙였다. 나머지 글은 원문 그대로다(탭·겹친 빈칸만 하나로)."]
    for name, questions, answers, picks, raw in parts:
        out += ["", f"# {name}", ""] + [f"- 입력 `{k}` sha256 `{v}`" for k, v in raw.items()]
        by = {q["q_num"]: q for q in questions}
        for n in picks:
            q = by[n]
            kind = classify_ask(q["stem"])[1]
            whole = q["stem"] + "\n" + "\n".join(q["options"].values())
            out += ["", f"## {name} 문 {n}", "", "```text", q["stem"], ""]
            out += [f"{CIRCLED[int(k) - 1]} {v}" for k, v in q["options"].items()]
            out += ["```", "", f"- 정답: **{answers['answers'][str(n)]}**",
                    f"- 극성: `{q['polarity']}`" + (f" / `{kind}`" if kind else ""),
                    f"- 세부 과목: {q['sub_area']} — {sub_area_of(q['subject'], q['stem'], q['options'])[1]}",
                    f"- 인용 조문: {', '.join(q['cited_statutes']) or '없음'}",
                    f"- 언급 법령: {', '.join(law_mentions(whole)) or '없음'}",
                    f"- 인용 판례: {', '.join(q['cited_cases']) or '없음'}"]
    return "\n".join(out) + "\n"


def parse_subject(raw_dir: pathlib.Path, subject: str, exam: str = EXAM, notice_ref: str = NOTICE_REF) -> tuple[list[dict], dict, dict]:
    mcq, ans = (pathlib.Path(raw_dir) / f"{exam}-{subject}-{k}.hwp" for k in ("mcq", "answer"))
    return build_questions(mcq, subject, exam), build_answers(ans, subject, exam, notice_ref), {p.name: sha256_file(p) for p in (mcq, ans)}


def questions_jsonl(questions: list[dict]) -> str:
    return "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oyer_harness.parse_moj_hwp", description=__doc__.split("\n")[0])
    ap.add_argument("--subject", choices=[*SUBJECTS, "all"], default="all")
    ap.add_argument("--exam", default=EXAM, help="회차(bar14 꼴). 읽을 파일과 쓸 파일의 앞머리, 문항에 적을 시험 이름을 정한다")
    ap.add_argument("--notice-ref", help=f"정답 파일에 적을 확정정답 공지의 번호(기본 {NOTICE_REF}, 제15회의 것)")
    ap.add_argument("--raw-dir", type=pathlib.Path, default=default_path("raw"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=default_path("data"))
    a = ap.parse_args(argv)
    try:
        exam_title(a.exam)
    except ParseError as e:
        ap.error(str(e))
    if a.exam != EXAM and a.notice_ref is None:
        print(f"주의: --notice-ref 가 없어 정답 파일에 제15회 공지({NOTICE_REF})를 적는다. {a.exam} 의 공지 번호를 준다", file=sys.stderr)
    notice_ref = NOTICE_REF if a.notice_ref is None else a.notice_ref
    parts, summary = [], {}
    for subject in (SUBJECTS if a.subject == "all" else [a.subject]):
        questions, answers, raw = parse_subject(a.raw_dir, subject, a.exam, notice_ref)
        files = {a.out_dir / f"{a.exam}_{subject}_questions.jsonl": questions_jsonl(questions),
                 a.out_dir / f"{a.exam}_{subject}_answers.json": json.dumps(answers, ensure_ascii=False, indent=1) + "\n"}
        for p, text in files.items():
            write_text(p, text)
        parts.append((SUBJECTS[subject]["name"], questions, answers, [1, 15, 30, 45, 60, 70] if subject == "civil" else [1, 20], raw))
        dist = {k: {v: sum(q[k] == v for q in questions) for v in sorted({q[k] for q in questions})} for k in ("sub_area", "polarity")}
        summary[subject] = {"questions": len(questions), "answers": len(answers["answers"]), **dist,
                            "sha256": {p.name: sha256_file(p) for p in files}}
    name = f"{a.exam}_{'civil' if a.subject == 'all' else a.subject}_parse_audit_sample.md"
    write_text(a.out_dir / name, audit_sample(parts))
    print(json.dumps({**summary, "audit_sample": name}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
