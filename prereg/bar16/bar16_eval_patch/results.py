"""다섯 군의 결과 파일을 읽고, 등록한 구성으로 돌린 것인지 확인하고, 묶어서 해시를 남긴다. 정답을 읽지 않는다.

파일이나 줄이 다른 군·시험의 것이면 ValueError 로 멈춘다. 이 군의 것이지만 등록한 값과 다르면 어긋난 점을 모두 적어 돌려준다.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

from oyer_harness.common import load_questions, sha256_file, sha256_text, write_text
from oyer_harness.harness import _ANSWER_RES, read_reply, stated_choice
from oyer_harness.llm import LLMError, json_objects
from oyer_harness.run_ab import now
from oyer_harness.score_ab import latest

from .controls import Budget
from .runner import LABEL, LAUNCH, patch_sha, registration

HARNESS_LABEL = "B"  # run_ab 가 하네스 군에 적는 글자
VOLATILE = {"session_id", "started_at", "questions", "questions_sha256"}  # 실행마다 다른 칸. 문항 파일의 해시는 따로 대조한다
OK_FIELDS = {"q_num", "arm", "attempt", "exam", "subject", "model", "status", "final_choice", "parse_fallback", "turns", "prompt_tokens", "completion_tokens", "finish_reasons", "responses", "wall_s"}


# ---------- 표준 JSON ----------


def _refuse(name: str):
    raise ValueError(f"표준 JSON 의 숫자가 아니다: {name}")


def _unique(pairs: list) -> dict:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("같은 이름의 칸이 두 번 있다")
    return out


def strict_object(text: str) -> dict | None:
    """글 전체가 표준 JSON(RFC 8259) 객체 하나일 때만 그 객체. 앞뒤에는 JSON 의 공백만 있어도 된다.

    NaN·Infinity, 문자열 안의 이스케이프하지 않은 제어 문자, 같은 이름의 칸, 앞뒤의 다른 글이나 코드 울타리가 있으면 None 이다.
    """
    try:
        obj = json.loads(text.strip(" \t\r\n"), parse_constant=_refuse, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


# ---------- 응답 읽기 ----------


def _read(text: str):
    """풀이 프로그램이 읽는 방식. 엄격 점수의 번호는 여기서 나오지 않는다."""
    try:
        return read_reply(text)
    except LLMError:
        return None, None


def read_as_json(row: dict) -> bool:
    """풀이 프로그램이 JSON 으로 읽은 최종 답이 한 번이라도 있었는가."""
    return any(_read(t)[1] for t in row.get("responses") or [])


_CIRCLED = r"(?<!조)(?<!조 )[①-⒛⓪-⓿❶-➓]"  # '제2조 ②'는 항 번호다
# 선지를 가리키는 번호: 2번, ②, 두 번째, 선지 2
_NUMBER = (r"(?:(?:(?<!\d)\d{1,2}|" + _CIRCLED + r")\s*번(?:\s*째)?|" + _CIRCLED + r"(?!\s*항)|(?:첫|두|세|네|다섯)\s*번\s*째|(?:첫|둘|셋|넷|다섯)째(?!로|\s*,)"
           r"|(?<![가-힣])[일이삼사오]번(?=[이입])|(?:선지|보기|\boption|\bchoice)\s*\d{1,2}(?!\d|\s*개))(?:\s*(?:선지|보기))?")
# 숫자만 적은 번호: 2가, 2로, 2 is, 문장 끝의 2. '2개', '2가지', '제2조', '2 이상'은 아니다
_BARE = r"(?<![\d.제A-Za-z가-힣])\d{1,2}(?:(?=[이가은는을를로]|으로|에서|입니다)(?!이[상하내후전]|가지)|(?=\s+(?:is|was)\b)|(?=\W*$))"
_ANSWER_WORD = re.compile(r"(?<!응)답(?![변사습])|고른다|고릅|고르겠|골라|골랐|선택(?![지형])|택[하한해]|결론|확정|유지|바꾸|바꾼|바꿔|바뀌|변경|수정|정정|교정|고[치친쳐]|\b(?:answer|choose|chose|select|correct|change)", re.I)
_ANY_NUMBER = re.compile(_NUMBER + "|" + _BARE, re.I)
_NUMBER_AS_ANSWER = re.compile(_NUMBER + r"(?:이(?![유후상하전론내])|가|으로|로|라|일|임|인|\s*(?:입니다|이다|맞|옳)|\W*$)", re.I)  # '2번이 맞다', '2번으로', '2번.'
_LABELLED = re.compile(r"(?:\banswer|\bchoice|(?<!응)답|선택|결론)\W{0,6}[\d①-⒛]", re.I)  # '답 → 2', {"answer": 2}
_ONLY_NUMBER = re.compile(r"\W*\d{1,2}\s*번?\s*(?:입니다|이다|임)?[^\w:{},]*")
_SENTENCE = re.compile(r"[.!?。]+(?=\W|$)|\n|[\"”]\s*[,:}\]]")
_MARKUP = re.compile(r"[*_`'\"“”‘’「」『』()\[\]\ufe0f\u20e3]")


def says_answer(text: str) -> bool:
    """글로 답을 말했는가. 번호와 답의 어순, 부정, 번호가 맞는지는 따지지 않는다.

    한 문장에 선지 번호와 답·선택·변경을 뜻하는 말이 함께 있거나, 번호에 '이·가·으로·이다'가 바로 붙거나, 문장이 번호로 끝나거나, 한 줄이 번호뿐이면 말한 것이다.
    '2번은 옳다'처럼 선지 하나를 판정한 말만 있으면 아니다.
    """
    if _LABELLED.search(text) or any(p.search(text) for p in _ANSWER_RES) or any(_ONLY_NUMBER.fullmatch(_MARKUP.sub("", x)) for x in text.splitlines()):
        return True
    parts = [_MARKUP.sub("", x) for x in _SENTENCE.split(text)]
    return any(_NUMBER_AS_ANSWER.search(x) or (_ANSWER_WORD.search(x) and _ANY_NUMBER.search(x)) for x in parts)


def gives_answer(text: str) -> bool:
    """이 응답이 최종 답을 말했는가. 번호가 맞는 꼴인지는 묻지 않는다.

    final_choice 칸이 있거나(값이 6, 4.0, false 여도, JSON 이 깨졌어도) 글로 답을 말했으면 답이다. 도구만 부른 응답과 답 없이 끊긴 글은 답이 아니다.
    """
    try:
        if stated_choice(json_objects(text))[0]:
            return True
    except LLMError:  # 숫자가 너무 길어 읽지 못한 JSON. 아래에서 글로 본다
        pass
    if _read(text)[0]:  # 도구를 불렀으면 검색어는 빼고 그 앞뒤에 적은 글만 본다
        text = text[:text.find("{")] + "\n" + text[text.rfind("}") + 1:]
    return "final_choice" in text or says_answer(text)


def submitted(row: dict) -> int | None:
    """모델이 표준 JSON 으로 마지막에 낸 번호. final_choice 가 1–5 의 정수일 때만이다.

    마지막 답의 자리를 먼저 정하고 그 답의 꼴을 본다. 꼴이 틀렸어도 앞의 답으로 돌아가지 않는다.
    하네스가 계산하거나 되돌린 번호, 느슨하게 읽은 번호, 글에서 건진 번호는 아니다.
    """
    text = next((t for t in reversed(row.get("responses") or []) if gives_answer(t)), None)
    n = (strict_object(text) or {}).get("final_choice") if text is not None else None
    return n if type(n) is int and 1 <= n <= 5 else None


def unreadable(row: dict) -> int:
    """도구 호출도 최종 답도 읽지 못한 응답의 수."""
    return sum(not any(_read(t)) for t in row.get("responses") or [])


# ---------- 설정 ----------


def expected_config(arm: str, reg: dict) -> dict:
    """등록한 대로 돌렸을 때 run_config.json 에 적혀야 할 모든 칸."""
    spec, exam, code = reg["arms"][arm], reg["exam"], reg["code"]
    dense = spec["config"]["retrieval"] == "adaptive"
    want = {"harness_version": code["harness_version"], "code_sha256": code["code_sha256"], "exam": exam["name"], "exam_cutoff": exam["cutoff"], "law_as_of": exam["law_as_of"],
            "profile": spec["profile"], "profile_sha256": reg["profiles"][spec["profile"]], "mock": False,
            "index_sha256": reg["index"]["sha256"] if spec["config"]["retrieval"] else None, "vectors_sha256": reg["vectors"]["keys_db_sha256"] if dense else None}
    own = {"exams_sha256": exam["exams_sha256"]} if spec["runner"] == "run_ab" else {"patch_sha256": code["patch_sha256"], "arm": LABEL[arm]}
    return want | own | spec["config"]


def expected_launch(arm: str, reg: dict) -> dict:
    return {"arm": arm, "timeout": float(reg["server"]["timeout_s"]), "patch_sha256": reg["code"]["patch_sha256"]}


def differing(want: dict, got: dict, volatile=frozenset()) -> list[str]:
    """값이 다르거나, 빠졌거나, 등록에 없는 칸."""
    absent = object()
    return sorted(k for k in (set(want) | set(got)) - set(volatile) if want.get(k, absent) != got.get(k, absent) or type(want.get(k)) is not type(got.get(k)))


def config_problem(arm: str, configs: list[dict], reg: dict) -> str | None:
    bad = sorted({k for c in configs for k in differing(expected_config(arm, reg), c, VOLATILE)})
    return f"{arm}: 등록한 값과 다르다 {bad}" if bad else None


def launch_problem(arm: str, launches: list[dict | None], reg: dict) -> str | None:
    if reg["arms"][arm]["runner"] != "run_ab":
        return None
    if None in launches:
        return f"{arm}: {LAUNCH} 이 없다. bar16.py harness 로 돌린 결과가 아니다"
    bad = sorted({k for x in launches for k in differing(expected_launch(arm, reg), x, {"started_at"})})
    return f"{arm}: 실행 기록이 등록한 값과 다르다 {bad}" if bad else None


# ---------- 줄 ----------


def was_run(row: dict | None) -> bool:
    """문항을 실제로 풀어 본 줄인가. 성공한 줄에는 응답이 하나 이상 있어야 하고, 응답을 못 받았으면 오류 줄이어야 한다."""
    return bool(row) and (row.get("status") == "error" or bool(row.get("responses")))


def check_rows(arm: str, name: str, rows: list[dict], config: dict, files: dict) -> None:
    """문항마다 한 줄로 줄이기 전에 모든 줄을 본다. 실패한 시도의 줄도 이 군·이 시험의 것이어야 한다."""
    want, solved = LABEL.get(arm, HARNESS_LABEL), set()
    for r in rows:
        at = f"{arm}: {name} 문 {r.get('q_num')}"
        if r.get("arm") != want:
            raise ValueError(f"{arm}: {name} 은 이 군의 결과가 아니다(적힌 이름 {r.get('arm')}, 필요한 이름 {want})")
        f = files.get(r.get("subject"))
        if not f or f["sha256"] != config.get("questions_sha256"):
            raise ValueError(f"{arm}: {r.get('subject')} 문항 파일이 실행 때와 다르다")
        if r.get("exam") != f["exam"] or r.get("q_num") not in f["ids"]:
            raise ValueError(f"{at}: 이 시험의 문항이 아니다({r.get('exam')})")
        if r.get("status") not in ("ok", "error") or r.get("model") != config.get("model"):
            raise ValueError(f"{at}: 상태나 모델 이름이 설정과 맞지 않는다")
        if type(r.get("turns", 0)) is not int or len({len(r.get(k) or []) for k in ("responses", "finish_reasons")} | {r.get("turns", 0)}) != 1:
            raise ValueError(f"{at}: 응답 수가 서로 맞지 않는다")
        if r["status"] == "error":
            if not isinstance(r.get("error"), str) or not r["error"] or r.get("final_choice") is not None:
                raise ValueError(f"{at}: 실패한 까닭이 없거나 답이 적힌 오류 줄이다")
            continue
        if lost := OK_FIELDS - set(r):
            raise ValueError(f"{at}: 빠진 칸 {sorted(lost)}")
        if not was_run(r):
            raise ValueError(f"{at}: 받은 응답이 하나도 없는데 성공이라고 적혀 있다")
        if r["q_num"] in solved:
            raise ValueError(f"{at}: 성공한 답이 두 번 있다")
        if ("tool_calls" in r) == (arm in LABEL) or ("rag" in r) != (arm == "C"):
            raise ValueError(f"{at}: 이 군의 줄에 있을 칸이 아니다")
        solved.add(r["q_num"])


def used_tokens(row: dict) -> list[int] | None:
    """응답마다 서버가 알려 준 출력 토큰. 응답이 없거나, 하나라도 빠졌거나 0 이면 None."""
    used = [u.get("completion_tokens") if isinstance(u, dict) else None for u in row.get("usage_raw") or []]
    return used if used and len(used) == row["turns"] and all(type(u) is int and u > 0 for u in used) else None


def response_caps(arm: str, row: dict, used: list[int], spec: dict) -> list[int] | None:
    """등록한 규칙으로 다시 셈한 응답마다의 상한. 셈할 수 없으면 None.

    대조군은 앞 응답들의 실제 사용량에서 정해진다. 하네스는 단계마다 정해져 있고, 단계는 언제나 tool, final, correction 의 차례다.
    """
    if arm in LABEL:
        b = Budget(**spec["config"]["budget"])
        return [b.main] + [b.grant(sum(used[:i]), b.retries - i + 1) for i in range(1, len(used))]
    seen, caps = row.get("phase_tokens"), []
    if not isinstance(seen, dict) or set(seen) - set(spec["limits"]["per_response"]):
        return None
    for phase, cap in spec["limits"]["per_response"].items():
        t = seen.get(phase) or {"calls": 0, "completion_tokens": 0}
        if type(t["calls"]) is not int or t["calls"] < 0 or sum(used[len(caps):len(caps) + t["calls"]]) != t["completion_tokens"]:
            return None
        caps += [cap] * t["calls"]
    return caps


def _limit_fault(arm: str, r: dict, spec: dict) -> str | None:
    top, used = spec["limits"], used_tokens(r)
    if used is None:
        return "응답마다의 사용량 없음"
    if r["turns"] > top["responses"] or sum(used) != r["completion_tokens"] or sum(used) > top["completion_tokens"]:
        return "응답 수나 토큰 합계"
    caps = response_caps(arm, r, used, spec)
    if caps is None or len(caps) != len(used) or any(u > c for u, c in zip(used, caps)):
        return "응답 하나의 상한"
    if arm in LABEL and r.get("budget") != {"total": top["completion_tokens"], "granted": caps, "used": used, "within": True}:
        return "예산 기록"
    if arm == "C" and r["status"] == "ok" and r["rag"]["chars"] > spec["config"]["rag"]["total_chars"]:
        return "자료의 글자 수"
    return None


def limit_problem(arm: str, rows: list[dict], reg: dict) -> str | None:
    """모든 응답의 출력 토큰을 등록한 상한과 하나씩 맞춰 본다. 줄이 스스로 적은 합계나 within 은 믿지 않는다. 받은 응답이 있는 실패한 시도도 본다."""
    bad = [f"{r['subject']}:{r['q_num']} {why}" for r in rows if (r["status"] == "ok" or r.get("turns")) and (why := _limit_fault(arm, r, reg["arms"][arm]))]
    return f"{arm}: 등록한 출력 상한을 어겼거나 확인할 수 없는 문항 {bad}" if bad else None


def _json(path: pathlib.Path) -> dict:
    if (d := strict_object(path.read_text(encoding="utf-8"))) is None:
        raise ValueError(f"{path.name}: 표준 JSON 객체가 아니다")
    return d


def all_rows(path: pathlib.Path) -> list[dict]:
    """결과 파일의 모든 줄. 실행기의 read_rows 는 개행으로 닫히지 않은 끝을 버리지만, 여기서는 덜 적힌 파일로 보고 거절한다."""
    *lines, tail = path.read_text(encoding="utf-8").split("\n")
    if tail or not lines:
        raise ValueError(f"{path.name}: 비었거나 마지막 줄이 개행으로 닫히지 않았다. 실행을 --resume 으로 이어서 마친 뒤 다시 한다")
    rows = [strict_object(x) for x in lines]
    if None in rows:
        raise ValueError(f"{path.name}: {rows.index(None) + 1}번째 줄이 표준 JSON 객체가 아니다")
    return rows


def bundle(arm: str, path: pathlib.Path) -> dict:
    """결과 파일과 그 옆의 설정을 하나로 묶은 해시. 다른 군의 설정과 바꿔 끼우면 달라진다."""
    parts = {"rows_sha256": sha256_file(path), "config_sha256": sha256_file(path.parent / "run_config.json"),
             "launch_sha256": sha256_file(path.parent / LAUNCH) if (path.parent / LAUNCH).is_file() else None}
    return {"arm": arm, **parts, "bundle_sha256": sha256_text("\0".join([arm, *(v or "-" for v in parts.values())]))}


def load_arm(arm: str, paths: list[pathlib.Path], files: dict, reg: dict) -> dict:
    """files 는 {과목: {"sha256", "exam", "ids"}}. rows 는 {(과목, 번호): 고른 줄}, attempts 는 모든 줄이다."""
    out = {"rows": {}, "attempts": [], "mock": False, "notes": [], "bundles": []}
    configs, launches = [], []
    for p in paths:
        c, side = _json(p.parent / "run_config.json"), p.parent / LAUNCH
        rows = all_rows(p)
        check_rows(arm, p.name, rows, c, files)
        for r in latest(rows).values():
            key = (r["subject"], r["q_num"])
            if key in out["rows"]:
                raise ValueError(f"{arm}: {key} 의 결과가 두 파일에 있다")
            out["rows"][key] = r
        out["attempts"] += rows
        out["mock"] |= bool(c.get("mock"))
        configs.append(c)
        launches.append(_json(side) if side.is_file() else None)
        out["bundles"].append(bundle(arm, p))
    out["notes"] = [x for x in (config_problem(arm, configs, reg), launch_problem(arm, launches, reg), limit_problem(arm, out["attempts"], reg)) if x]
    return out


def question_files(paths) -> tuple[dict, dict]:
    """({과목: 문항 파일의 신원}, {(과목, 번호): 문항})."""
    files, subjects = {}, {}
    for p in paths:
        qs = load_questions(p)
        s = {(q["subject"], q["exam"]) for q in qs}
        if len(s) != 1 or (subject := qs[0]["subject"]) in files:
            raise ValueError(f"{p.name}: 한 파일에는 한 시험의 한 과목만 있어야 하고 과목마다 파일이 하나여야 한다")
        files[subject] = {"sha256": sha256_file(p), "exam": qs[0]["exam"], "ids": {q["q_num"] for q in qs}}
        subjects |= {(subject, q["q_num"]): q for q in qs}
    return files, subjects


def arm_arguments(given: list[list[str]], reg: dict) -> dict[str, list[pathlib.Path]]:
    out = {}
    for name, *paths in given:
        if name not in reg["arms"] or not paths or name in out:
            raise ValueError(f"--arm 의 꼴이 틀렸다: {name}")
        out[name] = [pathlib.Path(p) for p in paths]
    return out


# ---------- 정답을 열기 전의 봉인 ----------


def seal_problem(path, bundles: list[dict]) -> str | None:
    """채점하는 파일이 정답을 열기 전에 해시를 공개한 그 파일인가."""
    if path is None:
        return "정답을 열기 전에 만든 봉인 목록(--sealed)이 없다"
    listed = {b["bundle_sha256"] for b in _json(pathlib.Path(path))["bundles"]}
    changed = sorted({b["arm"] for b in bundles if b["bundle_sha256"] not in listed})
    left = len(listed) - len({b["bundle_sha256"] for b in bundles} & listed)
    if changed:
        return f"봉인한 뒤 결과나 설정이 바뀐 군: {changed}"
    return f"봉인한 결과 가운데 채점에서 빠진 파일이 {left}개 있다" if left else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bar16.py seal", description="정답을 열기 전에 다섯 군의 결과와 설정을 확인하고 해시 목록을 만든다", allow_abbrev=False)
    ap.add_argument("--questions", action="append", type=pathlib.Path, required=True, help="과목마다 한 번")
    ap.add_argument("--arm", action="append", nargs="+", metavar="ARM RESULT", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    try:
        if a.out.exists():
            raise ValueError(f"{a.out.name} 이 이미 있다. 봉인은 한 번만 한다")
        reg = registration()
        files, _ = question_files(a.questions)
        got = {k: load_arm(k, v, files, reg) for k, v in arm_arguments(a.arm, reg).items()}
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as e:
        print(f"봉인하지 않는다: {e}")
        return 2
    notes = [n for g in got.values() for n in g["notes"]]
    out = {"sealed_at": now(), "patch_sha256": patch_sha(), "bundles": [b for g in got.values() for b in g["bundles"]], "items": {k: len(g["rows"]) for k, g in got.items()}, "deviations": notes}
    write_text(a.out, json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"봉인 {len(out['bundles'])}묶음, 문항 {out['items']}, 목록의 SHA-256 {sha256_file(a.out)}")
    for n in notes:
        print(f"등록과 다른 점: {n}")
    return 0
