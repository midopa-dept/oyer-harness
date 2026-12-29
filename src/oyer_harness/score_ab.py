"""결정론 채점기. 정답 파일을 읽는 유일한 모듈이다. 모델을 부르지 않는다."""

import argparse
import json
import math
import pathlib
import re

from .common import load_questions, sha256_file, write_text
from .run_ab import read_rows

Z95 = 1.959963984540054


SUBJECT_IDS = {"민사법": "civil", "공법": "public", "형사법": "criminal"}


class Answers(dict):
    """{문항 번호: 정답}. exam 은 어느 시험의 정답인지(예: bar15-civil)."""

    exam: str


def load_answers(path) -> Answers:
    d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(d, dict) or not isinstance(d.get("exam"), str) or not isinstance(d.get("answers"), dict):
        raise ValueError("정답 파일에 exam 과 answers 가 있어야 한다")
    out = Answers((int(k), v) for k, v in d["answers"].items())
    if any(type(v) is not int or not 1 <= v <= 5 for v in out.values()):
        raise ValueError("정답은 1..5 정수여야 한다")
    out.exam = d["exam"]
    return out


def exam_id(q: dict) -> str:
    """문항의 시험 회차와 과목을 정답 파일의 exam 과 같은 꼴로."""
    m = re.fullmatch(r"제(\d+)회 변호사시험", q["exam"])
    return f"bar{m.group(1)}-{SUBJECT_IDS[q['subject']]}" if m and q["subject"] in SUBJECT_IDS else f"{q['exam']}/{q['subject']}"


def mcnemar_exact(gained: int, regressed: int) -> float:
    """정확 양측 McNemar: 갈린 문항이 반반일 확률(이항 꼬리 두 배, 1 을 넘지 않게)."""
    n, k = gained + regressed, min(gained, regressed)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k: int, n: int) -> list[float] | None:
    """95% Wilson 신뢰구간."""
    if n == 0:
        return None
    p, z2 = k / n, Z95 ** 2
    mid, half = (p + z2 / (2 * n)) / (1 + z2 / n), Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [round(max(0.0, mid - half), 6), round(min(1.0, mid + half), 6)]


def latest(rows: list[dict]) -> dict[int, dict]:
    """문항마다 마지막 줄. 성공한 줄이 있으면 뒤의 오류 줄보다 앞선다."""
    out: dict[int, dict] = {}
    for r in rows:
        if r["q_num"] not in out or r.get("status") == "ok" or out[r["q_num"]].get("status") != "ok":
            out[r["q_num"]] = r
    return out


def paired(ids, a: dict, b: dict, answers: dict) -> dict:
    t = {"n": 0, "both_correct": 0, "gained": 0, "regressed": 0, "both_wrong": 0}
    for i in ids:
        x, y = a[i].get("final_choice") == answers[i], b[i].get("final_choice") == answers[i]
        t["n"] += 1
        t["both_correct" if x and y else "gained" if y else "regressed" if x else "both_wrong"] += 1
    n = t["n"]
    ca, cb = t["both_correct"] + t["regressed"], t["both_correct"] + t["gained"]
    return {**t, "acc_a": round(ca / n, 6) if n else None, "acc_b": round(cb / n, 6) if n else None,
            "delta_pp": round(100 * (cb - ca) / n, 4) if n else None}


def mean(rows, key) -> float | None:
    v = [key(r) for r in rows]
    return round(sum(v) / len(v), 3) if v else None


def share(k: int, n: int) -> dict:
    return {"n": n, "k": k, "rate": round(k / n, 6) if n else None}


def loop_summary(rows: dict[int, dict], answers: dict) -> dict:
    """근거 유무별 정답률, 거부한 뒤집기의 득실, 출력 상한에 닿은 비율. v0.2 결과에는 뒤의 두 칸이 비거나 거칠다."""
    ok = {i: r for i, r in rows.items() if r.get("status") == "ok"}
    right = lambda i, r: r["final_choice"] == answers[i]  # noqa: E731
    out = {"evidence": {}, "flip_rejected": None, "length_stops": None}
    for name, has in (("with_quote", True), ("without_quote", False)):
        part = [(i, r) for i, r in ok.items() if bool(r["verified_quotes"]) == has]
        out["evidence"][name] = share(sum(right(i, r) for i, r in part), len(part))
    bare = [e for r in ok.values() for e in (r.get("evidence") or {}).values()]
    if bare:
        out["evidence"]["units"] = {"n": len(bare), "with_quote": sum(e["quotes"] > 0 for e in bare), "searched_only": sum(not e["quotes"] and e["searched"] for e in bare),
                                    "neither": sum(not e["quotes"] and not e["searched"] for e in bare)}
    if any("flip_rejected" in r for r in ok.values()):
        hit = [(i, r) for i, r in ok.items() if r.get("flip_rejected")]
        out["flip_rejected"] = {"questions": len(hit), "units": sum(len(r["flip_rejected"]) for _, r in hit),
                                "saved": sum(right(i, r) and r["second_choice"] != answers[i] for i, r in hit), "lost": sum(not right(i, r) and r["second_choice"] == answers[i] for i, r in hit)}
    phases: dict[str, list[int]] = {}
    for r in ok.values():
        for k, t in (r.get("phase_tokens") or {}).items():
            c = phases.setdefault(k, [0, 0])
            c[0] += t["length_stops"]
            c[1] += t["calls"]
    out["length_stops"] = {"questions": share(sum("length" in (r.get("finish_reasons") or []) for r in ok.values()), len(ok)), "by_phase": {k: share(*v) for k, v in sorted(phases.items())}}
    return out


def arm_summary(rows: dict[int, dict], answers: dict) -> dict:
    n = len(rows)
    k = sum(r.get("final_choice") == answers[i] for i, r in rows.items())
    ok = [r for r in rows.values() if r.get("status") == "ok"]
    out = {"n": n, "correct": k, "accuracy": round(k / n, 6) if n else None, "wilson95": wilson(k, n),
           "errors": n - len(ok), "no_choice": sum(r.get("final_choice") is None for r in ok), "parse_fallback": sum(bool(r.get("parse_fallback")) for r in ok),
           "truncated": sum("length" in (r.get("finish_reasons") or []) for r in ok),
           "mean_turns": mean(ok, lambda r: r["turns"]), "mean_prompt_tokens": mean(ok, lambda r: r["prompt_tokens"]),
           "mean_completion_tokens": mean(ok, lambda r: r["completion_tokens"]), "mean_elapsed_s": mean(ok, lambda r: r["elapsed_s"]),
           "total_tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in ok)}
    if ok and "tool_calls" in ok[0]:
        good, bad = sum(len(r["verified_quotes"]) for r in ok), sum(len(r["unverified_quotes"]) for r in ok)
        fixed = [(i, r) for i, r in rows.items() if r.get("self_corrected")]
        out.update({
            "mean_tool_calls": mean(ok, lambda r: len(r["tool_calls"])),
            "quotes": {"verified": good, "unverified": bad, "verified_rate": round(good / (good + bad), 6) if good + bad else None,
                       "secondary_only": sum(bool(x.get("secondary")) for r in ok for x in r["verified_quotes"])},
            "self_correction": {"used": len(fixed), "no_first_answer": sum(r["first_choice"] is None for _, r in fixed),
                                "wrong_to_right": sum(r["first_choice"] is not None and r["first_choice"] != answers[i] == r["final_choice"] for i, r in fixed),
                                "right_to_wrong": sum(r["first_choice"] == answers[i] != r["final_choice"] for i, r in fixed),
                                "still_flagged": sum(bool(r["gate_final"]) for _, r in fixed)},
            "loop": loop_summary(rows, answers)})
    return out


def score(questions: list[dict], answers: dict[int, int], a_rows: list[dict], b_rows: list[dict], config: dict | None = None) -> dict:
    if isinstance(answers, Answers) and (exams := sorted({exam_id(x) for x in questions})) != [answers.exam]:
        raise ValueError(f"문항({', '.join(exams)})과 정답({answers.exam})의 시험이 다르다")
    q = {x["q_num"]: x for x in questions}
    if set(q) != set(answers):
        raise ValueError("문항과 정답의 번호가 다르다")
    for name, rows in (("A", a_rows), ("B", b_rows)):
        for r in rows:
            x = q.get(r.get("q_num"))
            if x is None:
                raise ValueError(f"문항에 없는 결과: {name} {r.get('q_num')}")
            if (r.get("exam"), r.get("subject")) != (x["exam"], x["subject"]):
                raise ValueError(f"{name} 문 {r['q_num']} 은 다른 시험의 결과다: {r.get('exam')}/{r.get('subject')} (문항은 {x['exam']}/{x['subject']})")
    a, b = latest(a_rows), latest(b_rows)
    ids = sorted(set(a) & set(b))
    groups = {
        "sub_area": lambda i: q[i]["sub_area"], "polarity": lambda i: q[i]["polarity"],
        "vexations_hit": lambda i: "있음" if b[i].get("vexations_hits") else "없음",
        "self_corrected": lambda i: "교정함" if b[i].get("self_corrected") else "교정 안 함",
        "verified_quote": lambda i: "있음" if b[i].get("verified_quotes") else "없음"}
    table = paired(ids, a, b, answers)
    return {
        "mock": bool((config or {}).get("mock")), "model": (config or {}).get("model"), "questions_total": len(q), "paired": table,
        "mcnemar_exact_p": round(mcnemar_exact(table["gained"], table["regressed"]), 10),
        "arm_a": arm_summary(a, answers), "arm_b": arm_summary(b, answers),
        "breakdown": {g: {v: paired([i for i in ids if f(i) == v], a, b, answers) for v in sorted({f(i) for i in ids})} for g, f in groups.items()},
        "gained_ids": [i for i in ids if a[i].get("final_choice") != answers[i] == b[i].get("final_choice")],
        "regressed_ids": [i for i in ids if a[i].get("final_choice") == answers[i] != b[i].get("final_choice")],
        "missing_a": sorted(set(q) - set(a)), "missing_b": sorted(set(q) - set(b)), "config": config or {}}


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def to_markdown(r: dict) -> str:
    t, a, b = r["paired"], r["arm_a"], r["arm_b"]
    ci = lambda s: "–" if not s["wilson95"] else f"{_pct(s['wilson95'][0])}–{_pct(s['wilson95'][1])}"  # noqa: E731
    out = ["# A/B 채점 결과", ""]
    if r["mock"]:
        out += ["**모의 실행이다. 배선만 시험한 것이며 성능 수치가 아니다.**", ""]
    delta = "–" if t["delta_pp"] is None else f"{t['delta_pp']:+.1f}%p"
    out += [f"모델 `{r['model']}` · 짝지은 문항 {t['n']}/{r['questions_total']} · **Δ {delta}** · 정확 McNemar p = {r['mcnemar_exact_p']:.4g}", "",
            "| | A 단독 | B 하네스 |", "|---|---|---|",
            f"| 정답 | {a['correct']}/{a['n']} ({_pct(a['accuracy'])}) | {b['correct']}/{b['n']} ({_pct(b['accuracy'])}) |",
            f"| 95% Wilson | {ci(a)} | {ci(b)} |"]
    for name, k in (("오류", "errors"), ("답 없음", "no_choice"), ("JSON 예비 파서", "parse_fallback"), ("길이 잘림", "truncated"), ("평균 턴", "mean_turns"),
                    ("평균 입력 토큰", "mean_prompt_tokens"), ("평균 출력 토큰", "mean_completion_tokens"), ("평균 지연(초)", "mean_elapsed_s"), ("전체 토큰", "total_tokens")):
        out.append(f"| {name} | {a[k] if a[k] is not None else '–'} | {b[k] if b[k] is not None else '–'} |")
    out += ["", "| 분할표 | B 맞음 | B 틀림 |", "|---|---|---|", f"| A 맞음 | {t['both_correct']} | {t['regressed']} |", f"| A 틀림 | {t['gained']} | {t['both_wrong']} |", "",
            f"- 새로 맞힌 문항: {r['gained_ids'] or '없음'}", f"- 새로 틀린 문항: {r['regressed_ids'] or '없음'}"]
    if "quotes" in b:
        s = b["self_correction"]
        out += [f"- 인용 검증률: {_pct(b['quotes']['verified_rate'])} (확인 {b['quotes']['verified']}, 미확인 {b['quotes']['unverified']}, 형식규칙만 인용 {b['quotes']['secondary_only']})",
                f"- 자가교정: {s['used']}문항, 틀림→맞음 {s['wrong_to_right']}, 맞음→틀림 {s['right_to_wrong']}, 교정 뒤에도 지적 남음 {s['still_flagged']}"]
        loop = b["loop"]
        frac = lambda x: f"{x['k']}/{x['n']} ({_pct(x['rate'])})"  # noqa: E731
        out.append(f"- 근거 유무별 정답률: 확인된 인용 있음 {frac(loop['evidence']['with_quote'])}, 없음 {frac(loop['evidence']['without_quote'])}")
        if u := loop["evidence"].get("units"):
            out.append(f"- 판정 단위 {u['n']}개: 인용 있음 {u['with_quote']}, 검색만 함 {u['searched_only']}, 둘 다 없음 {u['neither']}")
        if f := loop["flip_rejected"]:
            out.append(f"- 거부한 뒤집기: {f['questions']}문항 {f['units']}단위, 거부해서 맞음 {f['saved']}, 거부해서 틀림 {f['lost']}")
        ends = loop["length_stops"]
        out.append(f"- 출력 상한 도달: {frac(ends['questions'])}문항" + "".join(f", {k} {frac(v)}" for k, v in ends["by_phase"].items()))
    for g, name in (("sub_area", "세부 과목(추정)"), ("polarity", "발문 극성"), ("vexations_hit", "형식규칙 적중"), ("self_corrected", "자가교정"), ("verified_quote", "확인된 인용")):
        out += ["", f"## {name}", "", "| 구분 | 문항 | A | B | Δ | 새로 맞힘 | 새로 틀림 |", "|---|---|---|---|---|---|---|"]
        out += [f"| {k} | {v['n']} | {_pct(v['acc_a'])} | {_pct(v['acc_b'])} | {v['delta_pp']:+.1f}%p | {v['gained']} | {v['regressed']} |" for k, v in r["breakdown"][g].items()]
    out += ["", "오류와 답 없음은 틀린 것으로 센다. 분해 표는 문항 수가 적어 참고용이다."]
    if r["missing_a"] or r["missing_b"]:
        out.append(f"실행하지 않은 문항: A {len(r['missing_a'])}개, B {len(r['missing_b'])}개.")
    return "\n".join(out) + "\n"


def load_config(run_dir: pathlib.Path, questions: pathlib.Path) -> dict:
    """실행 설정. 없거나 읽을 수 없으면 모의 실행인지, 어떤 문항·모델의 결과인지 알 수 없으므로 ValueError."""
    p = run_dir / "run_config.json"
    if not p.exists():
        raise ValueError(f"{p.name} 이 없어 어떤 설정의 결과인지, 모의 실행인지 알 수 없다")
    c = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(c, dict) or not isinstance(c.get("mock"), bool) or not isinstance(c.get("model"), str):
        raise ValueError(f"{p.name} 에 mock·model 이 없다")
    if c.get("questions_sha256") != sha256_file(questions):
        raise ValueError("실행에 쓴 문항 파일과 채점할 문항 파일이 다르다")
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oyer_harness.score_ab", description=__doc__)
    ap.add_argument("--run-dir", type=pathlib.Path, required=True, help="arm_a.jsonl·arm_b.jsonl 이 든 폴더")
    ap.add_argument("--questions", type=pathlib.Path, required=True)
    ap.add_argument("--answers", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    try:
        config = load_config(a.run_dir, a.questions)
        r = score(load_questions(a.questions), load_answers(a.answers), read_rows(a.run_dir / "arm_a.jsonl"), read_rows(a.run_dir / "arm_b.jsonl"), config)
    except ValueError as e:
        print(f"채점하지 않는다: {e}")
        return 2
    write_text(a.run_dir / "report.json", json.dumps(r, ensure_ascii=False, indent=1) + "\n")
    write_text(a.run_dir / "report.md", to_markdown(r))
    print(to_markdown(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
