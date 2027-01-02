"""다섯 군을 한꺼번에 채점한다. 정답 파일은 oyer_harness.score_ab.load_answers 로만 읽는다. 모델을 부르지 않는다."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics

from oyer_harness.common import write_text
from oyer_harness.score_ab import Z95, exam_id, load_answers, mcnemar_exact, wilson

from .results import arm_arguments, load_arm, question_files, read_as_json, seal_problem, submitted, unreadable, was_run
from .runner import registration

FORMATS = ("json", "loose", "fallback", "unparsed", "error", "missing")


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm–Bonferroni 로 고친 p."""
    out, top = {}, 0.0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda x: x[1])):
        top = max(top, min(1.0, (len(ps) - i) * p))
        out[k] = top
    return out


def paired_ci(gained: int, regressed: int, n: int) -> list[float] | None:
    """짝지은 정답률 차이의 95% 구간(Agresti–Min: 네 칸에 0.5씩 더한 Wald), 퍼센트포인트."""
    if not n:
        return None
    b, c, m = gained + 0.5, regressed + 0.5, n + 2
    d, half = (b - c) / m, Z95 * math.sqrt((b + c) - (b - c) ** 2 / m) / m
    return [round(100 * max(-1.0, d - half), 2), round(100 * min(1.0, d + half), 2)]


def outcome(row: dict | None, right: set[int]) -> dict:
    """한 문항의 판정.

    strict   모델이 표준 JSON 으로 마지막에 낸 번호가 정답이다(주 지표). 표준에 맞는지는 results.strict_object 가 정한다.
    system   프로그램이 JSON 으로 읽은 문항에서 최종 답으로 내놓은 번호가 정답이다. 느슨하게 읽은 답과 하네스가 계산하거나 되돌린 번호도 들어간다.
    lenient  글에서 건진 번호까지 센다.
    origin   최종 번호가 어디서 왔는가: 모델이 낸 그대로(submitted), 하네스가 바꿈(altered), 모델의 마지막 답이 규격 밖(loose), 글에서 건짐(prose).
    """
    none = {"strict": False, "system": False, "lenient": False, "origin": None, "capped": False, "ended_capped": False}
    if row is None:
        return {"format": "missing", **none}
    if row.get("status") != "ok":
        return {"format": "error", **none}
    said, choice, stops = submitted(row), row.get("final_choice"), row.get("finish_reasons") or []
    if row.get("parse_fallback") or not read_as_json(row):
        form = "unparsed" if choice is None else "fallback"
    else:
        form = "json" if said is not None else "loose"
    return {"format": form, "strict": form == "json" and said in right, "system": form in ("json", "loose") and choice in right, "lenient": choice in right,
            "origin": None if choice is None else "prose" if form == "fallback" else "loose" if form == "loose" else "submitted" if said == choice else "altered",
            "capped": "length" in stops, "ended_capped": stops[-1:] == ["length"]}


def tally(items: list[tuple[dict, dict | None]]) -> dict:
    """군 하나의 문항별 최종 결과. items 는 (판정, 고른 줄). 버린 시도는 attempts_summary 가 센다."""
    n, ok = len(items), [r for _, r in items if r and r.get("status") == "ok"]
    k = sum(o["strict"] for o, _ in items)
    capped = [o for o, _ in items if o["capped"]]
    nums = lambda key: [r[key] for r in ok]  # noqa: E731
    stat = lambda v: {"mean": round(statistics.mean(v), 1), "median": statistics.median(v), "max": max(v), "total": round(sum(v), 1)} if v else None  # noqa: E731
    return {"n": n, "strict": k, "strict_rate": round(k / n, 6) if n else None, "wilson95": wilson(k, n), "system": sum(o["system"] for o, _ in items), "lenient": sum(o["lenient"] for o, _ in items),
            "format": {f: sum(o["format"] == f for o, _ in items) for f in FORMATS}, "origin": {f: sum(o["origin"] == f for o, _ in items) for f in ("submitted", "altered", "loose", "prose")},
            "capped": {"any_response": len(capped), "strict_correct": sum(o["strict"] for o in capped), "last_response": sum(o["ended_capped"] for o, _ in items)},
            "responses": stat(nums("turns")), "completion_tokens": stat(nums("completion_tokens")), "prompt_tokens": stat(nums("prompt_tokens")), "wall_s": stat(nums("wall_s"))}


def attempts_summary(rows: list[dict]) -> dict:
    """실패해서 버린 것까지 모든 시도. 실패한 요청의 토큰은 서버가 알려 주지 않으므로 합계는 저장된 응답만의 하한이다.

    대조군은 실패하기 전에 받은 응답도 남긴다. v1.0.1 의 run_ab 는 남기지 않으므로 그런 시도의 수를 errors_without_replies 로 따로 센다.
    """
    failed = [r for r in rows if r.get("status") != "ok"]
    unread = [n for r in rows if (n := unreadable(r))]
    per = {}
    for r in rows:
        per[r["subject"], r["q_num"]] = per.get((r["subject"], r["q_num"]), 0) + 1
    timed = [r["wall_s"] for r in rows if "wall_s" in r]
    return {"attempts": len(rows), "errors": len(failed), "questions_with_errors": len({(r["subject"], r["q_num"]) for r in failed}), "most_attempts_per_question": max(per.values(), default=0),
            "unreadable_replies": {"questions": len(unread), "replies": sum(unread)}, "known_completion_tokens": sum(r.get("completion_tokens", 0) for r in rows), "errors_without_replies": sum("responses" not in r for r in failed),
            "known_wall_s": round(sum(timed), 1), "attempts_without_time": len(rows) - len(timed)}


def compare(ids, x: dict, y: dict, key: str = "strict") -> dict:
    """y 가 x 보다 나은가. gained 는 y 만 맞힌 문항."""
    t = {"n": 0, "both": 0, "gained": 0, "regressed": 0, "neither": 0}
    for i in ids:
        a, b = x[i][key], y[i][key]
        t["n"] += 1
        t["both" if a and b else "gained" if b else "regressed" if a else "neither"] += 1
    return {**t, "delta_pp": round(100 * (t["gained"] - t["regressed"]) / t["n"], 2) if t["n"] else None, "ci95_pp": paired_ci(t["gained"], t["regressed"], t["n"]),
            "p": mcnemar_exact(t["gained"], t["regressed"])}


def score(subjects: dict, answers: dict, arms: dict, *, primary, secondary, void=frozenset(), alpha: float = 0.05, attempts: dict | None = None, registered: bool = False, deviant=frozenset()) -> dict:
    """subjects {(과목, 번호): 문항}, answers {같은 열쇠: 정답 집합}, arms {군: {같은 열쇠: 줄}}.

    비교의 수는 등록한 그대로다. 결과가 하나도 없는 군이 낀 비교는 p=1 로 두고 Holm 의 가족에 남긴다.
    주 비교의 기각 여부는 등록한 구성으로 세 군의 모든 문항을 푼 뒤에만 낸다. 그 전에는 None 이다.
    registered 는 문항 수·봉인처럼 모든 군에 걸린 조건을 확인했다는 뜻이며 적지 않으면 확증 판정이 없다. deviant 는 등록한 구성과 다르게 돌린 군이다.
    줄이 없는 문항은 틀린 것으로 센다. 응답 없이 성공이라고 적힌 줄도 풀지 않은 것이다. void(전원 정답)는 결과가 있는 모든 군이 맞은 것으로 센다.
    """
    if set(subjects) != set(answers):
        raise ValueError("문항과 정답의 번호가 다르다")
    ids = sorted(subjects)
    arms = {a: rows for a, rows in arms.items() if rows}
    for name, rows in arms.items():
        if extra := set(rows) - set(ids):
            raise ValueError(f"{name}: 문항에 없는 결과 {sorted(extra)[:3]}")
    named = list(dict.fromkeys(a for pair in (*primary, *secondary) for a in pair))
    state = {a: "absent" if a not in arms else "complete" if all(was_run(arms[a].get(i)) for i in ids) else "partial" for a in dict.fromkeys([*sorted(named), *arms])}
    marks = {a: {i: outcome(rows.get(i), answers[i]) | ({"strict": True, "system": True, "lenient": True} if i in void else {}) for i in ids} for a, rows in arms.items()}
    groups = {s: [i for i in ids if i[0] == s] for s in sorted({i[0] for i in ids})}

    def family(which, ready):
        made = {}
        for x, y in which:
            if x not in arms or y not in arms:
                made[f"{y} vs {x}"] = {"status": "not_run", "p": 1.0}
                continue
            json_both = [i for i in ids if marks[x][i]["format"] == marks[y][i]["format"] == "json"]
            made[f"{y} vs {x}"] = {"status": "complete" if state[x] == state[y] == "complete" else "partial", **compare(ids, marks[x], marks[y]), "system": compare(ids, marks[x], marks[y], "system"),
                                   "lenient": compare(ids, marks[x], marks[y], "lenient"), "both_json_only": compare(json_both, marks[x], marks[y]),
                                   "by_subject": {s: compare(g, marks[x], marks[y]) for s, g in groups.items()}}
        fixed = holm({k: v["p"] for k, v in made.items()})
        for (x, y), (k, v) in zip(which, made.items()):
            v |= {"p_holm": fixed[k], "reject": fixed[k] < alpha if ready(x, y, v) else None}
            if v["status"] != "not_run":
                v["favours"] = y if v["gained"] > v["regressed"] else x if v["regressed"] > v["gained"] else None
        return made

    done = all(state[a] == "complete" for pair in primary for a in pair)
    sound = done and registered and not any(a in deviant for pair in primary for a in pair)
    light = ("n", "strict", "strict_rate", "wilson95", "system", "lenient")
    return {"n": len(ids), "void": sorted(map(list, void)), "alpha": alpha, "state": state, "primary_complete": done, "confirmatory": sound,
            "arms": {a: {**tally([(marks[a][i], arms[a].get(i)) for i in ids]), "all_attempts": attempts_summary((attempts or {}).get(a, list(arms[a].values()))),
                         "by_subject": {s: {k: v for k, v in tally([(marks[a][i], arms[a].get(i)) for i in g]).items() if k in light} for s, g in groups.items()}} for a in arms},
            "primary": family(primary, lambda x, y, v: sound), "secondary": family(secondary, lambda x, y, v: v["status"] == "complete" and registered and not {x, y} & set(deviant))}


def markdown(r: dict, title: str) -> str:
    pct = lambda x: "–" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    out = [f"# {title}", ""]
    if r.get("mock"):
        out += ["**모의 실행이다. 배선만 시험한 것이며 성능 수치가 아니다.**", ""]
    if not r["confirmatory"]:
        why = [f"{a} {'결과 없음' if s == 'absent' else '일부 문항만'}" for a, s in r["state"].items() if s != "complete"]
        out += [f"**확증 판정을 내지 않는다. 아래는 기술통계다.** {'미완: ' + ', '.join(why) if why else '등록한 구성의 결과가 아니다'}.", ""]
    out += ["엄격 점수는 모델이 표준 JSON 으로 낸 번호만 센다. 결과가 없는 문항은 틀린 것으로 센다.", "",
            "| 군 | 정답(엄격) | 95% Wilson | 프로그램의 최종 답 | 글에서 건진 답 포함 | 규격 밖 답·글·못 읽음·오류·없음 | 하네스가 바꾼 답 | 평균 출력 토큰 | 평균 시간(초) |", "|---|---|---|---|---|---|---|---|---|"]
    for a, s in r["arms"].items():
        w, f = s["wilson95"], s["format"]
        mean = lambda k: s[k]["mean"] if s[k] else "–"  # noqa: B023, E731
        out.append(f"| {a} | {s['strict']}/{s['n']} ({pct(s['strict_rate'])}) | {pct(w[0])}–{pct(w[1])} | {s['system']} | {s['lenient']} | {f['loose']}·{f['fallback']}·{f['unparsed']}·{f['error']}·{f['missing']} | {s['origin']['altered']} | {mean('completion_tokens')} | {mean('wall_s')} |")
    out += ["", "## 길이 상한과 모든 시도", "", "실패해서 다시 푼 시도까지 센다. 토큰은 저장된 응답만의 합이다. 실패한 요청의 토큰은 어느 군도 알 수 없고, A·D·E 는 실패하기 전에 받은 응답도 남기지 않는다.", "",
            "| 군 | 한 응답이라도 상한 도달(그 가운데 맞음) | 마지막 응답이 상한 도달 | 시도(한 문항 최대) | 오류 | 읽지 못한 응답(문항) | 저장된 응답의 출력 토큰 | 앞 응답을 남기지 않은 오류 |", "|---|---|---|---|---|---|---|---|"]
    for a, s in r["arms"].items():
        c, t = s["capped"], s["all_attempts"]
        out.append(f"| {a} | {c['any_response']}({c['strict_correct']}) | {c['last_response']} | {t['attempts']}({t['most_attempts_per_question']}) | {t['errors']} | {t['unreadable_replies']['replies']}({t['unreadable_replies']['questions']}) | {t['known_completion_tokens']} | {t['errors_without_replies']} |")
    verdict = {True: "기각", False: "기각 못 함", None: "판정 안 함"}
    for name, fam in (("주 비교", r["primary"]), ("보조 비교(탐색)", r["secondary"])):
        out += ["", f"## {name}", "", "| 비교 | Δ(%p) | 95% 구간 | 앞만 맞음 | 뒤만 맞음 | McNemar p | Holm p | 판정 | 최종 답 기준 Δ(%p)·p |", "|---|---|---|---|---|---|---|---|---|"]
        for k, v in fam.items():
            if v["status"] == "not_run":
                out.append(f"| {k} | 실행하지 않음 | – | – | – | 1(배정) | {v['p_holm']:.4g} | 판정 안 함 | – |")
            else:
                out.append(f"| {k} | {v['delta_pp']:+.1f} | {v['ci95_pp'][0]:+.1f}–{v['ci95_pp'][1]:+.1f} | {v['gained']} | {v['regressed']} | {v['p']:.4g} | {v['p_holm']:.4g} | {verdict[v['reject']]} | {v['system']['delta_pp']:+.1f}·{v['system']['p']:.4g} |")
        out += ["", "| 비교 | 과목 | Δ(%p) | 앞만 맞음 | 뒤만 맞음 | p(보정 안 함) |", "|---|---|---|---|---|---|"]
        out += [f"| {k} | {s} | {x['delta_pp']:+.1f} | {x['gained']} | {x['regressed']} | {x['p']:.4g} |" for k, v in fam.items() for s, x in v.get("by_subject", {}).items()]
    if r.get("bundles"):
        out += ["", "## 채점한 파일", "", "| 군 | 결과와 설정을 묶은 SHA-256 |", "|---|---|"] + [f"| {b['arm']} | `{b['bundle_sha256']}` |" for b in r["bundles"]]
    return "\n".join(out) + "\n"


def load_amendments(path) -> tuple[dict, frozenset]:
    """확정 정답이 바뀐 문항. {"source": "공고", "multiple": {"민사법:12": [2, 4]}, "void": ["공법:7"]}. 출처 없이는 받지 않는다."""
    if path is None:
        return {}, frozenset()
    d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not d.get("source") or set(d) - {"source", "multiple", "void"}:
        raise ValueError("정답 변경 파일에는 source 가 있어야 하고 multiple·void 만 더 쓴다")
    key = lambda s: (s.rpartition(":")[0], int(s.rpartition(":")[2]))  # noqa: E731
    return {key(k): set(v) for k, v in d.get("multiple", {}).items()}, frozenset(map(key, d.get("void", [])))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bar16.py score", description=__doc__, allow_abbrev=False)
    ap.add_argument("--set", action="append", nargs=2, metavar=("QUESTIONS", "ANSWERS"), type=pathlib.Path, required=True, help="과목마다 한 번")
    ap.add_argument("--arm", action="append", nargs="+", metavar="ARM RESULT", required=True, help="A 결과.jsonl [결과.jsonl …]")
    ap.add_argument("--amendments", type=pathlib.Path)
    ap.add_argument("--key", choices=["provisional", "final"], required=True, help="정답가안인가 확정 정답인가")
    ap.add_argument("--sealed", type=pathlib.Path, help="정답을 열기 전에 bar16.py seal 이 만든 해시 목록")
    ap.add_argument("--exploratory", action="store_true", help="등록한 구성과 다른 실행도 채점하되 보고서에 그렇게 적는다")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    try:
        reg = registration()
        files, subjects = question_files([q for q, _ in a.set])
        got = {name: load_arm(name, paths, files, reg) for name, paths in arm_arguments(a.arm, reg).items()}
        bundles = [b for g in got.values() for b in g["bundles"]]
        counts = {s: len(f["ids"]) for s, f in files.items()}
        shared = [n for n in (seal_problem(a.sealed, bundles), None if counts == reg["exam"]["expected_items"] else f"문항 수가 등록과 다르다: {counts}") if n]
        notes, deviant = shared + [n for g in got.values() for n in g["notes"]], {k for k, g in got.items() if g["notes"]}
        if notes and not a.exploratory:
            raise ValueError("; ".join(notes) + ". 그래도 보려면 --exploratory")
        answers = {}  # 여기서부터 정답을 연다. 위에서 걸리면 정답 파일은 열리지 않는다
        for (qp, ap_), (subject, f) in zip(a.set, files.items()):
            key = load_answers(ap_)
            if exam_id({"exam": f["exam"], "subject": subject}) != key.exam or f["ids"] != set(key):
                raise ValueError(f"{qp.name} 과 {ap_.name} 이 같은 시험이 아니다")
            answers |= {(subject, n): {v} for n, v in key.items()}
        multiple, void = load_amendments(a.amendments)
        if unknown := (set(multiple) | void) - set(answers):
            raise ValueError(f"정답 변경 파일에 없는 문항이 있다: {sorted(unknown)}")
        r = score(subjects, answers | multiple, {k: g["rows"] for k, g in got.items()}, primary=reg["primary"], secondary=reg["secondary"], void=void, alpha=reg["alpha"],
                  attempts={k: g["attempts"] for k, g in got.items()}, registered=not shared, deviant=deviant)
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as e:
        print(f"채점하지 않는다: {e}")
        return 2
    r |= {"mock": any(g["mock"] for g in got.values()), "bundles": bundles, "answer_key": a.key, "deviations": notes}
    title = ("제16회 채점 결과" if not shared and not deviant & {x for pair in reg["primary"] for x in pair} else "등록 밖의 채점 결과") + (" — 정답가안(임시)" if a.key == "provisional" else " — 확정 정답")
    write_text(a.out.with_suffix(".json"), json.dumps(r, ensure_ascii=False, indent=1) + "\n")
    text = markdown(r, title) + ("\n등록과 다른 점: " + "; ".join(notes) + "\n" if notes else "")
    write_text(a.out.with_suffix(".md"), text)
    print(text)
    return 0
