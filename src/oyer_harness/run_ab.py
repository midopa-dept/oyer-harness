"""재현 가능한 A/B 실행기.

문항마다 결과를 arm_a.jsonl·arm_b.jsonl 에 한 줄씩 덧붙이기만 한다. 같은 폴더에서 --resume 하면 끝난 문항은 건너뛴다.
연결 끊김처럼 일시적인 오류로 실패한 문항은 실행 끝에 한 번만 다시 풀고, 두 시도를 모두 적는다(attempt 1·2).
회차·색인·벡터·프로필이 서로 맞지 않으면 아무것도 부르지 않고 2 로 끝난다.
429·402 나 한도 문구를 만나면 STOP-LIMIT 를 남기고 바로 끝난다(종료 코드 42). 이미 적은 결과는 건드리지 않는다.
"""

import argparse
import dataclasses
import json
import os
import pathlib
import re
import sqlite3
import time

from . import __version__
from .common import canon_json, default_path, load_questions, sha256_file, sha256_text, write_text
from .corpus import ForbiddenPath, check_path, db_cutoff, ro
from .harness import BASE_SYSTEM, HARNESS_SYSTEM, solve_baseline, solve_harness
from .lawapi import LawApiAuthError, LawClient, load_oc
from .llm import ChatClient, LLMError, LLMFatal, LLMTransient, MockClient, RateLimitStop, check_extra_body
from .profile import EVIDENCE_GATES, Exam, Profile, ProfileError, load_exam, load_profile
from .tools import Corpus

EXIT_LIMIT = 42
STOP_NAME = "STOP-LIMIT"
MAX_CONSECUTIVE_ERRORS = 3
DEFAULT_MODEL, DEFAULT_MAX_TOKENS, DEFAULT_TURNS = "deepseek-v4.1-flash", 16000, 4
MATERIAL_SHA = ("db_sha256", "index_sha256", "vectors_sha256", "archive_sha256", "shelf3_sha256")  # A 만 돌린 실행에는 비어 있고, B 를 이어 할 때 채운다


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def append(path: pathlib.Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_rows(path: pathlib.Path) -> list[dict]:
    """마지막 개행 뒤의 끊긴 조각은 바이트째 버린다. 개행으로 끝난 줄이 깨졌으면 멈춘다."""
    if not path.exists():
        return []
    out = []
    for i, line in enumerate(path.read_bytes().split(b"\n")[:-1], 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line.decode("utf-8")))
        except ValueError:  # UnicodeDecodeError·JSONDecodeError
            raise ValueError(f"{path.name}:{i} 깨진 줄") from None
    return out


def mend_tail(path: pathlib.Path) -> None:
    """마지막 줄이 개행 없이 끊겼으면 개행으로 닫지 않고 끊긴 조각만 .partial 로 옮긴다."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        with open(path.with_name(path.name + ".partial"), "ab") as f:
            f.write(data[cut:] + b"\n")
        with open(path, "r+b") as f:
            f.truncate(cut)


def parse_ids(s: str | None) -> list[int] | None:
    """'1,5,10-12' → [1, 5, 10, 11, 12]."""
    if not s:
        return None
    out: list[int] = []
    for part in s.split(","):
        a, _, b = part.strip().partition("-")
        out += range(int(a), int(b or a) + 1)
    return list(dict.fromkeys(out))


def extra_body_arg(s: str) -> dict:
    try:
        return check_extra_body(json.loads(s))
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def code_sha() -> str:
    here = pathlib.Path(__file__).resolve().parent
    return sha256_text("".join(sha256_file(p) for p in sorted(here.glob("*.py"))))


def run(questions: list[dict], *, llm, corpus: Corpus | None, out_dir: pathlib.Path, arms: str, max_turns: int = DEFAULT_TURNS, live_client=None,
        log=print, stop_files: tuple = (), profile: Profile | None = None, harness_mode: str = "v02", auto_borrowed: bool = False) -> int:
    """문항마다 A, B 차례로 푼다. 일시 오류는 끝에 한 번 더 푼다. 종료 코드를 돌려준다."""
    out_dir = pathlib.Path(out_dir)
    paths = {a: out_dir / f"arm_{a.lower()}.jsonl" for a in arms}
    done = {}
    for a, p in paths.items():
        mend_tail(p)
        done[a] = {r["q_num"] for r in read_rows(p) if r.get("status") == "ok"}

    def solve(q: dict, a: str) -> dict:
        if a == "A":
            return solve_baseline(q, llm)
        if harness_mode == "v03":
            from .harness_v03 import solve_harness_v03  # 개인 자료(sources)는 평가에서 열지 않는다
            client = llm
            if profile.policy == "guided":
                from .guided import Guided
                client = Guided(llm, profile, corpus, q)
            return solve_harness_v03(q, client, corpus, profile, **({"auto_borrowed": True} if auto_borrowed else {}))
        return solve_harness(q, llm, corpus, max_turns=max_turns, live_client=live_client)

    jobs = [(q, a, 1) for q in questions for a in arms if q["q_num"] not in done[a]]
    errors, again = 0, []
    while jobs or again:
        if not jobs:
            log(f"일시 오류로 실패한 {len(again)}건을 한 번 더 푼다")
            jobs, again, errors = again, [], 0
        q, a, attempt = jobs.pop(0)
        base = {"q_num": q["q_num"], "arm": a, "attempt": attempt, "exam": q["exam"], "subject": q["subject"], "sub_area": q["sub_area"], "polarity": q["polarity"],
                "model": llm.model, "at": now()}
        t0 = time.monotonic()
        try:
            hit = next((s for s in stop_files if pathlib.Path(s).exists()), None)
            if hit:
                raise RateLimitStop(f"{pathlib.Path(hit).name} 파일이 있다")
            got = solve(q, a)
        except RateLimitStop as e:
            write_text(out_dir / STOP_NAME, f"{now()} 문 {q['q_num']} {a}: {e}\n")
            log(f"STOP-LIMIT 문 {q['q_num']} {a}: {e}")
            return EXIT_LIMIT
        except LLMFatal as e:
            log(f"중단: {e}")
            return 2
        except LLMError as e:
            errors += 1
            append(paths[a], {**base, "status": "error", "error": str(e), "transient": isinstance(e, LLMTransient), "final_choice": None})
            log(f"문 {q['q_num']} {a}: 오류 {e}")
            if errors >= MAX_CONSECUTIVE_ERRORS:
                log(f"오류가 {errors}번 이어져 멈춘다")
                return 3
            if attempt == 1 and isinstance(e, LLMTransient):
                again.append((q, a, 2))
            continue
        errors = 0
        append(paths[a], {**base, "status": "ok", **got, "wall_s": round(time.monotonic() - t0, 3)})
        extra = "" if a == "A" else f" 도구 {len(got['tool_calls'])} 규칙 {len(got['vexations_hits'])} 교정 {int(got['self_corrected'])}"
        log(f"문 {q['q_num']} {a}: {got['final_choice']}번 턴 {got['turns']} 토큰 {got['prompt_tokens']}+{got['completion_tokens']}{extra}")
    return 0


# ---------- 사고 상한 스모크 ----------

PROBE_SLACK = 1500  # 사고가 끝난 뒤 답을 적는 데 드는 토큰의 여유
PROBE_QUESTION = """다음 다섯 문장 가운데 옳지 않은 것 하나를 고르시오. 갑·을·병·정·무 다섯 사람이 원탁에 앉아 있다. 갑의 바로 오른쪽은 을이고, 병은 갑과 이웃하지 않으며, 정은 을과 이웃하지 않는다.
① 을의 바로 오른쪽은 병이거나 무이다. ② 정은 갑의 바로 왼쪽일 수 있다. ③ 무는 갑과 을 모두와 이웃할 수 있다. ④ 병과 정은 이웃할 수 있다. ⑤ 가능한 배치는 하나보다 많다."""


def probe_reasoning_budget(make_client, extra_body: dict) -> dict:
    """합성 문제 하나를 reasoning_budget_tokens 1,024 · 4,096 · 없음으로 한 번씩 보내 서버가 그 값을 지키는지 본다. LLM 을 세 번 부른다."""
    tries = []
    for budget in (1024, 4096, None):
        body = {k: v for k, v in extra_body.items() if k != "reasoning_budget_tokens"} | ({"reasoning_budget_tokens": budget} if budget else {})
        r = make_client(body).chat([{"role": "system", "content": BASE_SYSTEM}, {"role": "user", "content": PROBE_QUESTION}])
        tries.append({"reasoning_budget_tokens": budget, "completion_tokens": r.completion_tokens, "reasoning_chars": r.reasoning_chars, "finish_reason": r.finish_reason, "elapsed_s": r.elapsed_s})
    a, b, c = (t["completion_tokens"] for t in tries)
    return {"honored": bool(a and b and a <= 1024 + PROBE_SLACK and b <= 4096 + PROBE_SLACK and c > b), "slack": PROBE_SLACK, "tries": tries}


# ---------- 자료 열기 ----------


def open_encoder(index: pathlib.Path, model: pathlib.Path):
    from .vectors import load_encoder
    return load_encoder(index, model)


def flag_problem(a, exam: Exam) -> str | None:
    """함께 쓸 수 없는 인자. 문제가 없으면 None."""
    if a.harness_mode != "v03" and (a.evidence_gate or a.auto_borrowed or a.shelf2_preview or a.shelf3_index):
        return "근거 검사·준용·추가 선반은 --harness-mode v03 에서만 쓴다"
    if a.harness_mode == "v03":
        if not (a.profile and a.index):
            return "v03 에는 --profile, --index 가 모두 있어야 한다"
        if getattr(a, "policy", None) != "guided" and a.retrieval != "adaptive":
            return "classic 에는 --retrieval adaptive 가 필요하다"
    if a.retrieval == "adaptive" and not (a.index and a.vectors and a.encoder):
        return "adaptive 에는 --index, --vectors, --encoder 가 모두 있어야 한다"
    if a.retrieval == "lexical" and (a.vectors or a.encoder):
        return "lexical 은 벡터를 쓰지 않는다. --vectors·--encoder 를 빼거나 --retrieval adaptive 로 한다"
    if not a.index and (a.archive or a.excerpt_mode or a.shelf2_tail is not None or a.shelf2_binary):
        return "--archive·--excerpt-mode·--shelf2-tail·--shelf2-binary 는 --index 와 함께 쓴다"
    if a.index and a.allow_live_law_api:
        return "실시간 조회는 --index 와 함께 쓰지 않는다"
    given = [f for f, v in (("--model", a.model), ("--max-tokens", a.max_tokens), ("--seed", a.seed), ("--extra-body", a.extra_body)) if v is not None]
    if a.profile and given:
        return f"--profile 이 정하는 값이다. 프로필 파일에서 바꾼다: {', '.join(given)}"
    if a.harness_mode == "v03" and a.max_turns is not None:
        return "v03 의 턴 수는 프로필의 max_turns 가 정한다"
    return None


def exam_problem(questions: list[dict], exam: Exam) -> str | None:
    """문항이 적은 회차와 --exam 이 어긋나면 다른 회차의 상한으로 풀게 된다."""
    named = {m[1] for q in questions if (m := re.fullmatch(r"제(\d+)회 변호사시험", q["exam"]))}
    want = re.fullmatch(r"bar(\d+)", exam.name)
    return f"문항은 제{', '.join(sorted(named))}회인데 --exam 은 {exam.name} 이다" if want and named - {want[1]} else None


def open_material(a, exam: Exam):
    """(Library 나 None, 실행 기록에 적을 해시). 회차와 맞지 않으면 ValueError."""
    if a.db is None and not a.index:
        a.db = default_path("corpus", "legal_sensory.db")
    side = getattr(a, "shelf3_index", None)
    if side:
        side = check_path(side)
    for p in filter(None, (a.db, a.index, a.archive, side)):
        if not p.is_file():
            raise ValueError(f"자료 파일이 없다: {p.name}")
    sha = dict.fromkeys(MATERIAL_SHA)
    if a.db:
        sha["db_sha256"] = sha256_file(a.db)
    if side:
        sha["shelf3_sha256"] = sha256_file(side)
    if not a.index:
        db = ro(a.db)
        try:
            made = db_cutoff(db)
        finally:
            db.close()
        if made != exam.cutoff:
            raise ValueError(f"자료 DB 의 상한 {made} 이 회차의 상한 {exam.cutoff} 와 다르다")
        return None, sha
    from .library import Library
    encoder = open_encoder(a.index, a.encoder) if a.retrieval == "adaptive" else None
    engine = {k: v for k, v in (("excerpt", a.excerpt_mode), ("shelf2_tail", a.shelf2_tail), ("shelf2_vector_mode", "binary" if a.shelf2_binary else None)) if v is not None}
    lib = Library(a.index, base=a.db, vectors=a.vectors, encoder=encoder, archive=a.archive, cutoff=exam.cutoff, law_as_of=exam.law_as_of, retrieval=a.retrieval,
                  shelf2_preview=getattr(a, "shelf2_preview", False), shelf3_index=side, **engine)
    sha["index_sha256"] = sha256_file(a.index)
    if lib.engine.dense:
        sha["vectors_sha256"] = sha256_file(lib.engine.dense.store.dir / "keys.db")  # 샤드마다의 해시가 이 안에 있고, 열 때 대조했다
    if a.archive:
        sha["archive_sha256"] = sha256_file(a.archive)
    return lib, sha


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oyer_harness.run_ab", description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--questions", type=pathlib.Path, default=default_path("data", "bar15_civil_questions.jsonl"), help="문항 JSONL(정답 없음)")
    ap.add_argument("--db", type=pathlib.Path, help="기존 자료 DB(조문·판례·형식규칙). --index 가 없을 때만 기본 corpus/legal_sensory.db")
    ap.add_argument("--exam", default="bar15", help="회차. 시점 상한과 법령 기준일을 정한다(profiles/exams.json)")
    ap.add_argument("--profile", help="모델 프로필의 이름(deepseek·qwen4)이나 JSON 경로. 안 적으면 아래 --model·--max-tokens·--seed·--extra-body 를 쓴다")
    ap.add_argument("--harness-mode", choices=["v02", "v03", "v04", "v05"])
    ap.add_argument("--policy", choices=["classic", "guided"], help="Override the profile policy for arm B")
    ap.add_argument("--retrieval", choices=["lexical", "adaptive"], default="lexical")
    ap.add_argument("--evidence-gate", choices=EVIDENCE_GATES, help="프로필의 근거 검사 방식을 바꾼다")
    ap.add_argument("--auto-borrowed", action=argparse.BooleanOptionalAction, default=False, help="명시 조문의 준용 조문을 한 단계 싣는다")
    ap.add_argument("--shelf2-preview", action="store_true", help="판례 검색에서 둘째 선반 첫 판결의 요지를 확인한다")
    ap.add_argument("--shelf3-index", type=pathlib.Path, help="별도 판결 본문 색인")
    ap.add_argument("--index", type=pathlib.Path, help="indexer 가 만든 legal_search_<cutoff>.db")
    ap.add_argument("--vectors", type=pathlib.Path, help="벡터 저장소 폴더")
    ap.add_argument("--encoder", type=pathlib.Path, help="질의를 부호화할 로컬 모델 폴더")
    ap.add_argument("--archive", type=pathlib.Path, help="색인에 없는 판결을 번호로 읽을 legal_archive.db")
    ap.add_argument("--excerpt-mode", choices=["balanced", "holdings_even", "best_chunk_even"], help="발췌 방식(기본 balanced)")
    ap.add_argument("--shelf2-tail", type=int, choices=range(0, 11), help="제목 줄에서 둘째 선반의 몫(기본 3). 0 이면 끈다")
    ap.add_argument("--arm", choices=["both", "A", "B"], default="both")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="인증값이 든 환경변수 이름(값을 인자로 받지 않는다)")
    ap.add_argument("--model", help=f"기본 {DEFAULT_MODEL}")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True, action="append", help="결과 폴더. 한 번만 쓴다")
    ap.add_argument("--ids", help="문항 번호: 1,5,10-12")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--resume", action="store_true", help="같은 설정의 기존 결과에 이어서 한다")
    ap.add_argument("--clear-stop", action="store_true", help="한도가 풀린 뒤 STOP-LIMIT 를 이름 바꿔 치우고 이어서 한다")
    ap.add_argument("--stop-file", action="append", default=[], help="이 파일이 생기면 한도로 보고 멈춘다(여러 번 쓸 수 있음)")
    ap.add_argument("--allow-live-law-api", action="store_true", help="로컬에 없는 대법원 판례를 회차의 상한 앞까지 실시간 조회한다(인증값 필요)")
    ap.add_argument("--max-turns", type=int, choices=range(1, 5), help=f"v02 의 턴 상한(기본 {DEFAULT_TURNS})")
    ap.add_argument("--max-tokens", type=int, help=f"기본 {DEFAULT_MAX_TOKENS}")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--seed", type=int, help="기본 0")
    ap.add_argument("--extra-body", type=extra_body_arg, help="요청 본문에 더할 JSON 객체(제공자별 설정). 모델·온도처럼 실행기가 정하는 칸은 거부한다")
    ap.add_argument("--shelf2-binary", action="store_true", help="둘째 선반의 순위를 이진 단계에서 끝낸다(검색이 느릴 때)")
    ap.add_argument("--probe-reasoning-budget", action="store_true",
                    help="문항을 풀지 않고, 서버가 reasoning_budget_tokens 를 지키는지 합성 문제로 세 번 물어 --out-dir 에 적는다")
    ap.add_argument("--mock", action="store_true", help="망 없이 배선만 시험한다(성능 수치가 아님)")
    a = ap.parse_args(argv)
    if len(a.out_dir) > 1:  # 뒤의 것이 이기게 두면 부르는 쪽이 보는 폴더와 실제로 쓰는 폴더가 갈린다
        ap.error("--out-dir 를 두 번 이상 쓸 수 없다")
    a.out_dir = a.out_dir[0]

    try:
        exam, profile = load_exam(a.exam), load_profile(a.profile) if a.profile else None
    except ProfileError as e:
        print(e)
        return 2
    # Explicit policy takes precedence over a mode alias, then a schema-2 profile.
    alias = {"v04": "classic", "v05": "guided"}.get(a.harness_mode)
    a.policy = a.policy or alias or (profile.policy if profile and profile.schema == 2 else None)
    if alias:
        a.harness_mode = "v03"
    a.harness_mode = a.harness_mode or ("v03" if a.policy else "v02")
    if a.policy and (not profile or a.harness_mode != "v03"):
        ap.error("--policy requires --profile and the indexed harness")
    if a.policy and a.policy != profile.policy:
        budget = 1536 if a.policy == "guided" else None
        profile = dataclasses.replace(profile, policy=a.policy, reasoning_budget_tokens=budget)
    if problem := flag_problem(a, exam):
        print(problem)
        return 2

    if a.evidence_gate:
        profile = dataclasses.replace(profile, evidence_gate=a.evidence_gate)
    if a.shelf3_index:
        try:
            a.shelf3_index = check_path(a.shelf3_index)
        except ForbiddenPath as e:
            print(e)
            return 2
        if not a.shelf3_index.is_file():
            print(f"본문 색인 파일이 없다: {a.shelf3_index.name}")
            return 2
    if a.probe_reasoning_budget:
        return probe(a, profile)

    questions = load_questions(a.questions)
    if problem := exam_problem(questions, exam):
        print(problem)
        return 2
    ids = parse_ids(a.ids)
    if ids is not None:
        unknown = sorted(set(ids) - {q["q_num"] for q in questions})
        if unknown:
            ap.error(f"없는 문항 번호: {unknown}")
        questions = [q for q in questions if q["q_num"] in set(ids)]
    if a.limit is not None:
        questions = questions[:a.limit]

    arms = "AB" if a.arm == "both" else a.arm
    lib, sha = None, dict.fromkeys(MATERIAL_SHA)
    if "B" in arms:
        try:
            lib, sha = open_material(a, exam)
        except (ValueError, RuntimeError, OSError, sqlite3.DatabaseError) as e:
            print(f"자료를 열지 않는다: {e}")
            return 2
    try:
        return start(a, questions, arms, exam, profile, lib, sha)
    finally:
        if lib:
            lib.close()


def client_values(a, profile: Profile | None) -> dict:
    """모델과 요청 설정. A 와 v02 는 단계를 가르지 않으므로 프로필을 쓰면 마지막 답의 상한을 쓴다."""
    if profile:
        final = profile.phases["final"]
        return {"model": profile.model, "temperature": profile.temperature, "seed": profile.seed, "max_tokens": final.max_tokens, "extra_body": final.extra_body}
    return {"model": a.model or DEFAULT_MODEL, "temperature": 0.0, "seed": 0 if a.seed is None else a.seed, "max_tokens": DEFAULT_MAX_TOKENS if a.max_tokens is None else a.max_tokens,
            "extra_body": a.extra_body or {}}


def probe(a, profile: Profile | None) -> int:
    if a.mock:
        print("--probe-reasoning-budget 은 실제 서버에 묻는 것이라 --mock 과 함께 쓰지 않는다")
        return 2
    v = client_values(a, profile)
    make = lambda body: ChatClient(a.base_url, v["model"], api_key=os.environ.get(a.api_key_env, ""), temperature=v["temperature"], seed=v["seed"], max_tokens=v["max_tokens"], timeout=a.timeout, extra_body=body)  # noqa: E731
    try:
        r = probe_reasoning_budget(make, v["extra_body"])
    except RateLimitStop as e:
        print(f"한도에 걸려 멈춘다: {e}")
        return EXIT_LIMIT
    except LLMError as e:
        print(f"중단: {e}")
        return 2
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = {**r, "model": v["model"], "max_tokens": v["max_tokens"], "at": now()}
    write_text(a.out_dir / "reasoning_budget_probe.json", json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(out, ensure_ascii=False))
    return 0


def start(a, questions: list[dict], arms: str, exam: Exam, profile: Profile | None, lib, sha: dict) -> int:
    """설정을 적거나 대조하고, 클라이언트를 만들어 돌린다."""
    v = client_values(a, profile)
    max_turns = profile.max_turns if a.harness_mode == "v03" else a.max_turns or DEFAULT_TURNS
    prompts = BASE_SYSTEM + HARNESS_SYSTEM
    if a.harness_mode == "v03":
        from .harness_v03 import prompt_text
        prompts = BASE_SYSTEM + prompt_text()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    config = {"harness_version": __version__, "code_sha256": code_sha(), "questions": a.questions.name, "questions_sha256": sha256_file(a.questions),
              "exam": exam.name, "exam_cutoff": exam.cutoff, "law_as_of": exam.law_as_of, "exams_sha256": exam.sha256,
              "profile": profile.name if profile else None, "profile_sha256": profile.sha256 if profile else None,
              "harness_mode": a.harness_mode, "retrieval": a.retrieval, "excerpt_mode": a.excerpt_mode, "shelf2_tail": a.shelf2_tail, "shelf2_binary": a.shelf2_binary, **sha,
              **v, "model": "mock" if a.mock else v["model"], "max_turns": max_turns,
              "allow_live_law_api": a.allow_live_law_api, "mock": a.mock, "prompt_sha256": sha256_text(prompts)}
    if a.harness_mode == "v03":
        if profile.policy == "guided":
            from .guided import system
            config.update(policy="guided", reasoning_budget_tokens=profile.reasoning_budget_tokens)
            if lib:
                config["prompt_sha256"] = sha256_text(BASE_SYSTEM + system(profile, lib))
        else:
            config["policy"] = "classic"
        config.update(evidence_gate=profile.evidence_gate, auto_borrowed=a.auto_borrowed, shelf2_preview=a.shelf2_preview)
    cpath = a.out_dir / "run_config.json"
    if cpath.exists():
        old = json.loads(cpath.read_text(encoding="utf-8"))
        arm_b = a.out_dir / "arm_b.jsonl"
        solved = arm_b.exists() and arm_b.stat().st_size > 0
        # 자료의 해시가 비어도 되는 것은 B 를 아직 풀지 않았을 때(이번에 채운다)와 이번에 A 만 풀 때다. 그 밖에는 B 의 문항마다 자료가 달라진다
        spare = lambda k: k in MATERIAL_SHA and ("B" not in arms or old.get(k) is None and not solved)  # noqa: E731
        diff = sorted(k for k in config if old.get(k) != config[k] and not spare(k))
        if not a.resume:
            print(f"{a.out_dir.name} 에 이미 결과가 있다. 이어서 하려면 --resume, 새로 하려면 다른 --out-dir 를 쓴다")
            return 2
        if diff:
            print(f"설정이 달라 이어서 할 수 없다: {diff}")
            return 2
        if new := {k: config[k] for k in MATERIAL_SHA if old.get(k) is None and config[k]}:
            write_text(cpath, json.dumps({**old, **new}, ensure_ascii=False, indent=1) + "\n")
    elif orphans := [n for n in ("arm_a.jsonl", "arm_b.jsonl") if (a.out_dir / n).exists()]:
        print(f"run_config.json 없이 결과만 있다: {', '.join(orphans)}. 어떤 설정의 결과인지 알 수 없어 섞지 않는다. 다른 --out-dir 를 쓴다")
        return 2
    else:
        write_text(cpath, json.dumps({**config, "session_id": "oyer-" + sha256_text(canon_json(config) + now())[:16], "started_at": now()}, ensure_ascii=False, indent=1) + "\n")
    session = json.loads(cpath.read_text(encoding="utf-8"))["session_id"]

    stop = a.out_dir / STOP_NAME
    if stop.exists():
        if not a.clear_stop:
            print(f"{STOP_NAME} 가 있다. 한도가 풀린 것을 확인한 뒤 --resume --clear-stop 으로 다시 실행한다")
            return EXIT_LIMIT
        n = 1
        while (moved := a.out_dir / f"{STOP_NAME}.cleared-{n}").exists():
            n += 1
        os.replace(stop, moved)

    llm = MockClient() if a.mock else ChatClient(a.base_url, api_key=os.environ.get(a.api_key_env, ""), session_id=session, timeout=a.timeout,
                                                 phases=profile.phases if profile else None, **v)
    live = None
    if a.allow_live_law_api and not a.mock:
        try:
            live = LawClient(load_oc())
        except LawApiAuthError as e:
            print(e)
            return 2
    corpus = lib or (Corpus(a.db, live_path=a.out_dir / "live_precedents.db" if live else None, cutoff=exam.cutoff) if "B" in arms else None)
    try:
        return run(questions, llm=llm, corpus=corpus, out_dir=a.out_dir, arms=arms, max_turns=max_turns, live_client=live,
                   log=lambda s: print(s, flush=True), stop_files=tuple(a.stop_file), profile=profile, harness_mode=a.harness_mode, auto_borrowed=a.auto_borrowed)
    finally:
        if corpus and corpus is not lib:
            corpus.close()


if __name__ == "__main__":
    raise SystemExit(main())
