"""대조군 B·C 의 실행기와, A·D·E 를 등록한 인자로만 부르는 입구. 정답을 읽지 않는다.

대조군의 재시도·한도·이어 하기의 규칙은 oyer_harness.run_ab 와 같다.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sqlite3
import time

from oyer_harness import __version__, run_ab
from oyer_harness.common import load_questions, sha256_file, sha256_text, write_text
from oyer_harness.library import Library
from oyer_harness.llm import ChatClient, LLMError, LLMFatal, LLMTransient, MockClient, RateLimitStop
from oyer_harness.profile import ProfileError, load_exam, load_profile
from oyer_harness.vectors import load_encoder

from . import ROOT
from .controls import RagSpec, control_budget, control_spec, rag_material, solve_control

LABEL = {"B": "CTRL_B", "C": "CTRL_C"}  # run_ab 의 'A'(단독)·'B'(하네스)와 섞이지 않게 따로 적는다
TIMEOUT = 1800.0  # 첫 응답 49,152토큰을 초당 30토큰으로 내도 끝나는 시간
LAUNCH = "launch.json"  # run_ab 이 적지 않는 것(등록한 군의 이름, 시간 상한)을 결과 옆에 남긴다


def registration() -> dict:
    return json.loads((ROOT / "registration.json").read_text(encoding="utf-8"))


def profile_arg(name: str) -> str:
    """load_profile 에 줄 말. 이 폴더의 프로필이면 경로, 아니면 하네스에 든 이름."""
    own = ROOT / "profiles" / f"{name}.json"
    return str(own) if own.is_file() else name


def patch_sha() -> str:
    here = pathlib.Path(__file__).resolve().parent
    return sha256_text("".join(sha256_file(p) for p in sorted(here.glob("*.py"))))


def rows_name(arm: str) -> str:
    return f"control_{arm.lower()}.jsonl"


def run(questions: list[dict], *, arm: str, llm, lib, budget, out_dir: pathlib.Path, rag: RagSpec = RagSpec(), log=print) -> int:
    """0 끝남 · 2 설정 오류 · 3 오류가 이어짐 · 42 한도."""
    path = pathlib.Path(out_dir) / rows_name(arm)
    run_ab.mend_tail(path)
    done = {r["q_num"] for r in run_ab.read_rows(path) if r.get("status") == "ok"}
    jobs, again, errors = [(q, 1) for q in questions if q["q_num"] not in done], [], 0
    while jobs or again:
        if not jobs:
            jobs, again, errors = again, [], 0
        q, attempt = jobs.pop(0)
        base = {"q_num": q["q_num"], "arm": LABEL[arm], "attempt": attempt, **{k: q[k] for k in ("exam", "subject", "sub_area", "polarity")}, "model": llm.model, "at": run_ab.now()}
        t0 = time.monotonic()
        try:
            got = solve_control(q, llm, budget, material=rag_material(q, lib, rag) if arm == "C" else None)
        except RateLimitStop as e:
            write_text(path.with_name(run_ab.STOP_NAME), f"{run_ab.now()} 문 {q['q_num']} {arm}: {e}\n")
            log(f"STOP-LIMIT 문 {q['q_num']} {arm}: {e}")
            return run_ab.EXIT_LIMIT
        except LLMFatal as e:
            log(f"중단: {e}")
            return 2
        except LLMError as e:
            errors += 1
            run_ab.append(path, {**base, "status": "error", "error": str(e), "transient": isinstance(e, LLMTransient), "final_choice": None, **getattr(e, "partial", {}), "wall_s": round(time.monotonic() - t0, 3)})
            log(f"문 {q['q_num']} {arm}: 오류 {e}")
            if errors >= run_ab.MAX_CONSECUTIVE_ERRORS:
                return 3
            if attempt == 1 and isinstance(e, LLMTransient):
                again.append((q, 2))
            continue
        errors = 0
        run_ab.append(path, {**base, "status": "ok", **got, "wall_s": round(time.monotonic() - t0, 3)})
        log(f"문 {q['q_num']} {arm}: {got['final_choice']}번 응답 {got['turns']} 출력 {got['completion_tokens']}/{budget.total}")
    return 0


def index_problem(index: pathlib.Path) -> str | None:
    want = registration()["index"]["sha256"]
    return None if sha256_file(index) == want else f"색인이 등록한 것과 다르다(등록 {want[:12]}). 이름이 같은 다른 판이 있으므로 해시로 확인한다"


def problem(a, questions, exam) -> str | None:
    if p := run_ab.exam_problem(questions, exam):
        return p
    if a.arm == "B":
        return "B 는 자료를 쓰지 않는다. --index·--vectors·--encoder 를 뺀다" if a.index or a.vectors or a.encoder else None
    if not a.index:
        return "C 에는 --index 가 있어야 한다"
    if a.retrieval == "adaptive" and not (a.vectors and a.encoder):
        return "C 의 등록한 검색은 adaptive 다. --vectors·--encoder 가 있어야 한다"
    if exam.name == "bar16":
        if a.retrieval != "adaptive":
            return "제16회의 C 는 A 와 같은 adaptive 로만 돌린다"
        return index_problem(a.index)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bar16.py controls", description=__doc__, allow_abbrev=False)
    ap.add_argument("--arm", choices=sorted(LABEL), required=True)
    ap.add_argument("--exam", default="bar16")
    ap.add_argument("--questions", type=pathlib.Path, required=True)
    ap.add_argument("--profile", default="qwen4_35b_classic", help="A 가 쓰는 프로필. 출력 예산을 여기서 셈한다")
    ap.add_argument("--index", type=pathlib.Path)
    ap.add_argument("--vectors", type=pathlib.Path)
    ap.add_argument("--encoder", type=pathlib.Path)
    ap.add_argument("--retrieval", choices=["adaptive", "lexical"], default="adaptive", help="lexical 은 배선 시험에만 쓴다")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--timeout", type=float, default=TIMEOUT)
    ap.add_argument("--ids")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mock", action="store_true", help="망 없이 배선만 시험한다")
    a = ap.parse_args(argv)
    try:
        exam, profile, questions = load_exam(a.exam), load_profile(a.profile), load_questions(a.questions)
    except (ProfileError, ValueError, OSError) as e:
        print(e)
        return 2
    if p := problem(a, questions, exam):
        print(p)
        return 2
    if a.ids:
        ids = set(run_ab.parse_ids(a.ids))
        if unknown := sorted(ids - {q["q_num"] for q in questions}):
            print(f"없는 문항 번호: {unknown}")
            return 2
        questions = [q for q in questions if q["q_num"] in ids]
    budget, rag, final = control_budget(profile), RagSpec(), profile.phases["final"]
    config = {"harness_version": __version__, "code_sha256": run_ab.code_sha(), "patch_sha256": patch_sha(), "arm": LABEL[a.arm], "exam": exam.name, "exam_cutoff": exam.cutoff,
              "law_as_of": exam.law_as_of, "questions": a.questions.name, "questions_sha256": sha256_file(a.questions), "profile": profile.name, "profile_sha256": profile.sha256,
              "retrieval": a.retrieval if a.arm == "C" else None, "index_sha256": sha256_file(a.index) if a.index else None, "vectors_sha256": None,
              "model": "mock" if a.mock else profile.model, "mock": a.mock, "temperature": profile.temperature, "seed": profile.seed, "extra_body": final.extra_body, "timeout": a.timeout,
              **control_spec(budget, a.arm, rag)}
    lib = None
    try:
        if a.arm == "C":
            dense = {"vectors": a.vectors, "encoder": load_encoder(a.index, a.encoder)} if a.retrieval == "adaptive" else {}
            lib = Library(a.index, cutoff=exam.cutoff, law_as_of=exam.law_as_of, retrieval=a.retrieval, **dense)
            if lib.engine.dense:
                config["vectors_sha256"] = sha256_file(lib.engine.dense.store.dir / "keys.db")
    except (ValueError, RuntimeError, OSError, sqlite3.DatabaseError) as e:
        print(f"자료를 열지 않는다: {e}")
        return 2
    try:
        cpath = a.out_dir / "run_config.json"
        if cpath.exists():
            old = json.loads(cpath.read_text(encoding="utf-8"))
            diff = sorted(k for k in config if old.get(k) != config[k])
            if not a.resume or diff:
                print(f"설정이 달라 이어서 할 수 없다: {diff}" if diff else "이미 결과가 있다. 이어서 하려면 --resume")
                return 2
        elif (a.out_dir / rows_name(a.arm)).exists():
            print("run_config.json 없이 결과만 있다. 다른 --out-dir 를 쓴다")
            return 2
        else:
            write_text(cpath, json.dumps({**config, "started_at": run_ab.now()}, ensure_ascii=False, indent=1) + "\n")
        if (a.out_dir / run_ab.STOP_NAME).exists():
            print(f"{run_ab.STOP_NAME} 가 있다. 한도가 풀린 것을 확인하고 파일 이름을 바꾼 뒤 --resume 으로 이어서 한다")
            return run_ab.EXIT_LIMIT
        llm = MockClient() if a.mock else ChatClient(a.base_url, profile.model, api_key=os.environ.get(a.api_key_env, ""), temperature=profile.temperature, seed=profile.seed,
                                                    timeout=a.timeout, phases=budget.phases(final.extra_body))
        return run(questions, arm=a.arm, llm=llm, lib=lib, budget=budget, out_dir=a.out_dir, rag=rag, log=lambda s: print(s, flush=True))
    finally:
        if lib:
            lib.close()


# ---------- A·D·E ----------


def harness_args(arm: str, a, reg: dict) -> list[str]:
    """등록한 구성을 run_ab 의 인자로. 사람이 고르는 것은 파일의 자리와 서버 주소뿐이다."""
    spec = reg["arms"][arm]
    c = spec["config"]
    out = ["--arm", "B", "--exam", a.exam, "--profile", profile_arg(spec["profile"]), "--policy", c["policy"], "--retrieval", c["retrieval"], "--timeout", str(float(reg["server"]["timeout_s"])),
           "--index", str(a.index), "--questions", str(a.questions), "--out-dir", str(a.out_dir), "--base-url", a.base_url, "--api-key-env", a.api_key_env]
    if c["retrieval"] == "adaptive":
        out += ["--vectors", str(a.vectors), "--encoder", str(a.encoder)]
    if c["archive_sha256"]:
        out += ["--archive", str(a.archive)]
    if c["excerpt_mode"]:
        out += ["--excerpt-mode", c["excerpt_mode"]]
    if c["shelf2_tail"] is not None:
        out += ["--shelf2-tail", str(c["shelf2_tail"])]
    return out + (["--ids", a.ids] if a.ids else []) + [f for f, on in (("--resume", a.resume), ("--clear-stop", a.clear_stop), ("--mock", a.mock)) if on]


def harness_problem(a, reg: dict) -> str | None:
    c = reg["arms"][a.arm]["config"]
    for flag, given, needed in (("--vectors", a.vectors, c["retrieval"] == "adaptive"), ("--encoder", a.encoder, c["retrieval"] == "adaptive"), ("--archive", a.archive, bool(c["archive_sha256"]))):
        if bool(given) != needed:
            return f"{a.arm} 에는 {flag} 가 있어야 한다" if needed else f"{a.arm} 는 {flag} 를 쓰지 않는다"
    if a.exam != "bar16":
        return None
    if p := index_problem(a.index):
        return p
    return "판결문 보관본이 등록한 것과 다르다" if a.archive and sha256_file(a.archive) != c["archive_sha256"] else None


def harness_main(argv=None) -> int:
    reg = registration()
    ap = argparse.ArgumentParser(prog="bar16.py harness", description="A·D·E 를 등록한 인자로 돌린다", allow_abbrev=False)
    ap.add_argument("--arm", choices=[k for k, v in reg["arms"].items() if v["runner"] == "run_ab"], required=True)
    ap.add_argument("--exam", default="bar16")
    for f in ("--questions", "--index", "--out-dir"):
        ap.add_argument(f, type=pathlib.Path, required=True)
    for f in ("--vectors", "--encoder", "--archive"):
        ap.add_argument(f, type=pathlib.Path)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--ids")
    for f in ("--resume", "--clear-stop", "--mock"):
        ap.add_argument(f, action="store_true")
    a = ap.parse_args(argv)
    try:
        if p := harness_problem(a, reg):
            print(p)
            return 2
        launch, path = {"arm": a.arm, "timeout": float(reg["server"]["timeout_s"]), "patch_sha256": patch_sha()}, a.out_dir / LAUNCH
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if diff := sorted(k for k in launch if old.get(k) != launch[k]):
                print(f"설정이 달라 이어서 할 수 없다: {diff}")
                return 2
        elif (a.out_dir / "run_config.json").exists():
            print(f"{LAUNCH} 없이 결과만 있다. 다른 --out-dir 를 쓴다")
            return 2
        else:
            a.out_dir.mkdir(parents=True, exist_ok=True)
            write_text(path, json.dumps({**launch, "started_at": run_ab.now()}, ensure_ascii=False, indent=1) + "\n")
    except (OSError, ValueError) as e:
        print(e)
        return 2
    return run_ab.main(harness_args(a.arm, a, reg))
