"""잠그기 전 점검. 파일만 읽고 망을 쓰지 않는다. 하나라도 어긋나면 1 로 끝난다.

--freeze 는 실물이 모두 있어야 통과한다. 색인·벡터·부호기·보관본·모델 파일의 해시, 서버의 문맥 길이, 두 언어 문서의 값, 묶음의 명세까지 본다.
모델 파일이 추론 서버에만 있으면 그 기계에서 server-evidence 를 돌려 파일을 직접 읽어 잰 기록을 만든다.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import re
import shlex

from oyer_harness import run_ab
from oyer_harness.common import sha256_file, write_text
from oyer_harness.corpus import ro
from oyer_harness.profile import load_exam, load_profile
from oyer_harness.vectors import VectorStore, check_model, coverage, index_spec

from . import ROOT
from .controls import RagSpec, control_budget, control_spec, harness_ceiling
from .results import strict_object
from .runner import TIMEOUT, patch_sha, profile_arg, registration

SLOW = 30  # 이 속도(토큰/초)까지는 시간 초과가 나지 않아야 한다
DOCS = ("PREREGISTRATION_BAR16.md", "PREREGISTRATION_BAR16.en.md")
MANIFEST = "SHA256SUMS"
PUBLIC = "SHA256SUMS.public"
HEX = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")


def profile_of(name: str):
    return load_profile(profile_arg(name))


def filled(v) -> bool:
    return not str(v).startswith("[TO ")


def leaves(node, where: str = "") -> list[tuple[str, object]]:
    """등록값의 모든 칸. 파일 이름이 열쇠인 곳은 그 이름도 값으로 본다."""
    if isinstance(node, dict):
        names = [(f"{where}.*", k) for k in node] if where.endswith("files") else []
        return names + [x for k, v in node.items() for x in leaves(v, f"{where}.{k}" if where else k)]
    return [(where, node)]


def blanks(node) -> list[str]:
    """아직 채우지 않은 칸."""
    return [k for k, v in leaves(node) if isinstance(v, str) and not filled(v)]


def malformed(reg: dict) -> list[str]:
    """해시와 커밋의 꼴이 아닌 칸. 아직 빈칸인 것은 blanks 가 센다."""
    is_hash = lambda k: "sha256" in k.rsplit(".", 1)[-1] or k.startswith("profiles.") or ".files." in k  # noqa: E731
    bad = [k for k, v in leaves(reg) if not k.endswith(".*") and v is not None and filled(v) and is_hash(k) and not HEX.fullmatch(str(v))]
    return bad + [k for k, v in leaves(reg) if k in ("code.commit", "encoder.revision") and filled(v) and not COMMIT.fullmatch(str(v))]


def doc_problems(reg: dict, texts: dict[str, str]) -> list[str]:
    """두 언어판이 등록값과 같은 해시·판·인자·파일 이름을 말하는가."""
    said = {str(v) for k, v in leaves(reg) if isinstance(v, str) and filled(v) and (HEX.fullmatch(v) or COMMIT.fullmatch(v) or k.startswith(("models.", "server.")) or k in ("exam.cutoff", "exam.law_as_of", "index.file"))}
    said |= {f"{reg['index'][k]:,}" for k in ("bytes", "chunks")} | {f"{n:,}" for n in (*reg["server"]["min_context"].values(), reg["server"]["timeout_s"])}
    out = [f"{name}: {v[:20]}" for name, t in texts.items() for v in sorted(said) if v not in t]
    known = {v for v in said if re.fullmatch(r"[0-9a-f]+", v)}
    return out + [f"{name}: 등록에 없는 해시 {h[:12]}" for name, t in texts.items() for h in sorted(set(re.findall(r"\b[0-9a-f]{40,64}\b", t)) - known)]


def bundle_files(root: pathlib.Path, public: bool) -> list[str]:
    """명세에 적을 파일. 공개 명세에는 내부 보고서와 실측 기록(evidence)을 넣지 않는다."""
    names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    if public:
        return [n for n in names if n not in (MANIFEST, PUBLIC) and not n.startswith(("REPORT_", "evidence/"))]
    return [n for n in names if n != MANIFEST]


def manifest_problems(root: pathlib.Path, name: str) -> list[str]:
    """명세와 다르거나, 명세에만 있거나, 명세에 없는 파일."""
    path = root / name
    if not path.is_file():
        return [f"{name} 없음"]
    listed = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not m:
            return [f"{name}: 읽을 수 없는 줄 {line[:40]!r}"]
        listed[m[2]] = m[1]
    want = bundle_files(root, name == PUBLIC)
    return [f"{k}: 명세에 없음" for k in want if k not in listed] + [f"{k}: 있을 파일이 아님" for k in listed if k not in want] + [f"{k}: 다름" for k in want if k in listed and sha256_file(root / k) != listed[k]]


def write_manifests(root: pathlib.Path = ROOT) -> None:
    """공개 명세를 먼저 쓴다. 전체 명세가 공개 명세의 해시를 담는다."""
    for name in (PUBLIC, MANIFEST):
        write_text(root / name, "".join(f"{sha256_file(root / f)}  {f}\n" for f in bundle_files(root, name == PUBLIC)))


def manifest_main(argv=None) -> int:
    argparse.ArgumentParser(prog="bar16.py manifest", description="전체 명세와 공개 명세를 다시 쓴다").parse_args(argv)
    write_manifests()
    for n in (MANIFEST, PUBLIC):
        print(f"{n} {len(bundle_files(ROOT, n == PUBLIC))}개 {sha256_file(ROOT / n)}")
    return 0


def arm_problems(reg: dict) -> list[str]:
    """등록에 적은 군별 설정과 상한이 지금 코드와 프로필에서 나오는 값과 같은가."""
    bad = []
    for arm, spec in reg["arms"].items():
        p, c = profile_of(spec["profile"]), spec["config"]
        f = p.phases["final"]
        want = {"model": p.model, "temperature": p.temperature, "seed": p.seed, "extra_body": f.extra_body}
        if spec["runner"] == "run_ab":
            calls, tokens = harness_ceiling(p)
            limits = {"per_response": {k: p.phases[k].max_tokens for k in ("tool", "final", "correction")}}
            want |= {"max_tokens": f.max_tokens, "max_turns": p.max_turns, "evidence_gate": p.evidence_gate}
        else:
            b = control_budget(p)
            calls, tokens, limits = 1 + b.retries, b.total, {}
            want |= {"timeout": TIMEOUT, **control_spec(b, arm, RagSpec())}
        bad += [f"{arm}.{k}" for k, v in want.items() if c.get(k) != v] + ([f"{arm}.limits"] if spec["limits"] != {"responses": calls, "completion_tokens": tokens} | limits else [])
    return bad


def reasoning_budgets(flags) -> list[str] | None:
    """서버 실행 인자에 적힌 사고 예산을 모두 꺼낸다. 셸이 나누는 대로 나누므로 탭, 따옴표, 등호, 줄 이음을 가리지 않는다. 읽을 수 없으면 None."""
    if not isinstance(flags, str) or re.search(r"[$`]", flags):  # 셸 변수나 명령은 무엇으로 바뀔지 알 수 없다
        return None
    try:
        words = shlex.split(flags.replace("\\\n", ""))
    except ValueError:  # 닫히지 않은 따옴표
        return None
    out = []
    for i, word in enumerate(words):
        name, eq, value = word.partition("=")
        if name.replace("_", "-") == "--reasoning-budget" or word.startswith("LLAMA_ARG_THINK_BUDGET="):  # llama.cpp 는 밑줄도, 환경 변수도 받는다
            value = value if eq else words[i + 1] if i + 1 < len(words) else ""
            if not re.fullmatch(r"-?[0-9]+", value):
                return None
            out.append(value)
        elif re.search(r"reasoning-budget(?!-message)|THINK_BUDGET(?!_MESSAGE)", word.replace("_", "-") + " " + word):
            return None  # 옵션 이름이 다른 글자와 붙어 있다
    return out


def evidence_problems(reg: dict, seen) -> list[tuple[str, bool, str]]:
    """추론 서버에서 만든 기록을 등록값과 맞춰 본다. 기록이 비었거나 꼴이 틀리면 모든 항목이 떨어진다."""
    seen = seen if isinstance(seen, dict) else {}
    out, server, servers = [], reg["server"], seen.get("servers")
    eb = server.get("engine_and_build")
    eb_ok = isinstance(eb, str) or (isinstance(eb, dict) and set(eb) == set(reg["models"]))
    for name in reg["models"]:
        s = servers.get(name) if isinstance(servers, dict) else None
        s = s if isinstance(s, dict) else {}
        n, need = s.get("context"), server["min_context"][name]
        out.append((f"서버 {name} 문맥", type(n) is int and n >= need, f"{n} / 필요 {need:,}"))
        want_build = (eb.get(name) if isinstance(eb, dict) else eb) if eb_ok else None
        build_ok = isinstance(want_build, str) and bool(want_build.strip()) and filled(want_build) and s.get("build") == want_build
        want_flags = server.get(f"flags_{name}")
        flags_ok = isinstance(want_flags, str) and bool(want_flags.strip()) and filled(want_flags) and s.get("flags") == want_flags
        same = {"판": build_ok, "인자": flags_ok, "모델 파일": s.get("model_file") in reg["models"][name]["files"]}
        out.append((f"서버 {name} 판·인자·모델", all(same.values()), ", ".join(k for k, ok in same.items() if not ok)))
    s = servers.get("35b") if isinstance(servers, dict) else None
    flags = s.get("flags") if isinstance(s, dict) else None
    read = [reasoning_budgets(flags), reasoning_budgets(server["flags_35b"])]
    known = isinstance(flags, str) and bool(flags.strip()) and None not in read  # 등록한 글자만으로는 서버를 확인한 것이 아니다
    fixed = sum(read, []) if known else []
    out.append(("35B 서버에 고정된 사고 예산 없음", known and all(m == "-1" for m in fixed), ", ".join(fixed) if known else "실행 인자가 없거나 읽을 수 없어 확인할 수 없다"))
    return out


def server_model_checks(reg: dict, seen) -> list[tuple[str, bool, str]]:
    """등록한 조각마다 추론 서버에서 잰 해시가 꼭 하나 있고 등록값과 같은가. 이 기계에서 잰 값은 여기에 쓰지 않는다."""
    models = seen.get("models") if isinstance(seen, dict) else None
    models = models if isinstance(models, dict) else {}
    got = [(name, m.get("file"), m.get("sha256")) if isinstance(m, dict) else (name, None, None) for name, ms in models.items() for m in (ms if isinstance(ms, list) else [None])]
    out = []
    for name, spec in reg["models"].items():
        for f, want in spec["files"].items():
            shas = [s for n, x, s in got if (n, x) == (name, f)]
            out.append((f"서버의 모델 {name} {f}", shas == [want], ", ".join(str(s)[:12] for s in shas) or "서버에서 잰 기록이 없다"))
    return out + [(f"서버의 모델 {n} {x}", False, "등록에 없는 파일이다") for n, x, _ in got if x not in reg["models"].get(n, {"files": {}})["files"]]


def local_model_checks(reg: dict, gguf) -> list[tuple[str, bool, str]]:
    """이 기계에 있는 모델 파일. 서버의 기록과 따로 등록값과 맞춰 본다."""
    out = []
    for name, p in gguf:
        f, sha = pathlib.Path(p).name, sha256_file(p)
        out.append((f"이 기계의 모델 {name} {f}", sha == reg["models"].get(name, {"files": {}})["files"].get(f), sha))
    return out


def checks(reg: dict, *, index=None, vectors=None, encoder=None, archive=None, gguf=(), context=None, server=None, freeze=False, root: pathlib.Path = ROOT) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []
    add = lambda name, ok, note="": out.append((name, bool(ok), str(note)))  # noqa: E731
    exam = load_exam(reg["exam"]["name"])
    add("회차 설정", (exam.cutoff, exam.law_as_of, exam.sha256) == (reg["exam"]["cutoff"], reg["exam"]["law_as_of"], reg["exam"]["exams_sha256"]), f"{exam.cutoff} · {exam.law_as_of}")
    for name, want in reg["profiles"].items():
        add(f"프로필 {name}", profile_of(name).sha256 == want, profile_of(name).sha256[:12])
    bad = arm_problems(reg)
    add("군별 등록 설정", not bad, ", ".join(bad))
    bad = malformed(reg)
    add("해시와 커밋의 꼴", not bad, ", ".join(bad))
    b = control_budget(profile_of(reg["arms"]["A"]["profile"]))
    add("대조군 예산", b.main + b.retry + (b.retries - 1) * b.floor == b.total, f"합 {b.total:,} = 첫 응답 {b.main:,} + 첫 재질문 {b.retry:,} + 그 뒤 {b.floor:,} × {b.retries - 1}")
    add("시간 상한", b.main / SLOW <= reg["server"]["timeout_s"] and TIMEOUT == reg["server"]["timeout_s"], f"{b.main:,}토큰을 초당 {SLOW}토큰으로 {b.main / SLOW:,.0f}초")
    if context is not None:
        add("서버 문맥(말로 준 값)", context >= max(reg["server"]["min_context"].values()), f"{context:,} / 필요 {max(reg['server']['min_context'].values()):,}")
    if freeze:
        for flag, given in (("--index", index), ("--vectors", vectors), ("--encoder", encoder), ("--archive", archive), ("--server-evidence", server)):
            add(f"실물 {flag}", given is not None and pathlib.Path(given).exists(), "잠글 때는 반드시 준다")
    real = lambda p: p is not None and pathlib.Path(p).exists()  # noqa: E731
    for name, p, want in (("색인 해시", index, reg["index"]["sha256"]), ("판결문 보관본 해시", archive, reg["archive"]["sha256"])):
        if p is not None and (real(p) or not freeze):
            got = sha256_file(p)
            add(name, got == want, got[:12])
    if real(index) and real(vectors):
        c = coverage(index, vectors)
        add("벡터 포함 범위", c and c["covered"] == c["wanted"], f"{c['covered']:,}/{c['wanted']:,}, 빠짐 {c['wanted'] - c['covered']:,}" if c else "저장소 없음")
        if c:
            if freeze:
                with contextlib.closing(ro(index)) as db:
                    n = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
                add("색인의 청크 수", n == reg["index"]["chunks"], f"{n:,}")
            keys, want = sha256_file(pathlib.Path(vectors) / c["store"] / "keys.db"), reg["vectors"]["keys_db_sha256"]
            if filled(want):
                add("벡터 열쇠 해시", keys == want and c["store"] == reg["vectors"]["store"], keys[:12])
            with contextlib.closing(ro(index)) as db:
                store = VectorStore(vectors, index_spec(db))
            try:
                store.verify(("int8", "bin"))
                add("벡터 샤드 해시", True, "int8·bin 모두 기록과 같다")
            except RuntimeError as e:
                add("벡터 샤드 해시", False, e)
            finally:
                store.close()
    if encoder is not None:
        for f, want in reg["encoder"]["files"].items():
            p = pathlib.Path(encoder) / f
            add(f"부호기 {f}", p.is_file() and sha256_file(p) == want)
        try:
            check_model({k: reg["encoder"][k] for k in ("model", "revision")}, encoder)
            add("부호기 커밋", True, reg["encoder"]["revision"][:12])
        except (RuntimeError, OSError) as e:
            add("부호기 커밋", False, e)
    out += local_model_checks(reg, gguf)
    if freeze or server is not None:
        seen = strict_object(pathlib.Path(server).read_text(encoding="utf-8")) if real(server) else None
        add("서버 기록의 꼴", seen is not None, "표준 JSON 객체여야 한다")
        out += server_model_checks(reg, seen) + evidence_problems(reg, seen)
    if freeze:
        left = blanks(reg)
        add("빈칸 없음", not left, ", ".join(left))
        add("하네스 코드 해시", run_ab.code_sha() == reg["code"]["code_sha256"], run_ab.code_sha()[:12])
        add("대조군 코드 해시", patch_sha() == reg["code"]["patch_sha256"], patch_sha()[:12])
        texts = {n: (root / n).read_text(encoding="utf-8") if (root / n).is_file() else "[TO " for n in DOCS}
        for n, t in texts.items():
            add(f"{n} 빈칸 없음", "[TO " not in t)
        bad = doc_problems(reg, texts)
        add("두 언어판의 값이 등록과 같음", not bad, ", ".join(bad[:6]))
        for n in (MANIFEST, PUBLIC):
            bad = manifest_problems(root, n)
            add(f"명세 {n}", not bad, ", ".join(bad[:6]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bar16.py preflight", description=__doc__, allow_abbrev=False)
    ap.add_argument("--index", type=pathlib.Path)
    ap.add_argument("--vectors", type=pathlib.Path)
    ap.add_argument("--encoder", type=pathlib.Path)
    ap.add_argument("--archive", type=pathlib.Path, help="A 가 여는 판결문 보관본")
    ap.add_argument("--gguf", action="append", nargs=2, metavar=("NAME", "PATH"), default=[], help="이 기계에 있는 모델 파일. 조각마다 한 번. 서버의 기록을 대신하지 않는다")
    ap.add_argument("--server-evidence", type=pathlib.Path, help="추론 서버에서 만든 기록(bar16.py server-evidence)")
    ap.add_argument("--context", type=int, help="서버의 문맥 길이(토큰). 미리 셈해 볼 때만 쓰며 --freeze 의 증거가 되지 않는다")
    ap.add_argument("--freeze", action="store_true", help="잠그기 직전: 실물 인자를 모두 요구하고 빈칸·코드·문서·명세까지 본다")
    ap.add_argument("--json", type=pathlib.Path)
    a = ap.parse_args(argv)
    if a.freeze and a.json and a.json.resolve().is_relative_to(ROOT):
        print("--freeze 의 결과를 이 폴더에 쓰면 명세가 어긋난다. 다른 폴더에 쓴다")
        return 2
    rows = checks(registration(), index=a.index, vectors=a.vectors, encoder=a.encoder, archive=a.archive, gguf=a.gguf, context=a.context, server=a.server_evidence, freeze=a.freeze)
    for name, ok, note in rows:
        print(f"{'통과' if ok else '실패'}  {name}  {note}")
    if a.json:
        write_text(a.json, json.dumps([{"check": n, "ok": ok, "note": note} for n, ok, note in rows], ensure_ascii=False, indent=1) + "\n")
    return 0 if all(ok for _, ok, _ in rows) else 1


# ---------- 추론 서버에서 ----------


def server_record(props: dict, flags: str) -> dict:
    """llama-server 의 GET /props 응답에서 문맥 길이와 판을 꺼낸다. 없으면 None 으로 남아 점검에서 떨어진다."""
    path = props.get("model_path")
    return {"context": (props.get("default_generation_settings") or {}).get("n_ctx"), "build": props.get("build_info"), "model_file": pathlib.PurePath(path).name if isinstance(path, str) else None, "flags": flags}


def evidence_main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bar16.py server-evidence", description="추론 서버에서 모델 파일을 직접 읽어 해시를 재고, 저장해 둔 /props 응답과 함께 기록한다. 망은 쓰지 않는다", allow_abbrev=False)
    ap.add_argument("--gguf", action="append", nargs=2, metavar=("NAME", "PATH"), required=True, help="35b 나 4b 와 파일. 조각마다 한 번")
    ap.add_argument("--server", action="append", nargs=3, metavar=("NAME", "PROPS_JSON", "FLAGS"), required=True, help="35b 나 4b, /props 응답을 저장한 파일, 서버를 띄운 인자 그대로")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    try:
        models: dict[str, list] = {}
        for name, p in a.gguf:
            models.setdefault(name, []).append({"file": pathlib.Path(p).name, "bytes": pathlib.Path(p).stat().st_size, "sha256": sha256_file(p)})
        servers = {name: server_record(json.loads(pathlib.Path(p).read_text(encoding="utf-8")), flags) for name, p, flags in a.server}
    except (OSError, ValueError) as e:
        print(e)
        return 2
    if set(servers) != {"35b", "4b"} or set(models) != set(servers):
        print("모델과 서버의 이름은 35b 와 4b 이고 둘 다 있어야 한다")
        return 2
    write_text(a.out, json.dumps({"measured_at": run_ab.now(), "models": models, "servers": servers}, ensure_ascii=False, indent=1) + "\n")
    print(f"{a.out.name} SHA-256 {sha256_file(a.out)}")
    return 0
