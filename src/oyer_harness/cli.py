"""oyer: 자료를 사용자 기기에서 직접 받아 만들고, 그 자료로 묻는 명령.

  oyer init --exam bar16 --data-root <폴더>      공개 자료 내려받기 → 아카이브 → (열쇠가 있으면) 법령·최근 판례 → 색인 → (주면) 벡터
  oyer doctor --exam bar16                       무엇이 있고 무엇이 빠졌는지
  oyer index --exam bar16 [--encoder <모델 폴더>]  색인을 다시 만들고, 모델이 있으면 벡터를 채운다
  oyer export-vectors --out <폴더>               글이 들지 않은 공개용 벡터 꾸러미
  oyer donate <결과 폴더> | --tip "내용"           실행 결과나 제보를 기여물로(기본은 미리보기만)
  oyer mcp --index FILE                         읽기 전용 로컬 MCP 서버
  oyer ask "질문" [--mode study|adversarial]     원문을 찾아 답하고 인용을 원문과 대조한다

- 이 저장소는 판결문·조문을 나눠 주지 않는다. 원자료는 제공처에서 사용자의 기기로 바로 받는다.
- 받은 파일은 '.part' 로 두었다가 SHA-256 이 맞아야 제 이름이 붙는다. 다르면 그 자리에서 멈추고 '.part' 만 남는다.
- init 은 끝난 일을 산출물에서 알아낸다. 멈췄으면 같은 명령에 --resume 을 붙인다.
- 국가법령정보센터 인증값은 환경변수 LAW_GO_KR_OC 로만 받는다. 없으면 조문 없이 판례만으로 만들고, 그렇다고 알린다.

종료 코드: 0 다 됨 · 1 검증 실패(해시·인증·빠진 자료), ask 는 답을 받지 못한 질문이 있음 · 2 설정 오류 · 3 덜 끝남(--resume 으로 이어 간다) · 42 모델의 사용 한도(ask)
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import importlib.util
import json
import os
import pathlib
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from . import __version__
from . import archive as ar
from . import ask as ak
from . import collect as co
from . import donate as dn
from . import indexer as bi
from . import textindex as ix
from . import vectors as vec
from .common import ROOT_ENV, find_data_root, sha256_file
from .corpus import ro
from .lawapi import OC_ENV, LawApiAuthError, load_oc
from .profile import Exam, load_exam

NO_LAW = "조문 없음, 판례만 됨"
NO_VECTORS = "벡터 없음, 어휘 검색만 됨(말을 바꾼 질문에 약하다: 바꿔 쓴 질문 60개 가운데 상위 5건 안에 정답이 든 것이 어휘만 6개, 벡터 28개). v0.3 하네스(run_ab --harness-mode v03)는 벡터가 있어야 돈다"
DAY_BUDGET = 1200  # 초당 0.5번이면 약 40분
LAW_SETS = ("core", "urgent", "p1_civil", "p1_public", "p1_criminal", "partial")
TRIES, BACKOFF = 3, (1, 4)
CHUNK = 1 << 20
SHA_RE = re.compile(r"[0-9a-f]{64}")
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class SetupError(ValueError):
    """인자나 폴더의 상태가 맞지 않는다."""


class CheckFailed(RuntimeError):
    """받은 것이 약속한 것과 다르다."""


class Unfinished(RuntimeError):
    """망이나 상한 때문에 덜 끝났다. --resume 으로 이어 간다."""


def say(s: str) -> None:
    print(s, file=sys.stderr, flush=True)


# ---------- 자리와 목록 ----------


class Places:
    """데이터 폴더 안의 자리."""

    def __init__(self, root: pathlib.Path):
        self.root = pathlib.Path(root)
        self.hf, self.vectors = self.root / "hf", self.root / "vectors"
        self.archive = self.root / "archive" / "legal_archive.db"

    def index(self, exam: Exam, curation: str = "option_c") -> pathlib.Path:
        return self.root / "index" / f"legal_search_{exam.cutoff.replace('-', '')}{'' if curation == 'option_c' else '_' + curation}.db"


def places(a) -> Places:
    root = a.data_root or find_data_root()
    if root is None:
        raise SetupError(f"데이터 폴더를 모른다. --data-root 나 환경변수 {ROOT_ENV} 로 준다(몇 GB 가 쌓인다)")
    return Places(pathlib.Path(root).expanduser())


def default_manifest() -> dict:
    """공식 저장소의 파케이. 주소는 커밋으로, 내용은 SHA-256 으로 고정한다."""
    return {"parquet": [{"code": code, "folder": folder, "at": at, "url": f"{ar.SOURCES[code][0]}/resolve/{ar.HF_REVISIONS[code]}/data", "files": dict(files)} for code, folder, at, files in ar.HF_SETS], "vectors": None}


def read_manifest(path) -> dict:
    """받을 목록을 갈아 끼운다(사내 사본이나 시험용 서버). 꼴이 조금이라도 다르면 쓰지 않는다."""
    if path is None:
        return default_manifest()
    try:
        d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        v = d["vectors"]
        ok = set(d) == {"parquet", "vectors"} and bool(d["parquet"]) and (v is None or set(v) == {"url", "manifest_sha256"} and bool(SHA_RE.fullmatch(v["manifest_sha256"])))
        for x in d["parquet"]:
            ok = ok and set(x) == {"code", "folder", "at", "url", "files"} and x["code"] in ar.HF_COLS and bool(x["files"])
            ok = ok and all(re.fullmatch(r"\w[\w.-]*", part) for part in x["folder"].split("/"))  # 폴더 밖으로 나가는 이름을 받지 않는다
            ok = ok and all(re.fullmatch(r"\w[\w.-]*\.parquet", n) and SHA_RE.fullmatch(h) for n, h in x["files"].items())
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise SetupError(f"목록 파일을 읽을 수 없다: {pathlib.Path(path).name}({type(e).__name__})") from None
    if not ok:
        raise SetupError(f"목록 파일의 꼴이 다르다: {pathlib.Path(path).name}")
    return d


def hf_sets(manifest: dict) -> tuple:
    return tuple((x["code"], x["folder"], x["at"], x["files"]) for x in manifest["parquet"])


# ---------- 내려받기 ----------


def open_url(url: str, timeout: float = 60.0):
    """https 만 연다. 자기 기기(시험용 서버)는 http 도 되고 프록시를 거치지 않는다."""
    u = urllib.parse.urlsplit(url)
    local = u.hostname in LOOPBACK
    if u.scheme != "https" and not (u.scheme == "http" and local):
        raise SetupError(f"https 주소만 받는다: {u.scheme}://{u.hostname}")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if local else urllib.request.build_opener()
    return opener.open(urllib.request.Request(url, headers={"User-Agent": f"oyer-harness/{__version__}"}), timeout=timeout)


def fetch(src: str, dest: pathlib.Path, want: str | None, *, opener=open_url, sleep=time.sleep) -> int:
    """src(주소나 로컬 파일)를 dest 로. '.part' 에 다 쓴 뒤 SHA-256 이 want 와 같아야 이름을 바꾼다. want 가 None 이면 해시만 견주지 않는다. 받은 바이트 수를 돌려준다."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(TRIES):
        try:
            h, n = hashlib.sha256(), 0
            with (opener(src) if "://" in src else open(src, "rb")) as r, open(part, "wb") as f:
                size = r.headers.get("Content-Length") if hasattr(r, "headers") else None
                while b := r.read(CHUNK):
                    h.update(b)
                    f.write(b)
                    n += len(b)
                f.flush()
                os.fsync(f.fileno())
            if size and size.isdigit() and n < int(size):
                raise ConnectionError("받다가 끊겼다")
            break
        except urllib.error.HTTPError as e:
            code = e.code
            e.close()
            if code < 500 and code != 429 or attempt == TRIES - 1:
                raise Unfinished(f"{dest.name}: HTTP {code}") from None
        except (OSError, http.client.HTTPException) as e:
            if "://" not in src:
                raise SetupError(f"{dest.name}: 읽을 수 없다({type(e).__name__})") from None
            if attempt == TRIES - 1:
                raise Unfinished(f"{dest.name}: 내려받지 못했다({type(e).__name__})") from None
        sleep(BACKOFF[attempt])
    if want is not None and h.hexdigest() != want:
        raise CheckFailed(f"SHA-256 이 다르다: {dest.name}. 받은 것은 {part.name} 로 남겨 두었고 쓰지 않는다. 원본이 바뀌었거나 내려받기가 상했다")
    os.replace(part, dest)
    return n


def join(base: str, name: str) -> str:
    return f"{base.rstrip('/')}/{name}" if "://" in base else str(pathlib.Path(base) / name)


# ---------- init 의 다섯 단계 ----------


def step_parquet(p: Places, sets, manifest: dict) -> dict:
    if ar.hf_ingested(p.archive, sets):
        return {"state": "skipped", "why": "이미 아카이브에 실었다"}
    got = kept = size = 0
    for x in manifest["parquet"]:
        for name, want in x["files"].items():
            dest = p.hf / x["folder"] / name
            if dest.exists():
                if sha256_file(dest) != want:
                    raise CheckFailed(f"SHA-256 이 다르다: {dest.name}. 앞서 있던 파일이라 지우지 않는다. 다른 곳으로 옮기고 다시 한다")
                kept += 1
                continue
            say(f"[1/5] {name} 받는 중")
            size += fetch(join(x["url"], name), dest, want)
            got += 1
    return {"state": "done", "downloaded": got, "kept": kept, "bytes": size}


def step_archive(p: Places, sets, workers: int) -> dict:
    if ar.hf_ingested(p.archive, sets):
        return {"state": "skipped", "why": "이미 실었다"}
    say("[2/5] 아카이브에 싣는 중")
    ar.open_archive(p.archive).close()
    with co.locked(p.archive):
        out = ar.ingest_hf(p.archive, sets, root=p.hf, workers=workers, log=say)
    return {"state": "done", "counts": out["counts"], "raw_only": out["raw_only"]}


def step_law(p: Places, exam: Exam, client, *, day_budget: int, max_hours: float, refresh: bool) -> dict:
    """법령 문언과 최근 판례. 두 실행이 따로 끝나고, 끝난 쪽은 다시 하지 않는다."""
    if client is None and not load_oc():
        return {"state": "skipped", "why": f"{OC_ENV} 가 없다"}
    policy = sha256_file(co.POLICY)

    def recent(run):
        since = co.recent_from(exam.cutoff)
        for court in ("sc", "cc"):
            run.catalog(court, year_from=int(since[:4]))
        run.plan_queue()
        run.fetch_queue("sc", lanes=["sc_recent"])
        run.fetch_selected("cc", "plenary", since=since)

    jobs = (("init.laws", lambda run: run.statutes(co.law_specs(LAW_SETS, exam))), ("init.recent", recent))
    client = client or co.XmlClient(load_oc(), rate_per_sec=co.RATE)
    out: dict = {"state": "done"}
    for name, work in jobs:
        tag = f"{name}:{exam.name}"
        with contextlib.closing(ro(p.archive)) as db:
            done = db.execute("SELECT 1 FROM fetch_runs WHERE collector=? AND policy_sha256=? AND stopped_reason='done'", (tag, policy)).fetchone()
        if done and not refresh:
            out[name] = {"state": "skipped"}
            continue
        say(f"[3/5] {'법령 문언' if name == 'init.laws' else '최근 판례'} 받는 중(초당 {co.RATE:g}번)")
        r = co.collect(p.archive, client, work, cutoff=exam.cutoff, collector=tag, day_budget=day_budget, max_hours=max_hours, log=say)
        lost = sorted(k for k, v in r.get("laws", {}).items() if v["status"] != "stored")
        out[name] = {"state": "partial" if r["stopped"] else "done", "stopped": r["stopped"], "calls": r["calls"], "counts": r["counts"], **({"laws_not_stored": lost} if lost else {}),
                     **({"list_shorter_than_total": r["list_shorter_than_total"]} if r["list_shorter_than_total"] else {})}
        if co.exit_code(r) == 1:
            raise CheckFailed(f"국가법령정보센터 수집을 멈췄다: {r['stopped'] or '인증값이 자료에 남았다'}. {OC_ENV} 를 확인하거나, 비우고 다시 하면 판례만으로 만든다")
        if str(r["stopped"]).startswith("signal"):
            raise Unfinished("신호를 받아 멈췄다")
        if r["stopped"]:
            out["state"] = "partial"
            break
    return out


def index_current(index: pathlib.Path, archive_sha: str, exam: Exam, curation: str, kiwi: bool) -> bool:
    """지금 아카이브·회차·선별·분석기로 만든 색인인가."""
    if not index.is_file():
        return False
    with contextlib.closing(ro(index)) as db:
        meta = dict(db.execute("SELECT key, value FROM meta"))
    want = {"archive_sha256": archive_sha, "cutoff": exam.cutoff, "law_as_of": exam.law_as_of, "builder_version": bi.VERSIONS[curation], "chunker_version": ix.VERSION, "kiwi": str(int(kiwi)),
            "tokenizer_version": tokenizer_name(kiwi)}
    return all(meta.get(k) == v for k, v in want.items())


def tokenizer_name(kiwi: bool) -> str:
    if not kiwi:
        return "rule-stem"
    import kiwipiepy
    return f"kiwipiepy {kiwipiepy.__version__}"


def step_index(p: Places, exam: Exam, *, curation: str = "option_c", kiwi: bool = True, workers: int, rebuild: bool = False, tag: str = "") -> dict:
    out = p.index(exam, curation)
    if not rebuild and index_current(out, sha256_file(p.archive), exam, curation, kiwi):
        return {"state": "skipped", "why": "지금 아카이브로 만든 색인이 있다", "index": out.name}
    say(f"{tag}색인 만드는 중")
    r = bi.build(p.archive, out, cutoff=exam.cutoff, law_as_of=exam.law_as_of, curation=curation, use_kiwi=kiwi, workers=workers, log=say)
    return {"state": "done", "index": out.name, **{k: r[k] for k in ("sha256", "bytes", "precedents", "shelves", "chunks", "decided_on_max", "seconds_total")}, "statutes": r["statutes"].get("articles"), "warnings": r["warnings"]}


def step_vectors(p: Places, index: pathlib.Path, pack: dict | None) -> dict:
    """공개 벡터 꾸러미를 받아 저장소로 놓고, 색인의 청크를 얼마나 덮는지 센다."""
    have = vec.coverage(index, p.vectors)
    if have is None and pack is None:
        return {"state": "skipped", "why": "벡터 꾸러미를 주지 않았다"}
    ignored = have is not None and pack is not None and have["covered"] < have["wanted"]
    if have is None:
        with contextlib.closing(ro(index)) as db:
            spec = vec.index_spec(db)
        name = vec.model_key(spec)
        inbox = p.vectors / f".{name}.incoming"
        inbox.mkdir(parents=True, exist_ok=True)
        say("[5/5] 벡터 받는 중")
        man_path = inbox / "manifest.json"
        fetch(join(pack["url"], "manifest.json"), man_path, pack["manifest_sha256"])  # 해시를 주지 않으면(None) 꾸러미가 스스로 적은 해시와 꼴만 본다
        try:
            man = json.loads(man_path.read_text(encoding="utf-8"))
            files = {n: f["sha256"] for n, f in man["files"].items()}
            if man["spec"] != spec or not all(vec.PACK_FILE_RE.fullmatch(n) and SHA_RE.fullmatch(h) for n, h in files.items()):
                raise CheckFailed("벡터 꾸러미의 모델·글 규칙이 색인과 다르다. 쓰지 않는다")
        except (ValueError, KeyError, TypeError, AttributeError):
            raise CheckFailed("벡터 꾸러미의 manifest.json 을 읽을 수 없다") from None
        for x in inbox.iterdir():  # 다른 꾸러미를 받다 만 것. 이 폴더에는 이 함수만 쓴다
            if x.name not in {"manifest.json", *files} and not x.is_dir():
                x.unlink()
        for n, want in files.items():
            if not ((inbox / n).is_file() and sha256_file(inbox / n) == want):
                fetch(join(pack["url"], n), inbox / n, want)
        vec.check_pack(inbox)
        os.replace(inbox, p.vectors / name)
        have = vec.coverage(index, p.vectors)
    return {"state": "done" if have["covered"] == have["wanted"] else "partial_coverage", **have, **({"pack_ignored": True} if ignored else {})}


def need_modules(*names: str) -> None:
    lack = [n for n in names if importlib.util.find_spec(n) is None]
    if lack:
        raise SetupError(f"없는 꾸러미: {', '.join(lack)}. pip install 'oyer-harness[index]' 로 깐다")


def cover_line(v: dict) -> str:
    s = f"벡터가 색인 청크의 {v['share']:.1%} 를 덮는다({v['covered']:,}/{v['wanted']:,})"
    return s if v["covered"] == v["wanted"] else s + ". 모두 덮어야 벡터 검색이 된다. oyer index --encoder <모델 폴더> 로 나머지를 채운다"


def has_openrail(archive) -> bool:
    # Filter by stable source code. Numeric IDs depend on archive creation order.
    if not archive.exists():
        return False
    with contextlib.closing(ro(archive)) as db:
        return db.execute("SELECT 1 FROM raw_documents JOIN sources USING(source_id) WHERE code='hf/prec' LIMIT 1").fetchone() is not None


def clean_manifest(manifest, archive):
    if has_openrail(archive):
        raise SetupError("이 데이터 폴더에는 재배포 조건을 확인하지 못한 hf/prec(openrail) 자료가 있다. 그대로 쓰려면 --include-openrail 을 붙이고, 빼려면 새 --data-root 를 준다")
    allowed = [item for item in manifest["parquet"] if item["code"] != "hf/prec"]
    if not allowed:
        raise SetupError("이 목록에는 hf/prec(openrail) 말고 받을 자료가 없다")
    return {**manifest, "parquet": allowed}


def cmd_init(a, client=None) -> tuple[dict, int]:
    exam, p, manifest = load_exam(a.exam), places(a), read_manifest(a.manifest)
    if a.include_openrail:
        say("※ hf/prec 의 표기는 openrail 이고 재배포 조건을 확인하지 못했다. 받은 자료와 그것으로 만든 색인은 이 기기에서만 쓰고 남에게 주지 않는다")
    else:
        manifest = clean_manifest(manifest, p.archive)
    need_modules("pyarrow", "numpy", *([] if a.no_kiwi else ["kiwipiepy"]))
    pack = {"url": a.vector_pack, "manifest_sha256": a.vector_pack_sha256} if a.vector_pack else manifest["vectors"]
    if a.vector_pack_sha256 and not (a.vector_pack and SHA_RE.fullmatch(a.vector_pack_sha256)):
        raise SetupError("--vector-pack-sha256 은 --vector-pack 과 함께, 64자리 16진수로 준다")
    if not a.resume and (found := [x.name for x in (p.hf, p.archive, p.index(exam)) if x.exists()]):
        raise SetupError(f"데이터 폴더에 앞서 만든 것이 있다: {', '.join(found)}. 이어서 하려면 --resume, 새로 하려면 다른 --data-root 를 준다")
    p.root.mkdir(parents=True, exist_ok=True)
    sets, steps = hf_sets(manifest), {}
    out = {"exam": exam.name, "cutoff": exam.cutoff, "law_as_of": exam.law_as_of, "steps": steps, "notices": []}
    steps["1_parquet"] = step_parquet(p, sets, manifest)
    steps["2_archive"] = step_archive(p, sets, a.workers)
    steps["3_law"] = step_law(p, exam, client, day_budget=a.day_budget, max_hours=a.max_hours, refresh=a.refresh_law)
    steps["4_index"] = step_index(p, exam, kiwi=not a.no_kiwi, workers=a.workers, tag="[4/5] ")
    steps["5_vectors"] = step_vectors(p, p.index(exam), pack)
    with contextlib.closing(ro(p.index(exam))) as db:
        n_law = db.execute("SELECT count(*) FROM statutes").fetchone()[0]
    if not n_law:
        out["notices"].append(f"{NO_LAW}. 조문까지 쓰려면 {OC_ENV} 를 넣고 oyer init --resume 을 다시 한다")
    if steps["3_law"]["state"] == "partial":
        out["notices"].append("법령·최근 판례를 다 받지 못했다(하루 예산이나 오류). 나중에 같은 명령에 --resume 을 붙이면 이어서 받고 색인을 다시 만든다")
    v = steps["5_vectors"]
    if v.get("pack_ignored"):
        out["notices"].append(f"벡터 저장소 {v['store']} 가 이미 있어 이번에 준 벡터 꾸러미는 받지 않았다. 그 꾸러미로 바꾸려면 데이터 폴더의 vectors/{v['store']} 를 다른 곳으로 옮기고 다시 한다")
    out["notices"].append(cover_line(v) if "share" in v else f"{NO_VECTORS}. 꾸러미가 있으면 --vector-pack, 모델이 있으면 oyer index --encoder 로 더한다")
    return out, 3 if steps["3_law"]["state"] == "partial" else 0


# ---------- doctor ----------


def diagnose(p: Places, exam: Exam, *, curation: str = "option_c", encoder=None, manifest: dict | None = None, deep: bool = False) -> list[dict]:
    """[{name, state: ok|warn|fail, detail, fix?}]. 망을 쓰지 않고 아무것도 고치지 않는다."""
    out: list[dict] = []

    def add(name: str, state: str, detail: str, fix: str | None = None) -> None:
        out.append({"name": name, "state": state, "detail": detail, **({"fix": fix} if fix else {})})

    has = lambda m: importlib.util.find_spec(m) is not None  # noqa: E731
    lack = [m for m in ("pyarrow", "kiwipiepy", "numpy") if not has(m)]
    add("꾸러미", "fail" if lack else "ok", f"없음: {', '.join(lack)}" if lack else "pyarrow·kiwipiepy·numpy 있음", "pip install 'oyer-harness[index]'" if lack else None)
    add("법령정보센터 열쇠", "ok" if load_oc() else "warn", f"{OC_ENV} {'있음(값은 보이지 않는다)' if load_oc() else '없음'}", None if load_oc() else "조문을 받으려면 open.law.go.kr 에서 인증값을 받아 환경변수로 넣는다")

    # 아카이브
    sets = hf_sets(manifest or default_manifest())
    if not p.archive.is_file():
        add("아카이브", "fail", "없음", f"oyer init --exam {exam.name}")
    else:
        try:
            with contextlib.closing(ro(p.archive)) as db:
                n = dict(db.execute("SELECT court, count(*) FROM decisions GROUP BY 1"))
                late = db.execute("SELECT count(*) FROM decisions WHERE decision_date>=?", (exam.cutoff,)).fetchone()[0]
                arts = db.execute("SELECT count(*) FROM statute_versions WHERE effective_from<=? AND (effective_to IS NULL OR ?<effective_to)", (exam.law_as_of, exam.law_as_of)).fetchone()[0]
            ingested = ar.hf_ingested(p.archive, sets)
            detail = f"대법원 {n.get(ar.SC, 0):,} · 헌재 {n.get(ar.CC, 0):,}건" + (f"(상한 뒤 {late:,}건은 색인에서 뺀다)" if late else "") + ("" if ingested else " · 공개 파케이를 실은 기록이 없다")
            add("아카이브", "ok" if n and ingested else "warn" if n else "fail", detail, None if n and ingested else f"oyer init --exam {exam.name} --resume")
            add("아카이브의 조문", "ok" if arts else "warn", f"{exam.law_as_of} 에 시행 중인 문언 {arts:,}개" if arts else NO_LAW, None if arts else f"{OC_ENV} 를 넣고 oyer init --exam {exam.name} --resume")
            if deep:
                r = ar.verify(p.archive)
                add("아카이브 검증", "ok" if r["ok"] else "fail", "무결성·원문 해시 맞음" if r["ok"] else "; ".join(r["problems"][:3]))
        except sqlite3.DatabaseError as e:
            add("아카이브", "fail", f"읽을 수 없다({type(e).__name__})")

    # 색인과 시점
    index, spec = p.index(exam, curation), None
    if not index.is_file():
        add("색인", "fail", f"없음: {index.name}", f"oyer index --exam {exam.name}")
    else:
        try:
            with contextlib.closing(ro(index)) as db:
                meta = dict(db.execute("SELECT key, value FROM meta"))
                spec = vec.index_spec(db)
                n, last = db.execute("SELECT count(*), max(decided_on) FROM precedents").fetchone()
                arts = db.execute("SELECT count(*) FROM statutes").fetchone()[0]
                laws = {ix.squash(x) for (x,) in db.execute("SELECT DISTINCT law FROM statutes")}
            add("색인", "ok" if n else "fail", f"{index.name}: 판결·결정 {n:,}건")
            right = meta.get("cutoff") == exam.cutoff and meta.get("law_as_of") == exam.law_as_of and (last or "") < exam.cutoff
            add("시점 상한", "ok" if right else "fail", f"선고일 < {meta.get('cutoff')}(가장 늦은 선고 {last}) · 조문은 {meta.get('law_as_of')} 기준" + ("" if right else f" — 회차 {exam.name} 은 {exam.cutoff} · {exam.law_as_of} 다"),
                None if right else f"oyer index --exam {exam.name} --rebuild")
            core = [s["name"] for s in co.policy()["statutes"]["groups"]["core"]]
            lost = [x for x in core if ix.squash(x) not in laws]
            add("조문", "ok" if arts and not lost else "warn", (f"{arts:,}개 조" if arts else NO_LAW) + (f" · 빠진 기본 법령 {len(lost)}개: {', '.join(lost[:5])}{' …' if len(lost) > 5 else ''}" if arts and lost else ""),
                None if arts and not lost else f"{OC_ENV} 를 넣고 oyer init --exam {exam.name} --resume")
            kiwi = meta.get("kiwi") == "1"
            now = "kiwipiepy 없음" if kiwi and not has("kiwipiepy") else tokenizer_name(kiwi)
            same = now == meta.get("tokenizer_version")
            add("형태소 분석기", "ok" if same else "fail", now if same else f"색인은 {meta.get('tokenizer_version')}, 지금은 {now}", None if same else "색인을 만든 판을 깔거나 oyer index --rebuild")
            if p.archive.is_file():
                fresh = sha256_file(p.archive) == meta.get("archive_sha256") if deep else p.archive.stat().st_mtime <= index.stat().st_mtime
                add("색인의 신선도", "ok" if fresh else "warn", "지금 아카이브로 만들었다" if fresh and deep else "아카이브보다 나중에 만들었다" if fresh else "아카이브가 색인 뒤에 바뀌었다", None if fresh else f"oyer index --exam {exam.name}")
        except (sqlite3.DatabaseError, vec.IndexMismatch) as e:
            add("색인", "fail", f"읽을 수 없다({type(e).__name__})", f"oyer index --exam {exam.name} --rebuild")

    # 벡터와 부호기
    full = False
    if spec:
        v = bad = None
        try:
            v = vec.coverage(index, p.vectors)
        except (vec.IndexMismatch, sqlite3.DatabaseError) as e:
            bad = f"저장소를 읽을 수 없다({type(e).__name__}: {e})"
        if bad:
            add("벡터", "fail", bad, "데이터 폴더의 vectors 에서 그 저장소를 다른 곳으로 옮기고 다시 받거나 만든다")
        elif v is None:
            add("벡터", "warn", NO_VECTORS, f"oyer index --exam {exam.name} --encoder <모델 폴더>")
        else:
            full = v["covered"] == v["wanted"]
            try:
                with contextlib.closing(vec.VectorStore(p.vectors, spec)) as store:
                    if deep:
                        store.verify(skip_absent=True)
                    elif gone := [f for (s,) in store.db.execute("SELECT shard FROM shards") for k in vec.PACK_KINDS if not (f := store.path(s, k)).is_file()]:
                        bad = f"샤드 파일이 없다: {gone[0].name}"
            except (vec.IndexMismatch, sqlite3.DatabaseError) as e:
                bad = str(e)
            full = full and not bad
            add("벡터", "fail" if bad else "ok" if full else "warn", bad or cover_line(v))
        if encoder is None:
            add("부호기", "warn", f"확인하지 않음. 색인은 {spec['model']}@{spec['revision'][:8]} 로 만든 벡터를 쓴다", "--encoder <모델 폴더> 를 주면 맞는지 본다")
        else:
            try:
                if not (pathlib.Path(encoder) / "config.json").is_file():
                    raise FileNotFoundError(f"모델 폴더가 아니다(config.json 없음): {pathlib.Path(encoder).name}")
                vec.check_model(spec, encoder)
                lack = [m for m in ("torch", "transformers") if not has(m)]
                known = vec.local_revision(pathlib.Path(encoder)) is not None
                add("부호기", "fail" if lack else "ok" if known else "warn", f"없는 꾸러미: {', '.join(lack)}" if lack else f"{spec['model']}@{spec['revision'][:8]} 와 {'맞는다' if known else '맞는지 폴더만으로는 알 수 없다(커밋 기록이 없다)'}",
                    "pip install 'oyer-harness[dense]'" if lack else None)
                full = full and not lack
            except (vec.IndexMismatch, FileNotFoundError) as e:
                add("부호기", "fail", str(e))
                full = False
    broken = any(x["state"] == "fail" and x["name"] in ("꾸러미", "아카이브", "색인", "시점 상한", "형태소 분석기") for x in out)
    add("쓸 수 있는 검색", "fail" if broken else "ok", "없음. 위의 fail 을 먼저 고친다" if broken else "어휘 + 벡터(adaptive)" if full and encoder is not None else "어휘(lexical)" + (". 벡터는 갖췄으니 부호기를 더하면 adaptive 도 된다" if full else ""))
    return out


def cmd_doctor(a) -> tuple[dict, int]:
    exam, p = load_exam(a.exam), places(a)
    manifest = read_manifest(a.manifest)
    if a.public_clean or not (a.include_openrail or has_openrail(p.archive)):  # 고르지 않으면 있는 아카이브를 보고 정한다
        manifest = clean_manifest(manifest, p.archive)
    checks = diagnose(p, exam, curation=a.curation, encoder=a.encoder, manifest=manifest, deep=a.deep)
    return {"exam": exam.name, "checks": checks}, int(any(c["state"] == "fail" for c in checks))


# ---------- index · export-vectors ----------


def cmd_index(a) -> tuple[dict, int]:
    exam, p = load_exam(a.exam), places(a)
    if a.build_shelf3 or a.out_shelf3:
        if not a.build_shelf3 or not a.out_shelf3:
            raise SetupError("--build-shelf3 와 --out-shelf3 를 함께 지정한다")
        return {"exam": exam.name, "shelf3": bi.build_shelf3(p.archive, exam.cutoff, a.out_shelf3)}, 0
    need_modules("numpy", *([] if a.no_kiwi else ["kiwipiepy"]))
    if not p.archive.is_file():
        raise SetupError(f"아카이브가 없다. oyer init --exam {exam.name} 부터 한다")
    out = {"exam": exam.name, "index": step_index(p, exam, curation=a.curation, kiwi=not a.no_kiwi, workers=a.workers, rebuild=a.rebuild)}
    index = p.index(exam, a.curation)
    if a.encoder is None:
        v = vec.coverage(index, p.vectors)
        out["notices"] = [cover_line(v) if v else NO_VECTORS]
        return out, 0
    enc = vec.load_encoder(index, a.encoder, backend=a.backend, device=a.device, batch=a.batch)
    out["vectors"] = vec.build_vectors(index, p.vectors, enc, max_seconds=a.max_seconds, log=say)
    return out, 0 if out["vectors"]["complete"] else 3


def cmd_export(a) -> tuple[dict, int]:
    root = a.vectors or places(a).vectors
    r = vec.export_pack(vec.only_store(root, a.store), a.out)
    return {k: r[k] for k in ("dir", "spec", "dim", "rows", "kinds", "bytes", "manifest_sha256")}, 0


# ---------- 명령줄 ----------


MARK = {"ok": "[됨]  ", "warn": "[주의]", "fail": "[안 됨]"}


def show(cmd: str, out: dict) -> str:
    """사람이 읽는 요약."""
    if cmd == "doctor":
        return "\n".join([f"회차 {out['exam']}", *(f"{MARK[c['state']]} {c['name']}: {c['detail']}" + (f"\n         → {c['fix']}" if "fix" in c else "") for c in out["checks"])])
    if cmd == "init":
        word = {"done": "끝냄", "skipped": "건너뜀", "partial": "덜 끝남", "partial_coverage": "일부만 덮음"}
        names = {"1_parquet": "내려받기", "2_archive": "아카이브", "3_law": "법령·최근 판례", "4_index": "색인", "5_vectors": "벡터"}
        return "\n".join([f"회차 {out['exam']} (선고일 < {out['cutoff']}, 조문 {out['law_as_of']} 기준)",
                          *(f"{names[k]}: {word[s['state']]}" + (f" — {s['why']}" if "why" in s else "") for k, s in out["steps"].items()), *(f"※ {n}" for n in out["notices"])])
    if cmd == "donate":
        return dn.show(out)
    if cmd == "ask":
        return ak.show(out)
    return json.dumps(out, ensure_ascii=False, indent=1)


def positive(s: str) -> int:
    if (n := int(s)) < 1:
        raise argparse.ArgumentTypeError("1 이상이어야 한다")
    return n


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="oyer", description=__doc__.split("\n")[0])
    ap.add_argument("--version", action="version", version=f"oyer-harness {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    from . import web_ui
    web_ui.add_arguments(sub.add_parser("web", help="로컬 법률 검색·근거 검증 시작", allow_abbrev=False))
    from . import download
    download.add_arguments(sub.add_parser("download-db", help="배포한 검색 색인을 내려받고 SHA-256 을 확인한다", allow_abbrev=False))
    m = sub.add_parser("mcp", help="Read-only local MCP server over stdio", allow_abbrev=False)
    m.add_argument("--index", required=True, type=pathlib.Path)
    i = sub.add_parser("init", help="공개 자료를 받아 아카이브와 색인을 만든다")
    d = sub.add_parser("doctor", help="무엇이 있고 무엇이 빠졌는지 본다")
    for s, clean, mixed in ((i, "hf/prec(openrail)를 받지 않는다. 기본값이며, 앞 판의 명령이 그대로 돌게 남긴 옵션이다", "재배포 조건을 확인하지 못한 hf/prec(openrail)도 이 기기로 받는다. 받은 자료와 색인은 남에게 주지 않는다"),
                            (d, "hf/prec(openrail)가 없는 자료로 본다", "hf/prec(openrail)까지 받은 자료로 본다. 둘 다 없으면 아카이브를 보고 정한다")):
        which = s.add_mutually_exclusive_group()
        which.add_argument("--public-clean", action="store_true", help=clean)
        which.add_argument("--include-openrail", action="store_true", help=mixed)
    x = sub.add_parser("index", help="색인을 만들고, 모델을 주면 벡터를 채운다")
    x.add_argument("--build-shelf3", action="store_true", help="본 색인과 벡터를 건드리지 않고 보조 본문 색인만 만든다")
    x.add_argument("--out-shelf3", type=pathlib.Path, help="새 보조 본문 색인 파일")
    e = sub.add_parser("export-vectors", help="글이 들지 않은 공개용 벡터 꾸러미를 내보낸다")
    g = sub.add_parser("donate", help="실행 결과나 한 줄 제보를 기여물로 만든다. 시키지 않으면 보내지 않는다", allow_abbrev=False)  # 줄인 이름으로 --submit-gh 나 --yes 가 켜지지 않게
    dn.add_arguments(g)
    q = sub.add_parser("ask", help="법령·판례 원문을 찾아 질문에 답하고 인용을 원문과 대조한다", allow_abbrev=False)
    q.add_argument("--cjk-logit-bias", type=pathlib.Path, help="JSON file mapping token IDs to bias values")
    q.add_argument("--no-cjk-guard", action="store_true", help="Disable the one-turn Korean prose check")
    ak.add_arguments(q)
    for s in (i, d, x, e, q):
        s.add_argument("--data-root", type=pathlib.Path, help=f"데이터 폴더. 없으면 환경변수 {ROOT_ENV}")
    for s in (i, d, x, e, g, q):
        s.add_argument("--json", action="store_true", help="결과를 JSON 으로 찍는다")
    for s in (i, d, x):
        s.add_argument("--exam", default="bar15", help="회차. 시점 상한과 법령 기준일을 정한다(profiles/exams.json)")
    for s in (i, d):
        s.add_argument("--manifest", type=pathlib.Path, help="내려받을 파일의 주소와 SHA-256 을 적은 JSON. 없으면 공식 저장소")
    for s in (i, x):
        s.add_argument("--workers", type=positive, default=min(8, os.cpu_count() or 1), help="적재와 낱말 나누기에 쓰는 프로세스 수(결과는 같다)")
        s.add_argument("--no-kiwi", action="store_true", help="형태소 분석기 없이 규칙 어간만 쓴다(빠른 시험용)")
    for s in (d, x):
        s.add_argument("--curation", choices=sorted(bi.PROFILES), default="option_c", help="option_b 는 앞 판과 견줄 때만 쓴다")
        s.add_argument("--encoder", type=pathlib.Path, help="이미 내려받은 로컬 모델 폴더")
    i.add_argument("--resume", action="store_true", help="앞서 하던 것을 이어서 한다. 끝난 단계는 건너뛴다")
    i.add_argument("--day-budget", type=positive, default=DAY_BUDGET, help="국가법령정보센터에 오늘 보낼 요청의 상한(재시도 포함)")
    i.add_argument("--max-hours", type=float, default=3.0, help="국가법령정보센터 수집의 시간 상한")
    i.add_argument("--refresh-law", action="store_true", help="끝낸 법령·최근 판례 단계를 다시 돌려 그동안 늘어난 것을 받는다")
    i.add_argument("--vector-pack", help="벡터 꾸러미(manifest.json 이 든 곳)의 https 주소나 로컬 폴더")
    i.add_argument("--vector-pack-sha256", help="그 manifest.json 의 SHA-256")
    d.add_argument("--deep", action="store_true", help="해시와 원문까지 모두 대조한다(몇 분 걸릴 수 있다)")
    x.add_argument("--rebuild", action="store_true", help="지금 아카이브로 만든 색인이 있어도 다시 만든다")
    x.add_argument("--device", default="auto", help="벡터를 만들 장치(auto·cpu·mps·cuda)")
    x.add_argument("--backend", default="hf", choices=("auto", "st", "hf"))
    x.add_argument("--batch", type=positive, default=16)
    x.add_argument("--max-seconds", type=float, help="벡터를 이 시간까지만 만들고 멈춘다. 다시 부르면 이어서 한다")
    e.add_argument("--vectors", type=pathlib.Path, help="벡터 저장소들이 든 폴더. 없으면 데이터 폴더의 vectors")
    e.add_argument("--store", help="저장소가 여럿일 때 폴더 이름")
    e.add_argument("--out", type=pathlib.Path, required=True, help="꾸러미를 놓을 폴더")
    return ap


def main(argv=None, client=None) -> int:
    """client 는 시험이 가짜 법령정보센터를 끼울 때만 준다."""
    a = parser().parse_args(argv)
    try:
        if a.cmd == "web":
            from .web_ui import run
            return run(a)
        if a.cmd == "download-db":
            from .download import run
            return run(a)
        if a.cmd == "mcp":
            from .mcp_server import main as serve
            return serve(["--index", str(a.index)])
        out, code = cmd_init(a, client) if a.cmd == "init" else {"doctor": cmd_doctor, "index": cmd_index, "export-vectors": cmd_export, "donate": dn.cmd, "ask": ak.cmd}[a.cmd](a)
    except CheckFailed as e:
        say(f"멈춤: {e}")
        return 1
    except Unfinished as e:
        say(f"덜 끝남: {e}. 같은 명령에 --resume 을 붙여 이어 간다")
        return 3
    except KeyboardInterrupt:
        say("중단했다. 같은 명령에 --resume 을 붙여 이어 간다")
        return 3
    except vec.PackError as e:
        say(f"멈춤: {e}")
        return 1
    except (ValueError, vec.IndexMismatch, LawApiAuthError, OSError, sqlite3.DatabaseError) as e:  # SetupError·BuildError·ArchiveError·ProfileError 도 ValueError 다
        say(f"설정 오류: {e}")
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=1) if a.json else show(a.cmd, out))
    return code


if __name__ == "__main__":
    sys.exit(main())
