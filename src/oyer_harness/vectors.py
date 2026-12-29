"""벡터: 부호기, 내용 주소 저장소, 두 단계 검색(이진 전수 → int8 다시 매기기). 망을 부르지 않는다(모델은 이미 내려받은 로컬 폴더만 연다).

  python -m oyer_harness.vectors --index legal_search_20260101.db --vectors vectors --model <로컬 모델 폴더> [--max-seconds 21600]

- 벡터는 vectors/<모델>-<커밋>-<글 규칙>/ 에 embed_key 로 담는다. 색인을 다시 만들거나 회차가 바뀌어도 새 글만 부호화한다. 멈춰도 이어서 돈다.
- 1비트로 줄인 전수 비교로 400개를 뽑고 int8 로 다시 매긴다. fp16 전수(mode='fp16')는 대조용, 이진에서 끝내는 것(mode='binary')은 느릴 때의 물러설 자리다.
- numpy 만 필수. 모델은 sentence_transformers 나 transformers+torch 를 늦게 부른다. 불러오기 전에 HF_HUB_OFFLINE=1·TRANSFORMERS_OFFLINE=1 을 건다.

종료 코드: 0 정상 · 2 설정 오류 · 3 시간 상한이나 중단으로 덜 끝남(다시 부르면 이어서 한다)
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import os
import pathlib
import re
import shutil
import sqlite3
import sys
import time

from . import indexer as bi
from .common import sha256_file
from .corpus import ro

STORE_FORMAT = "oyer-vectors-1"
DENSE_K, BINARY_K = 400, 400
SHARD_ROWS = 8192
MAX_PASSAGE_CHARS = 1800
EXCERPT_BATCH = 32  # 발췌 문장을 한꺼번에 부호화할 때의 묶음(문장은 짧아 색인 묶음보다 크게 잡는다)
QWEN_QUERY_PROMPT = "Instruct: Given a Korean legal question, retrieve Korean court decision passages that answer it\nQuery: "
_SHA40 = re.compile(r"[0-9a-f]{40}")


class IndexMismatch(RuntimeError):
    """밀집 색인과 DB·모델이 맞지 않는다. 검색하지 않는다."""


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model.split("/")[-1])


class Encoder:
    """encode(글들, kind='query'|'passage') → (n, dim) float32. name·revision·dim 을 가진다."""

    name: str
    revision: str
    dim: int
    takes_batch = False  # encode 가 batch 인자를 받는가

    def encode(self, texts, kind="passage"):
        raise NotImplementedError


def l2_normalize(m):
    import numpy as np
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(n, 1e-12)


def encode_by_length(enc: Encoder, texts: list, kind: str = "passage", batch: int = EXCERPT_BATCH):
    """길이가 비슷한 글끼리 묶어 한 번에 부호화하고 처음 순서로 돌려준다(채움 토큰이 줄어든다)."""
    import numpy as np
    order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
    v = np.asarray(enc.encode([texts[i] for i in order], kind, **({"batch": batch} if enc.takes_batch else {})), dtype=np.float32)
    out = np.empty_like(v)
    out[order] = v
    return out


def resolve_revision(model_path: pathlib.Path, revision: str | None) -> str:
    """HF 캐시의 snapshots/<커밋>/ 이면 거기서 읽는다. 아니면 --revision 으로 준 40자 커밋만 받는다."""
    if revision:
        if not _SHA40.fullmatch(revision):
            raise ValueError("--revision 은 40자 커밋 SHA 여야 한다")
        return revision
    p = model_path.resolve()
    if p.parent.name == "snapshots" and _SHA40.fullmatch(p.name):
        return p.name
    raise ValueError("모델 커밋을 알 수 없다. HF 캐시의 snapshots/<커밋> 폴더를 주거나 --revision 을 준다")


def model_name_of(model_path: pathlib.Path, name: str | None) -> str:
    if name:
        return name
    m = re.search(r"models--([^/]+?)--([^/]+)", str(model_path.resolve()))
    return f"{m[1]}/{m[2]}" if m else model_path.name


class LocalEncoder(Encoder):
    """로컬 폴더의 KURE-v1(XLM-R, CLS 풀링) 또는 Qwen3-Embedding(마지막 토큰 풀링, 질의 지시문)."""

    takes_batch = True

    def __init__(self, model_path, *, revision=None, name=None, backend="auto", device="auto", batch=16, max_tokens=512, dim=None):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.path = pathlib.Path(model_path)
        if not (self.path / "config.json").exists():
            raise FileNotFoundError(f"모델 폴더가 아니다(config.json 없음): {self.path}")
        self.revision = resolve_revision(self.path, revision)
        self.name = model_name_of(self.path, name)
        cfg = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        self.family = "qwen3" if "qwen3" in cfg.get("model_type", "").lower() else "bert-cls"
        self.pooling = "last" if self.family == "qwen3" else "cls"
        self.query_prompt = QWEN_QUERY_PROMPT if self.family == "qwen3" else ""
        self.batch, self.max_tokens, self._trunc = batch, max_tokens, dim  # dim: Qwen3 MRL 로 앞 몇 차원만 쓸 때
        import torch  # noqa: F401 — 둘 다 torch 가 필요하다
        self.device = device if device != "auto" else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.backend = backend
        if backend in ("auto", "st"):
            try:
                from sentence_transformers import SentenceTransformer
                self.st = SentenceTransformer(str(self.path), device=self.device, local_files_only=True)
                self.st.max_seq_length = max_tokens
                self.backend = "st"
            except ImportError:
                if backend == "st":
                    raise
        if self.backend != "st":
            from transformers import AutoModel, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(str(self.path), local_files_only=True, padding_side="left" if self.pooling == "last" else "right")
            self.model = AutoModel.from_pretrained(str(self.path), local_files_only=True, torch_dtype=torch.float16 if self.device != "cpu" else torch.float32).to(self.device).eval()
            self.backend = "hf"
        self.dim = int(self.encode(["차원 확인"], "passage").shape[1])

    def encode(self, texts, kind="passage", batch=None):
        import numpy as np
        batch = batch or self.batch
        texts = [(self.query_prompt + t) if kind == "query" else t for t in texts]
        if self.backend == "st":
            v = self.st.encode(texts, batch_size=batch, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False)
        else:
            import torch
            out = []
            with torch.inference_mode():
                for i in range(0, len(texts), batch):
                    x = self.tok(texts[i:i + batch], padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt").to(self.device)
                    h = self.model(**x).last_hidden_state
                    out.append((h[:, -1] if self.pooling == "last" else h[:, 0]).float().cpu().numpy())
            v = np.concatenate(out) if out else np.zeros((0, 1), np.float32)
        v = np.asarray(v, dtype=np.float32)
        return l2_normalize(v[:, :self._trunc] if self._trunc else v)

# ---------- 벡터 저장소 ----------


def model_key(spec: dict) -> str:
    """vectors/ 아래 폴더 이름. 모델·커밋·pooling·머리말·최대 글자가 하나라도 다르면 다른 폴더다."""
    tail = hashlib.sha256("|".join(str(spec[k]) for k in bi.EMBED_FIELDS).encode()).hexdigest()[:8]
    return f"{slug(spec['model'])}-{spec['revision'][:8]}-{tail}"


def spec_of(encoder: Encoder) -> dict:
    return {"model": encoder.name, "revision": encoder.revision, "pooling": getattr(encoder, "pooling", None), "prompt": getattr(encoder, "query_prompt", ""), "max_chars": MAX_PASSAGE_CHARS}


def to_int8(v):
    """벡터마다 가장 큰 성분을 127 로 맞춘 int8. 채점할 때 노름으로 나누므로 배율은 저장하지 않는다."""
    import numpy as np
    v = np.asarray(v, dtype=np.float32)
    return np.rint(v / np.maximum(np.abs(v).max(1, keepdims=True), 1e-12) * 127).astype(np.int8)


def to_bits(v):
    import numpy as np
    return np.packbits(np.asarray(v) > 0, axis=1)


def index_spec(db) -> dict:
    r = db.execute("SELECT value FROM meta WHERE key='embed_spec'").fetchone()
    if r is None:
        raise IndexMismatch("색인에 embed_spec 이 없다")
    return json.loads(r[0])


def passages(db):
    """(embed_key, 부호화할 글). 판결 본문은 한 번만 읽는다."""
    last, body = None, ""
    limit = index_spec(db)["max_chars"]
    for key, pid, head, a, b in db.execute("SELECT embed_key, prec_id, header, start, stop FROM chunks ORDER BY id"):
        if pid != last:
            last, body = pid, db.execute("SELECT body FROM precedents WHERE id=?", (pid,)).fetchone()[0]
        yield key, bi.passage(head, body[a:b], limit)


KEYS_DDL = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS shards(shard INTEGER PRIMARY KEY, n INTEGER NOT NULL, fp16 TEXT NOT NULL, int8 TEXT NOT NULL, bin TEXT NOT NULL) STRICT;
CREATE TABLE IF NOT EXISTS keys(embed_key TEXT PRIMARY KEY, shard INTEGER NOT NULL REFERENCES shards, row INTEGER NOT NULL) STRICT, WITHOUT ROWID;
"""


class VectorStore:
    """vectors/<model_key>/: shard-NNN.{fp16,int8,bin}.npy + keys.db(embed_key → 샤드·줄). 샤드는 다 쓴 뒤 keys.db 에 한 번에 올린다."""

    KINDS = ("fp16", "int8", "bin")

    def __init__(self, root, spec: dict, *, dim: int | None = None, max_tokens: int | None = None, create: bool = False):
        self._mappings = contextlib.ExitStack()
        self.dir, self.spec = pathlib.Path(root) / model_key(spec), spec
        path = self.dir / "keys.db"
        if not path.exists():
            if not create:
                raise IndexMismatch(f"벡터 저장소가 없다: {self.dir.name}. 먼저 oyer_harness.vectors 를 돌린다")
            self.dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path) if create else ro(path)
        try:
            self.dim = self._open(create, dim, max_tokens)
        except BaseException:
            self.db.close()
            raise

    def _open(self, create: bool, dim: int | None, max_tokens: int | None) -> int | None:
        """keys.db 의 기록을 지금 부호기와 맞춘다. 차원을 돌려준다."""
        spec = self.spec
        if create:
            self.db.executescript(KEYS_DDL)
        want = {"format": STORE_FORMAT, "spec": bi.canon_json({k: spec[k] for k in bi.EMBED_FIELDS})}
        if dim is not None:
            want["dim"] = str(dim)
        if max_tokens is not None:
            want["max_tokens"] = str(max_tokens)
        have = dict(self.db.execute("SELECT key, value FROM meta"))
        if not have and create:
            self.db.executemany("INSERT INTO meta VALUES(?,?)", sorted(want.items()))
            self.db.commit()
            have = want
        for k, v in want.items():
            if have.get(k) != v:
                raise IndexMismatch(f"벡터 저장소의 {k} 가 다르다: {have.get(k)} / 지금 {v}")
        return int(have["dim"]) if "dim" in have else None

    def path(self, shard: int, kind: str) -> pathlib.Path:
        return self.dir / f"shard-{shard:03d}.{kind}.npy"

    def verify(self, kinds=KINDS, *, skip_absent: bool = False) -> None:
        """샤드 파일의 해시가 기록과 같은가. skip_absent 면 처음부터 없다고 적힌 것(내려받은 꾸러미의 fp16)은 넘어간다."""
        for shard, _, *sums in self.db.execute("SELECT shard, n, fp16, int8, bin FROM shards ORDER BY shard"):
            for kind, want in zip(self.KINDS, sums):
                p = self.path(shard, kind)
                if kind in kinds and not (skip_absent and not want) and (not p.is_file() or sha256_file(p) != want):
                    raise IndexMismatch(f"벡터 샤드가 기록과 다르다: {p.name}")

    def add(self, keys: list[str], vecs) -> int:
        """샤드 하나를 쓴다. 세 파일을 다 바꿔치기한 뒤에야 keys.db 에 보이므로, 중간에 끊긴 샤드는 없는 것과 같다."""
        import numpy as np
        vecs = np.asarray(vecs, dtype=np.float16)
        if vecs.shape != (len(keys), self.dim) or not np.isfinite(vecs).all():
            raise RuntimeError(f"행렬 모양이나 값이 이상하다: {vecs.shape}")
        shard = (self.db.execute("SELECT max(shard) FROM shards").fetchone()[0] or 0) + 1
        sums = []
        for kind, m in (("fp16", vecs), ("int8", to_int8(vecs)), ("bin", to_bits(vecs))):
            p = self.path(shard, kind)
            tmp = p.with_name(p.name + ".building.npy")
            np.save(tmp, m)
            sums.append(sha256_file(tmp))
            os.replace(tmp, p)
        with self.db:
            self.db.execute("INSERT INTO shards VALUES(?,?,?,?,?)", (shard, len(keys), *sums))
            self.db.executemany("INSERT INTO keys VALUES(?,?,?)", ((k, shard, i) for i, k in enumerate(keys)))
        return shard

    def close(self):
        # SearchEngineV2.close delegates here. Cached engines can outlive the
        # directory, so never rely on collection of NumPy views to unmap files.
        try:
            self._mappings.close()
        finally:
            self.db.close()


def build_vectors(index_db, vector_dir, encoder: Encoder, *, shard_rows: int = SHARD_ROWS, block: int = 512, max_seconds: float | None = None,
                  log=lambda s: print(s, file=sys.stderr, flush=True)) -> dict:
    """색인의 embed_key 가운데 저장소에 없는 것만 채운다. 시간이 다 되거나 끊기면 거기까지 저장하고, 다시 부르면 이어서 한다."""
    import numpy as np
    t0 = time.perf_counter()
    spec, store = spec_of(encoder), None
    db = ro(index_db)
    try:
        if index_spec(db) != {k: spec[k] for k in bi.EMBED_FIELDS}:
            raise IndexMismatch(f"색인의 embed_key 를 만든 모델·글 규칙이 지금 부호기({spec['model']}@{str(spec['revision'])[:8]})와 다르다")
        store = VectorStore(vector_dir, spec, dim=encoder.dim, max_tokens=getattr(encoder, "max_tokens", None) or 0, create=True)
        store.verify(skip_absent=True)
        want = {r[0] for r in db.execute("SELECT DISTINCT embed_key FROM chunks")}
        have = {r[0] for r in store.db.execute("SELECT embed_key FROM keys")}
        todo = want - have
        out = {"model": spec["model"], "revision": spec["revision"], "wanted": len(want), "already": len(want) - len(todo), "encoded": 0}
        keys, vecs, stopped = [], [], None

        def save():
            nonlocal keys, vecs
            if keys:
                store.add(keys, np.concatenate(vecs))
                keys, vecs = [], []

        def run(buf):
            v = l2_normalize(encode_by_length(encoder, [t for _, t in buf], batch=getattr(encoder, "batch", 16)))
            keys.extend(k for k, _ in buf)
            vecs.append(v.astype(np.float16))
            out["encoded"] += len(buf)
            if len(keys) >= shard_rows:
                save()
            el = time.perf_counter() - t1
            log(f"[벡터] {out['encoded']:,}/{total:,} · {out['encoded'] / el:.1f}/초 · 남은 {(total - out['encoded']) / max(out['encoded'] / el, 1e-9) / 60:.0f}분")

        if todo:
            t1, total, buf = time.perf_counter(), len(todo), []
            try:
                for k, text in passages(db):
                    if k in todo:
                        todo.discard(k)
                        buf.append((k, text))
                        if len(buf) >= block:
                            run(buf)
                            buf = []
                            if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
                                stopped = "시간 상한"
                                break
                if buf:
                    run(buf)
                    buf = []
            except KeyboardInterrupt:
                stopped = "중단"
            finally:
                save()
        have = {r[0] for r in store.db.execute("SELECT embed_key FROM keys")}
        out |= {"missing": len(want - have), "complete": want <= have, "stopped": stopped, "shards": store.db.execute("SELECT count(*) FROM shards").fetchone()[0], "stored": len(have), "dir": store.dir.name,
                "bytes": sum(p.stat().st_size for p in store.dir.iterdir()), "seconds": round(time.perf_counter() - t0, 1)}
        return out
    finally:
        if store:
            store.close()
        db.close()


class Dense:
    """색인의 청크 순서대로 늘어놓은 이진 행렬과, 샤드에 있는 int8·fp16 줄의 자리."""

    def __init__(self, index_db, store: VectorStore, *, verify: bool = True, mode: str = "two_stage"):
        import numpy as np
        if verify:
            store.verify(("bin", "int8", "fp16") if mode == "fp16" else ("bin", "int8"))
        with contextlib.closing(ro(index_db)) as db:
            keys = [r[0] for r in db.execute("SELECT embed_key FROM chunks ORDER BY id")]
        at = {k: (s, r) for k, s, r in store.db.execute("SELECT embed_key, shard, row FROM keys")}
        lost = sum(k not in at for k in keys)
        if lost:
            raise IndexMismatch(f"벡터가 없는 청크가 {lost:,}개 있다. oyer_harness.vectors 를 끝까지 돌린다")
        self.shard = np.array([at[k][0] for k in keys], dtype=np.int32)
        self.row = np.array([at[k][1] for k in keys], dtype=np.int64)
        self.n, self.store, self.dim = len(keys), store, store.dim
        self._last = None
        shards = [r[0] for r in store.db.execute("SELECT shard FROM shards ORDER BY shard")]
        self._map = {}
        with contextlib.ExitStack() as pending:
            for s in shards:
                for kind in ("int8", "fp16"):
                    path = store.path(s, kind)
                    if kind == "fp16" and mode != "fp16" and not path.is_file():
                        continue
                    array = np.load(path, mmap_mode="r")
                    pending.callback(array._mmap.close)
                    self._map[s, kind] = array
            bits = np.zeros((self.n, (self.dim + 7) // 8), dtype=np.uint8)
            for s in shards:
                m = np.nonzero(self.shard == s)[0]
                if len(m):
                    bits[m] = np.load(store.path(s, "bin"))[self.row[m]]
            pad = -bits.shape[1] % 8
            self.bits = np.pad(bits, ((0, 0), (0, pad))).view(np.uint64) if pad else bits.view(np.uint64)
            store._mappings.enter_context(pending.pop_all())

    def _gather(self, idx, kind: str):
        import numpy as np
        out = np.empty((len(idx), self.dim), dtype=np.float32)
        for s in np.unique(self.shard[idx]):
            m = np.nonzero(self.shard[idx] == s)[0]
            out[m] = self._map[int(s), kind][self.row[idx[m]]]
        return out

    def rescore(self, q, idx):
        """int8 줄의 코사인."""
        import numpy as np
        m = self._gather(idx, "int8")
        return (m @ q) / np.maximum(np.linalg.norm(m, axis=1), 1e-12)

    def hamming(self, q):
        import numpy as np
        b = to_bits(q.reshape(1, -1))[0]
        b = np.pad(b, (0, self.bits.shape[1] * 8 - len(b))).view(np.uint64)
        return np.bitwise_count(self.bits ^ b).sum(1, dtype=np.int32)

    @staticmethod
    def _first(score, k: int):
        """score 가 작은 것부터 k 개의 자리. 같으면 앞 번호."""
        import numpy as np
        k = min(k, len(score))
        edge = np.partition(score, k - 1)[k - 1]
        idx = np.nonzero(score <= edge)[0]
        return idx[np.argsort(score[idx], kind="stable")][:k]

    def top(self, q, k: int = DENSE_K, *, weight=None, ok=None, binary_k: int = BINARY_K, mode: str = "two_stage"):
        """[(청크 자리(0부터), 코사인 × 의견 무게)] 높은 순. ok 가 False 인 줄은 처음부터 후보가 아니다."""
        import numpy as np
        q = l2_normalize(q).reshape(-1)
        if not self.n:
            return []
        if mode == "fp16":
            return self.top_fp16([q], k, weight=weight, ok=ok)[0]
        if self._last is None or not np.array_equal(self._last[0], q):  # 선반을 갈라 두 번 물을 때 한 번만 센다
            self._last = (q, self.hamming(q))
        far = self._last[1]
        if ok is not None:
            far = np.where(ok, far, np.iinfo(np.int32).max)
        idx = self._first(far, max(binary_k, k))
        if ok is not None:
            idx = idx[ok[idx]]
        return self._sorted(idx, 1.0 - far[idx] * (2.0 / self.dim) if mode == "binary" else self.rescore(q, idx), weight, k)

    @staticmethod
    def _sorted(idx, sim, weight, k):
        import numpy as np
        if weight is not None:
            sim = sim * weight[idx]
        order = np.lexsort((idx, -sim))[:k]
        return [(int(idx[i]), float(sim[i])) for i in order]

    def top_fp16(self, qs, k: int = DENSE_K, *, weight=None, ok=None, block: int = 16384):
        """질의 여럿을 fp16 전수로 한 번에. 행렬을 통째로 올리지 않고 토막마다 곱한다."""
        import numpy as np
        q = l2_normalize(np.stack([np.asarray(x).reshape(-1) for x in qs]))
        sims = np.empty((len(q), self.n), dtype=np.float32)
        for i in range(0, self.n, block):
            idx = np.arange(i, min(self.n, i + block))
            sims[:, idx] = q @ l2_normalize(self._gather(idx, "fp16")).T
        out = []
        for s in sims:
            s = s if weight is None else s * weight
            s = s if ok is None else np.where(ok, s, -np.inf)
            idx = self._first(-s, k)
            idx = idx[np.isfinite(s[idx])]
            out.append(self._sorted(idx, s[idx], None, k))
        return out


def local_revision(model: pathlib.Path) -> str | None:
    """폴더가 스스로 말하는 커밋: hf download --local-dir 가 남긴 기록, 또는 HF 캐시의 snapshots/<커밋>. 색인이 말하는 커밋인지 여기서 확인한다."""
    p = model / ".cache" / "huggingface" / "download" / "model.safetensors.metadata"
    if p.is_file():
        return p.read_text(encoding="utf-8").split("\n", 1)[0].strip()
    real = model.resolve()
    return real.name if real.parent.name == "snapshots" and _SHA40.fullmatch(real.name) else None


def cache_folder(model: pathlib.Path) -> str | None:
    """HF 캐시의 모델 폴더 이름(models--<기관>--<이름>). 캐시가 아니면 None."""
    return next((x for x in reversed(model.resolve().parts) if x.startswith("models--")), None)


def check_model(spec: dict, model) -> None:
    """로컬 모델 폴더가 색인이 말하는 모델·커밋인가. 모델을 불러오지 않는다."""
    model = pathlib.Path(model)
    folder = cache_folder(model)
    if folder and folder != "models--" + spec["model"].replace("/", "--"):
        raise IndexMismatch(f"모델 폴더 {folder} 가 색인의 모델 {spec['model']} 과 다르다")
    got = local_revision(model)
    if got and got != spec["revision"]:
        raise IndexMismatch(f"모델 폴더의 커밋 {got[:12]} 이 색인의 {spec['revision'][:12]} 와 다르다")


def load_encoder(index_db, model: pathlib.Path, *, backend="hf", device="auto", batch=16, max_tokens=512) -> Encoder:
    """로컬 모델 폴더. 이름과 커밋은 색인의 embed_spec 을 따른다."""
    model = pathlib.Path(model)
    with contextlib.closing(ro(index_db)) as db:
        spec = index_spec(db)
    check_model(spec, model)
    return LocalEncoder(model, revision=spec["revision"], name=spec["model"], backend=backend, device=device, batch=batch, max_tokens=max_tokens)


# ---------- 공개용 벡터 꾸러미 ----------

PACK_FORMAT = "oyer-vector-pack-1"
PACK_KINDS = ("int8", "bin")
PACK_NOTICE = ("Embedding vectors only: int8 and 1-bit codes keyed by SHA-256. No source text, headers, titles or case numbers are included. "
               "Embeddings can leak information about the text they were computed from; do not treat them as anonymized.")
PACK_FILE_RE = re.compile(r"shard-\d{3,6}\.(?:int8|bin)\.npy|keys\.db")
HANGUL_RE = re.compile("[\u1100-\u11ff\u3130-\u318f\ua960-\ua97f\uac00-\ud7ff]")
# UTF-8 한글 음절이 여섯 자 잇따른 자리. 벡터의 숫자도 우연히 한두 자처럼 읽히므로(바이트 천 개에 하나꼴) 행렬에서는 이어진 글만 본다
HANGUL_RUN_RE = re.compile(rb"(?:[\xea-\xed][\x80-\xbf]{2}){6}")


class PackError(ValueError):
    """꾸러미의 꼴이나 해시가 맞지 않거나, 벡터 말고 다른 것이 들었다."""


def only_store(root, name: str | None = None) -> pathlib.Path:
    """vectors/ 아래의 저장소 폴더 하나. 여럿이면 이름을 골라야 한다."""
    root = pathlib.Path(root)
    found = sorted(p.parent for p in root.glob("*/keys.db") if not p.parent.name.startswith("."))
    if name:
        found = [p for p in found if p.name == name]
    if len(found) != 1:
        raise PackError(f"벡터 저장소가 {'없다' if not found else '여럿이다. --store 로 고른다: ' + ', '.join(p.name for p in found)}")
    return found[0]


def coverage(index_db, root) -> dict | None:
    """색인의 embed_key 가운데 저장소에 벡터가 있는 몫. 저장소가 없으면 None."""
    with contextlib.closing(ro(index_db)) as db:
        path = pathlib.Path(root) / model_key(index_spec(db)) / "keys.db"
        if not path.is_file():
            return None
        want = {r[0] for r in db.execute("SELECT DISTINCT embed_key FROM chunks")}
    with contextlib.closing(ro(path)) as db:
        have = {r[0] for r in db.execute("SELECT embed_key FROM keys")}
    return {"store": path.parent.name, "wanted": len(want), "covered": len(want & have), "share": len(want & have) / len(want) if want else 1.0}


def _npy_shape(path: pathlib.Path, kind: str) -> tuple[int, int]:
    """행렬 파일이 머리말과 숫자뿐인가. 뒤에 붙은 바이트나 머리말에 숨은 글이 있으면 거절한다."""
    import io

    import numpy as np
    m = np.load(path, mmap_mode="r", allow_pickle=False)
    if m.ndim != 2 or m.dtype != {"int8": np.int8, "bin": np.uint8}[kind] or not m.flags.c_contiguous:
        raise PackError(f"벡터 행렬이 아니다: {path.name}")
    head = io.BytesIO()
    np.lib.format.write_array_header_1_0(head, np.lib.format.header_data_from_array_1_0(m))
    with open(path, "rb") as f:
        if f.read(len(head.getvalue())) != head.getvalue() or path.stat().st_size != len(head.getvalue()) + m.nbytes:
            raise PackError(f"행렬 말고 다른 바이트가 들었다: {path.name}")
    if HANGUL_RUN_RE.search(memoryview(m).cast("B")):
        raise PackError(f"행렬에 한글로 읽히는 글이 이어져 있다: {path.name}")
    return m.shape


def check_pack(folder) -> dict:
    """꾸러미 전체를 훑는다: 적힌 파일만 있고, 해시가 맞고, 메타는 한글 없는 ASCII 이고, 나머지는 열쇠와 숫자뿐이다. manifest 를 돌려준다."""
    folder = pathlib.Path(folder)
    try:
        text = (folder / "manifest.json").read_bytes().decode("ascii")
        man = json.loads(text)
        files, shards, spec = man["files"], man["shards"], man["spec"]
        if man["format"] != PACK_FORMAT or set(spec) != set(bi.EMBED_FIELDS) or HANGUL_RE.search(json.dumps(man, ensure_ascii=False)):
            raise PackError("manifest.json 의 꼴이 다르다")
        names = {"manifest.json", *files}
        if not all(PACK_FILE_RE.fullmatch(n) for n in files) or {p.name for p in folder.iterdir()} != names:
            raise PackError("manifest.json 에 적힌 파일과 폴더에 든 파일이 다르다")
        for name, want in files.items():
            if sha256_file(folder / name) != want["sha256"]:
                raise PackError(f"꾸러미의 SHA-256 이 다르다: {name}")
        dim = man["dim"]
        for x in shards:
            for kind, width in (("int8", dim), ("bin", (dim + 7) // 8)):
                if _npy_shape(folder / f"shard-{x['shard']:03d}.{kind}.npy", kind) != (x["rows"], width):
                    raise PackError(f"행렬의 크기가 다르다: 샤드 {x['shard']} {kind}")
        if len(files) != 1 + 2 * len(shards):
            raise PackError("샤드와 파일의 수가 다르다")
        if HANGUL_RE.search((folder / "keys.db").read_bytes().decode("utf-8", "ignore")):
            raise PackError("keys.db 에 한글이 있다")
        with contextlib.closing(ro(folder / "keys.db")) as db:
            meta = dict(db.execute("SELECT key, value FROM meta"))
            if {r[0] for r in db.execute("SELECT name FROM sqlite_master")} - {"meta", "shards", "keys"} or set(meta) != {"format", "spec", "dim", "max_tokens"}:
                raise PackError("keys.db 에 다른 표나 칸이 있다")
            if meta["format"] != STORE_FORMAT or json.loads(meta["spec"]) != spec or meta["dim"] != str(dim) or meta["max_tokens"] != str(man["max_tokens"]):
                raise PackError("keys.db 와 manifest.json 이 다르다")
            if db.execute("SELECT shard, n, fp16, int8, bin FROM shards ORDER BY shard").fetchall() != [
                    (x["shard"], x["rows"], "", *(files[f"shard-{x['shard']:03d}.{k}.npy"]["sha256"] for k in PACK_KINDS)) for x in shards]:
                raise PackError("keys.db 의 샤드 기록이 다르다")
            seen = collections.defaultdict(set)
            for key, shard, row in db.execute("SELECT embed_key, shard, row FROM keys"):
                if not re.fullmatch(r"[0-9a-f]{64}", key):
                    raise PackError("embed_key 가 SHA-256 꼴이 아니다")
                seen[shard].add(row)
            if {s: r for s, r in seen.items()} != {x["shard"]: set(range(x["rows"])) for x in shards} or man["rows"] != sum(x["rows"] for x in shards):
                raise PackError("열쇠와 행렬의 줄이 맞지 않는다")
    except (OSError, UnicodeDecodeError, KeyError, TypeError, AttributeError, ValueError, sqlite3.DatabaseError) as e:
        raise e if isinstance(e, PackError) else PackError(f"꾸러미를 읽을 수 없다({type(e).__name__})") from None
    return man


def export_pack(store_dir, out) -> dict:
    """저장소 하나를 공개용 꾸러미 out/<저장소 이름>/ 으로 내보낸다. int8·bin 과 열쇠만 옮기고 fp16·글·경로는 넣지 않는다. 다 검사한 뒤에야 제 이름이 붙는다."""
    import numpy as np
    store_dir, out = pathlib.Path(store_dir), pathlib.Path(out)
    with contextlib.closing(ro(store_dir / "keys.db")) as db:
        meta = dict(db.execute("SELECT key, value FROM meta"))
    if meta.get("format") != STORE_FORMAT:
        raise PackError("벡터 저장소가 아니다")
    spec = json.loads(meta["spec"])
    if model_key(spec) != store_dir.name:
        raise PackError("저장소의 폴더 이름이 그 안의 모델 기록과 다르다")
    final, tmp = out / store_dir.name, out / f".{store_dir.name}.building"
    if final.exists():
        raise PackError(f"이미 있다: {final.name}. 다른 --out 을 준다")
    if tmp.exists():
        raise PackError(f"앞서 하다 만 폴더가 있다: {tmp.name}. 확인하고 치운 뒤 다시 한다")
    store = VectorStore(store_dir.parent, spec)  # 폴더를 만들기 전에 연다. 열지 못하면 아무것도 남지 않는다
    try:
        store.verify(PACK_KINDS)
        out.mkdir(parents=True, exist_ok=True)
        tmp.mkdir()
    except BaseException:
        store.close()
        raise
    try:
        files, shards = {}, []
        for shard, n in store.db.execute("SELECT shard, n FROM shards ORDER BY shard").fetchall():
            for kind in PACK_KINDS:
                p = tmp / store.path(shard, kind).name
                np.save(p, np.load(store.path(shard, kind), allow_pickle=False))  # 파일을 베끼지 않고 숫자만 다시 쓴다
                files[p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            shards.append({"shard": shard, "rows": n})
        if not shards:
            raise PackError("저장소가 비어 있다")
        with contextlib.closing(sqlite3.connect(tmp / "keys.db")) as db:
            db.executescript(KEYS_DDL)
            with db:
                db.executemany("INSERT INTO meta VALUES(?,?)", [(k, meta[k]) for k in ("dim", "format", "max_tokens", "spec")])
                db.executemany("INSERT INTO shards VALUES(?,?,'',?,?)", [(x["shard"], x["rows"], *(files[f"shard-{x['shard']:03d}.{k}.npy"]["sha256"] for k in PACK_KINDS)) for x in shards])
                db.executemany("INSERT INTO keys VALUES(?,?,?)", store.db.execute("SELECT embed_key, shard, row FROM keys ORDER BY embed_key"))
            db.execute("VACUUM")
        files["keys.db"] = {"sha256": sha256_file(tmp / "keys.db"), "bytes": (tmp / "keys.db").stat().st_size}
        man = {"format": PACK_FORMAT, "store": store_dir.name, "spec": spec, "dim": store.dim, "max_tokens": int(meta["max_tokens"]), "kinds": list(PACK_KINDS),
               "rows": sum(x["rows"] for x in shards), "shards": shards, "files": files, "notice": PACK_NOTICE}
        (tmp / "manifest.json").write_text(json.dumps(man, ensure_ascii=True, indent=1) + "\n", encoding="ascii")
        check_pack(tmp)
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)  # 이 호출이 방금 만든 폴더다
        raise
    finally:
        store.close()
    return {**man, "dir": final.name, "bytes": sum(p.stat().st_size for p in final.iterdir()), "manifest_sha256": sha256_file(final / "manifest.json")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oyer_harness.vectors", description=__doc__.split("\n")[0])
    ap.add_argument("--index", type=pathlib.Path, required=True)
    ap.add_argument("--vectors", type=pathlib.Path, required=True)
    ap.add_argument("--model", type=pathlib.Path, required=True, help="로컬 모델 폴더. 이름과 커밋은 색인의 embed_spec 을 따른다")
    ap.add_argument("--backend", default="hf", choices=("auto", "st", "hf"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-seconds", type=float, help="이 시간이 지나면 거기까지 저장하고 멈춘다. 다시 부르면 이어서 한다")
    a = ap.parse_args(argv)
    try:
        enc = load_encoder(a.index, a.model, backend=a.backend, device=a.device, batch=a.batch, max_tokens=a.max_tokens)
        r = build_vectors(a.index, a.vectors, enc, max_seconds=a.max_seconds)
    except (IndexMismatch, ValueError, FileNotFoundError, sqlite3.DatabaseError) as x:
        print(x, file=sys.stderr)
        return 2
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0 if r["complete"] else 3


if __name__ == "__main__":
    sys.exit(main())
