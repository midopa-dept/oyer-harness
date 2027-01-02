"""법무부 문제 파일만 문항 JSONL 로 바꾼다. 배포한 parse_moj_hwp 는 정답 파일도 함께 읽으므로, 답안을 다 만들기 전에는 이것을 쓴다."""

from __future__ import annotations

import argparse
import json
import pathlib

from oyer_harness import parse_moj_hwp as moj
from oyer_harness.common import load_questions, sha256_file, write_text


def convert(raw: pathlib.Path, out: pathlib.Path, exam: str) -> dict:
    made = {}
    for s, conf in moj.SUBJECTS.items():
        source, target = raw / f"{exam}-{s}-mcq.hwp", out / f"{exam}_{s}_questions.jsonl"
        if target.exists():
            raise FileExistsError(f"이미 있다: {target.name}")
        text = moj.questions_jsonl(moj.build_questions(source, s, exam))
        write_text(target, text)
        made[s] = {"items": len(load_questions(target)), "expected": conf["count"], "source": source.name, "source_sha256": sha256_file(source), "file": target.name, "sha256": sha256_file(target)}
    return made


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bar16.py questions", description=__doc__, allow_abbrev=False)
    ap.add_argument("--exam", default="bar16")
    ap.add_argument("--raw-dir", type=pathlib.Path, required=True, help="<회차>-{civil,public,criminal}-mcq.hwp 가 든 폴더")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    try:
        made = convert(a.raw_dir, a.out_dir, a.exam)
    except (ValueError, OSError) as e:
        print(f"변환하지 않는다: {e}")
        return 2
    print(json.dumps(made, ensure_ascii=False, indent=1))
    return 0 if all(v["items"] == v["expected"] for v in made.values()) else 1
