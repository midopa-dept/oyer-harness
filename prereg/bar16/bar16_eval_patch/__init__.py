"""제16회 사전 등록의 대조군(B·C) 실행기와 다섯 군 채점기. oyer-harness v1.0.1 의 코드를 고치지 않고 가져다 쓴다.

oyer_harness 를 찾는 차례: 설치된 것 → 환경변수 OYER_HARNESS_SRC → 옆 폴더 oyer-harness-v101-staging/src.
"""

import importlib.util
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
HARNESS_ENV = "OYER_HARNESS_SRC"


def boot() -> None:
    if importlib.util.find_spec("oyer_harness"):
        return
    src = pathlib.Path(os.environ.get(HARNESS_ENV) or ROOT.parent / "oyer-harness-v101-staging" / "src")
    if not (src / "oyer_harness" / "run_ab.py").is_file():
        raise ImportError(f"oyer_harness 를 찾을 수 없다. 설치하거나 {HARNESS_ENV} 에 src 폴더를 준다")
    sys.path.insert(0, str(src))


boot()
