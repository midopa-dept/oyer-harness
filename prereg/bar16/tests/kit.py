"""시험이 함께 쓰는 것. 합성 색인은 v1.0.1 의 시험 자료(v03_kit)를 읽기만 해서 임시 폴더에 만든다."""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "tests")) if p not in sys.path]

import bar16_eval_patch  # noqa: E402,F401
import oyer_harness  # noqa: E402

sys.path.insert(0, str(pathlib.Path(oyer_harness.__file__).resolve().parents[2] / "tests"))

import v03_kit as kt  # noqa: E402,F401
from oyer_harness.llm import Reply  # noqa: E402


def final(n=3):
    return json.dumps({"final_choice": n, "brief_reason": "시험"}, ensure_ascii=False)


class Script:
    """정한 차례로 답하는 가짜 모델. (글, 끝난 까닭, 토큰) 이나 예외를 준다."""

    model = "script"

    def __init__(self, *steps):
        self.steps, self.seen, self.phases = list(steps), [], []

    def chat(self, messages, phase=None):
        self.seen.append([dict(m) for m in messages])
        self.phases.append(phase)
        s = self.steps.pop(0)
        if isinstance(s, Exception):
            raise s
        text, why, n = s if isinstance(s, tuple) else (s, "stop", 10)
        return Reply(text=text, raw_text=text, prompt_tokens=5, completion_tokens=n, finish_reason=why, usage={"prompt_tokens": 5, "completion_tokens": n} if n else {})


def answer(n=2, wrong=None):
    """검사에 걸리지 않는 최종 답(Q_SINGLE 은 옳지 않은 것을 묻는다). wrong 은 X 로 적을 선지다."""
    checks = {str(i): {"verdict": "X" if i == (wrong or n) else "O", "source_key": None, "quote": None} for i in range(1, 6)}
    return json.dumps({"final_choice": n, "option_checks": checks}, ensure_ascii=False)


def row(n, subject, choice, arm, **kw):
    """결과 한 줄. choice 는 모델이 JSON 으로 낸 번호이며, 다른 최종 답을 넣으려면 final_choice 를 따로 준다."""
    kind = {"tool_calls": [], "phase_tokens": {"tool": {"calls": 1, "completion_tokens": 20}}} if arm == "B" else {}
    if arm != "B":
        kind["budget"] = {"total": 65536, "granted": [49152], "used": [20], "within": True}
    if arm == "CTRL_C":
        kind["rag"] = {"sources": ["precedent:x"], "chars": 100}
    return {"q_num": n, "arm": arm, "attempt": 1, "exam": "제16회 변호사시험", "subject": subject, "model": "mock", "status": "ok", "final_choice": choice, "parse_fallback": False, "turns": 1,
            "prompt_tokens": 10, "completion_tokens": 20, "wall_s": 1.0, "finish_reasons": ["stop"], "responses": [final(choice) if choice else "모르겠다"], "usage_raw": [{"completion_tokens": 20}]} | kind | kw
