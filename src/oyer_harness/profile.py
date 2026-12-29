"""회차(시점 상한과 법령 기준일)와 모델 프로필을 읽는다. 모르는 칸·빠진 칸·범위 밖의 값은 모두 오류다.

회차가 바뀌면 exams.json 의 한 줄과 새 색인 파일만 바꾼다. 코드는 고치지 않는다.
"""

import json
import pathlib
from dataclasses import dataclass

from .common import sha256_file
from .corpus import is_day
from .llm import check_extra_body

HERE = pathlib.Path(__file__).resolve().parent / "profiles"
SCHEMA = 1
PHASES = ("tool", "final", "correction")
EVIDENCE_GATES = ("ask", "record", "zero_tool")
LENGTH_STOPS = ("ask_json_only_once", "none")


class ProfileError(ValueError):
    """회차나 프로필을 읽을 수 없다."""


@dataclass(frozen=True)
class Exam:
    name: str
    cutoff: str     # 이 날 앞에 선고된 판결만 쓴다
    law_as_of: str  # 이 날 시행 중인 조문만 쓴다
    sha256: str


@dataclass(frozen=True)
class Phase:
    max_tokens: int
    extra_body: dict


@dataclass(frozen=True)
class Profile:
    name: str
    model: str
    temperature: float
    seed: int | None
    max_turns: int
    max_tool_calls_per_turn: int
    correction_tool_calls: int
    evidence_gate: str
    phases: dict[str, Phase]
    on_length_stop: str
    sha256: str
    policy: str = "classic"
    reasoning_budget_tokens: int | None = None
    schema: int = 1


def _read(path: pathlib.Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise ProfileError(f"프로필 파일을 읽을 수 없다: {path.name}") from None
    except ValueError as e:
        raise ProfileError(f"{path.name}: JSON 이 아니다({e})") from None
    if not isinstance(d, dict):
        raise ProfileError(f"{path.name}: JSON 객체가 아니다")
    return d


def _keys(d, want: set[str], where: str) -> dict:
    if not isinstance(d, dict):
        raise ProfileError(f"{where}: JSON 객체가 아니다")
    missing, extra = sorted(want - set(d)), sorted(set(d) - want)
    if missing or extra:
        raise ProfileError(f"{where}: 빠진 칸 {missing}, 모르는 칸 {extra}")
    return d


def _int(v, low: int, high: int, where: str) -> int:
    if type(v) is not int or not low <= v <= high:
        raise ProfileError(f"{where}: {low}–{high} 의 정수여야 한다")
    return v


def _schema(d: dict, where: str) -> None:
    if type(d["schema"]) is not int or d["schema"] != SCHEMA:
        raise ProfileError(f"{where}: schema 는 {SCHEMA} 이어야 한다")


def load_exam(name: str, path=None) -> Exam:
    path = pathlib.Path(path or HERE / "exams.json")
    d = _keys(_read(path), {"schema", "exams"}, path.name)
    _schema(d, path.name)
    if not isinstance(d["exams"], dict) or name not in d["exams"]:
        raise ProfileError(f"모르는 회차: {name} (있는 것: {', '.join(sorted(d['exams'])) if isinstance(d['exams'], dict) else '없음'})")
    e = _keys(d["exams"][name], {"cutoff", "law_as_of"}, f"{path.name}:{name}")
    if not is_day(e["cutoff"]) or not is_day(e["law_as_of"]):
        raise ProfileError(f"{path.name}:{name}: cutoff 와 law_as_of 는 YYYY-MM-DD 여야 한다")
    return Exam(name, e["cutoff"], e["law_as_of"], sha256_file(path))


def load_profile(name: str) -> Profile:
    """이름(deepseek)이면 함께 배포한 파일, 빗금이나 .json 이 있으면 그 경로."""
    path = pathlib.Path(name) if name.endswith(".json") or "/" in name else HERE / f"{name}.json"
    d = _read(path)
    where = path.name
    if "exams" in d:
        raise ProfileError(f"{where}: 모델 프로필이 아니다")
    fields = set(Profile.__dataclass_fields__) - {"name", "sha256"}
    if type(d.get("schema")) is int and d["schema"] == 2:
        _keys(d, fields, where)
        if d["policy"] not in ("classic", "guided"):
            raise ProfileError(f"{where}: policy 는 classic 또는 guided 여야 한다")
        budget = d["reasoning_budget_tokens"]
        if budget is not None and (type(budget) is not int or budget < 0):
            raise ProfileError(f"{where}: reasoning_budget_tokens 는 null 또는 0 이상 정수여야 한다")
    else:
        _keys(d, fields - {"policy", "reasoning_budget_tokens"}, where)
        _schema(d, where)
    if not isinstance(d["model"], str) or not d["model"].strip():
        raise ProfileError(f"{where}: model 이 비어 있다")
    if type(d["temperature"]) not in (int, float) or not 0 <= d["temperature"] <= 2:
        raise ProfileError(f"{where}: temperature 는 0–2 여야 한다")
    if d["seed"] is not None:
        _int(d["seed"], 0, 2**31 - 1, f"{where}: seed")
    for key, allowed in (("evidence_gate", EVIDENCE_GATES), ("on_length_stop", LENGTH_STOPS)):
        if d[key] not in allowed:
            raise ProfileError(f"{where}: {key} 는 {', '.join(allowed)} 가운데 하나여야 한다")
    phases = {}
    for k, v in _keys(d["phases"], set(PHASES), f"{where}: phases").items():
        _keys(v, {"max_tokens", "extra_body"}, f"{where}: phases.{k}")
        try:
            phases[k] = Phase(_int(v["max_tokens"], 1, 1_000_000, f"{where}: phases.{k}.max_tokens"), check_extra_body(v["extra_body"]))
        except ProfileError:
            raise
        except ValueError as e:
            raise ProfileError(f"{where}: phases.{k}: {e}") from None
    return Profile(path.stem, d["model"], float(d["temperature"]), d["seed"], _int(d["max_turns"], 1, 12, f"{where}: max_turns"),
                   _int(d["max_tool_calls_per_turn"], 1, 12, f"{where}: max_tool_calls_per_turn"), _int(d["correction_tool_calls"], 0, 12, f"{where}: correction_tool_calls"),
                   d["evidence_gate"], phases, d["on_length_stop"], sha256_file(path),
                   d.get("policy", "classic"), d.get("reasoning_budget_tokens"), d["schema"])
