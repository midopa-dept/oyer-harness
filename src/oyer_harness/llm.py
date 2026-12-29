"""OpenAI 호환 /chat/completions 클라이언트(표준 urllib)와 응답 JSON 읽기.

429·402 나 한도 문구를 받으면 다시 묻지 않고 RateLimitStop 을 낸다. 인증값은 머리에만 넣고 예외·기록에 남기지 않는다.
"""

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

LIMIT_RE = re.compile(r"rate.?limit|quota|usage limit|limit (?:reached|exceeded)|insufficient (?:balance|credit)|payment required|too many requests|STOP-LIMIT", re.I)
RETRY_WAIT = (2, 6)
MANAGED_FIELDS = frozenset({"model", "messages", "temperature", "max_tokens", "stream", "seed", "response_format"})  # 실행 기록에 남는 값이라 덮어쓰지 못한다


class LLMError(Exception):
    """이 문항만 실패로 적고 넘어갈 수 있는 오류."""


class LLMTransient(LLMError):
    """연결·시간 초과·5xx 처럼 나중에 다시 하면 될 수 있는 오류. 되풀이해도 안 되어 이번에는 포기한 것이다."""


class LLMFatal(LLMError):
    """설정이 틀려 모든 호출이 실패할 오류(인증·모델 이름·주소)."""


class RateLimitStop(Exception):
    """사용 한도. 바로 멈춘다."""


@dataclass
class Reply:
    text: str
    raw_text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    response_format: str = "json_object"
    reasoning_chars: int = 0  # 따로 온 추론 글의 길이. 관측용이며 답으로 쓰지 않는다
    native_calls: list = field(default_factory=list)


def check_extra_body(v) -> dict:
    """요청에 더할 설정. 객체가 아니거나 실행기가 관리하는 칸이 있으면 ValueError."""
    if not isinstance(v, dict):
        raise ValueError("extra_body 는 JSON 객체여야 한다")
    if clash := sorted(MANAGED_FIELDS & set(v)):
        raise ValueError(f"extra_body 로 바꿀 수 없는 칸: {', '.join(clash)}")
    return dict(v)


def well_formed(x):
    """짝이 없는 서로게이트는 UTF-8 로 적을 수 없으므로 '?' 로 바꾼다."""
    return json.loads(json.dumps(x, ensure_ascii=False).encode("utf-8", "replace"))


def content_text(content) -> str:
    """message.content 를 글로. 글 조각 목록은 잇고(추론 등 다른 조각은 뺀다), 읽을 글이 없는 다른 꼴은 LLMError."""
    if content is None or isinstance(content, str):
        return content or ""
    if isinstance(content, list):
        parts = [p if isinstance(p, str) else p.get("text") if isinstance(p, dict) and p.get("type") in ("text", "output_text") else None for p in content]
        texts = [p for p in parts if isinstance(p, str)]
        if texts or not content:
            return "".join(texts)
    raise LLMError(f"읽을 수 없는 content 형식: {type(content).__name__}")


def strip_think(s: str) -> str:
    """Discard hidden reasoning in one pass, including truncated opening tags."""
    visible, start, hidden = [], 0, False
    for tag in re.finditer(r"</?think>", s, re.I):
        if tag[0][1] == "/":
            if not hidden:
                visible.clear()  # unmatched close: preceding text was reasoning
            start, hidden = tag.end(), False
        elif not hidden:
            visible.append(s[start:tag.start()])
            hidden = True
    if not hidden:
        visible.append(s[start:])
    return "".join(visible).strip()


def json_objects(s: str) -> list[dict]:
    """Decode disjoint outer objects only. Never retry a malformed object's suffix."""
    dec, out = json.JSONDecoder(strict=False), []
    depth = start = 0
    quoted = escaped = False
    for i, char in enumerate(s):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"' and depth:
            quoted = True
        elif char == "{":
            if not depth:
                start = i
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth:
                continue
            try:
                obj = well_formed(dec.decode(s[start:i + 1]))
            except (json.JSONDecodeError, RecursionError):
                continue
            except ValueError as e:
                raise LLMError(f"응답 JSON 의 숫자를 읽지 못했다: {str(e)[:120]}") from None
            if isinstance(obj, dict):
                out.append(obj)
    return out


def tool_calls(text, objs):
    calls = []
    for obj in objs:
        items = obj.get("tool_calls")
        if not isinstance(items, list):
            items = [obj] if "arguments" in obj or "function" in obj or "args" in obj else []
        for item in items:
            if isinstance(item, dict):
                fn = item.get("function") if isinstance(item.get("function"), dict) else item
                if isinstance(fn.get("name"), str) and fn["name"].strip():
                    calls.append(item)
    if not calls:
        for name, body in re.findall(r"<function=([\w]+)>(.*?)</function>", text, re.S):
            args = {k: v.strip() for k, v in re.findall(r"<parameter=(\w+)>(.*?)</parameter>", body, re.S)}
            calls.append({"name": name, "arguments": args})
    return calls


def native_history(messages, enabled=True):
    """Map by original call ID. No reconstruction from formatted tool output."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            if enabled:
                out.append(m)
            else:
                out.append({"role": "assistant", "content": m["content"] + json.dumps({"tool_calls": m["tool_calls"]}, ensure_ascii=False)})
        elif m.get("role") == "tool" and not enabled:
            out.append({"role": "user", "content": m["content"]})
        elif enabled and m["role"] == "system":
            content = re.sub(r"출력은 언제나 JSON 객체 하나뿐이다\..*?\(나\) 최종 답:[^\n]*", "", m["content"], flags=re.S)
            out.append({**m, "content": content + "\n도구는 제공된 함수 호출로만 사용한다. 최종 답만 지정된 JSON 객체로 낸다."})
        else:
            out.append(m)
    return out


class ChatClient:
    def __init__(self, base_url: str, model: str, *, api_key: str = "", session_id: str = "", temperature: float = 0.0, seed: int | None = 0,
                 max_tokens: int = 16000, timeout: float = 600.0, extra_body: dict | None = None, opener=None, sleep=time.sleep,
                 phases: dict | None = None, logit_bias: dict | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self._key, self.session_id = model, api_key, session_id
        self.temperature, self.seed, self.max_tokens, self.timeout = temperature, seed, max_tokens, timeout
        self.extra_body = check_extra_body({} if extra_body is None else extra_body)
        self.logit_bias = logit_bias
        self.phases = phases or {}  # {단계: max_tokens·extra_body 를 가진 것}. 단계를 적지 않은 호출은 위의 값을 쓴다
        self._open = opener or (lambda req, t: urllib.request.urlopen(req, timeout=t))
        self._sleep = sleep
        self.formats = ["json_object", "text"]
        self.send_seed = seed is not None
        self.v05 = False
        self.native_enabled = True
        self.budget_key = "reasoning_budget_tokens"
        self.reasoning_budget_tokens = 1536

    def __repr__(self) -> str:
        return f"ChatClient(url={self.url!r}, model={self.model!r}, key={'***' if self._key else ''!r})"

    def _redact(self, s: str) -> str:
        return s.replace(self._key, "***") if self._key else s

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "oyer-harness"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        if self.session_id:
            headers["x-opencode-session"] = self.session_id
        req = urllib.request.Request(self.url, data=json.dumps(body, ensure_ascii=False).encode(), headers=headers, method="POST")
        with self._open(req, self.timeout) as r:
            return well_formed(json.loads(r.read().decode("utf-8")))

    def chat(self, messages: list[dict], phase: str | None = None) -> Reply:
        """phase 를 적으면 그 단계의 상한과 설정으로 보낸다. 모르는 단계는 KeyError(설정과 코드가 어긋난 것)."""
        at = self.phases[phase] if phase is not None else self
        extra = check_extra_body(at.extra_body)
        if self.logit_bias is not None:
            extra["logit_bias"] = self.logit_bias
        t0 = time.monotonic()
        waits = list(RETRY_WAIT)
        omit_next = False
        while True:
            fmt = "text" if omit_next else self.formats[0]
            omit_next = False
            body = {"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": at.max_tokens,
                    "stream": False, **extra}
            if self.v05:
                from .v05 import NATIVE
                for key in ("reasoning_budget_tokens", "reasoning_budget", "tools", "tool_choice"):
                    body.pop(key, None)
                if self.budget_key and self.reasoning_budget_tokens is not None:
                    body[self.budget_key] = min(self.reasoning_budget_tokens, max(0, at.max_tokens - 256))
                last = messages[-1]["content"] if messages else ""
                auto = (phase == "tool" and "길이 상한에 걸려" not in last) or (phase == "correction" and "한 번만 더" in last)
                history = any(m.get("tool_calls") for m in messages)
                native = self.native_enabled and (auto or history)
                body["messages"] = native_history(messages, native)
                if native:
                    body.update(tools=NATIVE, tool_choice="auto" if auto else "none")
                    if auto:
                        fmt = "text"
            if fmt != "text":
                body["response_format"] = {"type": fmt}
            if self.send_seed:
                body["seed"] = self.seed
            try:
                data = self._post(body)
                break
            except urllib.error.HTTPError as e:
                code = e.code
                try:
                    detail = self._redact(e.read(4000).decode("utf-8", "replace"))
                except (OSError, http.client.HTTPException):
                    detail = "(오류 본문을 읽지 못함)"
                e.close()
                if code in (402, 429) or LIMIT_RE.search(detail):
                    raise RateLimitStop(f"HTTP {code}: {detail[:200]}") from None
                if code in (401, 403, 404):
                    raise LLMFatal(f"HTTP {code}: {detail[:200]}") from None
                if code in (400, 422) and fmt == "json_object":
                    # Some compatible endpoints only support plain completions.
                    # Keep the same parser and avoid probing again on every turn.
                    self.formats = ["text"]
                    continue
                if self.v05 and "tools" in body and code in (400, 422) and re.search(r"tools?|function.call", detail, re.I):
                    self.native_enabled = False
                    continue
                if self.v05 and self.budget_key in body and code in (400, 422) and re.search(
                        r"reasoning[_ -]?budget|unknown (?:parameter|field)|extra inputs|unsupported (?:parameter|field)", detail, re.I):
                    self.budget_key = "reasoning_budget" if self.budget_key == "reasoning_budget_tokens" else None
                    continue
                problem = f"HTTP {code}: {detail[:200]}"
                if not 500 <= code < 600:
                    raise LLMError(problem) from None
                if fmt != "text" and re.search(r"structured_output|invalid JSON|duplicate JSON key|Expecting", detail, re.I):
                    omit_next = True
            except (OSError, ValueError, RecursionError, http.client.HTTPException) as e:  # 연결·시간 초과·끊긴 본문·깨진 응답
                problem = self._redact(f"{type(e).__name__}: {e}")[:200]
            if not waits:
                raise LLMTransient(problem)
            self._sleep(waits.pop(0))
        if not isinstance(data, dict) or (data.get("error") and not data.get("choices")):
            text = self._redact(json.dumps(data["error"] if isinstance(data, dict) else data, ensure_ascii=False))
            raise (RateLimitStop if LIMIT_RE.search(text) else LLMError)(text[:300])
        try:
            choice = data["choices"][0]
            message = choice["message"]
            content = message.get("content")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise LLMError("choices 가 없는 응답") from None
        raw = content_text(content)
        native = message.get("tool_calls") if self.v05 else None
        native = tool_calls("", [{"tool_calls": native}]) if isinstance(native, list) else []
        visible = strip_think(raw)
        if native:
            visible += "\n" + json.dumps({"tool_calls": native}, ensure_ascii=False)
        thought = message.get("reasoning_content")
        usage = data["usage"] if isinstance(data.get("usage"), dict) else {}
        count = lambda k: usage[k] if type(usage.get(k)) is int else 0  # noqa: E731
        return Reply(text=visible, raw_text=strip_think(raw) if native else raw, native_calls=native, prompt_tokens=count("prompt_tokens"), completion_tokens=count("completion_tokens"),
                     elapsed_s=round(time.monotonic() - t0, 3), finish_reason=choice.get("finish_reason"), usage=usage,
                     response_format=fmt, reasoning_chars=len(thought) if isinstance(thought, str) else 0)


class MockClient:
    """망 없이 배선을 시험하는 가짜 모델. 문항 글의 해시로만 답을 고르므로 정답과 무관하다."""

    model = "mock"

    def chat(self, messages: list[dict], phase: str | None = None) -> Reply:
        import hashlib

        if '"ledger"' in messages[0]["content"]:
            return self._chat_v03(messages, phase)
        first = messages[1]["content"]
        pick = int(hashlib.sha256(first.split("## 자료")[0].encode()).hexdigest(), 16) % 5 + 1
        turn = sum(m["role"] == "assistant" for m in messages)
        if "tool_calls" not in messages[0]["content"]:
            out = {"final_choice": pick, "brief_reason": "모의 응답"}
        elif turn == 0:
            out = {"tool_calls": [{"name": "statute_lookup", "arguments": {"law_name": "민법", "article": "제107조"}},
                                  {"name": "vexations_check", "arguments": {"query": "민법 제126조 표현대리 기본대리권"}}]}
        else:
            # 판정을 모두 '?' 로 두어 게이트가 교정 턴을 부르게 하고, 교정 때는 고른 선지만 남긴다
            neg = "극성: 옳지 않은" in first
            v = {str(i): {"verdict": "?" if turn == 1 else ("X" if (i == pick) == neg else "O"), "source_key": None, "quote": None, "note": "모의"} for i in range(1, 6)}
            out = {"polarity_understood": "모의", "option_checks": v, "final_choice": pick}
        text = json.dumps(out, ensure_ascii=False)
        return Reply(text=text, raw_text=text, prompt_tokens=sum(len(m["content"]) for m in messages) // 2, completion_tokens=len(text) // 2, finish_reason="stop")

    def _chat_v03(self, messages: list[dict], phase: str | None) -> Reply:
        """도구 한 턴 → 판정을 '?' 로 둔 답 → 교정에서 도구 한 턴 → 고른 선지만 남긴 답."""
        import hashlib

        first = messages[1]["content"]
        pick = int(hashlib.sha256(first.split("## 자료")[0].encode()).hexdigest(), 16) % 5 + 1
        turn = sum(m["role"] == "assistant" for m in messages)
        words = " ".join(re.findall(r"[가-힣]{2,}", first.split("① ")[-1])[:3])
        if turn == 0 or (phase == "correction" and turn == 2):
            out = {"ledger": {"1": {"verdict": "?", "why": "모의", "source_key": None}},
                   "tool_calls": [{"name": "precedent_search", "arguments": {"query": words if turn == 0 else words + " 판례"}},
                                  {"name": "statute_lookup", "arguments": {"law_name": "민법", "article": "제107조" if turn == 0 else "제126조"}}]}
        else:
            neg = "극성: 옳지 않은" in first
            v = {str(i): {"verdict": "?" if turn == 1 else ("X" if (i == pick) == neg else "O"), "source_key": None, "quote": None, "note": "모의"} for i in range(1, 6)}
            out = {"polarity_understood": "모의", "option_checks": v, "final_choice": pick}
        text = json.dumps(out, ensure_ascii=False)
        return Reply(text=text, raw_text=text, prompt_tokens=sum(len(m["content"]) for m in messages) // 2, completion_tokens=len(text) // 2, finish_reason="stop")
