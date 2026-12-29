"""Translate guided model turns into the frozen tool loop without patching it."""
import copy
import json
from dataclasses import replace

from . import v05
from .harness_v03 import TOOL_DOC_V03, read_plan, system_text
from .llm import json_objects, tool_calls


def system(profile, lib):
    doc = TOOL_DOC_V03 if lib.base else TOOL_DOC_V03.rsplit("\n", 1)[0]
    prompt = system_text(profile.max_tool_calls_per_turn, bool(lib.base))
    return v05.date_note(lib.cutoff, lib.law_as_of) + "\n" + prompt.replace(doc, v05.DOC)


def translate(call):
    fn = call["function"] if isinstance(call.get("function"), dict) else call
    name = fn.get("name")
    args = fn.get("arguments", fn.get("args", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    if not isinstance(args, dict) or not isinstance(name, str) or name not in v05.TOOLS:
        return {"name": "invalid", "arguments": {}}
    args = dict(args)
    if name == "statute_lookup" and "query" in args:
        if "article" in args and "law_name" in args:
            args.pop("query")
        else:
            name = "statute_search"
            args.pop("article", None)
    if name == "read_source":
        args.pop("query", None)
    return {"name": name, "arguments": args}


class Guided:
    def __init__(self, client, profile, lib, question):
        # Isolate negotiation and budgets from arm A and future classic runs.
        self.client = copy.copy(client)
        self.client.v05 = True
        self.client.reasoning_budget_tokens = profile.reasoning_budget_tokens
        self.system = system(profile, lib)
        pivots = v05.pivots(read_plan(question))
        self.hint = ("\n축 지문 " + ", ".join(pivots)
                     + "의 적용 조건과 반례를 검토하고 원문을 인용한다. 판정에서 번호를 계산한다.") if pivots else ""

    def chat(self, messages, phase=None):
        wire = [dict(m) for m in messages]
        wire[0]["content"] = self.system
        wire[1]["content"] += self.hint
        reply = self.client.chat(wire, phase=phase)
        objects = json_objects(reply.text)
        if not reply.native_calls and any("final_choice" in obj for obj in objects):
            return reply
        calls = reply.native_calls or tool_calls(reply.text, objects)
        if calls:
            text = json.dumps({"tool_calls": [translate(c) for c in calls]}, ensure_ascii=False)
            return replace(reply, text=text)
        return reply
