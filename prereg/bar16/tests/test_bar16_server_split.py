"""35B(PolyStrata)와 4B(llama.cpp)가 서로 다른 엔진·판을 쓸 때의 동결 점검 회귀 시험."""

import copy
import json
import unittest

import test_bar16_audit as r1

from bar16_eval_patch import preflight


class PerModelEngineBuildChecks(r1.World):
    def split_world(self):
        r, kw = self.world()
        r["server"]["engine_and_build"] = {"35b": "PolyStrata 0.1.66", "4b": "b12977-1579b0254"}
        ev = json.loads(kw["server"].read_text(encoding="utf-8"))
        ev["servers"]["35b"]["build"] = "PolyStrata 0.1.66"
        ev["servers"]["4b"]["build"] = "b12977-1579b0254"
        kw["server"].write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
        root = kw["root"]
        text = "\n".join(
            [str(v) for _, v in preflight.leaves(r)]
            + [f"{r['index'][x]:,}" for x in ("bytes", "chunks")]
            + ["81,920", "1,800"]
        )
        for n in preflight.DOCS:
            (root / n).write_text(text, encoding="utf-8")
        (root / "registration.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        preflight.write_manifests(root)
        return r, kw, ev

    def test_split_builds_pass_freeze_and_docs(self):
        r, kw, _ = self.split_world()
        self.assertEqual(self.failed(r, kw), [])

    def test_each_build_mismatch_or_bad_shape_fails_closed(self):
        r, kw, ev = self.split_world()

        def fail_with_ev(fn):
            e = copy.deepcopy(ev)
            fn(e)
            p = self.d / "ev_mod.json"
            p.write_text(json.dumps(e, ensure_ascii=False), encoding="utf-8")
            return self.failed(r, kw | {"server": p})

        self.assertEqual(fail_with_ev(lambda e: e["servers"]["35b"].update(build="b12977-1579b0254")), ["서버 35b 판·인자·모델"])
        self.assertEqual(fail_with_ev(lambda e: e["servers"]["4b"].update(build="PolyStrata 0.1.66")), ["서버 4b 판·인자·모델"])
        self.assertEqual(fail_with_ev(lambda e: e["servers"]["35b"].update(build=None)), ["서버 35b 판·인자·모델"])

        for bad_eb, want_in in (
            ({"35b": "PolyStrata 0.1.66"}, "서버 4b 판·인자·모델"),
            ({"35b": "PolyStrata 0.1.66", "4b": "b12977-1579b0254", "extra": "x"}, "서버 35b 판·인자·모델"),
            ({"35b": "[TO PIN]", "4b": "b12977-1579b0254"}, "빈칸 없음"),
            ({"35b": "", "4b": "b12977-1579b0254"}, "서버 35b 판·인자·모델"),
            ({"35b": None, "4b": "b12977-1579b0254"}, "서버 35b 판·인자·모델"),
        ):
            rr = copy.deepcopy(r)
            rr["server"]["engine_and_build"] = bad_eb
            e = copy.deepcopy(ev)
            if isinstance(bad_eb, dict) and bad_eb.get("35b") in ("", None, "[TO PIN]"):
                e["servers"]["35b"]["build"] = bad_eb["35b"]  # even matching sentinel/empty/None must fail!
            p = self.d / "ev_shape.json"
            p.write_text(json.dumps(e, ensure_ascii=False), encoding="utf-8")
            bad = self.failed(rr, kw | {"server": p})
            self.assertIn(want_in, bad, repr(bad_eb))

    def test_doc_must_contain_both_builds(self):
        r, kw, _ = self.split_world()
        en = kw["root"] / preflight.DOCS[1]
        en.write_text(en.read_text(encoding="utf-8").replace("PolyStrata 0.1.66", "OTHER"), encoding="utf-8")
        preflight.write_manifests(kw["root"])
        self.assertEqual(self.failed(r, kw), ["두 언어판의 값이 등록과 같음"])


if __name__ == "__main__":
    unittest.main()
