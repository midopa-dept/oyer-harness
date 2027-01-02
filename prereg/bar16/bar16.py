"""제16회 사전 등록 도구의 입구: python -IB bar16.py {questions|harness|controls|seal|score|preflight|server-evidence|manifest|smoke} …"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))


def main(argv: list[str]) -> int:
    from bar16_eval_patch import convert, preflight, results, runner, scoring, smoke
    verbs = {"questions": convert.main, "harness": runner.harness_main, "controls": runner.main, "seal": results.main, "score": scoring.main,
             "preflight": preflight.main, "server-evidence": preflight.evidence_main, "manifest": preflight.manifest_main, "smoke": smoke.main}
    if not argv or argv[0] not in verbs:
        print(__doc__)
        return 2
    return verbs[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
