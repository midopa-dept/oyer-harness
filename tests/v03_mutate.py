"""변이 시험의 도구: 보호 장치를 하나씩 망가뜨려 그것을 지키는 시험이 실제로 실패하는지 본다."""

import contextlib
import inspect
import io
import sys
import textwrap
import unittest
from unittest import mock


def run(module: str, *names) -> unittest.TestResult:
    mod = sys.modules[module]
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n, mod) for n in names)
    return unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)


def swap(obj, name, make):
    return mock.patch.object(obj, name, make(getattr(obj, name)))


def source(obj, name, *pairs):
    """함수·메서드의 글에서 (옛 글, 새 글) 자리를 바꿔 다시 만든 것으로 갈아 끼운다."""
    f = inspect.getattr_static(obj, name)
    code = textwrap.dedent(inspect.getsource(getattr(f, "__func__", f)))
    if sys.version_info[:2] == (3, 11) and getattr(f, "__module__", None) == "oyer_harness.search":
        # inspect reads the frozen source from disk, bypassing the import loader.
        from oyer_harness._compat311 import compatible_source
        code = compatible_source(code)
    for old, new in zip(pairs[::2], pairs[1::2]):
        assert code.count(old) >= 1, (name, old)
        code = code.replace(old, new)
    scope = sys.modules[(f.__func__ if isinstance(f, staticmethod) else f).__module__].__dict__
    box: dict = {}
    exec("from __future__ import annotations\n" + code, scope, box)  # noqa: S102
    return mock.patch.object(obj, name, box[name])


@contextlib.contextmanager
def both(*patchers):
    with contextlib.ExitStack() as stack:
        for p in patchers:
            stack.enter_context(p)
        yield


def check(case: unittest.TestCase, module: str, mutants) -> None:
    """mutants: [(이름, 망가뜨리는 것을 만드는 함수, [시험 이름])]. 성한 코드에서는 통과하고, 망가뜨리면 이름을 적은 시험이 실패한다."""
    r = run(module, *sorted({n for *_, ns in mutants for n in ns}))
    case.assertTrue(r.wasSuccessful(), [(str(t), e[-600:]) for t, e in r.failures + r.errors])
    for name, patcher, names in mutants:
        with case.subTest(name), patcher():
            r = run(module, *names)
            case.assertEqual(r.testsRun, len(names))
            case.assertFalse(r.wasSuccessful(), f"변이 '{name}' 을 시험이 잡지 못했다")
