"""Shared checks for both double-click launchers. Never interpolate paths in a shell."""
import os
import re
import sqlite3
import subprocess
import sys
import webbrowser
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import wait_ready


def message(name):
    print((ROOT / "launch" / (name + ".txt")).read_text(encoding="utf-8"), flush=True)
    return 1


def main():
    if sys.version_info < (3, 11):
        return message("nopython")
    if sys.argv[1:] not in ([], ["--check"]):
        return 2
    try:
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
    except sqlite3.Error:
        return message("nopython")
    text = os.environ.get("OYER_WEB_PORT", "8797")
    if not re.fullmatch("[0-9]{1,5}", text) or not 1 <= int(text) <= 65535:
        print("OYER_WEB_PORT는 1~65535 사이의 숫자여야 합니다.")
        return 2
    port = int(text)
    override = os.environ.get("OYER_WEB_INDEX")
    candidates = [Path(override)] if override else sorted((ROOT / "data").glob("legal_search*.db"))
    try:
        from oyer_harness import web_ui
        if len(candidates) != 1 or not candidates[0].is_file():
            return message("nodata")
        index = candidates[0].resolve()
        with web_ui.web_index.open_index(index):
            pass
    except (OSError, ValueError, KeyError, sqlite3.Error):
        return message("nodata")
    if "--check" in sys.argv:
        print(f"확인 완료 · Python {sys.version.split()[0]} · FTS5 · 검색 색인 · 포트 {port}")
        return 0
    state = wait_ready.probe(port)
    if state == wait_ready.OURS:
        print("이미 켜져 있습니다. 브라우저를 엽니다.")
        webbrowser.open(f"http://127.0.0.1:{port}/")
        return 0
    if state != wait_ready.FREE:
        return message("portbusy")
    command = [sys.executable, "-B", "-S", "-P", "-X", "utf8", "-m", "oyer_harness.web_ui",
               "--index", str(index), "--port", str(port)]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    try:
        return subprocess.run(command, env=env, cwd=ROOT, check=False).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
