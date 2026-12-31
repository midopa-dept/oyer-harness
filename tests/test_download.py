"""색인 내려받기의 시험. 바깥에 접속하지 않는다. 주소와 넘겨주기 검사는 배포판 그대로 두고 전송만 127.0.0.1 로 돌린다."""
import argparse
import contextlib
import errno
import hashlib
import http.client
import io
import os
from pathlib import Path
import socket
import ssl
import stat
import subprocess
import sys
import shutil
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests"), str(ROOT / "tools")]

import v03_mutate as mu  # noqa: E402
from oyer_harness import cli, download as dl, web_ui  # noqa: E402

BODY = bytes(range(256)) * 1200 + b"end"
CDN = "https://us.aws.cdn.hf.co/xet/blob?sig=1"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        s = self.server
        s.seen.append((self.headers["Host"], self.path, self.headers.get("Range")))
        step = s.script.pop(0) if s.script else {}
        if "to" in step:
            self.send_response(step.get("status", 302))
            self.send_header("Location", step["to"])
            self.send_header("Content-Length", "0")
            return self.end_headers()
        body, start = step.get("body", s.body), 0
        if (want := self.headers.get("Range")) and not step.get("no_range"):
            start = int(want.removeprefix("bytes=").rstrip("-"))
        code = step.get("status", 206 if start else 200)
        self.send_response(code)
        if code == 206:
            self.send_header("Content-Range", step.get("range", f"bytes {start}-{len(body) - 1}/{len(body)}"))
        if step.get("encoding"):
            self.send_header("Content-Encoding", step["encoding"])
        data = body[start:] + step.get("extra", b"") if code < 400 else b""
        for length in step.get("lengths", [len(data)]):
            self.send_header("Content-Length", str(length))
        self.end_headers()
        if "then" in step:
            step["then"]()
        with contextlib.suppress(ConnectionError):  # 머리글만 보고 끊는 시험이 있다
            self.wfile.write(data[:step.get("cut", len(data))])
        self.close_connection = True


class Loopback(urllib.request.HTTPSHandler):
    """https 요청을 평문으로 바꿔 시험 서버에 보낸다. 넘겨받은 주소도 같은 서버가 답한다."""

    def __init__(self, port):
        super().__init__()
        self.port = port

    def https_open(self, req):
        return self.do_open(lambda host, **kw: http.client.HTTPConnection("127.0.0.1", self.port, timeout=kw.get("timeout")), req)


class Tty(io.StringIO):
    def isatty(self):
        return True


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = Path(t.name).resolve() / "data"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.body, self.server.script, self.server.seen = BODY, [], []
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.spec = dl.Spec(dl.RELEASE.url, dl.RELEASE.name, len(BODY), hashlib.sha256(BODY).hexdigest())
        env = mock.patch.dict(os.environ, {dl.OPT_OUT: "", "no_proxy": "*", "NO_PROXY": "*"})
        env.start()
        self.addCleanup(env.stop)
        nets = mock.patch.object(urllib.request, "getproxies", return_value={})  # 시험하는 기기의 프록시 설정에 기대지 않는다
        self.proxies = nets.start()
        self.addCleanup(nets.stop)
        self.slept = []
        self.dest, self.part = self.dir / self.spec.name, self.dir / (self.spec.name + ".part")

    @property
    def ranges(self):
        return [r for *_, r in self.server.seen]

    def opener(self):
        return dl.make_opener(Loopback(self.server.server_port))

    def get(self, *script, spec=None):
        self.server.script = list(script)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                return dl.download(self.dir, spec=spec or self.spec, opener=self.opener(), sleep=self.slept.append)
            finally:
                self.out = out.getvalue()

    def fail_with(self, code, word, *script, **kw):
        with self.assertRaises(dl.DownloadError) as e:
            self.get(*script, **kw)
        self.assertEqual(e.exception.code, code, str(e.exception))
        self.assertIn(word, str(e.exception))
        self.assertFalse(self.dest.exists())

    def seed(self, data):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.part.write_bytes(data)

    def files(self):
        return sorted(p.name for p in self.dir.iterdir())


class ReceiveTest(Base):
    def test_fresh(self):
        self.assertEqual(self.get(), (self.dest, "downloaded"))
        self.assertEqual((self.dest.read_bytes(), self.files()), (BODY, [self.spec.name]))
        self.assertEqual(self.ranges, [None])
        self.assertIn("100%", self.out)
        # 다시 부르면 접속하지 않고 확인만 한다
        self.assertEqual((self.get()[1], len(self.server.seen)), ("kept", 1))

    def test_resume_through_the_redirect(self):
        self.seed(BODY[:1000])
        self.get({"to": CDN})
        self.assertEqual(self.dest.read_bytes(), BODY)
        self.assertEqual([(h, r) for h, _, r in self.server.seen], [("huggingface.co", "bytes=1000-"), ("us.aws.cdn.hf.co", "bytes=1000-")])

    def test_cut_connection_is_resumed(self):
        self.get({"cut": 5000}, {"status": 503}, {"cut": 7000})
        self.assertEqual((self.dest.read_bytes(), self.ranges), (BODY, [None, "bytes=5000-", "bytes=5000-", "bytes=12000-"]))
        self.assertEqual(self.slept, [1, 2, 4])

    def test_server_without_ranges_starts_over(self):
        self.seed(b"x" * 1000)
        self.get({"no_range": True})
        self.assertEqual((self.dest.read_bytes(), self.ranges), (BODY, ["bytes=1000-"]))

    def test_416_and_oversized_part_start_over(self):
        self.seed(b"x" * 1000)
        self.get({"status": 416})
        self.assertEqual((self.dest.read_bytes(), self.ranges), (BODY, ["bytes=1000-", None]))
        self.dest.unlink()
        self.server.seen.clear()
        self.seed(BODY + b"more")
        self.get()
        self.assertEqual(self.ranges, [None])

    def test_complete_part_is_only_checked(self):
        self.seed(BODY)
        self.get()
        self.assertEqual((self.dest.read_bytes(), self.server.seen), (BODY, []))

    def test_wrong_hash_is_deleted(self):
        bad = b"X" + BODY[1:]
        self.fail_with(1, "SHA-256", {"body": bad})
        self.assertFalse(self.part.exists())
        self.seed(bad[:4000])  # 앞부분이 상한 채 이어받아도 전체를 다시 센다
        self.fail_with(1, "SHA-256")
        self.assertFalse(self.part.exists())
        self.get()
        self.assertEqual(self.dest.read_bytes(), BODY)

    def test_another_size_stops_before_writing(self):
        self.fail_with(1, "다릅니다", {"body": BODY + b"new"})
        self.assertFalse(self.part.exists())
        self.seed(BODY[:1000])
        for r in (f"bytes 1000-{len(BODY)}/{len(BODY) + 1}", f"bytes 0-{len(BODY) - 1}/{len(BODY)}", "nonsense"):
            self.fail_with(1, "다릅니다", {"range": r})
        self.fail_with(1, "압축", {"encoding": "gzip"})
        self.assertEqual(self.part.read_bytes(), BODY[:1000])

    def test_offline_keeps_the_part(self):
        self.seed(BODY[:1000])
        self.fail_with(3, "이어받습니다", *[{"status": 503}] * 5)
        self.assertEqual((self.slept, self.part.read_bytes()), ([1, 2, 4, 8], BODY[:1000]))
        # 막힌 네트워크는 PermissionError 로도 온다. 폴더 탓으로 돌리지 않는다
        for why in (OSError("no route"), PermissionError(errno.EPERM, "blocked"), TimeoutError()):
            opener = mock.Mock(open=mock.Mock(side_effect=urllib.error.URLError(why)))
            with self.assertRaises(dl.DownloadError) as e:
                dl.download(self.dir, spec=self.spec, opener=opener, sleep=lambda s: None)
            self.assertEqual((e.exception.code, str(e.exception)), (3, dl.OFFLINE))

    def test_hopeless_errors_are_not_retried(self):
        self.fail_with(1, "HTTP 404", {"status": 404})
        self.assertEqual((len(self.server.seen), self.slept), (1, []))
        for error, word in ((ssl.SSLCertVerificationError("bad"), "인증서"), (OSError(errno.ENOSPC, "full"), "디스크")):
            opener = mock.Mock(open=mock.Mock(side_effect=urllib.error.URLError(error)))
            with self.assertRaisesRegex(dl.DownloadError, word):
                dl.download(self.dir, spec=self.spec, opener=opener, sleep=self.slept.append)
            opener.open.assert_called_once()

    def test_no_room(self):
        with mock.patch.object(dl.shutil, "disk_usage", return_value=mock.Mock(free=dl.SPARE)):
            self.fail_with(2, "디스크 공간")
        self.assertEqual(self.server.seen, [])

    def test_longer_responses_are_refused(self):
        """알린 길이가 다르거나, 길이를 알리지 않고 더 보내면 받지 않는다."""
        self.seed(BODY[:1000])
        left = len(BODY) - 1000
        for step in ({"extra": b"more"}, {"lengths": [left + 4]}, {"lengths": [left - 4]}, {"lengths": [left, left + 4]},
                     {"lengths": [], "extra": b"m"}, {"no_range": True, "lengths": [], "extra": b"more"}):
            with self.subTest(step):
                self.seed(BODY[:1000])
                self.fail_with(1, "다릅니다", step)
                self.assertFalse(self.part.exists() and self.part.stat().st_size == len(BODY))
        self.seed(BODY[:1000])
        self.get({"lengths": []})  # 길이를 알리지 않아도 꼭 맞으면 받는다
        self.assertEqual(self.dest.read_bytes(), BODY)

    def test_existing_file_is_never_replaced(self):
        self.dir.mkdir(parents=True)
        self.dest.write_bytes(b"mine")
        with self.assertRaisesRegex(dl.DownloadError, "지우지 않았습니다"):
            self.get()
        self.assertEqual((self.dest.read_bytes(), self.server.seen), (b"mine", []))

    def test_replaced_part_survives_the_cleanup(self):
        """틀린 파일을 지우려는 마지막 순간에 이름이 남의 것으로 바뀌어도 그 파일은 남는다."""
        real = dl.Folder.move

        def late(place, name, new):
            if name == self.part.name:
                self.part.unlink()
                self.part.write_bytes(b"mine")
            real(place, name, new)
        self.seed(b"X" + BODY[1:])
        with mock.patch.object(dl.Folder, "move", late):
            self.fail_with(2, "지우지 않았습니다")
        self.assertEqual((self.files(), self.part.read_bytes()), ([self.part.name], b"mine"))

    def test_two_windows(self):
        self.dir.mkdir(parents=True)
        with dl.Folder(self.dir) as place:
            first = dl.Part(place, self.part.name)
            self.addCleanup(first.close)
            self.fail_with(2, "다른 창")
            self.assertEqual(self.server.seen, [])
            first.close()
        self.get()
        self.assertEqual(self.files(), [self.spec.name])


class PathReceiveTest(ReceiveTest):
    """폴더를 연 채로 다룰 수 없는 곳(Windows)이 쓰는 길로 같은 시험을 한 번 더 한다."""

    def setUp(self):
        super().setUp()
        for name, value in (("AT", False), ("RENAME_KEEPS", True)):
            p = mock.patch.object(dl, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_windows_simulated_reuse_after_close(self):
        """잠금이 풀린 직후 다른 창이 같은 파일에 새로 받은 내용도 지우면 안 된다."""
        real = dl.Folder.move

        def late(place, name, new):
            if name == self.part.name:
                self.part.write_bytes(b"mine")  # 번호가 그대로인 경우를 확실히 만든다
            real(place, name, new)

        self.seed(b"X" + BODY[1:])
        with mock.patch.object(dl.Folder, "move", late):
            self.fail_with(2, "지우지 않았습니다")
        self.assertEqual(self.part.read_bytes(), b"mine")

    def test_windows_simulated_write_before_retire(self):
        real = dl.Folder.retire

        def late(place, name, mine):
            self.part.write_bytes(b"mine")
            real(place, name, mine)

        self.seed(b"X" + BODY[1:])
        with mock.patch.object(dl.Folder, "retire", late):
            self.fail_with(2, "지우지 않았습니다")
        self.assertEqual(self.part.read_bytes(), b"mine")

    def test_busy_rename_waits(self):
        self.seed(BODY)
        with dl.Folder(self.dir) as place:
            part = dl.Part(place, self.part.name)
            part.close()
            with mock.patch.object(dl.os, "rename", side_effect=[PermissionError(), PermissionError(), None]):
                part.rename(self.spec.name, self.slept.append)
            self.assertEqual(self.slept, [0.5, 1])
            with mock.patch.object(dl.os, "rename", side_effect=PermissionError()), self.assertRaises(dl.DownloadError) as e:
                part.rename(self.spec.name, self.slept.append)
        self.assertEqual((e.exception.code, self.part.read_bytes()), (3, BODY))

    def test_file_is_counted_again_after_the_rename(self):
        real = os.rename

        def swapped(a, b):
            Path(a).write_bytes(b"X" + BODY[1:])
            real(a, b)
        with mock.patch.object(dl.os, "rename", swapped), self.assertRaisesRegex(dl.DownloadError, "바뀌었습니다"):
            self.get()

    @unittest.skipUnless(os.name == "nt", "Windows 의 이름 바꾸기만 이미 있는 이름을 거부한다")
    def test_rename_never_replaces(self):
        with self.assertRaisesRegex(dl.DownloadError, "덮어쓰지"):
            self.get({"then": lambda: self.dest.write_bytes(b"mine")})
        self.assertEqual(self.dest.read_bytes(), b"mine")


@unittest.skipIf(os.name == "nt", "링크를 만들 권한이 필요하다")
class FolderTest(Base):
    """링크와 끼어들기. 바깥의 파일은 한 바이트도 바뀌지 않고, 링크도 그대로 남는다."""

    def setUp(self):
        super().setUp()
        self.dir.mkdir()
        self.outside = self.dir.parent / "outside"
        self.outside.mkdir()
        self.victim = self.outside / "victim"
        self.victim.write_bytes(b"precious")

    def refused(self, word="", *script, seen=0):
        with self.assertRaisesRegex(dl.DownloadError, word):
            self.get(*script)
        self.assertEqual((self.victim.read_bytes(), len(self.server.seen)), (b"precious", seen))

    def test_linked_folders(self):
        self.dir.rmdir()
        self.dir.symlink_to(self.outside, target_is_directory=True)
        self.refused("링크")
        self.assertIsNone(self.default())
        with self.assertRaisesRegex(dl.DownloadError, "링크"):  # 위쪽 폴더가 링크여도 마찬가지다
            dl.download(self.dir / "deep" / "data", spec=self.spec, opener=self.opener())
        self.assertEqual(sorted(p.name for p in self.outside.iterdir()), ["victim"])
        self.dir.unlink()
        self.dir.write_bytes(b"")
        self.refused("폴더가 아닙니다")

    def default(self, **kw):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            path = dl.default_index(self.dir, spec=self.spec, tty=False, **kw)
        self.out = out.getvalue()
        return path

    @unittest.skipUnless(sys.platform == "darwin", "macOS 의 /var 는 운영체제가 둔 링크다")
    def test_system_links_are_followed(self):
        self.assertEqual(dl.Folder.walk(Path("/var/tmp"), False), Path("/private/var/tmp"))
        with self.assertRaises(dl.DownloadError):
            dl.Folder.walk(Path("/var"), False)

    def test_linked_files(self):
        good = self.outside / "good"
        good.write_bytes(BODY)
        for name in (self.part, self.dest):
            for target in (self.victim, good, self.outside / "missing", self.outside):
                with self.subTest(name=name.name, target=target.name):
                    name.symlink_to(target)
                    self.refused("보통 파일이 아닙니다")
                    self.assertTrue(name.is_symlink())
                    if name == self.dest:
                        self.assertIsNone(self.default())  # 내용이 맞아도 링크는 쓰지 않는다
                        with self.assertRaises(dl.DownloadError):
                            dl.verify(self.dir, self.spec)
                    name.unlink()
        self.assertFalse((self.outside / "missing").exists())

    def test_shared_or_special_part(self):
        os.link(self.victim, self.part)
        self.refused("다른 이름")
        self.part.unlink()
        self.part.mkdir()
        self.refused("보통 파일이 아닙니다")
        self.part.rmdir()
        os.mkfifo(self.part)
        self.refused("보통 파일이 아닙니다")

    def test_file_that_appears_is_not_replaced(self):
        self.refused("덮어쓰지", {"then": lambda: self.dest.write_bytes(b"mine")}, seen=1)
        self.assertEqual((self.dest.read_bytes(), self.part.read_bytes()), (b"mine", BODY))
        self.dest.unlink()
        self.server.seen.clear()
        real = dl.Folder.link

        def late(place, name, new):  # 마지막 검사와 이름 붙이기 사이에 끼어든다
            if new == self.spec.name:
                self.dest.symlink_to(self.victim)
            real(place, name, new)
        with mock.patch.object(dl.Folder, "link", late):
            self.refused("덮어쓰지")
        self.assertTrue(self.dest.is_symlink())

    def test_part_swapped_while_receiving(self):
        def swap():
            self.part.unlink()
            self.part.symlink_to(self.victim)
        self.refused("", {"then": swap}, seen=1)
        self.assertFalse(self.dest.exists())

        def swap_file():
            self.part.unlink()
            self.part.write_bytes(b"X" + BODY[1:])
        self.part.unlink()
        self.server.seen.clear()
        self.refused("바뀌어", {"then": swap_file}, seen=1)
        self.assertFalse(self.dest.exists())

    def test_change_after_the_count(self):
        real = dl.Folder.link

        def touched(place, name, new):
            if new == self.spec.name:
                self.part.write_bytes(b"X" + BODY[1:])
            real(place, name, new)
        with mock.patch.object(dl.Folder, "link", touched):
            self.refused("바뀌어", seen=1)
        self.assertFalse(self.dest.exists())

        def swapped(place, name, new):
            if new == self.spec.name:
                self.part.unlink()
                self.part.write_bytes(b"X" + BODY[1:])
            real(place, name, new)
        self.part.unlink()
        self.server.seen.clear()
        with mock.patch.object(dl.Folder, "link", swapped):
            self.refused("지우지 않았습니다", seen=1)
        # 붙은 것이 우리 파일이 아니므로 지우지 않는다. 다음에 켤 때 해시가 달라 열지 않는다
        self.assertEqual(self.dest.read_bytes(), b"X" + BODY[1:])
        self.assertIsNone(self.default())
        self.assertIn("배포한 파일과 다릅니다", self.out)

    def replacements(self):
        """붙인 이름을 차지하는 남의 것. (이름, 만드는 일, 그대로인지 보는 값)"""
        def look():
            st = self.dest.lstat()
            return st.st_ino, st.st_mode, st.st_mtime_ns, os.readlink(self.dest) if self.dest.is_symlink() else self.dest.read_bytes() if self.dest.is_file() else sorted(os.listdir(self.dest))
        return [("다른 파일", lambda: self.dest.write_bytes(b"mine"), look), ("내용이 같은 파일", lambda: self.dest.write_bytes(BODY), look),
                ("링크", lambda: self.dest.symlink_to(self.victim), look), ("폴더", self.dest.mkdir, look)]

    def test_contested_destination_is_preserved(self):
        """이름을 붙인 뒤 다른 프로그램이 그 이름을 바꿔도 바뀐 것을 지우지 않는다. 받은 파일도 남아 다시 받지 않는다."""
        real, unlink, removed = dl.Folder.link, os.unlink, []

        def spy(path, **kw):
            removed.append(Path(path).name)
            unlink(path, **kw)
        for n, (label, make, look) in enumerate(self.replacements()):
            with self.subTest(label):
                self.server.seen.clear()
                removed.clear()
                seen = []

                def replaced(place, name, new):
                    real(place, name, new)
                    if new == self.spec.name:
                        unlink(self.dest)
                        make()
                        seen.append(look())
                with mock.patch.object(dl.Folder, "link", replaced), mock.patch.object(dl.os, "unlink", spy):
                    self.refused("지우지 않았습니다", seen=1)
                self.assertEqual([look()], seen)
                self.assertNotIn(self.spec.name, removed)
                self.assertNotIn(self.part.name, removed)
                self.assertEqual((self.files(), self.part.read_bytes()), ([self.spec.name, self.part.name], BODY))
                away = self.outside / f"moved-{n}"
                self.dest.rename(away)
                self.assertEqual((self.get()[1], self.files(), len(self.server.seen)), ("downloaded", [self.spec.name], 1))
                self.dest.unlink()

    def test_destination_taken_during_rollback_is_preserved(self):
        """붙인 뒤 내용이 바뀌어 되돌리는 마지막 순간에 이름이 바뀌어도 바뀐 것을 돌려놓는다."""
        link, move = dl.Folder.link, dl.Folder.move

        def touched(place, name, new):
            if new == self.spec.name and name == self.part.name:
                self.part.write_bytes(b"X" + BODY[1:])
            link(place, name, new)
        for again in (False, True):
            with self.subTest(again=again):
                kept = []

                def late(place, name, new):
                    if name == self.spec.name:
                        self.dest.unlink()
                        self.dest.write_bytes(b"mine")
                        kept.append(self.dest.stat().st_ino)
                    move(place, name, new)
                    if name == self.spec.name and again:
                        self.dest.write_bytes(b"second")
                self.server.seen.clear()
                with mock.patch.object(dl.Folder, "link", touched), mock.patch.object(dl.Folder, "move", late):
                    self.refused("남겨 두었습니다" if again else "지우지 않았습니다", seen=1)
                aside = [p for p in self.dir.iterdir() if p.name.endswith(".tmp")]
                self.assertEqual(len(aside), int(again))
                mine = aside[0] if again else self.dest
                self.assertEqual((mine.read_bytes(), [mine.stat().st_ino]), (b"mine", kept))
                self.assertEqual(self.dest.read_bytes(), b"second" if again else b"mine")
                for p in self.dir.iterdir():
                    p.unlink()

    def test_contested_part_is_preserved_after_publishing(self):
        """색인에 이름을 붙인 뒤 '.part' 가 남의 것으로 바뀌었으면 그것도 지우지 않는다. 색인은 온전하다."""
        real = dl.Folder.link

        def swapped(place, name, new):
            real(place, name, new)
            if new == self.spec.name:
                self.part.unlink()
                self.part.write_bytes(b"mine")
        with mock.patch.object(dl.Folder, "link", swapped):
            self.refused("지우지 않았습니다", seen=1)
        self.assertEqual((self.dest.read_bytes(), self.part.read_bytes()), (BODY, b"mine"))
        self.assertEqual((self.get()[1], self.part.read_bytes()), ("kept", b"mine"))

    def test_systems_whose_rename_replaces_are_refused(self):
        """폴더를 연 채로 다룰 수 없고 이름 바꾸기가 덮어쓰는 운영체제에서는 받기 전에 멈춘다."""
        with mock.patch.object(dl, "AT", False):
            self.assertFalse(dl.RENAME_KEEPS)
            self.refused("이 운영체제")
        self.assertEqual(self.files(), [])

    def test_folder_swapped_while_receiving(self):
        away = self.dir.parent / "away"

        def swap():
            self.dir.rename(away)
            self.dir.symlink_to(self.outside, target_is_directory=True)
        self.refused("폴더가 바뀌어", {"then": swap}, seen=1)
        self.assertEqual(sorted(p.name for p in self.outside.iterdir()), ["victim"])
        self.assertFalse((away / self.spec.name).exists())

    def test_disks_that_cannot_do_it_safely(self):
        for code in (dl.errno.ENOTSUP, dl.errno.EPERM):
            with mock.patch.object(dl.os, "link", side_effect=OSError(code, "no")):
                self.refused("내장 디스크")
        import fcntl
        with mock.patch.object(fcntl, "flock", side_effect=OSError(dl.errno.ENOTSUP, "no")):
            self.refused("잠글 수 없습니다")
        self.assertEqual([p for p in self.files() if p.endswith(".tmp")], [])

    def test_crash_between_two_names(self):
        self.dest.write_bytes(BODY)
        os.link(self.dest, self.part)
        self.assertEqual((self.get()[1], self.files()), ("kept", [self.spec.name]))
        self.seed(b"another download")
        self.get()
        self.assertEqual(self.part.read_bytes(), b"another download")

    def test_result_is_private_and_single(self):
        self.get()
        st = self.dest.stat()
        self.assertEqual((stat.S_IMODE(st.st_mode), st.st_nlink), (0o600, 1))


class OldReleaseTest(unittest.TestCase):
    def test_index_of_an_earlier_release_is_named(self):
        """1.0.x 의 색인을 상한 파일이나 모를 파일로 부르지 않는다. 크기가 다르면 그렇게 부르지 않는다."""
        old = dl.wrong_file(dl.RELEASE, dl.OLD_SIZE)
        self.assertIn("앞 판(1.0.x)", old)
        self.assertIn("지우지 않았습니다", old)
        self.assertNotIn("앞 판", dl.wrong_file(dl.RELEASE, dl.OLD_SIZE + 1))
        other = dl.Spec("https://example.org/x.db", "x.db", 5, "0" * 64)
        self.assertNotIn("앞 판", dl.wrong_file(other, dl.OLD_SIZE))


class AddressTest(Base):
    BAD = ("http://huggingface.co/x", "file:///etc/hosts", "ftp://huggingface.co/x", "https://example.com/x", "https://huggingface.co.example.com/x",
           "https://evilhf.co/x", "https://hf.co.example.com/x", "https://user:pw" + "@huggingface.co/x", "https://huggingface.co:8443/x",
           "https://huggingface.co:bad/x", "https://127.0.0.1/x", "https://[::1]/x", "//huggingface.co/x", "", "https://\uff48f.co/x")

    def test_only_https_hugging_face(self):
        for url in ("https://huggingface.co/x", "https://HuggingFace.co:443/x", CDN, "https://cas-bridge.xethub.hf.co/x", "https://cdn-lfs.huggingface.co/x"):
            self.assertEqual(dl.check_url(url), url)
        for url in self.BAD:
            with self.subTest(url), self.assertRaises(dl.DownloadError):
                dl.check_url(url)
            with self.subTest("direct " + url):
                self.fail_with(1, "", spec=dl.Spec(url, self.spec.name, self.spec.size, self.spec.sha256))
        self.assertEqual(self.server.seen, [])

    def test_redirect_is_checked_before_it_is_followed(self):
        for url in self.BAD[:-3]:
            with self.subTest(url):
                self.server.seen.clear()
                self.fail_with(1, "", {"to": url})
                self.assertEqual(len(self.server.seen), 1)
                self.assertEqual(self.slept, [])
        self.server.seen.clear()
        self.fail_with(1, "", {"to": CDN}, {"to": "http://us.aws.cdn.hf.co/x"})  # 두 번째 넘겨주기도 본다
        self.assertEqual(len(self.server.seen), 2)

    PUBLIC = ("18.244.202.73", "2600:9000:26ca::1", "64:ff9b::12f4:ca49")
    PRIVATE = ("127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.0.2", "169.254.169.254", "100.64.0.1", "198.18.0.1", "0.0.0.0", "224.0.0.1", "239.1.1.1",
               "240.0.0.1", "255.255.255.255", "192.0.2.1", "::", "::1", "fe80::1", "fe80::1%en0", "fec0::1", "fc00::1", "fd12::1", "ff02::1", "2001:db8::1",
               "::ffff:127.0.0.1", "::ffff:192.168.0.2", "64:ff9b::7f00:1", "64:ff9b::c0a8:2", "64:ff9b:1::1", "2002:7f00:1::1", "2001:0:1::1", "::7f00:1", "name", "")

    def test_only_public_addresses(self):
        for a in self.PUBLIC:
            self.assertTrue(dl.public(a), a)
        for a in self.PRIVATE:
            self.assertFalse(dl.public(a), a)

    @contextlib.contextmanager
    def network(self, names):
        """배포판의 연결 코드를 그대로 돌린다. DNS 답은 names 에서 주고, 연결은 어디로 가려 했는지 적은 뒤 시험 서버로 돌린다."""
        self.dialed, self.sni, self.asked, port = [], [], [], self.server.server_port

        class Sock(socket.socket):
            def __init__(sock, family, kind, proto):
                super().__init__(socket.AF_INET, socket.SOCK_STREAM)

            def connect(sock, address):
                self.dialed.append(address[:2])
                if address[0] in self.dead:
                    raise ConnectionRefusedError()
                super().connect(("127.0.0.1", port))

        def getaddrinfo(host, port, type):
            self.asked.append(host)
            answer = names[host].pop(0) if isinstance(names[host][0], (list, tuple)) else names[host]
            return [(socket.AF_INET6 if ":" in a else socket.AF_INET, type, 6, "", (a, port, 0, 0) if ":" in a else (a, port)) for a in answer]

        class Tls:
            verify_mode = ssl.CERT_REQUIRED
            check_hostname = True

            def wrap_socket(tls, sock, server_hostname):
                self.sni.append(server_hostname)
                return sock
        with mock.patch.object(dl, "socket", types.SimpleNamespace(getaddrinfo=getaddrinfo, socket=Sock, SOCK_STREAM=socket.SOCK_STREAM)), \
                mock.patch.object(dl, "tls_context", self.tls or Tls):
            yield

    dead, tls = (), None

    def fetch(self, names, *script):
        self.server.script = list(script)
        with self.network(names), contextlib.redirect_stdout(io.StringIO()):
            return dl.download(self.dir, spec=self.spec, sleep=self.slept.append)

    def test_every_hop_is_pinned_to_the_checked_ip(self):
        self.fetch({"huggingface.co": ["18.1.1.1"], "us.aws.cdn.hf.co": ["2600:9000::7"]}, {"to": CDN})
        self.assertEqual(self.dialed, [("18.1.1.1", 443), ("2600:9000::7", 443)])
        self.assertEqual(self.sni, ["huggingface.co", "us.aws.cdn.hf.co"])  # 인증서는 IP 가 아니라 이름으로 본다
        self.assertEqual(self.asked, self.sni)
        self.assertEqual([h for h, *_ in self.server.seen], self.sni)

    def test_private_answers_never_reach_connect(self):
        for bad in (["127.0.0.1"], ["192.168.0.2"], ["fd12::1"], ["::ffff:10.0.0.1"], ["18.1.1.1", "10.0.0.1"], ["2600:9000::7", "::1"], []):
            with self.subTest(first=bad), self.assertRaises(dl.DownloadError) as e:
                self.fetch({"huggingface.co": [bad]})
            self.assertEqual((e.exception.code, self.dialed), (2, []))
            with self.subTest(second=bad), self.assertRaises(dl.DownloadError):
                self.fetch({"huggingface.co": [["18.1.1.1"]], "us.aws.cdn.hf.co": [bad]}, {"to": CDN})
            self.assertEqual(self.dialed, [("18.1.1.1", 443)])
        self.assertEqual(self.slept, [])

    def test_changed_dns_answer_is_checked_again(self):
        with self.assertRaises(dl.DownloadError):  # 끊긴 뒤 다시 연결할 때 답이 내부망으로 바뀐다
            self.fetch({"huggingface.co": [["18.1.1.1"], ["10.0.0.1"]]}, {"cut": 5000})
        self.assertEqual((self.dialed, self.asked), ([("18.1.1.1", 443)], ["huggingface.co"] * 2))

    def test_next_address_is_tried(self):
        self.dead = ("2600:9000::7",)
        self.fetch({"huggingface.co": ["2600:9000::7", "18.1.1.1"]})
        self.assertEqual(self.dialed, [("2600:9000::7", 443), ("18.1.1.1", 443)])
        with self.assertRaises(OSError), self.network({"huggingface.co": ["2600:9000::7"]}):
            dl.dial("huggingface.co", 1)

    def test_proxy_settings_are_not_used(self):
        proxy = f"http://127.0.0.1:{self.server.server_port}"
        with mock.patch.dict(os.environ, {"https_proxy": proxy, "HTTPS_PROXY": proxy, "ALL_PROXY": proxy, "no_proxy": "", "NO_PROXY": ""}):
            self.fetch({"huggingface.co": ["18.1.1.1"]})
            self.assertEqual((self.dialed, self.sni), ([("18.1.1.1", 443)], ["huggingface.co"]))
            self.dest.unlink()
            self.proxies.return_value = {"https": proxy}
            self.fail_with(3, "프록시", *[{"status": 503}] * 5)
        self.assertFalse([h for h in dl.make_opener().handlers if isinstance(h, urllib.request.ProxyHandler)])

    def test_real_tls_refuses_a_plain_server(self):
        self.tls = dl.tls_context
        with self.assertRaises(dl.DownloadError) as e:
            self.fetch({"huggingface.co": ["18.1.1.1"]})
        self.assertEqual((e.exception.code, self.server.seen, self.dest.exists()), (3, [], False))

    def test_redirect_loop_ends(self):
        self.fail_with(1, "넘겨져", *[{"to": dl.RELEASE.url}] * 30)
        self.assertLess(len(self.server.seen), 12)

    def test_opener_has_no_other_protocols(self):
        opener = dl.make_opener()
        for kind in (urllib.request.HTTPHandler, urllib.request.FileHandler, urllib.request.FTPHandler, urllib.request.DataHandler):
            self.assertFalse([h for h in opener.handlers if isinstance(h, kind)])
        for url in ("http://127.0.0.1/x", "file:///etc/hosts", "data:,x"):
            with self.assertRaises(urllib.error.URLError):
                opener.open(url)
        ctx = dl.tls_context()
        self.assertEqual((ctx.verify_mode, ctx.check_hostname), (ssl.CERT_REQUIRED, True))

    def test_release_is_pinned(self):
        self.assertEqual(dl.RELEASE, dl.Spec("https://huggingface.co/datasets/midopa-dept/oyer-lex-db/resolve/main/v1.1.0/legal_search_20270101-c.db",
                                             "legal_search_20270101-c.db", 1489920000, "e3721f5acf75f60fb24834767bc38c2448fa2a88148fd94d17e1ffb593ee1b5a"))
        for name in ("README.md", "README.en.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            for w in (dl.RELEASE.name, f"{dl.RELEASE.size:,}", dl.PAGE):
                self.assertIn(w, text)


class OfferTest(Base):
    def offer(self, answer="", *, tty=True, **kw):
        self.ask = mock.Mock(side_effect=answer if isinstance(answer, type) else [answer])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            path = dl.offer(self.dir, spec=self.spec, opener=self.opener(), ask=self.ask, tty=tty, sleep=self.slept.append, **kw)
        self.out = out.getvalue()
        self.assertNotIn(str(self.dir.parent), self.out)
        return path

    def nothing_happened(self):
        self.assertEqual((self.server.seen, self.dir.exists()), ([], False))
        self.assertIn(dl.PAGE, self.out)

    def test_enter_downloads(self):
        for answer in ("", "Y", "네"):
            self.assertEqual(self.offer(answer), self.dest)
            self.assertIn("Hugging Face", self.out)
            self.dest.unlink()

    def test_no_means_no(self):
        for answer in ("n", "아니요", "?"):
            self.assertIsNone(self.offer(answer))
            self.nothing_happened()
        for stop in (KeyboardInterrupt, EOFError):
            self.assertIsNone(self.offer(stop))
            self.assertIn("중단", self.out)

    def test_opt_out(self):
        self.assertIsNone(self.offer(no_download=True))
        self.ask.assert_not_called()
        self.nothing_happened()
        for value, off in (("1", True), ("true", True), ("0", False), ("", False), ("no", False)):
            self.assertEqual(dl.opted_out(env={dl.OPT_OUT: value}), off)
        with mock.patch.dict(os.environ, {dl.OPT_OUT: "1"}):
            self.assertIsNone(self.offer())
            self.ask.assert_not_called()
            self.nothing_happened()

    def test_nobody_to_ask(self):
        self.assertIsNone(self.offer(tty=False))
        self.ask.assert_not_called()
        self.nothing_happened()
        for stdin in (None, io.StringIO("\n")):
            with mock.patch.object(sys, "stdin", stdin):
                self.assertIsNone(self.offer(tty=None))
                self.nothing_happened()
        with mock.patch.object(sys, "stdin", Tty()):
            self.assertEqual(self.offer(tty=None), self.dest)

    def test_failure_is_a_message(self):
        self.server.script = [{"status": 404}]
        self.assertIsNone(self.offer())
        self.assertIn("HTTP 404", self.out)
        self.assertIn(dl.PAGE, self.out)
        self.seed(BODY[:2_000])
        self.server.script = [{"status": 503}] * 5
        self.assertIsNone(self.offer())
        self.assertIn(dl.OFFLINE, self.out)
        self.assertIn("받아 둠", self.out)


class CommandTest(Base):
    def run_db(self, *argv, script=()):
        self.server.script = list(script)
        p = argparse.ArgumentParser()
        dl.add_arguments(p)
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = dl.run(p.parse_args(["--dir", str(self.dir), *argv]), spec=self.spec, opener=self.opener(), sleep=self.slept.append)
        self.out, self.err = out.getvalue(), err.getvalue()
        self.assertEqual(str(self.dir) in self.out + self.err, "--show-path" in argv)
        return code

    def test_command(self):
        self.assertEqual((self.run_db("--verify"), self.server.seen), (1, []))
        with mock.patch.dict(os.environ, {dl.OPT_OUT: "1"}):  # 직접 친 명령은 막지 않는다
            self.assertEqual(self.run_db(), 0, self.err)
        self.assertEqual((self.run_db("--verify"), self.run_db(), len(self.server.seen)), (0, 0, 1))
        self.assertIn("이미 있습니다", self.out)
        self.dest.unlink()
        self.assertEqual(self.run_db(script=[{"status": 503}] * 5), 3)
        self.assertEqual(self.run_db(script=[{"status": 404}]), 1)
        self.assertIn(dl.PAGE, self.err)
        self.assertNotIn("Traceback", self.err)

    def test_paths_are_shown_only_on_request(self):
        """계정 이름이 든 전체 경로는 --show-path 를 붙일 때만 적는다."""
        for argv, script in ((["--verify"], []), ([], [{"status": 404}]), ([], []), ([], []), (["--verify"], [])):
            self.run_db(*argv, script=script)
            text = self.out + self.err
            self.run_db(*argv, "--show-path", script=script)
            self.assertNotEqual(text, self.out + self.err)
        self.assertEqual(dl.shown(ROOT / "data" / dl.RELEASE.name), "data/" + dl.RELEASE.name)
        self.assertEqual(dl.shown(self.dest), self.dest.name)
        self.assertIn("압축을 푼 폴더 안의 data", dl.by_hand(dl.default_folder()))

    def test_oyer_download_db(self):
        with mock.patch.object(dl, "download", return_value=(self.dest, "downloaded")) as d, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["download-db", "--dir", str(self.dir)]), 0)
        self.assertEqual((d.call_args.args, d.call_args.kwargs["spec"]), ((self.dir,), dl.RELEASE))

    def test_default_folder(self):
        self.assertEqual(dl.default_folder(), ROOT / "data")
        with mock.patch.object(dl, "__file__", str(self.dir / "a" / "b" / "download.py")):
            self.assertEqual(dl.default_folder(), Path.cwd() / "data")

    def default(self, **kw):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            path = dl.default_index(self.dir, spec=self.spec, opener=self.opener(), tty=False, **kw)
        self.out = out.getvalue()
        self.assertNotIn(str(self.dir.parent), self.out)
        return path

    def test_default_index_is_checked_every_time(self):
        self.assertIsNone(self.default())
        self.assertIn("검색 색인이 없습니다", self.out)
        self.dir.mkdir(parents=True)
        self.dest.write_bytes(BODY)
        self.assertEqual(self.default(), self.dest)
        for bad in (b"X" + BODY[1:], BODY[:-1], BODY + b"x", b""):  # 앞서 통과했어도 다음에 다시 본다
            self.dest.write_bytes(bad)
            self.assertIsNone(self.default())
            self.assertIn("배포한 파일과 다릅니다", self.out)
            self.assertIn("다른 폴더로 옮기고", self.out)
            self.assertEqual(self.dest.read_bytes(), bad)
        self.dest.write_bytes(BODY)
        self.assertEqual((self.default(), self.server.seen), (self.dest, []))

    def test_custom_index_is_never_picked_silently(self):
        self.dir.mkdir(parents=True)
        (self.dir / "legal_search_mine.db").write_bytes(b"mine")
        self.assertIsNone(self.default(check_only=True))
        for word in ("legal_search_mine.db", "OYER_WEB_INDEX", "--index", "검색 색인이 없습니다"):
            self.assertIn(word, self.out)
        self.dest.write_bytes(BODY)
        self.assertEqual(self.default(), self.dest)
        self.assertIn("legal_search_mine.db", self.out)

    def test_web_uses_the_default_or_says_custom(self):
        args = lambda index=None, checked=False: argparse.Namespace(index=index, no_download=True, index_checked=checked)  # noqa: E731
        with mock.patch.object(dl, "default_folder", return_value=self.dir), mock.patch.object(dl, "default_index", return_value=self.dest) as find:
            self.assertEqual(web_ui.pick_index(args()), self.dest)
            find.assert_called_once_with(self.dir, no_download=True)
            for index, checked, said in ((self.dest, False, True), (self.dir / "mine.db", False, True), (self.dest, True, False)):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(web_ui.pick_index(args(index, checked)), index)
                self.assertEqual(web_ui.CUSTOM in out.getvalue(), said)
            find.assert_called_once()
        with mock.patch.object(web_ui, "pick_index", return_value=None):
            self.assertEqual(web_ui.main(["--no-browser", "--no-download"]), 2)

    def test_windows_simulated_slow_refusal(self):
        """빈 포트의 연결 거절이 늦어도 단독으로 쓸 수 있으면 실행한다."""
        import wait_ready
        with mock.patch.object(socket, "SO_EXCLUSIVEADDRUSE", 1, create=True), mock.patch.object(socket, "socket") as sock, \
                mock.patch.object(http.client, "HTTPConnection") as connection:
            connection.return_value.connect.side_effect = TimeoutError
            self.assertEqual(wait_ready.probe(8797), wait_ready.FREE)
            bound = sock.return_value.__enter__.return_value
            bound.setsockopt.assert_called_with(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            bound.bind.assert_called_with(("127.0.0.1", 8797))
            bound.bind.side_effect = OSError
            self.assertEqual(wait_ready.probe(8797), wait_ready.OTHERS)

    def test_launcher_offers_then_starts(self):
        import launch_windows as lw
        with mock.patch.object(lw, "ROOT", self.dir.parent), mock.patch.object(dl, "default_index", return_value=self.dest) as find, \
                mock.patch.object(web_ui.web_index, "open_index", return_value=contextlib.nullcontext()), \
                mock.patch.object(lw.wait_ready, "probe", return_value=lw.wait_ready.FREE) as probe, mock.patch.object(lw.webbrowser, "open") as opened, mock.patch.object(lw, "message", return_value=1) as told, \
                mock.patch.object(lw.subprocess, "run", return_value=mock.Mock(returncode=0)) as start, mock.patch.object(sys, "argv", ["launch"]), \
                mock.patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
            os.environ.pop("OYER_WEB_INDEX", None)
            os.environ.pop("OYER_WEB_PORT", None)
            self.assertEqual(lw.main(), 0)
            find.assert_called_once_with(self.dir, no_download=False, check_only=False)
            command = start.call_args.args[0]
            self.assertEqual(command[command.index("--index") + 1:][:2], [str(self.dest), "--index-checked"])
            find.return_value = None
            self.assertEqual((lw.main(), start.call_count), (1, 1))
            probe.return_value = lw.wait_ready.OTHERS  # 포트가 막혔으면 1.5 GB 를 받기 전에 알린다
            self.assertEqual((lw.main(), find.call_count), (1, 2))
            told.assert_called_once_with("portbusy")
            probe.return_value = lw.wait_ready.OURS
            self.assertEqual((lw.main(), find.call_count, opened.call_count), (0, 2, 1))

    @unittest.skipIf(os.name == "nt", "macOS 의 실행 파일을 돌린다")
    def test_real_launcher_checks_the_release_name(self):
        """실행 파일을 그대로 돌린다. 고정값만 작은 합성 색인의 것으로 바꾼 사본에서 본다."""
        from test_v03_library import LibBase
        kit = type("Kit", (LibBase,), {"runTest": lambda s: None})()
        kit.setUp()
        self.addCleanup(kit.doCleanups)
        root = self.dir.parent / "copy"
        root.mkdir()
        for name in ("tools", "launch", "src"):
            shutil.copytree(ROOT / name, root / name)
        launcher, raw = shutil.copy2(ROOT / "start-mac.command", root), kit.k.index.read_bytes()
        code = root / "src/oyer_harness/download.py"
        text = code.read_text(encoding="utf-8").replace(f"{dl.RELEASE.size:_}", str(len(raw))).replace(dl.RELEASE.sha256, hashlib.sha256(raw).hexdigest())
        code.write_text(text, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith("OYER_")} | {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}

        def check(expected, *flags, **more):
            p = subprocess.run([launcher, "--check", *flags], env=env | more, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", timeout=20)
            self.assertEqual((p.returncode, p.stderr), (expected, ""), p.stdout)
            self.assertNotIn(str(root), p.stdout)
            return p.stdout
        (root / "data").mkdir()
        dest = root / "data" / dl.RELEASE.name
        dest.write_bytes(raw)
        self.assertIn("확인 완료", check(0))
        self.assertIn("확인 완료", check(0, "--no-download"))
        old = raw + bytes(4096)  # 열리기는 하지만 배포한 파일이 아닌 이전 색인
        dest.write_bytes(old)
        self.assertIn("배포한 파일과 다릅니다", check(1))
        self.assertEqual(dest.read_bytes(), old)
        self.assertIn("대조하지 않았습니다", check(0, OYER_WEB_INDEX=str(dest)))  # 직접 고른 것은 알리고 연다


class ProgressTest(unittest.TestCase):
    def test_terminal_and_log(self):
        for out, lines in ((Tty(), 1), (io.StringIO(), 10)):
            p = dl.Progress("받는 중", 1000, out=out)
            for n in range(100, 1001, 100):
                p(n)
            p.close()
            self.assertEqual(out.getvalue().count("\n"), lines)
            self.assertIn("100%", out.getvalue())


class MutationTest(unittest.TestCase):
    def test_each_guard_is_load_bearing(self):
        src, posix = mu.source, os.name != "nt"
        mutants = [
            ("해시를 대조하지 않는다", lambda: src(dl, "intact", "digest_fd(fd, spec.size) != spec.sha256", "False"), ["ReceiveTest.test_wrong_hash_is_deleted", "CommandTest.test_default_index_is_checked_every_time"]),
            ("틀린 파일을 남긴다", lambda: mock.patch.object(dl.Part, "discard", lambda s: None), ["ReceiveTest.test_wrong_hash_is_deleted"]),
            ("넘겨받은 주소를 보지 않는다", lambda: mock.patch.object(dl.Redirect, "redirect_request", urllib.request.HTTPRedirectHandler.redirect_request), ["AddressTest.test_redirect_is_checked_before_it_is_followed"]),
            ("https 가 아니어도 된다", lambda: src(dl, "check_url", 'u.scheme != "https"', "False"), ["AddressTest.test_only_https_hugging_face"]),
            ("아무 호스트나 된다", lambda: src(dl, "check_url", 'host != "huggingface.co" and', "False and"), ["AddressTest.test_only_https_hugging_face", "AddressTest.test_redirect_is_checked_before_it_is_followed"]),
            ("내부망으로도 연결한다", lambda: mock.patch.object(dl, "public", lambda a: True), ["AddressTest.test_private_answers_never_reach_connect", "AddressTest.test_changed_dns_answer_is_checked_again"]),
            ("섞인 답에서 하나만 본다", lambda: src(dl, "resolve", "not all(", "not any("), ["AddressTest.test_private_answers_never_reach_connect"]),
            ("검사한 IP 대신 이름으로 연결한다", lambda: src(dl, "dial", "sock.connect(address)", "sock.connect((host, 443))"), ["AddressTest.test_every_hop_is_pinned_to_the_checked_ip"]),
            ("인증서를 IP 로 본다", lambda: src(dl.Direct, "connect", "server_hostname=self.host", "server_hostname=sock.getpeername()[0]"), ["AddressTest.test_every_hop_is_pinned_to_the_checked_ip"]),
            ("이어받지 않는다", lambda: src(dl, "receive", 'headers["Range"]', 'headers["X-Range"]'), ["ReceiveTest.test_resume_through_the_redirect"]),
            ("범위를 확인하지 않는다", lambda: src(dl, "body_start", "if not re.fullmatch(", "if False and not re.fullmatch("), ["ReceiveTest.test_another_size_stops_before_writing"]),
            ("알린 길이를 보지 않는다", lambda: src(dl, "body_start", "if not lengths <=", "if False and not lengths <="), ["ReceiveTest.test_longer_responses_are_refused"]),
            ("끝까지 읽지 않는다", lambda: src(dl, "receive", "n == spec.size and r.read(1)", "False"), ["ReceiveTest.test_longer_responses_are_refused"]),
            ("환경 변수를 무시한다", lambda: src(dl, "opted_out", "flag or", "flag or False and"), ["OfferTest.test_opt_out"]),
            ("묻지 않고 받는다", lambda: src(dl, "offer", "if not (sys.stdin", "if False and not (sys.stdin"), ["OfferTest.test_nobody_to_ask"]),
            ("잠그지 않는다", lambda: mock.patch.object(dl.Part, "lock", lambda s: None), ["ReceiveTest.test_two_windows"]),
            ("기본 색인을 대조하지 않는다", lambda: mock.patch.object(dl.Folder, "matches", lambda *a: True), ["CommandTest.test_default_index_is_checked_every_time"]),
            ("전체 경로를 적는다", lambda: mock.patch.object(dl, "shown", lambda p, full=False: str(p)), ["CommandTest.test_paths_are_shown_only_on_request"]),
        ]
        if posix:
            mutants += [
                ("링크를 따라간다", lambda: mock.patch.object(dl, "linked", lambda st: False), ["FolderTest.test_linked_folders"]),
                ("보통 파일인지 보지 않는다", lambda: src(dl.Folder, "entry", "linked(st) or not stat.S_ISREG(st.st_mode)", "False"), ["FolderTest.test_linked_files", "FolderTest.test_shared_or_special_part"]),
                ("있는 이름을 덮어쓴다", lambda: mock.patch.object(dl.Folder, "link", lambda s, a, b: os.replace(a, b, src_dir_fd=s.fd, dst_dir_fd=s.fd)), ["FolderTest.test_file_that_appears_is_not_replaced"]),
                ("센 뒤의 변경을 보지 않는다", lambda: src(dl.Part, "publish", "stamp(mine) != seal", "False"), ["FolderTest.test_change_after_the_count"]),
                ("바뀐 이름을 지운다", lambda: src(dl.Part, "publish", "mine = self.place.own(spec.name, self.fd)", "try:\n                mine = self.place.own(spec.name, self.fd)\n            except DownloadError:\n                self.place.remove(spec.name)\n                raise"), ["FolderTest.test_contested_destination_is_preserved"]),
                ("지우기 전에 다시 보지 않는다", lambda: src(dl.Folder, "retire", "(moved := self.entry(aside)) is not None and stamp(moved) == stamp(now)", "True"), ["ReceiveTest.test_replaced_part_survives_the_cleanup", "FolderTest.test_destination_taken_during_rollback_is_preserved"]),
                ("돌려놓으며 덮어쓴다", lambda: src(dl.Folder, "retire", "self.link(aside, name)", "self.move(aside, name); return"), ["FolderTest.test_destination_taken_during_rollback_is_preserved"]),
                ("덮어쓰는 이름 바꾸기를 쓴다", lambda: src(dl.Folder, "can_publish", "if not RENAME_KEEPS", "if False"), ["FolderTest.test_systems_whose_rename_replaces_are_refused"]),
                ("잠금 오류를 넘긴다", lambda: src(dl.Part, "lock", 'raise DownloadError("이 디스크', 'e = DownloadError("이 디스크', "실행하세요.\", 2) from None", "실행하세요.\", 2)"), ["FolderTest.test_disks_that_cannot_do_it_safely"]),
                ("폴더가 바뀐 것을 보지 않는다", lambda: mock.patch.object(dl.Folder, "still_here", lambda s: None), ["FolderTest.test_folder_swapped_while_receiving"]),
            ]
        mu.check(self, __name__, mutants)


if __name__ == "__main__":
    unittest.main()
