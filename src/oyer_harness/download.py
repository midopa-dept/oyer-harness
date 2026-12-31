"""배포한 검색 색인 하나를 Hugging Face 에서 내려받고 확인한다. 표준 라이브러리만 쓴다.

주소·크기·SHA-256 은 이 파일에 고정했고 바꾸는 옵션은 없다.
- https 만 쓴다. 넘겨주기(redirect)는 huggingface.co 와 그 하위, *.hf.co(Xet·CDN)로만 따른다.
  포트가 443 이 아니거나 계정이 든 주소는 거부한다.
- 연결할 때마다 이름을 한 번 풀고, 나온 IP 가 모두 공인 주소일 때만 그 IP 로 바로 연결한다. 인증서는 원래 이름으로 확인한다.
  프록시가 이름을 풀면 이 검사를 할 수 없으므로 프록시 설정은 쓰지 않는다.
- 링크를 따라가지 않는다. 잠근 '.part' 하나를 연 채로 받고 세고, 전체 SHA-256 이 맞을 때만 제 이름을 붙인다. 다르면 지운다.
- 이미 있는 파일은 덮어쓰지도 지우지도 않는다. 작업하는 사이 남의 것으로 바뀐 이름도 그대로 둔다. 기본 폴더의 색인은 켤 때마다 크기와 SHA-256 을 확인한다.
- 자동으로 권하는 것은 --no-download 나 OYER_NO_AUTO_DOWNLOAD=1 로 끈다.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import errno
import functools
import hashlib
import http.client
import ipaddress
import operator
import os
import re
import secrets
import shutil
import socket
import ssl
import stat
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from . import __version__

PAGE = "https://huggingface.co/datasets/midopa-dept/oyer-lex-db"
OPT_OUT = "OYER_NO_AUTO_DOWNLOAD"
CHUNK = 1 << 20
TIMEOUT = 30
CONNECT = 10                # IP 하나에 연결을 기다리는 초
BACKOFF = (1, 2, 4, 8)      # 나아가지 못한 시도 사이에 쉬는 초
FORWARD = 8 << 20           # 이만큼은 받아야 나아간 것으로 치고 시도 횟수를 되돌린다
SPARE = 64 << 20            # 색인 말고 남겨 둘 디스크 여유
MAC_CA = Path("/etc/ssl/cert.pem")


@dataclasses.dataclass(frozen=True)
class Spec:
    url: str
    name: str
    size: int
    sha256: str


RELEASE = Spec(PAGE + "/resolve/main/v1.1.0/legal_search_20270101-c.db", "legal_search_20270101-c.db", 1_489_920_000,
               "e3721f5acf75f60fb24834767bc38c2448fa2a88148fd94d17e1ffb593ee1b5a")


class DownloadError(Exception):
    """code: 1 받은 것이나 주소를 믿을 수 없음, 2 이 기기의 설정, 3 다시 하면 이어받음."""

    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


# ---------- 주소와 연결 ----------


def check_url(url: str) -> str:
    """고정한 주소와 넘겨받은 주소가 모두 지나는 검사."""
    try:
        u = urlsplit(url)
        host, port = (u.hostname or "").lower(), u.port
    except ValueError:
        raise DownloadError("내려받을 주소가 올바르지 않습니다.") from None
    if u.scheme != "https":
        raise DownloadError("https 가 아닌 주소로는 내려받지 않습니다.")
    if u.username is not None or u.password is not None or port not in (None, 443):
        raise DownloadError("계정이나 다른 포트가 든 주소로는 내려받지 않습니다.")
    if not host.isascii() or host != "huggingface.co" and not host.endswith((".huggingface.co", ".hf.co")):
        raise DownloadError("Hugging Face 가 아닌 곳으로 넘겨져 멈췄습니다.")
    return url


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)  # Range 머리글을 그대로 넘긴다


def tls_context() -> ssl.SSLContext:
    """검증은 끄지 않는다. python.org 의 macOS 판에는 인증서 묶음이 없을 수 있어 그때만 운영체제의 묶음을 읽는다."""
    ctx = ssl.create_default_context()
    ctx.set_alpn_protocols(["http/1.1"])
    if sys.platform == "darwin" and not ctx.cert_store_stats()["x509_ca"] and MAC_CA.is_file():
        ctx.load_verify_locations(MAC_CA)
    return ctx


def public(address: str) -> bool:
    """인터넷의 공인 주소인가. 내부망·루프백·링크 로컬·멀티캐스트·예약 주소와 그것을 감싼 IPv6 주소는 아니다."""
    try:
        ip = ipaddress.ip_address(address.partition("%")[0])
    except ValueError:
        return False
    if ip.version == 6:
        inner = ip.ipv4_mapped or (ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF) if ip in NAT64 else None)
        if inner is None and (ip not in GLOBAL6 or ip.sixtofour or ip.teredo):
            return False
        ip = inner or ip
    return ip.is_global and not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified)


NAT64, GLOBAL6 = ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("2000::/3")


def resolve(host: str) -> list[tuple]:
    """이름을 한 번 푼다. 하나라도 공인 주소가 아니면 모두 거부한다."""
    try:
        found = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except UnicodeError:
        raise DownloadError("내려받을 주소가 올바르지 않습니다.") from None
    if not found or not all(public(a[4][0]) for a in found):
        raise DownloadError("받는 곳의 이름이 인터넷 주소가 아닌 곳을 가리켜 멈췄습니다. 공용 와이파이의 로그인 화면, VPN, 보안 프로그램을 확인하고 다시 실행하세요.", 2)
    return found


def dial(host: str, timeout: float) -> socket.socket:
    """검사한 IP 로 바로 연결한다. 여기서 이름을 다시 풀지 않으므로 그사이 DNS 답이 바뀌어도 소용없다."""
    error: OSError = ConnectionError("주소가 없다")
    for family, kind, proto, _, address in resolve(host):
        sock = None
        try:
            sock = socket.socket(family, kind, proto)
            sock.settimeout(min(timeout, CONNECT))
            sock.connect(address)
            sock.settimeout(timeout)
            return sock
        except OSError as e:
            error = e
            if sock is not None:
                sock.close()
    raise error


class Direct(http.client.HTTPSConnection):
    """검사한 공인 IP 로 연결하고 SNI 와 인증서는 원래 이름으로 확인한다."""

    def __init__(self, host, *, context, timeout=TIMEOUT, **kw):
        super().__init__(host, context=context, timeout=timeout, **kw)
        self.tls = context

    def connect(self):
        sock = dial(self.host, self.timeout)
        try:
            self.sock = self.tls.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise


class Https(urllib.request.HTTPSHandler):
    def __init__(self):
        self.tls = tls_context()
        super().__init__(context=self.tls)

    def https_open(self, req):
        return self.do_open(Direct, req, context=self.tls)


def make_opener(https=None) -> urllib.request.OpenerDirector:
    """http·ftp·file·프록시 처리기를 넣지 않는다. https 는 시험이 전송만 갈아 끼울 때 준다."""
    opener = urllib.request.OpenerDirector()
    for h in (https or Https(), Redirect(), urllib.request.HTTPDefaultErrorHandler(), urllib.request.HTTPErrorProcessor(), urllib.request.UnknownHandler()):
        opener.add_handler(h)
    return opener


# ---------- 화면 ----------


def mb(n: int) -> str:
    return f"{n / 1e6:,.0f} MB"


class Progress:
    """터미널에서는 한 줄을 고쳐 쓰고, 파일로 넘기면 10%마다 한 줄씩 적는다."""

    def __init__(self, word: str, total: int, start: int = 0, out=None):
        self.word, self.total, self.first = word, total, start
        self.out = out or sys.stdout
        self.live = self.out.isatty()
        self.began, self.last, self.step = time.monotonic(), -1.0, start * 10 // total

    def __call__(self, n: int) -> None:
        now = time.monotonic()
        if self.live:
            if now - self.last < 0.5 and n < self.total:
                return
            self.last = now
        elif n * 10 // self.total == self.step:
            return
        self.step = n * 10 // self.total
        text = f"{self.word} {n * 100 // self.total:3d}%  {mb(n)} / {mb(self.total)}"
        speed = (n - self.first) / max(now - self.began, 0.001)
        if n < self.total and speed > 0 and now - self.began > 2:
            left = int((self.total - n) / speed)
            text += f"  남은 시간 약 {left // 60}분 {left % 60:02d}초"
        print(f"\r{text:<70}" if self.live else text, end="" if self.live else "\n", file=self.out, flush=True)

    def close(self) -> None:
        if self.live and self.last >= 0:
            print(file=self.out, flush=True)


# ---------- 폴더와 파일 ----------

# 폴더를 연 채로 그 안의 이름만 다룰 수 있는가(macOS·Linux). Windows 에서는 경로로 다루고 앞뒤로 확인한다
AT = hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY") and {os.open, os.stat, os.link, os.unlink, os.rename} <= os.supports_dir_fd
RENAME_KEEPS = os.name == "nt"  # 이름 바꾸기가 이미 있는 이름을 덮어쓰지 않는가. POSIX 는 덮어쓴다
BUSY = {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}
NO_LINK = {getattr(errno, n) for n in ("EPERM", "ENOTSUP", "EOPNOTSUPP", "ENOSYS", "EINVAL", "EMLINK") if hasattr(errno, n)}
LOCK_AT = 2_000_000_000     # 자료가 닿지 않는 자리. Windows 의 잠금은 그 바이트를 읽지도 못하게 한다


def flags(*names: str) -> int:
    return functools.reduce(operator.or_, (getattr(os, n, 0) for n in names))


def linked(st: os.stat_result) -> bool:
    """심볼릭 링크, 또는 다른 곳을 가리키는 Windows 의 재분석 지점(정션 따위). OneDrive 의 표시는 여기에 들지 않는다."""
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_reparse_tag", 0) & 0x20000000)


def same(a: os.stat_result, b: os.stat_result) -> bool:
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def stamp(st: os.stat_result) -> tuple:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def digest_fd(fd: int, total: int, word: str = "확인 중") -> str:
    h, n = hashlib.sha256(), 0
    show = Progress(word, max(total, 1))
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        while b := os.read(fd, CHUNK):
            h.update(b)
            show(min(n := n + len(b), show.total))
    finally:
        show.close()
    return h.hexdigest()


def intact(fd: int, spec: Spec) -> tuple | None:
    """연 파일의 크기와 SHA-256 이 고정한 값과 같고 세는 동안 바뀌지 않았으면 그때의 표시를, 아니면 None 을 준다."""
    before = os.fstat(fd)
    if before.st_size != spec.size or digest_fd(fd, spec.size) != spec.sha256 or stamp(os.fstat(fd)) != stamp(before):
        return None
    return stamp(before)


class Folder:
    """색인을 둘 폴더. 폴더와 그 위의 링크를 거부하고, 안의 이름도 링크를 따라가지 않고 연다."""

    def __init__(self, path, *, create: bool = False):
        self.path, self.fd = self.walk(Path(os.path.abspath(path)), create), None
        if AT:
            self.fd = os.open(self.path, flags("O_RDONLY", "O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC"))
        self.id = os.fstat(self.fd) if AT else os.lstat(self.path)
        try:
            self.still_here()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def walk(path: Path, create: bool) -> Path:
        """맨 위부터 하나씩 본다. 운영체제가 둔 링크(관리자 소유, macOS 의 /tmp 따위)만 따라간다."""
        here = Path(path.anchor)
        for left, name in reversed(list(enumerate(reversed(path.parts[1:])))):
            here = here / name
            try:
                st = os.lstat(here)
            except FileNotFoundError:
                if not create:
                    raise
                with contextlib.suppress(FileExistsError):
                    os.mkdir(here)
                st = os.lstat(here)
            if linked(st):
                if os.name == "nt" or st.st_uid != 0 or left == 0:
                    raise DownloadError(f"'{name}' 폴더가 링크입니다. 링크가 아닌 실제 폴더를 쓰세요.", 2)
                here = Path(os.path.realpath(here))
            elif not stat.S_ISDIR(st.st_mode):
                raise DownloadError(f"'{name}' 은 폴더가 아닙니다.", 2)
        return here

    def still_here(self) -> None:
        now = os.lstat(self.path)
        if linked(now) or not same(now, self.id):
            raise DownloadError("작업하는 동안 폴더가 바뀌어 멈췄습니다. 다시 실행하세요.", 2)

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def at(self, name: str) -> tuple:
        return (name, {"dir_fd": self.fd}) if AT else (self.path / name, {})

    def entry(self, name: str) -> os.stat_result | None:
        """그 이름이 지금 가리키는 보통 파일. 없으면 None, 링크나 폴더면 멈춘다."""
        where, kw = self.at(name)
        try:
            st = os.stat(where, follow_symlinks=False, **kw)
        except FileNotFoundError:
            return None
        if linked(st) or not stat.S_ISREG(st.st_mode):
            raise DownloadError(f"{name} 이 보통 파일이 아닙니다(링크나 폴더). 지우지 않았습니다. 다른 곳으로 옮기고 다시 실행하세요.", 2)
        if AT:
            return st
        fd = os.open(where, flags("O_RDONLY", "O_BINARY", "O_NOINHERIT"))  # Windows 의 lstat 와 fstat 는 번호가 다를 수 있어 fstat 끼리 견준다
        try:
            return os.fstat(fd)
        finally:
            os.close(fd)

    def open(self, name: str, *, create: bool = False) -> int:
        """링크를 따라가지 않고 연다. 연 것이 그 이름의 파일이 맞는지 확인한다."""
        self.still_here()
        self.entry(name)
        where, kw = self.at(name)
        mode = ("O_RDWR", "O_CREAT") if create else ("O_RDONLY",)
        fd = os.open(where, flags(*mode, "O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC", "O_BINARY", "O_NOINHERIT"), 0o600, **kw)
        try:
            self.own(name, fd)
        except BaseException:
            os.close(fd)
            raise
        return fd

    def own(self, name: str, fd: int) -> os.stat_result:
        """그 이름이 아직 연 파일을 가리키는가."""
        st, now = os.fstat(fd), self.entry(name)
        if now is None or not same(st, now):
            raise DownloadError(f"작업하는 동안 {name} 이 바뀌어 멈췄습니다. 그 이름의 파일은 지우지 않았습니다. 다시 실행하세요.", 2)
        return st

    def remove(self, name: str) -> None:
        where, kw = self.at(name)
        os.unlink(where, **kw)

    def move(self, name: str, new: str) -> None:
        (old, _), (to, _) = self.at(name), self.at(new)
        os.rename(old, to, **({"src_dir_fd": self.fd, "dst_dir_fd": self.fd} if AT else {}))

    def retire(self, name: str, mine: os.stat_result) -> None:
        """그 이름이 우리 파일일 때만 지운다. 남의 것으로 바뀌었으면 그대로 두고 멈춘다.

        이름을 보고 지우는 사이에도 바뀔 수 있다. 그래서 아무도 모르는 이름으로 옮겨 놓고 다시 본 뒤에 지운다."""
        now = self.entry(name)
        # Windows에서는 닫으면서 잠금이 풀린다. 그 뒤 같은 번호에 새로 쓴 내용은 지우지 않는다.
        if now is None or not same(mine, now) or now.st_size != mine.st_size:
            raise DownloadError(f"작업하는 동안 {name} 이 바뀌어 멈췄습니다. 그 이름의 파일은 지우지 않았습니다. 다시 실행하세요.", 2)
        aside = f".oyer-{secrets.token_hex(8)}.tmp"
        self.move(name, aside)
        with contextlib.suppress(DownloadError):  # 링크나 폴더도 우리 것이 아니다
            if (moved := self.entry(aside)) is not None and stamp(moved) == stamp(now):
                return self.remove(aside)
        try:  # 옮긴 것이 남의 것이다. 그사이 또 생긴 이름을 덮어쓰지 않고 돌려놓는다
            if AT:
                self.link(aside, name)
                self.remove(aside)
            else:
                self.move(aside, name)
        except OSError:
            raise DownloadError(f"작업하는 동안 {name} 이 바뀌어 멈췄습니다. 그 파일은 지우지 않고 {aside} 이라는 이름으로 남겨 두었습니다.", 2) from None
        raise DownloadError(f"작업하는 동안 {name} 이 바뀌어 멈췄습니다. 그 이름의 파일은 지우지 않았습니다. 다시 실행하세요.", 2)

    def link(self, name: str, new: str) -> None:
        """새 이름을 붙인다. 이미 있으면 FileExistsError 이고 있던 것은 그대로다."""
        os.link(name, new, src_dir_fd=self.fd, dst_dir_fd=self.fd, follow_symlinks=False)

    def can_publish(self) -> None:
        """덮어쓰지 않고 이름을 붙일 수 있는 디스크인지 받기 전에 본다. 일부 USB 디스크(exFAT)와 네트워크 폴더에서는 안 된다."""
        if not AT:
            if not RENAME_KEEPS:
                raise DownloadError("이 운영체제에서는 색인을 안전하게 저장할 수 없습니다. 브라우저로 받아 넣으세요.", 2)
            return
        a, b = (f".oyer-{secrets.token_hex(8)}.tmp" for _ in "ab")
        os.close(os.open(a, flags("O_WRONLY", "O_CREAT", "O_EXCL", "O_NOFOLLOW", "O_CLOEXEC"), 0o600, dir_fd=self.fd))
        try:
            self.link(a, b)
            self.remove(b)
        except OSError as e:
            if e.errno in NO_LINK:
                raise DownloadError("이 디스크에는 안전하게 저장할 수 없습니다. 압축을 푼 폴더를 컴퓨터의 내장 디스크로 옮기고 다시 실행하세요.", 2) from None
            raise
        finally:
            self.remove(a)

    def matches(self, spec: Spec) -> bool:
        fd = self.open(spec.name)
        try:
            return intact(fd, spec) is not None
        finally:
            os.close(fd)


class Part:
    """받는 중인 파일 하나. 연 채로 잠그고, 받기·세기·이름 붙이기를 모두 이 손잡이로 한다."""

    def __init__(self, place: Folder, name: str):
        self.place, self.name = place, name
        self.fd: int | None = place.open(name, create=True)
        try:
            self.lock()
            st = place.own(name, self.fd)  # 잠그기를 기다리는 사이 앞의 창이 이름을 바꿨을 수 있다
            if st.st_nlink != 1 or AT and st.st_uid != os.geteuid():
                raise DownloadError(f"{name} 을 다른 이름이나 다른 사용자와 함께 쓰고 있습니다. 다른 곳으로 옮기고 다시 실행하세요.", 2)
        except BaseException:
            self.close()
            raise

    def lock(self) -> None:
        """두 창이 같은 파일에 쓰지 못하게 한다. 프로그램이 죽으면 운영체제가 잠금을 푼다."""
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(self.fd, LOCK_AT, os.SEEK_SET)
                msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            if e.errno in BUSY:
                raise DownloadError("다른 창에서 이미 내려받고 있습니다. 그 창이 끝난 뒤 다시 여세요.", 2) from None
            raise DownloadError("이 디스크에서는 파일을 잠글 수 없습니다. 압축을 푼 폴더를 컴퓨터의 내장 디스크로 옮기고 다시 실행하세요.", 2) from None

    def size(self) -> int:
        return os.fstat(self.fd).st_size

    def cut(self, n: int) -> None:
        os.ftruncate(self.fd, n)

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def discard(self) -> None:
        """우리가 연 파일이 맞을 때만 지운다."""
        self.cut(0)
        mine = self.place.own(self.name, self.fd)
        if not AT:
            self.close()  # Windows 는 연 파일을 옮기거나 지우지 못한다
        self.place.retire(self.name, mine)

    def publish(self, spec: Spec, seal: tuple, sleep) -> None:
        """검사를 마친 파일에 제 이름을 붙인다. 그 이름이 이미 있으면 실패하고, 붙인 뒤에도 같은 파일인지 다시 본다.

        붙인 이름이 남의 것으로 바뀌었으면 아무것도 지우지 않고 멈춘다. 받은 '.part' 도 남으므로 다시 받지 않아도 된다."""
        self.place.still_here()
        self.place.own(self.name, self.fd)
        try:
            if AT:
                self.place.link(self.name, spec.name)
                mine = self.place.own(spec.name, self.fd)
                if stamp(mine) != seal:
                    self.place.retire(spec.name, mine)
                    raise DownloadError("확인한 뒤에 파일이 바뀌어 멈췄습니다. 다시 실행하세요.")
                self.place.retire(self.name, mine)
                os.fsync(self.place.fd)
            else:
                self.close()  # 연 채로는 이름을 바꾸지 못한다. 그 틈은 바꾼 뒤 전체를 다시 세어 메운다
                self.rename(spec.name, sleep)
                if not self.place.matches(spec):
                    raise DownloadError(f"확인한 뒤에 파일이 바뀌었습니다. {spec.name} 을 다른 곳으로 옮기고 다시 실행하세요.")
        except FileExistsError:
            raise DownloadError(f"{spec.name} 이 그사이 생겼습니다. 덮어쓰지 않습니다.", 2) from None

    def rename(self, new: str, sleep) -> None:
        """Windows 의 백신이 잠깐 잡고 있으면 조금 기다린다."""
        for wait in (0.5, 1, 2, None):
            try:
                return os.rename(self.place.path / self.name, self.place.path / new)
            except PermissionError:
                if wait is None:
                    raise DownloadError("받은 파일의 이름을 바꾸지 못했습니다. 잠시 뒤 다시 실행하세요. 다시 받지는 않습니다.", 3) from None
                sleep(wait)


# ---------- 받기 ----------

CHANGED = "서버의 파일이 이 버전이 쓰는 색인과 다릅니다. 새 버전이 있는지 확인하세요."


def body_start(r, have: int, spec: Spec) -> int:
    """응답이 쓸 자리. 머리글이 고정한 크기와 다르면 받기 전에 멈춘다."""
    lengths = {x.strip() for x in r.headers.get_all("Content-Length", [])}
    if r.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise DownloadError("압축된 응답이 와서 멈췄습니다.")
    if r.status == 206 and have:
        if not re.fullmatch(rf"bytes {have}-{spec.size - 1}/{spec.size}", r.headers.get("Content-Range", "").strip()):
            raise DownloadError(CHANGED)
        start = have
    elif r.status == 200:
        start = 0
    else:
        raise DownloadError(f"예상하지 않은 응답입니다(HTTP {r.status}).")
    if not lengths <= {str(spec.size - start)}:
        raise DownloadError(CHANGED)
    return start


def receive(part: Part, spec: Spec, opener) -> None:
    """한 번 이어받는다. 끊기면 OSError 나 HTTPException 이고 받은 만큼 '.part' 에 남는다."""
    have = part.size()
    headers = {"User-Agent": f"oyer-harness/{__version__}", "Accept-Encoding": "identity"}
    if have:
        headers["Range"] = f"bytes={have}-"
    with opener.open(urllib.request.Request(check_url(spec.url), headers=headers), timeout=TIMEOUT) as r:
        n = start = body_start(r, have, spec)
        part.cut(n)
        show = Progress("받는 중", spec.size, n)
        try:
            with open(part.fd, "r+b", closefd=False) as f:
                f.seek(n)
                while n < spec.size and (b := r.read(min(CHUNK, spec.size - n))):
                    f.write(b)
                    show(n := n + len(b))
                f.flush()
                os.fsync(f.fileno())
        finally:
            show.close()
        if n == spec.size and r.read(1):  # 길이를 알리지 않은 응답이 더 길다
            part.cut(start)
            raise DownloadError(CHANGED)
    if n < spec.size:
        raise ConnectionError("받다가 끊겼다")


OFFLINE = "인터넷에 연결하지 못했거나 연결이 끊겼습니다. 받은 부분은 남겨 두었습니다. 다시 실행하면 이어받습니다."
PROXY = " 이 프로그램은 회사나 학교의 프록시를 쓰지 않습니다. 그런 네트워크라면 브라우저로 받아 넣으세요."


def explain(e: BaseException) -> DownloadError | None:
    """다시 해도 소용없는 까닭이면 그 설명을, 다시 해 볼 일이면 None 을 준다."""
    if isinstance(e, urllib.error.HTTPError):
        code = e.code
        e.close()
        if code == 429 or code >= 500:
            return None
        if 300 <= code < 400:
            return DownloadError("허용하지 않는 주소로 넘겨져 멈췄습니다.")
        return DownloadError(f"파일을 받을 수 없습니다(HTTP {code}). 배포 페이지를 확인하세요.")
    why = e.reason if isinstance(e, urllib.error.URLError) else e
    if isinstance(why, ssl.SSLCertVerificationError):
        return DownloadError("서버 인증서를 확인하지 못해 멈췄습니다. 기기의 날짜와 시각, 보안 프로그램, 회사나 학교의 네트워크 설정을 확인하세요.", 2)
    if isinstance(why, OSError) and why.errno in (errno.ENOSPC, errno.EDQUOT if hasattr(errno, "EDQUOT") else errno.ENOSPC):
        return DownloadError("디스크 공간이 모자랍니다. 공간을 비우고 다시 실행하면 이어받습니다.", 2)
    if why is e and isinstance(why, (PermissionError, IsADirectoryError, NotADirectoryError)):  # 연결이 막힌 것은 URLError 로 온다
        return DownloadError("이 폴더에 파일을 쓸 수 없습니다. 압축을 푼 폴더를 문서나 다운로드 폴더로 옮기세요.", 2)
    return None


def download(folder, *, spec: Spec = RELEASE, opener=None, sleep=time.sleep) -> tuple[Path, str]:
    """(색인 경로, 'kept'|'downloaded'). 실패하면 DownloadError."""
    name = spec.name + ".part"
    try:
        with Folder(folder, create=True) as place:
            if (there := place.entry(spec.name)) is not None:
                if not place.matches(spec):
                    raise DownloadError(wrong_file(spec, there.st_size))
                if (left := place.entry(name)) is not None and same(left, there):
                    place.retire(name, there)  # 이름을 붙인 직후 멈춰 남은 같은 파일의 옛 이름
                return place.path / spec.name, "kept"
            place.can_publish()
            part = Part(place, name)
            try:
                if part.size() > spec.size:
                    part.cut(0)
                fetch_all(part, spec, opener, sleep)
                if (seal := intact(part.fd, spec)) is None:
                    part.discard()
                    raise DownloadError("받은 파일의 SHA-256 이 다릅니다. 받은 파일을 지웠습니다. 다시 실행하면 처음부터 받습니다.")
                part.publish(spec, seal, sleep)
            finally:
                with contextlib.suppress(DownloadError, OSError):
                    if part.fd is not None and part.size() == 0:
                        part.discard()  # 받은 것이 없으면 빈 파일을 남기지 않는다
                part.close()
            return place.path / spec.name, "downloaded"
    except OSError as e:
        raise explain(e) or DownloadError(f"파일을 다루지 못했습니다({type(e).__name__}).", 2) from None


def fetch_all(part: Part, spec: Spec, opener, sleep) -> None:
    tries, mark = 0, part.size()
    while part.size() < spec.size:
        need = spec.size - part.size() + SPARE
        if shutil.disk_usage(part.place.path).free < need:
            raise DownloadError(f"디스크 공간이 모자랍니다. {mb(need)} 이상 비운 뒤 다시 실행하세요.", 2)
        try:
            opener = opener or make_opener()
            receive(part, spec, opener)
        except (OSError, http.client.HTTPException) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 416 and part.size():
                e.close()
                part.cut(0)  # 서버가 이 자리를 모른다. 처음부터 받는다
            elif stop := explain(e):
                raise stop from None
            if part.size() - mark >= FORWARD:
                tries, mark = 0, part.size()
            if tries == len(BACKOFF):
                raise DownloadError(OFFLINE + (PROXY if urllib.request.getproxies().get("https") else ""), 3) from None
            sleep(BACKOFF[tries])
            tries += 1


# ---------- 이미 있는 색인 ----------


OLD_SIZE = 1_299_222_528  # 1.0.0–1.0.3 이 받던 색인


def wrong_file(spec: Spec, size: int) -> str:
    if spec.name == RELEASE.name and size == OLD_SIZE != spec.size:
        return (f"{spec.name} 이 앞 판(1.0.x)의 색인입니다. 이 판은 시행일 기준으로 다시 받은 새 색인을 씁니다. "
                "지우지 않았습니다. 다른 폴더로 옮기고 다시 실행하면 새로 받습니다.")
    return (f"{spec.name} 이 이미 있지만 배포한 파일과 다릅니다(크기 {size:,}바이트, 배포한 파일은 {spec.size:,}바이트). "
            "덜 옮겨졌거나 다른 버전의 색인일 수 있습니다. 지우지 않았습니다. 다른 폴더로 옮기고 다시 실행하면 새로 받습니다.")


def verify(folder, spec: Spec = RELEASE) -> bool | None:
    """배포 이름의 파일이 배포한 것과 같은가. 없으면 None. 접속하지 않는다."""
    try:
        with Folder(folder) as place:
            return None if place.entry(spec.name) is None else place.matches(spec)
    except (FileNotFoundError, NotADirectoryError):
        return None


def default_index(folder, *, no_download: bool = False, check_only: bool = False, spec: Spec = RELEASE, **kw) -> Path | None:
    """기본 폴더에서 쓸 색인. 배포 이름의 파일만 보고, 켤 때마다 크기와 SHA-256 을 확인한다. 못 쓰면 까닭을 알리고 None 을 준다."""
    try:
        for p in find_indexes(folder):
            if p.name != spec.name:
                print(f"{p.name} 은 배포한 색인이 아니어서 자동으로 쓰지 않습니다. 직접 만든 색인은 OYER_WEB_INDEX 나 --index 로 지정하세요.", flush=True)
        state = verify(folder, spec)
        if state is False:
            print(wrong_file(spec, (Path(folder) / spec.name).lstat().st_size), flush=True)
            return None
    except DownloadError as e:
        print(e, flush=True)
        return None
    except OSError as e:
        print(f"검색 색인을 읽지 못했습니다({type(e).__name__}).", flush=True)
        return None
    if state:
        return Path(folder) / spec.name
    if check_only:
        print("검색 색인이 없습니다.\n" + by_hand(folder, spec), flush=True)
        return None
    return offer(folder, no_download=no_download, spec=spec, **kw)


# ---------- 권하기 ----------


def home() -> Path:
    """압축을 푼 폴더. 설치해서 쓰면 지금 폴더."""
    root = Path(__file__).resolve().parents[2]
    return root if (root / "start-mac.command").is_file() else Path.cwd()


def default_folder() -> Path:
    return home() / "data"


def shown(path, full: bool = False) -> str:
    """화면에 적을 경로. 계정 이름이 드러나지 않게 압축을 푼 폴더 아래만 적고, 그 밖은 마지막 이름만 적는다."""
    path = Path(path)
    if full:
        return str(path)
    for base in (home(), Path(os.path.realpath(home()))):
        with contextlib.suppress(ValueError):
            return path.relative_to(base).as_posix()
    return path.name


def find_indexes(folder) -> list[Path]:
    return sorted(Path(folder).glob("legal_search*.db"))


def opted_out(flag: bool = False, env=os.environ) -> bool:
    return flag or env.get(OPT_OUT, "").strip().lower() not in ("", "0", "false", "no", "off")


def by_hand(folder, spec: Spec = RELEASE, full: bool = False) -> str:
    where = "압축을 푼 폴더 안의 data" if not full and Path(folder) == default_folder() else shown(folder, full)
    return f"직접 받으려면 {PAGE}/tree/main/v1.1.0 에서 {spec.name} 을 받아 {where} 폴더에 넣으세요."


def offer(folder, *, no_download: bool = False, spec: Spec = RELEASE, opener=None, ask=input, tty=None, sleep=time.sleep) -> Path | None:
    """색인이 없을 때 한 번 묻고 받는다. 사람이 답할 수 없는 자리(CI·배경 실행)에서는 받지 않는다."""
    if opted_out(no_download):
        print("검색 색인이 없습니다. 자동 내려받기는 꺼져 있습니다.\n" + by_hand(folder, spec), flush=True)
        return None
    if not (sys.stdin is not None and sys.stdin.isatty() if tty is None else tty):
        print("검색 색인이 없습니다. 실행 파일을 두 번 누르거나 터미널에서 oyer download-db 를 실행하세요.\n" + by_hand(folder, spec), flush=True)
        return None
    have = 0
    with contextlib.suppress(OSError):
        have = (Path(folder) / (spec.name + ".part")).lstat().st_size
    print(f"처음 한 번 법령·판례 검색 색인이 필요합니다.\n  파일: {spec.name} ({mb(spec.size)}{f', {mb(have)} 받아 둠' if have else ''})\n"
          f"  받는 곳: Hugging Face midopa-dept/oyer-lex-db\n  넣을 곳: {shown(folder)} 폴더", flush=True)
    try:
        if ask("지금 받을까요? Enter 키를 누르면 받습니다. 받지 않으려면 n 을 누르세요. ").strip().lower() not in ("", "y", "yes", "예", "네", "ㅛ"):
            print("받지 않았습니다.\n" + by_hand(folder, spec), flush=True)
            return None
        path, _ = download(folder, spec=spec, opener=opener, sleep=sleep)
    except (KeyboardInterrupt, EOFError):
        print("\n중단했습니다. 다시 실행하면 이어받습니다.", flush=True)
        return None
    except DownloadError as e:
        print(f"{e}\n{by_hand(folder, spec)}", flush=True)
        return None
    print("내려받기와 SHA-256 확인을 마쳤습니다.", flush=True)
    return path


# ---------- 명령줄 ----------


def add_arguments(parser) -> None:
    parser.add_argument("--dir", type=Path, help="색인을 넣을 폴더. 없으면 압축을 푼 폴더(설치판은 지금 폴더)의 data")
    parser.add_argument("--show-path", action="store_true", help="파일의 전체 경로를 적는다. 계정 이름이 드러날 수 있다")
    parser.add_argument("--verify", action="store_true", help="접속하지 않고 이미 있는 파일의 크기와 SHA-256 만 확인한다")


def run(args, *, spec: Spec = RELEASE, opener=None, sleep=time.sleep) -> int:
    folder = args.dir or default_folder()
    try:
        if args.verify:
            ok = verify(folder, spec)
            print(f"{shown(folder / spec.name, args.show_path)}: " + {True: "배포한 파일과 같습니다.", False: "배포한 파일과 다릅니다.", None: "파일이 없습니다."}[ok])
            return 0 if ok else 1
        path, state = download(folder, spec=spec, opener=opener, sleep=sleep)
    except KeyboardInterrupt:
        print("\n중단했습니다. 다시 실행하면 이어받습니다.", file=sys.stderr)
        return 3
    except DownloadError as e:
        print(f"{e}\n{by_hand(folder, spec, args.show_path)}", file=sys.stderr)
        return e.code
    except OSError as e:
        print(f"파일을 읽지 못했습니다({type(e).__name__}).", file=sys.stderr)
        return 2
    print(f"{'이미 있습니다. SHA-256 이 맞습니다' if state == 'kept' else '내려받기와 SHA-256 확인을 마쳤습니다'}: {shown(path, args.show_path)}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="배포한 검색 색인을 내려받고 SHA-256 을 확인한다", allow_abbrev=False)
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
