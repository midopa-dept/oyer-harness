"""Loopback readiness check. Refuse redirects and unrelated local applications."""
import argparse
import http.client
import json
import time
import webbrowser

FREE, OURS, OTHERS = 0, 10, 11


def probe(port, timeout=1):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        try:
            conn.connect()
        except ConnectionRefusedError:
            return FREE
        conn.request("GET", "/api/health")
        reply = conn.getresponse()
        if reply.status == 200:
            body = json.loads(reply.read(4096))
            if (isinstance(body, dict) and body.get("ok") is True
                    and body.get("app") == "oyer-harness-web" and body.get("index_loaded") is True):
                return OURS
    except (OSError, ValueError, RecursionError, http.client.HTTPException):
        pass
    finally:
        conn.close()
    return OTHERS


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("port", type=int)
    parser.add_argument("--free", action="store_true")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("포트는 1~65535 사이여야 합니다.")
    if args.free:
        return probe(args.port)
    end = time.monotonic() + 30
    while time.monotonic() < end:
        if probe(args.port) == OURS:
            if args.open:
                webbrowser.open(f"http://127.0.0.1:{args.port}/")
            return 0
        time.sleep(0.3)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
