#!/bin/bash
# Finder에서 열기. --check 는 브라우저와 서버를 켜지 않습니다.
cd "$(dirname "$0")" || exit 1
launch_oyer_web() {
  local candidate
  for candidate in python3 python3.15 python3.14 python3.13 python3.12 python3.11; do
    command -v "$candidate" >/dev/null 2>&1 || continue
    "$candidate" -IBS -c 'import sqlite3,sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1 || continue
    "$candidate" -IBS tools/launch_windows.py "$@"
    return $?
  done
  cat launch/nopython.txt >&2
  return 1
}
launch_oyer_web "$@"
code=$?
case " $* " in *" --check "*) exit "$code" ;; esac
if [ "$code" != 0 ] && [ -t 0 ]; then
  printf '\nEnter 키를 누르면 닫습니다. '
  read -r
fi
exit "$code"
