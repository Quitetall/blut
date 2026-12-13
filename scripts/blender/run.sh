#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# The blender: adversarial robustness scenarios for the host queue
# (docs/BLENDER.md, S7-blender).
#
#   run.sh --list                      name every scenario, its tier and invariant
#   run.sh [--tier ci|host|all] [--out DIR] [NAME...]
#
# Each scenario runs a blut binary ($BLUT_BIN, else the engine CLI example,
# target/{debug,release}/examples/blut_cli) against scratch state under $TMPDIR, writes
# <DIR>/<scenario>.jsonl (one record) and <DIR>/summary.json. --tier ci (the
# default) needs no systemd; --tier host also starts transient user units named
# blut-cmd-blender-*, stops them by name, and touches no runner, slice, unit
# file or the real queue. Names select scenarios regardless of tier.
#
# Before a host run it waits while the host is busy (load1 > 64 or
# MemAvailable < 8 GiB), as builds do; BLENDER_NO_GATE=1 skips the wait.
#
# Exit codes: 0 every scenario passed, was skipped, or failed only on a filed
# defect (status known); 1 a scenario failed; 2 usage or no blut binary.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${BLENDER_PYTHON:-python3}

usage() {
  sed -n '3,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

tier=ci
args=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --tier) tier=${2:-}; shift ;;
    --tier=*) tier=${1#--tier=} ;;
  esac
  shift
done

host_busy() {
  local load mem
  load=$(cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo 0)
  mem=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null || echo 99)
  [ "${load%.*}" -gt 64 ] || [ "$mem" -lt 8 ]
}

if [ "$tier" != ci ] && [ "${BLENDER_NO_GATE:-0}" != 1 ] && [ -r /proc/loadavg ]; then
  waited=0
  while host_busy; do
    if [ "$waited" -ge "${BLENDER_GATE_WAIT:-3600}" ]; then
      echo "run.sh: the host stayed busy for ${waited}s; not starting" >&2
      exit 1
    fi
    echo "run.sh: host busy ($(cut -d' ' -f1 /proc/loadavg) load1); waiting" >&2
    sleep 30
    waited=$((waited + 30))
  done
fi

exec "$PY" "$here/blender.py" "${args[@]}"
