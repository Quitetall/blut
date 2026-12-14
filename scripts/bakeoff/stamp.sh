#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# stamp.sh FILE -- CMD [ARGS...]: record when CMD starts, the cgroup and unit
# it runs in and that unit's limits, then become CMD (exec, so signals and the
# exit status are CMD's own). Both arms of the bake-off (docs/BAKEOFF.md) put
# it between the wrapper and the job, so "start" means the same thing in each:
# the moment the wrapper let the job run.
#
# FILE: line 1 the start in unix ms, then cgroup=, unit= and the unit's
# Slice, MemoryMax, MemoryHigh, MemorySwapMax, CPUWeight and IOWeight as
# `systemctl --user show` prints them. Reads only; never changes a unit.
f=$1
shift
[ "${1:-}" = -- ] && shift
{
  # Bash's own clock, not `date +%s%3N`: uutils date (Ubuntu 26.04's) prints
  # %3N without its leading zeros, so 12:00:00.024 read as .240.
  now=${EPOCHREALTIME/[.,]/}
  echo "${now%???}"
  cg=$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null | head -1)
  echo "cgroup=$cg"
  unit=""
  IFS=/ read -r -a parts <<<"$cg"
  for p in "${parts[@]}"; do
    case "$p" in *.service | *.scope) unit=$p ;; esac
  done
  echo "unit=$unit"
  if [ -n "$unit" ] && command -v systemctl >/dev/null 2>&1; then
    timeout 5 systemctl --user show "$unit" -p Slice -p MemoryMax -p MemoryHigh -p MemorySwapMax \
      -p CPUWeight -p IOWeight 2>/dev/null
  fi
} >"$f.tmp" 2>/dev/null && mv -f "$f.tmp" "$f"
exec "$@"
