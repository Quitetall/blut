#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# A `systemctl` stand-in for the supersede tests (S3-supersede), installed
# through $BLUT_SYSTEMCTL. State lives in $BLUT_SHIM_DIR:
#   calls.log         one line per call: `lock=free|held|n/a <arguments>`
#   job               the job id every unit's Description names
#   stopped/<unit>    the unit was stopped (reads inactive)
#   stop-delay        if present, seconds `stop` sleeps before it answers
#                     (and before it logs the call): a slow unit stop
#
# Before answering `stop`, it tries to take $BLUT_ADMISSION_DIR/ledger.lock
# for up to 5 s: `lock=held` means the caller stopped a unit while holding
# the ledger lock, which supersede must never do. Other verbs log `n/a`.
#
# It answers `--version`, `show --property=Id,ActiveState,Description -- U..`
# (one block per unit) and `stop` of any units. Everything else succeeds
# silently.
set -u
dir="${BLUT_SHIM_DIR:?BLUT_SHIM_DIR is not set}"
mkdir -p "$dir/stopped"

verb=""
property=""
units=""
for arg in "$@"; do
  case "$arg" in
    --user|--quiet|--no-pager|--) ;;
    --version) echo "systemd 999 (blut supersede shim)"; exit 0 ;;
    --property=*) property="${arg#--property=}" ;;
    -p) property="next" ;;
    *)
      if [ "$property" = "next" ]; then
        property="$arg"
      elif [ -z "$verb" ]; then
        verb="$arg"
      else
        units="$units $arg"
      fi
      ;;
  esac
done

lock="n/a"
if [ "$verb" = "stop" ] && [ -e "$dir/stop-delay" ]; then
  sleep "$(cat "$dir/stop-delay")"
fi
if [ "$verb" = "stop" ]; then
  if flock -w 5 "${BLUT_ADMISSION_DIR:?}/ledger.lock" true; then
    lock=free
  else
    lock=held
  fi
fi
printf 'lock=%s %s\n' "$lock" "$*" >> "$dir/calls.log"

job="$(cat "$dir/job" 2>/dev/null || true)"
case "$verb" in
  show)
    for unit in $units; do
      state=active
      [ -e "$dir/stopped/$unit" ] && state=inactive
      printf 'Id=%s\nActiveState=%s\nDescription=blut job %s\n\n' "$unit" "$state" "$job"
    done
    ;;
  stop)
    for unit in $units; do : > "$dir/stopped/$unit"; done
    ;;
esac
exit 0
