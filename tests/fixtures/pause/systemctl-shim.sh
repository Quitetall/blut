#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# A `systemctl` stand-in for the pause tests (#142, P142-pause), installed
# through $BLUT_SYSTEMCTL. State lives in $BLUT_SHIM_DIR:
#   argv.log          one line per call, the arguments joined by spaces
#   job               the job id every unit's Description names
#   frozen/<unit>     the unit is frozen
#   stopped/<unit>    the unit was stopped (reads inactive)
#   freeze_broken     present: `freeze` does nothing, so units stay running
#
# It answers `--version`, `show --property=Id,ActiveState,Description -- U..`
# (one block per unit), `show -p FreezerState -- U`, and `freeze`, `thaw`
# and `stop` of any units. Everything else succeeds silently.
set -u
dir="${BLUT_SHIM_DIR:?BLUT_SHIM_DIR is not set}"
mkdir -p "$dir/frozen" "$dir/stopped"
printf '%s\n' "$*" >> "$dir/argv.log"

verb=""
property=""
units=""
for arg in "$@"; do
  case "$arg" in
    --user|--quiet|--no-pager|--) ;;
    --version) echo "systemd 999 (blut pause shim)"; exit 0 ;;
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

job="$(cat "$dir/job" 2>/dev/null || true)"
case "$verb" in
  show)
    for unit in $units; do
      if [ "$property" = "FreezerState" ]; then
        if [ -e "$dir/frozen/$unit" ]; then
          echo "FreezerState=frozen"
        else
          echo "FreezerState=running"
        fi
      else
        state=active
        [ -e "$dir/stopped/$unit" ] && state=inactive
        printf 'Id=%s\nActiveState=%s\nDescription=blut job %s\n\n' "$unit" "$state" "$job"
      fi
    done
    ;;
  freeze)
    if [ ! -e "$dir/freeze_broken" ]; then
      for unit in $units; do : > "$dir/frozen/$unit"; done
    fi
    ;;
  thaw)
    for unit in $units; do rm -f "$dir/frozen/$unit"; done
    ;;
  stop)
    for unit in $units; do rm -f "$dir/frozen/$unit"; : > "$dir/stopped/$unit"; done
    ;;
esac
exit 0
