#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# A `systemctl` stand-in for the presence tick tests (tests/presence_tick.rs,
# tests/responsiveness_sim.rs), installed through $BLUT_SYSTEMCTL. State
# lives in $BLUT_SHIM_DIR:
#   calls.log        one line per call: the verb, then `|` and the arguments;
#                    a freeze also logs `ledger=held|free`, whether
#                    $BLUT_ADMISSION_DIR/ledger.lock was held by someone else
#   units/<unit>     the unit runs; the file holds its job id (its
#                    Description is `blut job <job>`)
#   cpu/<unit>       its CPUUsageNSec (default 0)
#   frozen/<unit>    the unit is frozen
#   freeze_hangs     present: `freeze` sleeps 30 s
#   tick.log         one line per `show -p CPUUsageNSec` call
set -u
dir="${BLUT_SHIM_DIR:?BLUT_SHIM_DIR is not set}"
mkdir -p "$dir/units" "$dir/cpu" "$dir/frozen"

verb=""
property=""
units=""
for arg in "$@"; do
  case "$arg" in
    --user|--quiet|--no-pager|--) ;;
    --version) echo "systemd 999 (blut presence tick shim)"; exit 0 ;;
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

extra=""
if [ "$verb" = freeze ]; then
  if flock -n "${BLUT_ADMISSION_DIR:?}/ledger.lock" true 2>/dev/null; then
    extra=" ledger=free"
  else
    extra=" ledger=held"
  fi
fi
printf '%s%s|%s\n' "$verb" "$extra" "$*" >> "$dir/calls.log"

case "$verb" in
  show)
    for unit in $units; do
      case "$property" in
        FreezerState)
          if [ -e "$dir/frozen/$unit" ]; then
            echo "FreezerState=frozen"
          else
            echo "FreezerState=running"
          fi
          ;;
        CPUUsageNSec)
          if [ -e "$dir/cpu/$unit" ]; then
            echo "CPUUsageNSec=$(cat "$dir/cpu/$unit")"
          else
            echo "CPUUsageNSec=0"
          fi
          ;;
        *)
          if [ -e "$dir/units/$unit" ]; then
            printf 'Id=%s\nActiveState=active\nDescription=blut job %s\n\n' \
              "$unit" "$(cat "$dir/units/$unit")"
          else
            printf 'Id=%s\nActiveState=inactive\nDescription=\n\n' "$unit"
          fi
          ;;
      esac
    done
    ;;
  freeze)
    if [ -e "$dir/freeze_hangs" ]; then
      exec sleep 30
    fi
    for unit in $units; do : > "$dir/frozen/$unit"; done
    ;;
  thaw)
    for unit in $units; do rm -f "$dir/frozen/$unit"; done
    ;;
esac
exit 0
