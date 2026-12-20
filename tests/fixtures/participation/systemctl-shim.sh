#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# A `systemctl` stand-in for the participation-cap tests
# (tests/participation_caps.rs), installed through $BLUT_SYSTEMCTL. It
# answers the two calls PT-CAP makes and hands every other call to the
# presence tick's shim beside it. State lives in $BLUT_SHIM_DIR:
#   calls.log        one line per call: the verb, `|`, the arguments
#   memory_current   the slice's MemoryCurrent in bytes (absent: [not set])
#   set_fails        present: every set-property fails
set -u
dir="${BLUT_SHIM_DIR:?BLUT_SHIM_DIR is not set}"
case " $* " in
  *" set-property "*)
    printf 'set-property|%s\n' "$*" >> "$dir/calls.log"
    if [ -e "$dir/set_fails" ]; then
      echo "Failed to set unit properties: shim refused" >&2
      exit 1
    fi
    exit 0
    ;;
  *" -p MemoryCurrent "*)
    printf 'show-memory|%s\n' "$*" >> "$dir/calls.log"
    if [ -e "$dir/memory_current" ]; then
      echo "MemoryCurrent=$(cat "$dir/memory_current")"
    else
      echo "MemoryCurrent=[not set]"
    fi
    exit 0
    ;;
esac
exec "$(dirname "$0")/../presence_tick/systemctl-shim.sh" "$@"
