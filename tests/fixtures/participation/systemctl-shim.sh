#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# A `systemctl` stand-in for the participation-cap tests
# (tests/participation_caps.rs, tests/presence_triggers.rs), installed
# through $BLUT_SYSTEMCTL. It models the part of the user manager PT-CAP
# touches, and hands every other call to the presence tick's shim beside it.
#
# A slice's properties are its unit file (base/<slice>), then every drop-in
# in $XDG_RUNTIME_DIR/systemd/user.control/<slice>.d/*.conf and in the
# persistent control directory ($XDG_CONFIG_HOME/systemd/user.control, where
# `set-property` without --runtime writes) in file-name order, whatever the
# directory, the last assignment winning and an empty one resetting, as read
# at the last load: the first call about the slice (the manager's start), then
# each daemon-reload. `set-property --runtime` writes 50-<Property>.conf
# there and applies the value at once, as systemd does. State lives in
# $BLUT_SHIM_DIR:
#   calls.log        one line per call: the verb, `|`, the arguments; and
#                    `caps|<slice> <Property>=<value>` each time a property
#                    in force changes (an empty value: back to the default)
#   base/<slice>     the slice's unit file, one `Property=value` a line
#   live/<slice>     the properties in force, the same way
#   loaded/<slice>   the drop-ins the last load read: path, tab, checksum
#   memory_current   the slice's MemoryCurrent in bytes (absent: [not set])
#   set_fails        present: every set-property fails
#   reload_fails     present: every daemon-reload fails
set -u
dir="${BLUT_SHIM_DIR:?BLUT_SHIM_DIR is not set}"
control="${XDG_RUNTIME_DIR:?XDG_RUNTIME_DIR is not set}/systemd/user.control"
persistent="${XDG_CONFIG_HOME:?XDG_CONFIG_HOME is not set}/systemd/user.control"

verb="" props="" operands="" runtime=0 expect_p=0
for arg in "$@"; do
  if [ "$expect_p" = 1 ]; then props="$props $arg"; expect_p=0; continue; fi
  case "$arg" in
    --user | --quiet | --no-pager | --) ;;
    --runtime) runtime=1 ;;
    -p) expect_p=1 ;;
    --property=*) props="$props ${arg#--property=}" ;;
    *) if [ -z "$verb" ]; then verb=$arg; else operands="$operands $arg"; fi ;;
  esac
done

case "$verb" in
  set-property | daemon-reload) ;;
  show)
    case " $props " in
      *" MemoryCurrent "* | *" CPUQuotaPerSecUSec "* | *" DropInPaths "*) ;;
      *) exec "$(dirname "$0")/../presence_tick/systemctl-shim.sh" "$@" ;;
    esac
    ;;
  *) exec "$(dirname "$0")/../presence_tick/systemctl-shim.sh" "$@" ;;
esac

mkdir -p "$dir/base" "$dir/live" "$dir/loaded"
printf '%s|%s\n' "$verb" "$*" >>"$dir/calls.log"

# The drop-ins of SLICE, in the order the manager reads them: by file name,
# whatever the directory.
dropins() {
  for d in "$persistent" "$control"; do
    [ -d "$d/$1.d" ] || continue
    LC_ALL=C ls -1 "$d/$1.d" | grep '\.conf$' | while read -r name; do
      printf '%s/%s\n' "$name" "$d/$1.d/$name"
    done
  done | LC_ALL=C sort -t / -k 1,1 | cut -d / -f 2-
}

# Each drop-in of SLICE and its checksum.
snapshot() {
  dropins "$1" | while read -r f; do printf '%s\t%s\n' "$f" "$(cksum <"$f")"; done
}

# What a load of SLICE reads: the unit file, then each drop-in.
merged() {
  {
    [ -f "$dir/base/$1" ] && cat "$dir/base/$1"
    dropins "$1" | while read -r f; do
      cat "$f"
      echo
    done
  } | awk '
    /^[A-Za-z]+=/ {
      k = substr($0, 1, index($0, "=") - 1); v = substr($0, index($0, "=") + 1)
      if (!(k in seen)) { seen[k] = 1; order[++n] = k }
      if (v == "") delete val[k]; else val[k] = v
    }
    END { for (i = 1; i <= n; i++) if (order[i] in val) print order[i] "=" val[order[i]] }'
}

# The value of PROPERTY in FILE (`Property=value` lines; the last wins).
value_in() {
  [ -f "$1" ] || return 0
  awk -v k="$2" 'index($0, k "=") == 1 { v = substr($0, length(k) + 2) } END { if (v != "") print v }' "$1"
}

# `caps|SLICE P=V` for each property whose value differs from file OLD to
# file NEW.
log_changes() {
  for k in $(cat "$2" "$3" 2>/dev/null | sed -n 's/^\([A-Za-z]*\)=.*/\1/p' | LC_ALL=C sort -u); do
    a=$(value_in "$2" "$k")
    b=$(value_in "$3" "$k")
    [ "$a" = "$b" ] || printf 'caps|%s %s=%s\n' "$1" "$k" "$b" >>"$dir/calls.log"
  done
}

# The first call about SLICE: the manager read its drop-ins when it started.
ensure() {
  [ -f "$dir/live/$1" ] && return 0
  merged "$1" >"$dir/live/$1"
  snapshot "$1" >"$dir/loaded/$1"
}

# A daemon-reload of SLICE, logging what changed in force. A slice never
# asked about had its unit file alone in force.
load() {
  if [ ! -f "$dir/live/$1" ]; then
    if [ -f "$dir/base/$1" ]; then cp "$dir/base/$1" "$dir/live/$1"; else : >"$dir/live/$1"; fi
  fi
  merged "$1" >"$dir/live/.$1.new"
  log_changes "$1" "$dir/live/$1" "$dir/live/.$1.new"
  mv "$dir/live/.$1.new" "$dir/live/$1"
  snapshot "$1" >"$dir/loaded/$1"
}

# A CPUQuota= value as `systemctl show` prints CPUQuotaPerSecUSec.
usec() {
  case "$1" in
    "" | infinity) echo infinity ;;
    *%) awk -v p="${1%\%}" 'BEGIN {
          u = p * 10000; out = ""
          if (u >= 60000000) {
            m = int(u / 60000000); u -= m * 60000000; out = m "min"
            if (u == 0) { print out; exit }
            out = out " "
          }
          if (u >= 1000000) {
            s = int(u / 1000000); f = u - s * 1000000
            if (f == 0) printf "%s%ds\n", out, s; else printf "%s%d.%06ds\n", out, s, f
          } else if (u >= 1000) {
            ms = int(u / 1000); f = u - ms * 1000
            if (f == 0) printf "%s%dms\n", out, ms; else printf "%s%d.%03dms\n", out, ms, f
          } else printf "%s%dus\n", out, u
        }' ;;
    *) echo "$1" ;;
  esac
}

case "$verb" in
  set-property)
    [ "$runtime" = 1 ] || { echo "the shim models --runtime only" >&2; exit 1; }
    if [ -e "$dir/set_fails" ]; then
      echo "Failed to set unit properties: shim refused" >&2
      exit 1
    fi
    # shellcheck disable=SC2086 # the slice and its assignments, one word each
    set -- $operands
    slice=$1
    shift
    ensure "$slice"
    mkdir -p "$control/$slice.d"
    for assignment in "$@"; do
      k=${assignment%%=*}
      v=${assignment#*=}
      printf '# This is a drop-in unit file extension, created via "systemctl set-property"\n# or an equivalent operation. Do not edit.\n[Slice]\n%s=%s\n' \
        "$k" "$v" >"$control/$slice.d/50-$k.conf"
      grep -v "^$k=" "$dir/live/$slice" >"$dir/live/.$slice.new" || true
      [ -z "$v" ] || echo "$k=$v" >>"$dir/live/.$slice.new"
      log_changes "$slice" "$dir/live/$slice" "$dir/live/.$slice.new"
      mv "$dir/live/.$slice.new" "$dir/live/$slice"
    done
    # systemd counts the drop-in it wrote as loaded.
    snapshot "$slice" >"$dir/loaded/$slice"
    ;;
  daemon-reload)
    if [ -e "$dir/reload_fails" ]; then
      echo "Failed to reload daemon: shim refused" >&2
      exit 1
    fi
    for slice in $({ ls -1 "$dir/live" "$dir/base"; ls -1 "$control" 2>/dev/null | sed -n 's/\.d$//p'; } | grep '\.slice$' | LC_ALL=C sort -u); do
      load "$slice"
    done
    ;;
  show)
    for slice in $operands; do
      ensure "$slice"
      live="$dir/live/$slice"
      for p in $props; do
        case "$p" in
          CPUQuotaPerSecUSec) echo "CPUQuotaPerSecUSec=$(usec "$(value_in "$live" CPUQuota)")" ;;
          # systemd prints a CPU set's ranges apart by spaces.
          AllowedCPUs) echo "AllowedCPUs=$(value_in "$live" AllowedCPUs | tr ',' ' ')" ;;
          CPUWeight | IOWeight)
            v=$(value_in "$live" "$p")
            echo "$p=${v:-[not set]}"
            ;;
          MemoryHigh | MemoryMax)
            v=$(value_in "$live" "$p")
            echo "$p=${v:-infinity}"
            ;;
          MemoryCurrent)
            if [ -e "$dir/memory_current" ]; then
              echo "MemoryCurrent=$(cat "$dir/memory_current")"
            else
              echo "MemoryCurrent=[not set]"
            fi
            ;;
          DropInPaths) echo "DropInPaths=$(cut -f1 "$dir/loaded/$slice" | tr '\n' ' ' | sed 's/ $//')" ;;
          NeedDaemonReload)
            if [ "$(snapshot "$slice")" = "$(cat "$dir/loaded/$slice")" ]; then
              echo "NeedDaemonReload=no"
            else
              echo "NeedDaemonReload=yes"
            fi
            ;;
          *) echo "$p=" ;;
        esac
      done
    done
    ;;
esac
exit 0
