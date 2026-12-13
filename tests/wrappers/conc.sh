#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# conc.sh DIR: the command tests/wrappers_shim.rs runs through `heavy`. It
# counts itself in DIR/cur (and the highest count in DIR/max) while it runs,
# waits until DIR/release exists (at most 120 s), then appends to DIR/done.
d=$1
bump() {
  (
    flock 8
    n=$(($(cat "$d/cur" 2>/dev/null || echo 0) + $1))
    echo "$n" >"$d/cur"
    m=$(cat "$d/max" 2>/dev/null || echo 0)
    if [ "$n" -gt "$m" ]; then echo "$n" >"$d/max"; fi
  ) 8>"$d/lock"
}
bump 1
i=0
while [ ! -e "$d/release" ] && [ "$i" -lt 1200 ]; do
  sleep 0.1
  i=$((i + 1))
done
bump -1
echo x >>"$d/done"
