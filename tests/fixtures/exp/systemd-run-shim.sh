#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# A stand-in for systemd-run and systemctl in the EX-launch tests
# ($BLUT_SYSTEMD_RUN and $BLUT_SYSTEMCTL both name it). Nothing is started.
#
#   SHIM_DIR              where the shim keeps its state (required)
#   SHIM_SYSTEMD_VERSION  the release `--version` reports (default 256)
#
# As systemd-run it appends its arguments to $SHIM_DIR/calls, one per line,
# each call ended by a line `--end--`, and marks the unit live in
# $SHIM_DIR/units/<unit>. A second start of a live unit fails as systemd does.
# As systemctl, `show ... <unit>.service` prints `active` for a live unit and
# `inactive` otherwise.
set -eu
: "${SHIM_DIR:?SHIM_DIR is not set}"
mkdir -p "$SHIM_DIR/units"

if [ "${1-}" = "--version" ]; then
    v="${SHIM_SYSTEMD_VERSION:-256}"
    echo "systemd $v ($v.1-1-shim)"
    echo "+PAM +AUDIT"
    exit 0
fi

for arg in "$@"; do
    case "$arg" in
    show-environment)
        exit 0
        ;;
    show)
        for last in "$@"; do :; done
        unit="${last%.service}"
        if [ -e "$SHIM_DIR/units/$unit" ]; then echo active; else echo inactive; fi
        exit 0
        ;;
    esac
done

unit=""
for arg in "$@"; do
    printf '%s\n' "$arg" >>"$SHIM_DIR/calls"
    case "$arg" in
    --unit=*) unit="${arg#--unit=}" ;;
    esac
done
echo "--end--" >>"$SHIM_DIR/calls"
if [ -z "$unit" ]; then
    echo "shim: no --unit" >&2
    exit 2
fi
if [ -e "$SHIM_DIR/units/$unit" ]; then
    echo "Failed to start transient service unit: Unit $unit.service was already loaded or has a fragment file." >&2
    exit 1
fi
: >"$SHIM_DIR/units/$unit"
echo "Running as unit: $unit.service" >&2
