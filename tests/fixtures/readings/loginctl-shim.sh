#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# A `loginctl` stand-in for the S2a tests (tests/presence_readings.rs),
# installed through $BLUT_LOGINCTL. It logs every call to calls.log beside
# itself and answers from the files there:
#   user          what `show-user <uid> -p ...` prints
#   session-<id>  what `show-session <id> -p ...` prints
# A missing file fails the call, as loginctl fails for an unknown session.
dir=$(dirname "$0")
printf '%s\n' "$*" >> "$dir/calls.log"
case "$1" in
    show-user) exec cat "$dir/user" ;;
    show-session) exec cat "$dir/session-$2" ;;
    *)
        echo "loginctl shim: unexpected call: $*" >&2
        exit 1
        ;;
esac
