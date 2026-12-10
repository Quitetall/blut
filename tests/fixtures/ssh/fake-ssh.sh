#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# A stand-in for ssh in tests (BLUT_SSH_PROGRAM, #144): it drops every ssh
# option and the destination, up to and including `--`, and runs the rest on
# this host through sh, as sshd runs a remote command through the login shell.
# With FAKE_SSH_BANNER set it first prints that line on stdout, like a login
# banner a shell profile echoes.
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--" ]; then
    shift
    if [ -n "${FAKE_SSH_BANNER:-}" ]; then
      printf '%s\n' "$FAKE_SSH_BANNER"
    fi
    exec /bin/sh -c "$*"
  fi
  shift
done
echo "fake-ssh: no -- before the remote command" >&2
exit 255
