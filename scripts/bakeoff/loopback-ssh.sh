#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# ssh for the bake-off's loopback cluster nodes (docs/BAKEOFF.md "Two
# nodes"). blut runs it as BLUT_SSH_PROGRAM: `loopback-ssh.sh [OPTIONS]
# DESTINATION -- COMMAND`. The destination names a scratch node of this run;
# its environment file, `$BLUT_BAKEOFF_LOOPBACK/<destination>.env`, holds
# that node's state variables (BLUT_BROKER_CONFIG, BLUT_ADMISSION_DIR,
# XDG_*, BLUT_NODE_ID, ...), one NAME=VALUE per line. The command then runs
# on this host through sh, as sshd runs it through the login shell, with
# that node's state in place of the submitter's. So the second node answers
# `node-exec` with its own broker.toml, its own admission ledger and its own
# participation profile, as a second machine would.
#
# A destination without an environment file is refused (exit 255, as ssh
# exits when it cannot connect), so nothing ever runs in the submitter's
# state by mistake.
dest=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--" ]; then
    shift
    break
  fi
  dest=$1
  shift
done
if [ -z "$dest" ] || [ "$#" -eq 0 ]; then
  echo "loopback-ssh: expected [options] DESTINATION -- COMMAND" >&2
  exit 255
fi
case "$dest" in
  *@*) dest=${dest#*@} ;;
esac
case "$dest" in
  *[!A-Za-z0-9._-]* | .* ) echo "loopback-ssh: bad destination '$dest'" >&2; exit 255 ;;
esac
dir=${BLUT_BAKEOFF_LOOPBACK:-}
envfile=$dir/$dest.env
if [ -z "$dir" ] || [ ! -f "$envfile" ]; then
  echo "loopback-ssh: no loopback node '$dest' (BLUT_BAKEOFF_LOOPBACK=${dir:-unset})" >&2
  exit 255
fi
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    '' | '#'*) continue ;;
    *=*) export "${line%%=*}=${line#*=}" ;;
    *) echo "loopback-ssh: $envfile: not NAME=VALUE: $line" >&2; exit 255 ;;
  esac
done <"$envfile"
exec /bin/sh -c "$*"
