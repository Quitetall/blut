#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# Answer one question: is it safe to start a CI job on this box right now?
#
# Exit 0 = safe, exit 1 = wait. `--explain` also prints every rule's reading,
# limit and verdict, with the verdict line last.
#
# The readings and limits now live in broker.toml's [[rules]] (the interlock
# rules in contrib/broker.toml.example), and blut reads them:
#
#   blut queue rules --eval --class ci --pool gha-lamquant [--all --explain]
#
# Unknown still refuses: a rule's reading that is missing or unreadable holds
# unless the rule says `on_missing = "admit"`, and this script refuses when
# blut or broker.toml is absent, since no rule could then be checked.
# Differences from the shell interlock it replaces: docs/HOST_SCHEDULING.md,
# section S5-shims.
set -uo pipefail

explain=()
[[ "${1:-}" == "--explain" ]] && explain=(--all --explain)

if [ -n "${BLUT_BROKER_CONFIG:-}" ]; then
  broker=$BLUT_BROKER_CONFIG
elif [ "${XDG_CONFIG_HOME#/}" != "${XDG_CONFIG_HOME:-}" ]; then
  broker=$XDG_CONFIG_HOME/blut/broker.toml
else
  broker=$HOME/.config/blut/broker.toml
fi

if ! command -v blut >/dev/null 2>&1; then
  [ ${#explain[@]} -gt 0 ] && echo "  VERDICT         WAIT -- blut is not on PATH"
  exit 1
fi
if [ ! -f "$broker" ]; then
  [ ${#explain[@]} -gt 0 ] && echo "  VERDICT         WAIT -- no broker.toml at $broker"
  exit 1
fi

# 0 admits; 1 holds; any other code (a config error) also refuses.
exec blut queue rules --eval --class ci --pool gha-lamquant "${explain[@]}"
