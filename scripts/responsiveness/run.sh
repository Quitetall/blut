#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Desktop responsiveness and away utilisation under CI load: phases A-F
# (docs/HOST_SCHEDULING.md, section S6-harness).
#
#   A  idle                         the baseline; must itself meet the SLOs
#   B  present, wrappers arm        today's path (heavy, oneoff, priority-build)
#   C  present, blut arm            classes, rules and presence as configured
#   D  away                         presence override away; only while the
#                                   session is locked, or with --owner-away
#   E  return                       three flips to present under load
#   O  overhead (--with-overhead)   N waiting tickets, nothing else running
#   F  drain                        always, also on exit: stop and check
#
# It refuses (exit 3) unless the host is quiet, does nothing without --yes,
# never fakes input, never calls KDE, and never changes the owner's slices:
# its own units are named blut-resp-* and stopped by name. Samples go to
# /tmp/blut-resp-<id> and are copied once to --out, where report.py writes
# summary.json. Cite a recorded run by summary.json's path and sha256; do not
# commit it.
#
# Exit codes: 0 pass; 1 an SLO failed; 2 usage, missing --yes, or incomplete
# input; 3 the host is not quiet (preflight, or the idle phase broke an SLO).
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SYSTEMD_RUN=${BLUT_RESP_SYSTEMD_RUN:-systemd-run}
SYSTEMCTL=${BLUT_RESP_SYSTEMCTL:-systemctl}
LOGINCTL=${BLUT_RESP_LOGINCTL:-loginctl}
BLUT=${BLUT_RESP_BLUT:-blut}
PY=${BLUT_RESP_PYTHON:-python3}

usage() {
  sed -n '3,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  cat <<'EOF'
Usage: run.sh --out DIR --yes [options]
       run.sh --preflight        check the host only (exit 0 quiet, 3 not)
       run.sh --dry-run [...]    print the plan and every command, run nothing

Options:
  --out DIR            where the run directory is copied (required for a run)
  --id ID              run id (default: UTC time)
  --phases LIST        comma list from A,B,C,D,E (default A,B,C,D,E); F always runs
  --with-overhead      add phase O (needs --overhead-cmd to make tickets wait)
  --overhead-n N       waiting tickets in phase O (default 50)
  --overhead-cmd CMD   one ticket's command, run N times (default below)
  --owner-away         run D and E without a locked session (the owner says so)
  --trace FILE         trace for load.py (default trace-ci13.jsonl)
  --scratch DIR        stress-ng scratch root (system disk; /mnt/4tb is refused)
  --time-scale F       scale every load duration (default 1)
  --secs A=180,B=600,C=600,D=600,O=300   phase lengths in seconds
  --flip-every S       E: seconds between flips to present (default 180)
  --flip-away S        E: seconds away before each flip (default 60)
  --gpu-stub           a GPU is free: emit the trial's command_gpu stub node
  --yes                consent: arm B degrades the desktop on purpose
Environment: BLUT_RESP_BLUT, BLUT_RESP_SYSTEMD_RUN, BLUT_RESP_SYSTEMCTL,
BLUT_RESP_LOGINCTL, BLUT_RESP_PYTHON replace the programs it runs.
EOF
}

yes=0 owner_away=0 preflight_only=0 dry_run=0 with_overhead=0 gpu_stub=0
out="" id="" trace="$here/trace-ci13.jsonl" scratch_root="" phases="A,B,C,D,E"
time_scale=1 flip_every=180 flip_away=60 overhead_n=50
overhead_cmd="$BLUT run --class batch --needs gpu=1 --wait 30m -- true"
declare -A secs=([A]=180 [B]=600 [C]=600 [D]=600 [O]=300)

while [ $# -gt 0 ]; do
  case "$1" in
    --yes) yes=1 ;;
    --owner-away) owner_away=1 ;;
    --preflight) preflight_only=1 ;;
    --dry-run) dry_run=1 ;;
    --with-overhead) with_overhead=1 ;;
    --gpu-stub) gpu_stub=1 ;;
    --out) out=$2; shift ;;
    --id) id=$2; shift ;;
    --phases) phases=$2; shift ;;
    --trace) trace=$2; shift ;;
    --scratch) scratch_root=$2; shift ;;
    --time-scale) time_scale=$2; shift ;;
    --flip-every) flip_every=$2; shift ;;
    --flip-away) flip_away=$2; shift ;;
    --overhead-n) overhead_n=$2; shift ;;
    --overhead-cmd) overhead_cmd=$2; shift ;;
    --secs)
      IFS=, read -r -a pairs <<<"$2"
      for kv in "${pairs[@]}"; do
        k=${kv%%=*} v=${kv#*=}
        case "$k" in A|B|C|D|O) ;; *) echo "run.sh: --secs: unknown phase '$k'" >&2; exit 2 ;; esac
        [[ "$v" =~ ^[0-9]+$ ]] || { echo "run.sh: --secs: $k=$v is not whole seconds" >&2; exit 2; }
        secs[$k]=$v
      done
      shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "run.sh: unknown argument '$1' (try --help)" >&2; exit 2 ;;
  esac
  shift
done

IFS=, read -r -a phase_list <<<"$phases"
for p in "${phase_list[@]}"; do
  case "$p" in A|B|C|D|E) ;; *) echo "run.sh: --phases: unknown phase '$p'" >&2; exit 2 ;; esac
done
[ "${phase_list[0]:-}" = A ] || { echo "run.sh: --phases must start with A, the idle baseline" >&2; exit 2; }
[ "$with_overhead" = 1 ] && phase_list+=(O)

id=${id:-$(date -u +%Y%m%dT%H%M%SZ)}
[[ "$id" =~ ^[A-Za-z0-9]+$ ]] || { echo "run.sh: --id must be letters and digits (it names units)" >&2; exit 2; }
work=/tmp/blut-resp-$id
scratch_root=${scratch_root:-${XDG_CACHE_HOME:-$HOME/.cache}/blut-resp/scratch}
scratch=$scratch_root/$id
drivers_slice=blut-resp-$id.slice
probe_unit=app-blut-resp-probe-$id.service
sample_unit=blut-resp-sample-$id.service
e_secs=$((2 * flip_every + flip_away + 60))
gpu_flag=()
[ "$gpu_stub" = 1 ] && gpu_flag=(--gpu-stub)

# The user manager gets our PATH and the blut state variables that are set.
unit_env=()
for v in PATH HOME BLUT_BROKER_CONFIG BLUT_ADMISSION_DIR XDG_CONFIG_HOME XDG_STATE_HOME XDG_CACHE_HOME; do
  [ -n "${!v:-}" ] && unit_env+=("--setenv=$v")
done

say() { echo "run.sh: $*" >&2; }
run() {
  if [ "$dry_run" = 1 ]; then printf '+'; printf ' %q' "$@"; printf '\n'; return 0; fi
  "$@"
}

preflight() {
  "$PY" "$here/sample.py" --preflight
}

if [ "$preflight_only" = 1 ]; then
  preflight
  exit $?
fi

plan() {
  echo "Responsiveness run $id"
  echo "  phases: ${phase_list[*]} F"
  for p in "${phase_list[@]}"; do
    case "$p" in
      A) echo "  A idle            ${secs[A]}s" ;;
      B) echo "  B present/wrappers ${secs[B]}s: $trace through heavy/oneoff/priority-build (ci.slice as today)" ;;
      C) echo "  C present/blut    ${secs[C]}s: $trace through blut run" ;;
      D) echo "  D away            ${secs[D]}s: presence override away; needs a locked session or --owner-away" ;;
      E) echo "  E return          ${e_secs}s: 3 flips to present, ${flip_every}s apart, under load" ;;
      O) echo "  O overhead        ${secs[O]}s: $overhead_n x '$overhead_cmd'" ;;
    esac
  done
  echo "  F drain: stop blut-resp units, cancel blut-resp jobs, clear the override, check, report"
  echo "  samples: $work -> $out"
  echo "  scratch: $scratch (deleted in F)"
}

if [ "$dry_run" = 0 ]; then
  if ! preflight >/dev/null; then
    say "the host is not quiet; refusing (exit 3). Details: run.sh --preflight"
    exit 3
  fi
fi
[ -n "$out" ] || { echo "run.sh: --out is required" >&2; exit 2; }
plan
if [ "$yes" = 0 ] && [ "$dry_run" = 0 ]; then
  say "arm B degrades the desktop on purpose; re-run with --yes to start"
  exit 2
fi

# ---------------------------------------------------------------- state

load_units=()
d_aborted=""
override_set=0
drained=0
phase_name="" phase_kind="" phase_gate=true phase_start=0 phase_flips="" phase_aborted=""

# Bash's own clock, not `date +%s%3N`: uutils date (Ubuntu 26.04's) prints
# %3N without its leading zeros, so 12:00:00.024 read as .240.
now_ms() { local t=${EPOCHREALTIME/[.,]/}; echo "${t%???}"; }

phase_begin() {
  phase_name=$1 phase_kind=$2 phase_gate=$3 phase_start=$(now_ms) phase_flips="" phase_aborted=""
  say "phase $phase_name ($phase_kind) begins"
}

phase_end() {
  local end aborted=null
  end=$(now_ms)
  [ -n "$phase_aborted" ] && aborted="\"$phase_aborted\""
  [ "$dry_run" = 1 ] && return 0
  printf '{"schema":"blut.resp-phase/v1","phase":"%s","kind":"%s","gate":%s,"start_unix_ms":%s,"end_unix_ms":%s,"flips":[%s],"aborted":%s}\n' \
    "$phase_name" "$phase_kind" "$phase_gate" "$phase_start" "$end" "$phase_flips" "$aborted" >>"$work/phases.jsonl"
  say "phase $phase_name ends"
}

session_locked() {
  local display
  display=$("$LOGINCTL" show-user "$(id -u)" -p Display --value 2>/dev/null) || return 1
  [ -n "$display" ] || return 1
  [ "$("$LOGINCTL" show-session "$display" -p LockedHint --value 2>/dev/null)" = yes ]
}

away_allowed() { [ "$owner_away" = 1 ] || session_locked; }
has_phase() { case " ${phase_list[*]} " in *" $1 "*) return 0 ;; esac; return 1; }
has_unit() { case " ${load_units[*]} " in *" $1 "*) return 0 ;; esac; return 1; }

# Sleep $1 seconds; with "watch", give up (return 1) when the session unlocks.
hold() {
  local left=$1 watch=${2:-}
  [ "$dry_run" = 1 ] && { echo "+ sleep $left"; return 0; }
  while [ "$left" -gt 0 ]; do
    local step=$((left < 5 ? left : 5))
    sleep "$step"
    left=$((left - step))
    if [ -n "$watch" ] && ! away_allowed; then return 1; fi
  done
}

set_presence() { # STATE SECONDS; called as a condition, so a refusal aborts the phase
  override_set=1
  run "$BLUT" host presence set "$1" --for "$2s" --reason "blut-resp run $id phase $phase_name"
}

start_load() { # PHASE ARM
  local dir=$work/load-$1 unit=blut-resp-load-$1-$id
  run "$PY" "$here/load.py" emit --trace "$trace" --arm "$2" --out "$dir" --scratch "$scratch/$1" \
    --time-scale "$time_scale" --blut "$BLUT" "${gpu_flag[@]}"
  run "$SYSTEMD_RUN" --user --quiet --collect --unit="$unit" --slice="$drivers_slice" \
    --working-directory="$dir" "${unit_env[@]}" -- "$PY" "$here/load.py" replay --dir "$dir"
  load_units+=("$unit.service")
}

stop_load() { # PHASE
  run "$SYSTEMCTL" --user stop "blut-resp-load-$1-$id.service" || true
}

cancel_resp_jobs() {
  local ids
  ids=$("$BLUT" queue status --json 2>/dev/null | "$PY" -c '
import json, sys
try:
    snap = json.load(sys.stdin)
except ValueError:
    sys.exit(0)
for job in snap.get("jobs") or []:
    if str(job.get("name") or "").startswith("blut-resp-") and job.get("state") in ("queued", "running", "paused"):
        print(job["job_id"])
') || true
  for j in $ids; do run "$BLUT" cancel "$j" || true; done
}

drain() {
  [ "$drained" = 1 ] && return 0
  drained=1
  trap - EXIT INT TERM
  phase_begin F drain false
  for u in "${load_units[@]}"; do run "$SYSTEMCTL" --user stop "$u" || true; done
  if [ "$dry_run" = 0 ]; then cancel_resp_jobs; fi
  if [ "$override_set" = 1 ]; then run "$BLUT" host presence clear || true; fi
  run "$SYSTEMCTL" --user stop "$sample_unit" "$probe_unit" "$drivers_slice" || true
  local left="" frozen=""
  if [ "$dry_run" = 0 ]; then
    left=$("$SYSTEMCTL" --user list-units --all --no-legend --plain 'blut-resp-*' 'app-blut-resp-*' 2>/dev/null | awk '{print $1}' | tr '\n' ' ')
    frozen=$("$SYSTEMCTL" --user list-units --state=frozen --no-legend --plain 2>/dev/null | awk '{print $1}' | tr '\n' ' ' || true)
  fi
  [ -z "${left// /}" ] || { say "units left after the drain: $left"; phase_aborted="units left: $left"; }
  [ -z "${frozen// /}" ] || { say "frozen units after the drain: $frozen"; phase_aborted="${phase_aborted:+$phase_aborted; }frozen: $frozen"; }
  run rm -rf "$scratch"
  phase_end
  [ "$dry_run" = 1 ] && return 0
  mkdir -p "$(dirname "$out")"
  cp -a "$work" "$out"
  rm -rf "$work"
  set +e
  "$PY" "$here/report.py" --run "$out"
  local rc=$?
  set -e
  # A unit left running or frozen fails the run even when every SLO held.
  if [ -n "$phase_aborted" ] && [ "$rc" = 0 ]; then rc=1; fi
  say "summary: $out/summary.json"
  if [ -f "$out/summary.json" ]; then sha256sum "$out/summary.json" >&2; fi
  return $rc
}

on_exit() {
  local rc=$?
  drain || rc=$?
  exit $rc
}

# ---------------------------------------------------------------- run

if [ "$dry_run" = 0 ]; then
  [ ! -e "$work" ] || { say "$work exists; pick another --id"; exit 2; }
  [ ! -e "$out" ] || { say "$out exists; pick another --out"; exit 2; }
  mkdir -p "$work"
  cp "$here/slo.toml" "$work/slo.toml"
  {
    printf '{"schema":"blut.resp-meta/v1","id":"%s","started_unix_ms":%s,' "$id" "$(now_ms)"
    printf '"kernel":"%s","host_cpus":%s,' "$(uname -r)" "$(nproc)"
    printf '"commit":"%s",' "$(git -C "$here" rev-parse HEAD 2>/dev/null || echo unknown)"
    printf '"blut":"%s",' "$("$BLUT" --version 2>/dev/null | head -1 || echo unknown)"
    printf '"sched_ext":"%s",' "$(cat /sys/kernel/sched_ext/state 2>/dev/null || echo absent)"
    printf '"time_scale":%s,"owner_away":%s,"phases":"%s",' "$time_scale" "$owner_away" "${phase_list[*]}"
    printf '"trace":"%s"}\n' "$(basename "$trace")"
  } >"$work/meta.json"
  "$PY" "$here/sample.py" --preflight --window 2 >"$work/preflight.json" 2>/dev/null || true
fi
trap on_exit EXIT INT TERM

sample_args=(--out "$work/samples.jsonl" --probe-unit "$probe_unit" --drivers-slice "$drivers_slice" --blut "$BLUT")
[ "$with_overhead" = 1 ] && sample_args+=(--count-exec nvidia-smi)
run "$SYSTEMD_RUN" --user --quiet --collect --unit="$sample_unit" --slice=background.slice "${unit_env[@]}" \
  -- "$PY" "$here/sample.py" "${sample_args[@]}"
run "$SYSTEMD_RUN" --user --quiet --collect --unit="$probe_unit" --slice=app.slice "${unit_env[@]}" \
  -- "$PY" "$here/probe.py" --id "$id" --out "$work/probe.jsonl"
if [ "$dry_run" = 0 ]; then
  for _ in $(seq 1 120); do [ -s "$work/probe.jsonl" ] && break; sleep 0.5; done
  [ -s "$work/probe.jsonl" ] || { say "the probe printed nothing in 60s"; exit 2; }
fi

for p in "${phase_list[@]}"; do
  case "$p" in
    A)
      phase_begin A idle true
      hold "${secs[A]}"
      phase_end ;;
    B)
      phase_begin B present false
      start_load B wrappers
      hold "${secs[B]}"
      stop_load B
      phase_end ;;
    C)
      phase_begin C present true
      start_load C blut
      hold "${secs[C]}"
      stop_load C
      phase_end ;;
    D)
      phase_begin D away true
      if [ "$dry_run" = 0 ] && ! away_allowed; then
        phase_aborted="the session is not locked and --owner-away was not given"
        d_aborted=1
        phase_end
        continue
      fi
      if ! set_presence away "$((secs[D] + e_secs + 60))"; then
        phase_aborted="blut host presence set away failed (is [presence] configured?)"
        d_aborted=1
        phase_end
        continue
      fi
      start_load D blut
      if ! hold "${secs[D]}" watch; then
        phase_aborted="the session unlocked"
        d_aborted=1
        run "$BLUT" host presence clear || true
        override_set=0
        stop_load D
      elif ! has_phase E; then
        stop_load D
      fi
      phase_end ;;
    E)
      phase_begin E return true
      if [ "$dry_run" = 0 ] && ! away_allowed; then
        phase_aborted="the session is not locked and --owner-away was not given"
        phase_end
        continue
      fi
      # E carries on under D's load; without a D that ran, it starts its own.
      e_load=D
      if ! has_unit "blut-resp-load-D-$id.service" || [ -n "$d_aborted" ]; then
        e_load=E
        start_load E blut
      fi
      for i in 1 2 3; do
        if ! set_presence away "$((flip_away + 30))"; then phase_aborted="blut host presence set away failed"; break; fi
        if ! hold "$flip_away" watch; then phase_aborted="the session unlocked"; break; fi
        if ! set_presence present "$((flip_every + 60))"; then phase_aborted="blut host presence set present failed"; break; fi
        sep=${phase_flips:+,}
        phase_flips="$phase_flips$sep{\"to\":\"present\",\"unix_ms\":$(now_ms)}"
        wait_s=$((i < 3 ? flip_every - flip_away : 60))
        hold "$wait_s"
      done
      stop_load "$e_load"
      phase_end ;;
    O)
      phase_begin O overhead true
      for i in $(seq 1 "$overhead_n"); do
        run "$SYSTEMD_RUN" --user --quiet --collect --unit="blut-resp-overhead-$i-$id" --slice="$drivers_slice" \
          "${unit_env[@]}" -- /bin/sh -c "$overhead_cmd"
        load_units+=("blut-resp-overhead-$i-$id.service")
      done
      hold "${secs[O]}"
      phase_end ;;
  esac
done

trap - EXIT INT TERM
drain
