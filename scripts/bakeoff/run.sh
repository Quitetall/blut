#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# The H2 bake-off (docs/BAKEOFF.md): replay one committed schedule through
# today's wrappers (arm W) and through blut with the S5 shims of this tree
# (arm B), repetition by repetition, with the S6-harness probe and sampler
# watching, then judge the runs with verdict.py against criteria.toml.
#
# Each run (one arm, one repetition) is: phase A, idle, the probe's
# baseline; phase L, the schedule's load, until every job ends. Arms
# alternate ABBA (default) or ABAB. Arm B's blut state is scratch under the
# run's directory (BLUT_BROKER_CONFIG, BLUT_ADMISSION_DIR, XDG_*), with
# broker.candidate.toml as its broker.toml; nothing under ~/.config,
# ~/.local/state or the user's systemd configuration is written, and the
# only drop-ins it removes are blut's participation caps (below). The only
# units it starts are its own transient ones (blut-bakeoff-*), and the jobs'.
#
# blut's participation caps (docs/HOST_SCHEDULING.md, PT-CAP) are blut's own
# runtime drop-ins, <slice>.d/40-blut-participation-<Property>.conf in the
# user manager's runtime control directory, each naming the state directory
# that wrote it, and outlive a run's scratch state. So every arm starts and
# ends with none on the run's slices: they are removed before and after each
# arm (and on exit), with one `systemctl --user daemon-reload` when there
# were any. The run is refused (exit 3) while blut's presence timer or
# service runs, while another blut that still ticks holds caps on a slice
# arm B runs work in or caps, or while such a slice has a drop-in that sorts
# after blut's and sets a capped property (the owner's set-property, with or
# without --runtime, or one an older blut left): each would decide the caps
# in both arms. Drop-ins on other slices are never touched.
#
# A participation schedule (one with a `profile`, docs/BAKEOFF.md
# "Participation") runs arm B only, forces blut's presence to the profile in
# scratch state, ticks presence every 10 s as the installed timer would, may
# add the frame-time probe, and is judged by participation.py instead.
#
# A two-node schedule (one with [cluster], docs/BAKEOFF.md "Two nodes") runs
# arm B (the first node alone) against arm C (the trace spread over every
# node), each node with its own scratch state, slices and forced profile;
# the other nodes are loopback nodes on this host, reached through
# loopback-ssh.sh. It is judged by cluster.py.
#
# Exit codes: 0 the verdict is BETTER (participation: PASS); 1 WORSE or NO
# DIFFERENCE (FAIL); 2 usage, missing --yes, or an incomplete run; 3 the host
# is not quiet, short of disk, runs blut's presence timer, or has caps on the
# run's slices that are not this run's. A --smoke run exits 0 when the
# plumbing worked; it is never a verdict.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
resp=$(cd "$here/../responsiveness" && pwd)
SYSTEMD_RUN=${BLUT_BAKEOFF_SYSTEMD_RUN:-systemd-run}
SYSTEMCTL=${BLUT_BAKEOFF_SYSTEMCTL:-systemctl}
PY=${BLUT_BAKEOFF_PYTHON:-python3}
# The user manager's runtime control directory, where blut's participation
# drop-ins and set-property --runtime's live, and its persistent one, where
# set-property without --runtime writes.
CONTROL=${BLUT_BAKEOFF_CONTROL_DIR:-${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/systemd/user.control}
PCONTROL=${BLUT_BAKEOFF_PERSISTENT_CONTROL_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user.control}
# The properties blut's participation profiles set (PT-CAP, and PT-PIN's
# AllowedCPUs): another drop-in that sets one after blut's decides it.
CAP_PROPS="AllowedCPUs CPUQuota CPUWeight IOWeight MemoryHigh MemoryMax"

usage() {
  sed -n '3,46p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Usage: run.sh --schedule FILE --out DIR --blut PATH --yes [options]
       run.sh --schedule FILE --dry-run     print both arms' commands, run nothing

Options:
  --schedule FILE   a committed schedule-*.toml (required)
  --jobs FILE       the jobs file (default jobs.toml beside this script)
  --out DIR         where the runs and verdict.json go; it must not exist
                    (recorded runs: /mnt/4tb/artifacts/BLUT/keep/bakeoff/<date>/)
  --blut PATH       arm B's blut, built from this tree (the shims call it)
  --reps N          repetitions per arm (default 2)
  --order ABBA|ABAB arm order across repetitions (default ABBA)
  --idle-secs N     phase A's length (default 120; smoke 30)
  --id ID           run id, letters and digits (default UTC time)
  --no-warm         skip the unrecorded warm-up pass through arm W
  --min-load-secs N hold phase L open at least N seconds after the replay
                    starts (default 0; smoke 35). The probe touches its
                    memory every 30 s, so a phase L shorter than that has no
                    mem event and the report rejects the run as incomplete.
  --smoke           one repetition, no quiet-host preflight, no warm-up;
                    results are marked SMOKE and never cited as the verdict
  --yes             consent: the load degrades the desktop on purpose
Environment: BLUT_BAKEOFF_SYSTEMD_RUN, BLUT_BAKEOFF_SYSTEMCTL and
BLUT_BAKEOFF_PYTHON replace the programs it runs; BLUT_BAKEOFF_CONTROL_DIR
the user manager's runtime control directory
($XDG_RUNTIME_DIR/systemd/user.control), BLUT_BAKEOFF_PERSISTENT_CONTROL_DIR
its persistent one ($XDG_CONFIG_HOME/systemd/user.control).
EOF
}

schedule="" jobs="$here/jobs.toml" out="" blut="" reps=2 order=ABBA idle_secs="" id=""
warm=1 smoke=0 yes=0 dry_run=0 min_load_secs=""
while [ $# -gt 0 ]; do
  case "$1" in
    --schedule) schedule=$2; shift ;;
    --jobs) jobs=$2; shift ;;
    --out) out=$2; shift ;;
    --blut) blut=$2; shift ;;
    --reps) reps=$2; shift ;;
    --order) order=$2; shift ;;
    --idle-secs) idle_secs=$2; shift ;;
    --min-load-secs) min_load_secs=$2; shift ;;
    --id) id=$2; shift ;;
    --no-warm) warm=0 ;;
    --smoke) smoke=1 ;;
    --yes) yes=1 ;;
    --dry-run) dry_run=1 ;;
    -h | --help) usage; exit 0 ;;
    *) echo "run.sh: unknown argument '$1' (try --help)" >&2; exit 2 ;;
  esac
  shift
done

say() { echo "run.sh: $*" >&2; }
[ -n "$schedule" ] || { say "--schedule is required"; exit 2; }
[ -f "$schedule" ] || { say "$schedule does not exist"; exit 2; }
[[ "$reps" =~ ^[1-9][0-9]*$ ]] || { say "--reps must be a whole number >= 1"; exit 2; }
case "$order" in ABBA | ABAB) ;; *) say "--order must be ABBA or ABAB"; exit 2 ;; esac
if [ "$smoke" = 1 ]; then
  reps=1 warm=0 idle_secs=${idle_secs:-30} min_load_secs=${min_load_secs:-35}
fi
idle_secs=${idle_secs:-120}
min_load_secs=${min_load_secs:-0}
[[ "$min_load_secs" =~ ^[0-9]+$ ]] || { say "--min-load-secs must be whole seconds"; exit 2; }
[[ "$idle_secs" =~ ^[0-9]+$ ]] || { say "--idle-secs must be whole seconds"; exit 2; }
id=${id:-$(date -u +%Y%m%dT%H%M%SZ)}
[[ "$id" =~ ^[A-Za-z0-9]+$ ]] || { say "--id must be letters and digits (it names units)"; exit 2; }
work=/tmp/blut-bakeoff-$id

# The schedule's run-level settings: sched_cap_slices, sched_arms,
# sched_profile, sched_broker_extra, sched_frametime_hz, sched_frametime_work,
# sched_window_s, and for a two-node schedule sched_placement, sched_nodes,
# sched_node_profiles.
info=$("$PY" "$here/bakeoff.py" info --jobs "$jobs" --schedule "$schedule") || exit 2
eval "$info"

# Not `date +%s%3N`: uutils date drops %3N's leading zeros (see stamp.sh).
now_ms() { local t=${EPOCHREALTIME/[.,]/}; echo "${t%???}"; }

# blut_owner FILE: the state directory a blut participation drop-in names
# (`# Owner: "<dir>"`); nothing for one that names none.
blut_owner() { sed -n 's/^# Owner: "\(.*\)"$/\1/p' "$1" | head -n 1; }

# held_elsewhere FILE SLICE: FILE, a blut participation drop-in on SLICE, is
# held by a blut outside this run that still ticks: its participation.json
# names SLICE under a lease that has not run out.
held_elsewhere() {
  local owner rec lease slice
  owner=$(blut_owner "$1")
  [ -n "$owner" ] || return 1
  case "$owner/" in "$work"/*) return 1 ;; esac
  rec=$owner/participation.json
  [ -f "$rec" ] || return 1
  lease=$(sed -n 's/^ *"lease_until_unix_ms": *\([0-9]*\).*/\1/p' "$rec" | head -n 1)
  slice=$(sed -n 's/^ *"slice": *"\([^"]*\)".*/\1/p' "$rec" | head -n 1)
  [ "$slice" = "$2" ] && [ "${lease:-0}" -gt "$(now_ms)" ]
}

# reset_caps WHEN: remove blut's participation drop-ins (PT-CAP) on the
# run's slices, but those another blut that still ticks holds (check_caps
# refuses them), and reload the user manager once, so no arm starts or ends
# under another run's caps. Other slices are not the run's and are never
# touched. Nothing to remove: nothing is called.
reset_caps() {
  local s f found=()
  for s in $sched_cap_slices; do
    for f in "$CONTROL/$s.d"/40-blut-participation-*.conf; do
      [ -e "$f" ] || continue
      held_elsewhere "$f" "$s" || found+=("$f")
    done
  done
  [ "${#found[@]}" -gt 0 ] || return 0
  say "$1: lifting blut's participation caps left in force: ${found[*]#"$CONTROL"/}"
  rm -f -- "${found[@]}"
  "$SYSTEMCTL" --user daemon-reload
}

# check_caps WHEN: refuse (exit 3) while a slice of the run has, in the
# runtime or the persistent control directory, a drop-in that sorts after
# blut's and sets a capped property, or a blut drop-in another blut that
# still ticks holds: either would decide the caps in both arms.
check_caps() {
  local LC_ALL=C s d f name p bad=() held=()
  for s in $sched_cap_slices; do
    for d in "$CONTROL" "$PCONTROL"; do
      for f in "$d/$s.d"/*.conf; do
        [ -e "$f" ] || continue
        name=${f##*/}
        case "$name" in
          40-blut-participation-*)
            held_elsewhere "$f" "$s" && held+=("$f")
            continue
            ;;
        esac
        for p in $CAP_PROPS; do
          if [[ "$name" > "40-blut-participation-$p.conf" ]] && grep -q "^[[:space:]]*$p=" "$f"; then
            bad+=("$f")
            break
          fi
        done
      done
    done
  done
  if [ "${#held[@]}" -gt 0 ]; then
    say "$1: refused: another blut that still ticks holds caps on the run's slices: ${held[*]}"
    say "stop its presence tick (or turn its [presence] off) and let it lift them, then run again"
    exit 3
  fi
  [ "${#bad[@]}" = 0 ] && return 0
  say "$1: refused: drop-ins that are not blut's set caps on the run's slices: ${bad[*]}"
  say "they are yours, or an older blut's set-property left them; if they are not yours, remove them and run: $SYSTEMCTL --user daemon-reload"
  exit 3
}

# check_presence_timer WHEN: refuse (exit 3) while the installed blut's
# presence timer or service runs: its ticks would cap, freeze and thaw
# beside the run's.
check_presence_timer() {
  local u
  for u in blut-presence.timer blut-presence.service; do
    if "$SYSTEMCTL" --user is-active --quiet "$u"; then
      say "$1: refused: $u is active; stop it for the run (systemctl --user stop blut-presence.timer)"
      exit 3
    fi
  done
}

# arms ORDER REP: the arms of one repetition, in order (only the schedule's).
# The schedule's first two arms take turns (W B, or B C for a two-node one).
arms() {
  local first second
  read -r first second _ <<<"$sched_arms"
  if [ -z "$second" ]; then echo "$first"; return; fi
  if [ "$1" = ABAB ] || [ $(($2 % 2)) = 1 ]; then echo "$first $second"; else echo "$second $first"; fi
}
case " $sched_arms " in *" W "*) ;; *) warm=0 ;; esac

if [ "$dry_run" = 1 ]; then
  echo "Bake-off $id: schedule $schedule, $reps repetition(s), order $order$([ "$smoke" = 1 ] && echo ', SMOKE')"
  for r in $(seq 1 "$reps"); do echo "  repetition $r: arms $(arms "$order" "$r")"; done
  echo "  each run: phase A idle ${idle_secs}s, phase L the schedule; probe, sampler and /mnt/4tb write-latency units"
  [ -n "$sched_frametime_hz" ] && echo "  plus the frame-time probe at ${sched_frametime_hz} Hz in app.slice"
  [ -n "$sched_profile" ] && echo "  arm B: presence forced to '$sched_profile' (blut host presence set, scratch state), a presence tick every 10s; judged by participation.py"
  if [ -n "$sched_nodes" ]; then
    read -ra _n <<<"$sched_nodes"
    read -ra _p <<<"$sched_node_profiles"
    echo "  nodes: $(for i in "${!_n[@]}"; do printf '%s (%s) ' "${_n[$i]}" "${_p[$i]}"; done)- each with its own scratch state and slices, presence forced to its profile, a presence tick every 10s"
    echo "  arm B: ${_n[0]} alone; arm C: placement '$sched_placement' over every node (loopback nodes through loopback-ssh.sh); judged by cluster.py"
  fi
  [ "$warm" = 1 ] && echo "  warm-up: one unrecorded pass through arm W first"
  echo "  before and after each arm, and on exit: rm $(for s in $sched_cap_slices; do printf '%s ' "$CONTROL/$s.d/40-blut-participation-*.conf"; done)(but another ticking blut's), then $SYSTEMCTL --user daemon-reload if there were any"
  echo "  refused (exit 3) while blut-presence.timer or .service is active, another ticking blut holds caps there, or any of $(for s in $sched_cap_slices; do printf '%s ' "{$CONTROL,$PCONTROL}/$s.d/*.conf"; done)sorts after blut's and sets one of ${CAP_PROPS// /, }"
  "$PY" "$here/bakeoff.py" plan --jobs "$jobs" --schedule "$schedule" --work "$work"
  exit $?
fi

# ---------------------------------------------------------------- guards

[ -n "$out" ] || { say "--out is required"; exit 2; }
[ ! -e "$out" ] || { say "$out exists; pick another --out"; exit 2; }
[ -n "$blut" ] && [ -x "$blut" ] || { say "--blut must name an executable blut built from this tree"; exit 2; }
blut=$(cd "$(dirname "$blut")" && pwd)/$(basename "$blut")
if [ "$yes" = 0 ]; then
  say "the load degrades the desktop on purpose; re-run with --yes to start"
  exit 2
fi
free_gb() { df -P -BG "$1" 2>/dev/null | awk 'NR == 2 { sub("G", "", $4); print $4 }'; }
g4=$(free_gb /mnt/4tb) groot=$(free_gb /)
if ! [[ "$g4" =~ ^[0-9]+$ && "$groot" =~ ^[0-9]+$ ]] || [ "$g4" -lt 200 ] || [ "$groot" -lt 80 ]; then
  say "refused: /mnt/4tb needs 200 GB free and / 80 GB (have ${g4:-?} and ${groot:-?})"
  exit 3
fi
if [ "$smoke" = 0 ] && ! "$PY" "$resp/sample.py" --preflight >/dev/null; then
  say "the host is not quiet; refusing (exit 3). Details: python3 $resp/sample.py --preflight"
  say "for a plumbing check only, --smoke skips this and marks the results SMOKE"
  exit 3
fi
[ ! -e "$work" ] || { say "$work exists; pick another --id"; exit 2; }

sched_sha=$(sha256sum "$schedule" | cut -d' ' -f1)
jobs_sha=$(sha256sum "$jobs" | cut -d' ' -f1)
crit_sha=$(sha256sum "$here/criteria.toml" | cut -d' ' -f1)
wlat_dir=/mnt/4tb/tmp/blut-bakeoff/wlat-$id
mkdir -p "$work" "$out"

units=() slices=()
stop_units() {
  [ "${#units[@]}" -gt 0 ] || return 0
  "$SYSTEMCTL" --user stop "${units[@]}" 2>/dev/null || true
  units=()
}
# A two-node run's own slices (blutbko<run><node>.slice): stopped, and the
# runtime properties its profile put on them (and their class slices)
# reverted, so nothing of the run outlives it in the user manager.
stop_slices() {
  [ "${#slices[@]}" -gt 0 ] || return 0
  local s all=()
  for s in "${slices[@]}"; do all+=("$s" "${s%.slice}-ci.slice" "${s%.slice}-batch.slice"); done
  "$SYSTEMCTL" --user stop "${all[@]}" 2>/dev/null || true
  "$SYSTEMCTL" --user revert "${all[@]}" >/dev/null 2>&1 || true
  slices=()
}
cleanup() {
  local rc=$?
  stop_units
  stop_slices
  reset_caps cleanup || true
  rm -rf "$wlat_dir"
  exit $rc
}
trap cleanup EXIT INT TERM

check_presence_timer preflight
check_caps preflight
reset_caps preflight

"$PY" "$here/bakeoff.py" prepare --jobs "$jobs" --schedule "$schedule"

phase() { # NAME KIND START END
  printf '{"schema":"blut.resp-phase/v1","phase":"%s","kind":"%s","gate":true,"start_unix_ms":%s,"end_unix_ms":%s,"flips":[],"aborted":null}\n' \
    "$1" "$2" "$3" "$4" >>"$rd/phases.jsonl"
}

# one_run REP ARM: one recorded run into $out/r<REP>-<ARM>.
one_run() {
  local rep=$1 arm=$2 tag="r$1$2"
  rd=$work/r$rep-$arm
  local state=$rd/state unit_tag=$id$tag
  check_presence_timer "$tag"
  reset_caps "$tag"
  check_caps "$tag"
  mkdir -p "$rd" "$state"
  cp "$resp/slo.toml" "$rd/slo.toml"
  local envs=() replay_args=() sample_extra=(--queue-every 0)
  if [ -n "$sched_nodes" ]; then
    # Every node's scratch state, broker.toml (own slices, own profile) and
    # env file; nodes.json records them (bakeoff.py cluster-setup).
    local setup
    setup=$("$PY" "$here/bakeoff.py" cluster-setup --jobs "$jobs" --schedule "$schedule" --arm "$arm" \
      --run-dir "$rd" --state "$state" --blut "$blut" --tag "$unit_tag") || exit 2
    eval "$setup"
    cp "$state/broker.toml" "$rd/broker.toml"
    envs=("--setenv=BLUT_BROKER_CONFIG=$state/broker.toml" "--setenv=BLUT_ADMISSION_DIR=$state/admission"
      "--setenv=XDG_STATE_HOME=$state/xdg/state" "--setenv=XDG_CONFIG_HOME=$state/xdg/config")
    replay_args=(--blut "$blut")
    sample_extra=(--broker-config "$state/broker.toml" --admission-dir "$state/admission" --blut "$state/bin/blut")
  elif [ "$arm" = B ]; then
    cp "$here/broker.candidate.toml" "$state/broker.toml"
    [ -z "$sched_broker_extra" ] || cat "$sched_broker_extra" >>"$state/broker.toml"
    cp "$state/broker.toml" "$rd/broker.toml"
    envs=("--setenv=BLUT_BROKER_CONFIG=$state/broker.toml" "--setenv=BLUT_ADMISSION_DIR=$state/admission"
      "--setenv=XDG_STATE_HOME=$state/xdg/state" "--setenv=XDG_CONFIG_HOME=$state/xdg/config")
    replay_args=(--blut "$blut")
    sample_extra=(--broker-config "$state/broker.toml" --admission-dir "$state/admission" --blut "$state/bin/blut")
  fi
  {
    printf '{"schema":"blut.resp-meta/v1","id":"%s","started_unix_ms":%s,' "$unit_tag" "$(now_ms)"
    printf '"kernel":"%s","host_cpus":%s,' "$(uname -r)" "$(nproc)"
    printf '"commit":"%s",' "$(git -C "$here" rev-parse HEAD 2>/dev/null || echo unknown)"
    printf '"blut":"%s",' "$("$blut" --version 2>/dev/null | head -1 || echo unknown)"
    printf '"phases":"A L","trace":"%s",' "$(basename "$schedule")"
    printf '"bakeoff":{"arm":"%s","rep":%s,"order":"%s","smoke":%s,' "$arm" "$rep" "$order" "$([ "$smoke" = 1 ] && echo true || echo false)"
    printf '"schedule":"%s","schedule_sha256":"%s","jobs_sha256":"%s","criteria_sha256":"%s"}}\n' \
      "$(basename "$schedule")" "$sched_sha" "$jobs_sha" "$crit_sha"
  } >"$rd/meta.json"
  local probe_unit=app-blut-bakeoff-probe-$unit_tag.service
  local sample_unit=blut-bakeoff-sample-$unit_tag.service
  local wlat_unit=blut-bakeoff-wlat-$unit_tag.service
  "$SYSTEMD_RUN" --user --quiet --collect --unit="$sample_unit" --slice=background.slice "--setenv=PATH=$PATH" "${envs[@]}" \
    -- "$PY" "$resp/sample.py" --out "$rd/samples.jsonl" --probe-unit "$probe_unit" "${sample_extra[@]}"
  units+=("$sample_unit")
  "$SYSTEMD_RUN" --user --quiet --collect --unit="$probe_unit" --slice=app.slice "--setenv=PATH=$PATH" \
    -- "$PY" "$resp/probe.py" --id "$unit_tag" --out "$rd/probe.jsonl"
  units+=("$probe_unit")
  "$SYSTEMD_RUN" --user --quiet --collect --unit="$wlat_unit" --slice=background.slice "--setenv=PATH=$PATH" \
    -- "$PY" "$here/bakeoff.py" wlat --dir "$wlat_dir" --out "$rd/wlat.jsonl"
  units+=("$wlat_unit")
  if [ -n "$sched_frametime_hz" ]; then
    local ft_unit=app-blut-bakeoff-frametime-$unit_tag.service
    "$SYSTEMD_RUN" --user --quiet --collect --unit="$ft_unit" --slice=app.slice "--setenv=PATH=$PATH" \
      -- "$PY" "$resp/frametime.py" run --hz "$sched_frametime_hz" --work-fraction "$sched_frametime_work" \
      --id "$unit_tag" --out "$rd/frametime.jsonl"
    units+=("$ft_unit")
  fi
  if [ -n "$sched_profile" ] && [ "$arm" = B ]; then
    # Scratch state only: the override and presence.json land in the run's
    # BLUT_ADMISSION_DIR. The override outlives the run's window and is
    # cleared after phase L.
    # The same scratch state the replayed jobs get (bakeoff.py STATE_ENV), so
    # the tick sees their jobs.
    local bstate=("BLUT_BROKER_CONFIG=$state/broker.toml" "BLUT_ADMISSION_DIR=$state/admission"
      "BLUT_EXP_STATE_DIR=$state/exp" "BLUT_REGISTRY_DB=$state/registry.db"
      "LAMU_TRAIN_DATA_DIR=$state/lamu/data" "LAMU_TRAIN_JOBS_DIR=$state/lamu/jobs"
      "XDG_CONFIG_HOME=$state/xdg/config" "XDG_DATA_HOME=$state/xdg/data"
      "XDG_STATE_HOME=$state/xdg/state" "XDG_CACHE_HOME=$state/xdg/cache")
    local hold=$(( sched_window_s + idle_secs + 600 ))
    [ "$hold" -le 86400 ] || hold=86400
    if ! env "${bstate[@]}" "$blut" host presence set "$sched_profile" --for "${hold}s" --reason "bakeoff $unit_tag" >&2; then
      if [ "$smoke" = 1 ]; then
        say "$tag: could not force presence to '$sched_profile' (SMOKE: carrying on; participation.py will say so)"
      else
        say "$tag: could not force presence to '$sched_profile'; the run is incomplete"
        exit 2
      fi
    fi
    local tick_unit=blut-bakeoff-tick-$unit_tag.service
    "$SYSTEMD_RUN" --user --quiet --collect --unit="$tick_unit" --slice=background.slice "--setenv=PATH=$PATH" \
      "${bstate[@]/#/--setenv=}" -- bash -c 'while :; do "$0" queue tick >/dev/null 2>&1; sleep 10; done' "$blut"
    units+=("$tick_unit")
  fi
  if [ -n "$sched_nodes" ]; then
    # Each node's profile, forced in its own scratch state, and its own
    # presence tick, which puts the profile's caps on its own slice. Its
    # slice is stopped and its runtime properties reverted after the run.
    local i nenv
    for i in $(seq 1 "$cluster_n"); do
      local nname=cluster_name_$i nprof=cluster_profile_$i nstate=cluster_state_$i nslice=cluster_slice_$i
      mapfile -t nenv <"${!nstate}/env"
      slices+=("${!nslice}")
      local hold=$(( sched_window_s + idle_secs + 600 ))
      [ "$hold" -le 86400 ] || hold=86400
      if ! env "${nenv[@]}" "$blut" host presence set "${!nprof}" --for "${hold}s" --reason "bakeoff $unit_tag" >&2; then
        say "$tag: could not force node ${!nname} to '${!nprof}'; the run is incomplete"
        exit 2
      fi
      local tick_unit=blut-bakeoff-tick-$unit_tag-${!nname}.service
      "$SYSTEMD_RUN" --user --quiet --collect --unit="$tick_unit" --slice=background.slice "--setenv=PATH=$PATH" \
        "${nenv[@]/#/--setenv=}" -- bash -c 'while :; do "$0" queue tick >/dev/null 2>&1; sleep 10; done' "$blut"
      units+=("$tick_unit")
    done
  fi
  for _ in $(seq 1 120); do [ -s "$rd/probe.jsonl" ] && break; sleep 0.5; done
  [ -s "$rd/probe.jsonl" ] || { say "the probe printed nothing in 60s"; exit 2; }
  if [ -n "$sched_frametime_hz" ]; then
    for _ in $(seq 1 60); do [ -s "$rd/frametime.jsonl" ] && break; sleep 0.5; done
    [ -s "$rd/frametime.jsonl" ] || { say "the frame-time probe printed nothing in 30s"; exit 2; }
  fi

  say "$tag: phase A (idle, ${idle_secs}s)"
  local a0 a1 l0 l1 rc=0
  a0=$(now_ms)
  sleep "$idle_secs"
  a1=$(now_ms)
  phase A idle "$a0" "$a1"
  say "$tag: phase L (arm $arm, $(basename "$schedule"))"
  l0=$(now_ms)
  "$PY" "$here/bakeoff.py" replay --jobs "$jobs" --schedule "$schedule" --arm "$arm" --run-dir "$rd" \
    --state "$state" "${replay_args[@]}" || rc=$?
  # A schedule that ends within one probe cycle leaves phase L without a mem
  # event; hold the phase open (both arms alike) so the report has one.
  local held=$(( ($(now_ms) - l0) / 1000 ))
  if [ "$held" -lt "$min_load_secs" ]; then sleep $(( min_load_secs - held )); fi
  l1=$(now_ms)
  phase L present "$l0" "$l1"
  [ -z "$sched_nodes" ] || "$PY" "$here/bakeoff.py" cluster-snapshot --run-dir "$rd" --blut "$blut" || true
  sleep 3
  stop_units
  if [ -n "$sched_profile" ] && [ "$arm" = B ]; then
    env "${bstate[@]}" "$blut" host presence clear >/dev/null 2>&1 || true
  fi
  if [ -n "$sched_nodes" ]; then
    for i in $(seq 1 "$cluster_n"); do
      local nstate=cluster_state_$i
      mapfile -t nenv <"${!nstate}/env"
      env "${nenv[@]}" "$blut" host presence clear >/dev/null 2>&1 || true
    done
    stop_slices
  fi
  # The tick units are stopped: lift what the arm's last tick put in force.
  reset_caps "$tag"
  if [ "$rc" = 2 ]; then say "$tag: the replay did not finish; the bake-off is incomplete"; exit 2; fi
  set +e
  "$PY" "$resp/report.py" --run "$rd" >/dev/null
  local rrc=$?
  set -e
  if [ "$rrc" = 2 ] || [ ! -f "$rd/summary.json" ]; then say "$tag: report.py found the run incomplete"; exit 2; fi
  "$PY" "$here/bakeoff.py" metrics --run "$rd" --phase L
  rm -rf "$state/bin" "$state/scratch"
  cp -a "$rd" "$out/r$rep-$arm"
  rm -rf "$rd"
  say "$tag: done (jobs exit $rc, report exit $rrc)"
}

if [ "$warm" = 1 ]; then
  say "warm-up: one unrecorded pass through arm W (build caches for both arms)"
  rd=$work/warm
  mkdir -p "$rd"
  "$PY" "$here/bakeoff.py" replay --jobs "$jobs" --schedule "$schedule" --arm W --run-dir "$rd" --state "$rd/state" || true
  rm -rf "$rd"
fi

wdirs=() bdirs=() cdirs=()
for r in $(seq 1 "$reps"); do
  for arm in $(arms "$order" "$r"); do
    one_run "$r" "$arm"
    case "$arm" in W) wdirs+=("$out/r$r-W") ;; B) bdirs+=("$out/r$r-B") ;; C) cdirs+=("$out/r$r-C") ;; esac
  done
done
rm -rf "$work"

smoke_flag=()
[ "$smoke" = 1 ] && smoke_flag=(--smoke)
set +e
if [ -n "$sched_nodes" ]; then
  "$PY" "$here/cluster.py" --criteria "$here/criteria.toml" --schedule "$schedule" \
    --one "${bdirs[@]}" --two "${cdirs[@]}" --out "$out/verdict.json" "${smoke_flag[@]}" | tee "$out/verdict.md"
elif [ -n "$sched_profile" ]; then
  "$PY" "$here/participation.py" --criteria "$here/criteria.toml" --schedule "$schedule" --jobs "$jobs" \
    --runs "${bdirs[@]}" --out "$out/verdict.json" "${smoke_flag[@]}" | tee "$out/verdict.md"
else
  "$PY" "$here/verdict.py" --criteria "$here/criteria.toml" --wrappers "${wdirs[@]}" --blut "${bdirs[@]}" \
    --out "$out/verdict.json" "${smoke_flag[@]}" | tee "$out/verdict.md"
fi
vrc=${PIPESTATUS[0]}
set -e
[ -f "$out/verdict.json" ] && sha256sum "$out/verdict.json" | tee "$out/verdict.json.sha256" >&2
exit "$vrc"
