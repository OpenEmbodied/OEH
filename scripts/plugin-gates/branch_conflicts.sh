#!/usr/bin/env bash
# Active-branch conflict simulation: which extra conflicts would a candidate add for the lines that are running?
#
#   scripts/plugin-gates/branch_conflicts.sh [--cand <ref>] [--base <ref>] [--hours N] [--include-plugin] [--files]
#
# For every branch (local, and origin/*) whose tip commit is at most N hours old (default 24), run
#   git merge-tree --write-tree --name-only --no-messages <base> <branch>     (base default origin/develop)
#   git merge-tree --write-tree --name-only --no-messages <cand> <branch>     (cand default HEAD)
# and print, per branch, the conflicting files each way and the EXTRA ones (in the candidate merge, not in the base merge).
# Nothing is checked out, nothing is written but loose tree objects. Run `git fetch origin` first.
#
# Branches skipped: the base and candidate refs themselves, origin/HEAD, the trunk (local and origin/), and (unless
# --include-plugin) every plugin/* branch: they descend from the trunk and conflict with the candidate by construction.
# A local branch and its origin/ twin at the same commit are listed once.
# Table columns: branch, tip date, conflicts vs base, conflicts vs candidate, extra. --files lists the extra files.
# A merge-tree that fails for another reason than conflicts (exit not 0 or 1) is shown as ERR. Exit status is 0.
set -uo pipefail
cand=HEAD; base=origin/develop; hours=24; include_plugin=0; files=0
while [ $# -gt 0 ]; do
  case "$1" in
    --cand) cand=$2; shift 2;;
    --base) base=$2; shift 2;;
    --hours) hours=$2; shift 2;;
    --include-plugin) include_plugin=1; shift;;
    --files) files=1; shift;;
    -h|--help) sed -n '2,19p' "$0"; exit 0;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
git rev-parse --verify -q "$base^{commit}" >/dev/null || { echo "no such base $base" >&2; exit 2; }
git rev-parse --verify -q "$cand^{commit}" >/dev/null || { echo "no such candidate $cand" >&2; exit 2; }
base_sha=$(git rev-parse "$base^{commit}"); cand_sha=$(git rev-parse "$cand^{commit}")
since=$(( $(date +%s) - hours * 3600 ))

conflicts() {  # conflicts <a> <b>: file names, sorted; prints ERR on failure
  local out rc
  out=$(git merge-tree --write-tree --name-only --no-messages "$1" "$2" 2>&1); rc=$?
  if [ $rc -gt 1 ]; then echo ERR; return; fi
  printf '%s\n' "$out" | tail -n +2 | sed '/^$/d' | sort -u
}

printf 'candidate %s (%s)\nbase      %s (%s)\nactive since %s (last %sh)\n\n' "$cand" "${cand_sha:0:9}" "$base" "${base_sha:0:9}" \
  "$(date -r "$since" '+%Y-%m-%d %H:%M')" "$hours"
printf '%-62s %-16s %6s %6s %6s\n' branch "tip date" base cand extra
seen=" "; total_extra=0; n=0; n_extra=0
while read -r ref sha ts; do
  short=${ref#refs/heads/}; short=${short#refs/remotes/}
  case "$short" in origin/HEAD|origin|origin/develop|origin/exp/plugin-trunk|exp/plugin-trunk|develop) continue;; esac
  [ "$sha" = "$base_sha" ] && continue
  [ "$ts" -ge "$since" ] || continue
  if [ $include_plugin = 0 ]; then case "$short" in plugin/*|origin/plugin/*) continue;; esac; fi
  case "$seen" in *" $sha "*) continue;; esac   # local branch and its origin twin: once
  seen="$seen$sha "
  [ "$sha" = "$cand_sha" ] && continue
  n=$((n+1))
  cb=$(conflicts "$base_sha" "$sha"); cc=$(conflicts "$cand_sha" "$sha")
  if [ "$cb" = ERR ] || [ "$cc" = ERR ]; then
    printf '%-62s %-16s %6s %6s %6s\n' "${short:0:62}" "$(date -r "$ts" '+%m-%d %H:%M')" "$cb" "$cc" "ERR"; continue
  fi
  nb=$(printf '%s' "$cb" | grep -c .); nc=$(printf '%s' "$cc" | grep -c .)
  extra=$(comm -13 <(printf '%s\n' "$cb") <(printf '%s\n' "$cc") | sed '/^$/d'); ne=$(printf '%s' "$extra" | grep -c .)
  [ "$ne" -gt 0 ] && n_extra=$((n_extra+1)); total_extra=$((total_extra+ne))
  printf '%-62s %-16s %6s %6s %6s\n' "${short:0:62}" "$(date -r "$ts" '+%m-%d %H:%M')" "$nb" "$nc" "$ne"
  [ $files = 1 ] && [ "$ne" -gt 0 ] && printf '%s\n' "$extra" | sed 's/^/      + /'
done < <(git for-each-ref --format='%(refname) %(objectname) %(committerdate:unix)' refs/heads refs/remotes/origin)
printf '\nbranches checked: %s; with extra conflicts: %s; extra conflicting files in total: %s\n' "$n" "$n_extra" "$total_extra"
