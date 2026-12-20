#!/usr/bin/env bash
# Prints the GitHub release notes (Markdown) for one release tag. The release workflow and
# `scripts/flow.sh release rc` publish with it, so every release "OEH vX.Y.Z" reads the same way.
#
#   scripts/release-notes.sh v0.1.2 [<commit>]         # a release
#   scripts/release-notes.sh v0.1.2-rc.1 [<commit>]    # a release candidate (pre-release)
#
# <commit> defaults to the tag; pass it when the tag does not exist yet. The notes are: the summary
# and highlights from that version's section in the commit's CHANGELOG.md (a candidate falls back to
# [Unreleased]), every PR merged since the previous release grouped by its Conventional Commits type,
# how to get the release, and the compare link. Needs the history with tags and an authenticated `gh`.
set -euo pipefail
cd "$(dirname "$0")/.."

tag=${1:?usage: scripts/release-notes.sh vX.Y.Z[-rc.N] [commit]}
ref=${2:-$tag}
[[ $tag =~ ^v([0-9]+\.[0-9]+\.[0-9]+)(-rc\.[0-9]+)?$ ]] ||
  { echo "release-notes: tag must be vX.Y.Z or vX.Y.Z-rc.N (got '$tag')" >&2; exit 1; }
version=${BASH_REMATCH[1]}
rc=${BASH_REMATCH[2]}
repo=${GITHUB_REPOSITORY:-$(gh repo view --json nameWithOwner --jq .nameWithOwner)}
url="https://github.com/$repo"

# The previous release is the highest vX.Y.Z tag (candidates excluded) that is already in this one.
prev=""
while read -r t; do
  [ "$t" = "v$version" ] && continue
  if git merge-base --is-ancestor "$t" "$ref" 2>/dev/null; then prev=$t; break; fi
done < <(git tag -l 'v[0-9]*' --sort=-v:refname | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' || true)

# The body of "## [<name>]" in the CHANGELOG.md of the release commit (not of the working tree, which
# may be develop), without surrounding blank lines.
changelog=$(git show "$ref:CHANGELOG.md" 2>/dev/null || true)
section() {
  awk -v want="## [$1]" '
    /^## \[/ { if (on) exit; on = (index($0, want) == 1); next }
    /^\[[^]]+\]: / { if (on) exit }
    on' <<<"$changelog" | sed -e '/./,$!d' | sed -e ':a' -e '/^\n*$/{$d;N;ba' -e '}'
}
notes=$(section "$version")
[ -z "$notes" ] && [ -n "$rc" ] && notes=$(section Unreleased)
summary=$(sed '/^### /,$d' <<<"$notes" | sed -e ':a' -e '/^\n*$/{$d;N;ba' -e '}')
highlights=$(sed -n '/^### /,$p' <<<"$notes")

if [ -n "$rc" ]; then
  echo "> [!NOTE]"
  echo "> Release candidate of OEH v$version for gray testing. Fixes go to \`release/$version\` as \`fix/…\` PRs; the next candidate is tagged after them."
  echo
fi
if [ -n "$summary" ]; then echo "$summary"; echo; fi
if [ -n "$highlights" ]; then
  echo "## ✨ Highlights"
  echo
  echo "$highlights"
  echo
fi

# PRs: squash merges end in "(#N)", merge commits start with "Merge #N:" or "Merge pull request #N".
mapfile -t numbers < <(git log --format=%s "${prev:+$prev..}$ref" |
  sed -nE 's/.*\(#([0-9]+)\)$/\1/p; s/^Merge #([0-9]+):.*/\1/p; s/^Merge pull request #([0-9]+) .*/\1/p' | sort -un)
declare -A groups=()
cc='^([a-z]+)(\(([^)]*)\))?(!)?: (.+)$'
for n in "${numbers[@]}"; do
  line=$(gh pr view "$n" -R "$repo" --json title,author,state \
    --jq 'select(.state == "MERGED") | [.title, .author.login] | @tsv' 2>/dev/null) || continue
  [ -n "$line" ] || continue
  IFS=$'\t' read -r title author <<<"$line"
  if [[ $title =~ $cc ]]; then
    type=${BASH_REMATCH[1]} scope=${BASH_REMATCH[3]} bang=${BASH_REMATCH[4]} text=${BASH_REMATCH[5]}
  else
    type=other scope="" bang="" text=$title
  fi
  [ "$type" = release ] || [[ $title == chore\(release\)* ]] && continue
  case "$type" in
    feat) g=feat ;; fix) g=fix ;; perf) g=perf ;; docs) g=docs ;; *) g=other ;;
  esac
  [ -n "$bang" ] && g=breaking
  groups[$g]+="- ${scope:+**$scope:** }$text by @$author in #$n"$'\n'
done
if ((${#groups[@]})); then
  echo "## 🔀 Pull requests"
  for g in breaking feat fix perf docs other; do
    [ -n "${groups[$g]:-}" ] || continue
    case "$g" in
      breaking) h="Breaking changes" ;; feat) h="Features" ;; fix) h="Bug fixes" ;;
      perf) h="Performance" ;; docs) h="Documentation" ;; other) h="Maintenance" ;;
    esac
    printf '\n### %s\n\n%s' "$h" "${groups[$g]}"
  done
  echo
fi

echo "## 📦 Get this release"
echo
echo '```bash'
echo "git fetch origin --tags"
echo "git switch --detach $tag"
echo '```'
echo
if [ -n "$rc" ]; then
  echo "Every push to \`release/$version\` runs the full checks on Linux and WSL2 (Ubuntu 24.04)."
else
  echo "Platforms: Linux and WSL2 (Ubuntu 24.04). \`platform/linux\` and \`platform/wsl\` advance to this release once it passes on that platform."
fi
echo
if [ -n "$prev" ]; then
  echo "**Full changelog**: $url/compare/$prev...$tag"
else
  echo "**Full changelog**: $url/commits/$tag"
fi
