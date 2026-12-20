#!/usr/bin/env bash
# git-flow helper for the release manager. The rules are in CONTRIBUTING.md; this script only
# saves typing and keeps the branch names, versions, tags and release notes consistent.
#
#   scripts/flow.sh status                # main / develop / platform heads, open release and hotfix branches
#   scripts/flow.sh release start         # develop -> release/X.Y.Z with the next patch version, PR into main
#   scripts/flow.sh release start minor   # minor, major or an explicit X.Y.Z: only when the owner asks for it
#   scripts/flow.sh release rc            # tag the next vX.Y.Z-rc.N on the open release branch (gray testing)
#   scripts/flow.sh hotfix start          # main -> hotfix/X.Y.Z with the next patch version, PR into main
#
# Versions go up by one patch (0.1.2 -> 0.1.3), counted from the highest vX.Y.Z tag and any open
# release/hotfix branch. You finish a release or hotfix by merging its PR into main with "Create a
# merge commit". The release workflow then tags vX.Y.Z, publishes the GitHub release "OEH vX.Y.Z"
# (notes from scripts/release-notes.sh), verifies the commit on Linux and WSL2, advances each
# platform/* branch that passed, and opens the back-merge PR into develop.
set -euo pipefail
cd "$(dirname "$0")/.."

semver='^[0-9]+\.[0-9]+\.[0-9]+$'
die() { echo "flow: $*" >&2; exit 1; }
need_clean() { git diff --quiet && git diff --cached --quiet || die "working tree has uncommitted changes"; }

# The highest X.Y.Z among release tags and open release/hotfix branches (call after a fetch).
latest_version() {
  { git tag -l 'v[0-9]*' | sed -nE 's/^v([0-9]+\.[0-9]+\.[0-9]+)$/\1/p'
    git ls-remote --heads origin 'release/*' 'hotfix/*' | sed -nE 's#.*refs/heads/(release|hotfix)/([0-9]+\.[0-9]+\.[0-9]+)$#\2#p'
  } | sort -V | tail -1
}

next_version() { # patch (default) | minor | major | X.Y.Z
  local bump=${1:-patch} cur x y z
  if [[ $bump =~ $semver ]]; then echo "$bump"; return; fi
  cur=$(latest_version)
  [ -n "$cur" ] || die "no vX.Y.Z tag to count from"
  IFS=. read -r x y z <<<"$cur"
  case "$bump" in
    patch) echo "$x.$y.$((z + 1))" ;;
    minor) echo "$x.$((y + 1)).0" ;;
    major) echo "$((x + 1)).0.0" ;;
    *) die "the version is patch (default), minor, major or X.Y.Z (got '$bump')" ;;
  esac
}

# Writes the version into Cargo.toml and every python/*/pyproject.toml, and moves the changelog's
# [Unreleased] entries under "## [X.Y.Z] - <today>".
bump_versions() {
  local v=$1
  python3 - "$v" "$(date -u +%F)" <<'PY'
import pathlib, re, sys
v, today = sys.argv[1], sys.argv[2]
root = pathlib.Path(".")
cargo = root / "Cargo.toml"
text = cargo.read_text()
new, n = re.subn(r'(\[workspace\.package\][^\[]*?\nversion = ")[^"]+(")', rf'\g<1>{v}\2', text, count=1)
if n != 1:
    sys.exit("flow: no version under [workspace.package] in Cargo.toml")
cargo.write_text(new)
for py in sorted(root.glob("python/*/pyproject.toml")):
    t = py.read_text()
    t2, n = re.subn(r'(?m)^version = "[^"]+"', f'version = "{v}"', t, count=1)
    if n:
        py.write_text(t2)
log = root / "CHANGELOG.md"
t = log.read_text()
t, n = re.subn(r'(?m)^## \[Unreleased\]\n', f'## [Unreleased]\n\n## [{v}] - {today}\n', t, count=1)
if n != 1:
    sys.exit("flow: no '## [Unreleased]' heading in CHANGELOG.md")
m = re.search(r'(?m)^\[Unreleased\]: (\S+)/compare/(v[^.\s]+\.[^.\s]+\.[^.\s]+)\.\.\.(\S+)$', t)
if m:
    base, prev, head = m.groups()
    t = t.replace(m.group(0), f'[Unreleased]: {base}/compare/v{v}...{head}\n[{v}]: {base}/compare/{prev}...v{v}', 1)
log.write_text(t)
PY
  cargo update --workspace --quiet
  git add Cargo.toml Cargo.lock python/*/pyproject.toml CHANGELOG.md
  git commit -q -m "chore(release): version $v"
}

start_branch() { # kind from bump
  local kind=$1 from=$2 v branch body
  need_clean
  git fetch -q origin --tags
  v=$(next_version "${3:-}")
  branch="$kind/$v"
  git rev-parse -q --verify "refs/tags/v$v" >/dev/null && die "tag v$v already exists"
  git ls-remote --exit-code --heads origin "$branch" >/dev/null && die "$branch already exists on origin"
  echo "flow: $branch (OEH v$v)"
  git switch -q -c "$branch" "origin/$from"
  bump_versions "$v"
  git push -q -u origin "$branch"
  if [ "$kind" = release ]; then
    body="Release OEH v$v, cut from develop. Gray testing runs on this branch: \`scripts/flow.sh release rc\` tags each candidate, and every push here runs the platform checks (Linux, WSL2). Only fixes land here (fix/* PRs with base $branch).

Merge with **Create a merge commit** when the owner signs off. The release workflow then tags v$v, publishes the release OEH v$v, verifies it on Linux and WSL2, advances platform/*, and opens the back-merge into develop."
  else
    body="Hotfix OEH v$v, cut from main. Put the fix on this branch, then merge with **Create a merge commit**. The release workflow then tags v$v, publishes the release OEH v$v, verifies it on Linux and WSL2, advances platform/*, and opens the back-merge into develop."
  fi
  gh pr create --base main --head "$branch" --title "release: v$v" --body "$body"
}

case "${1:-} ${2:-}" in
  "status "*|"status")
    git fetch -q origin --tags
    for b in main develop platform/linux platform/wsl; do
      printf '%-16s %s\n' "$b" "$(git log -1 --format='%h %cs %s' "origin/$b" 2>/dev/null || echo '(missing)')"
    done
    echo "latest tags:  $(git tag -l 'v*' --sort=-v:refname | head -5 | tr '\n' ' ')"
    echo "next release: $(next_version patch) (patch)"
    echo "open release/hotfix branches:"
    git branch -r --list 'origin/release/*' 'origin/hotfix/*' | sed 's/^/  /'
    echo "develop is $(git rev-list --count origin/main..origin/develop) commits ahead of main"
    ;;
  "release start") start_branch release develop "${3:-}" ;;
  "hotfix start") start_branch hotfix main "${3:-}" ;;
  "release rc")
    git fetch -q origin --tags
    v=${3:-}
    if [ -z "$v" ]; then
      mapfile -t open < <(git ls-remote --heads origin 'release/*' | sed -nE 's#.*refs/heads/release/([0-9]+\.[0-9]+\.[0-9]+)$#\1#p')
      [ "${#open[@]}" -eq 1 ] || die "${#open[@]} release branches are open; name one: scripts/flow.sh release rc X.Y.Z"
      v=${open[0]}
    fi
    [[ $v =~ $semver ]] || die "version must be X.Y.Z (got '$v')"
    git rev-parse -q --verify "origin/release/$v" >/dev/null || die "origin/release/$v does not exist"
    n=1
    while git rev-parse -q --verify "refs/tags/v$v-rc.$n" >/dev/null; do n=$((n + 1)); done
    tag="v$v-rc.$n"
    notes=$(mktemp)
    scripts/release-notes.sh "$tag" "origin/release/$v" >"$notes"
    git tag -a "$tag" "origin/release/$v" -m "OEH $tag"
    git push -q origin "$tag"
    gh release create "$tag" --verify-tag --prerelease --title "OEH $tag" --notes-file "$notes"
    rm -f "$notes"
    echo "tagged $tag on origin/release/$v"
    ;;
  *)
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
