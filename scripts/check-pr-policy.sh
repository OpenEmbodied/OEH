#!/usr/bin/env bash
# Check one PR against the branch model in CONTRIBUTING.md. CI calls this with the PR's head branch,
# base branch and title; you can run it locally the same way before you open a PR.
#
#   scripts/check-pr-policy.sh <head-branch> <base-branch> "<pr title>"
#
# It checks three things: the head branch name has a known prefix, that prefix may target this base,
# and the title follows Conventional Commits (it becomes the squash commit on develop). It exits 1
# with one line per problem.
set -euo pipefail
head=${1:?head branch}
base=${2:?base branch}
title=${3:?pr title}

problems=()
fail() { problems+=("$1"); }

topic='^(feat|fix|docs|ci|build|refactor|perf|test|chore|revert|exp|plugin)/[a-z0-9][a-z0-9._-]*(/[a-z0-9._-]+)*$'
# Branches that agent tools and bots create by default count as topic branches.
agent='^(claude|codex|dependabot)/.+$'
semver='[0-9]+\.[0-9]+\.[0-9]+'
release="^release/${semver}$"
hotfix="^hotfix/${semver}$"

is_topic() { [[ $1 =~ $topic || $1 =~ $agent ]]; }

case "$base" in
  main)
    [[ $head =~ $release || $head =~ $hotfix ]] ||
      fail "only release/X.Y.Z and hotfix/X.Y.Z merge into main (got '$head'); feature work targets develop: gh pr edit --base develop"
    ;;
  develop)
    if ! is_topic "$head" && ! [[ $head =~ $release || $head =~ $hotfix || $head =~ ^chore/back-merge-v ]]; then
      fail "head branch '$head' needs a type prefix: feat/ fix/ docs/ ci/ build/ refactor/ perf/ test/ chore/ revert/ exp/ (lowercase, e.g. feat/eval-study-export)"
    fi
    ;;
  release/*|hotfix/*)
    [[ $head =~ ^(fix|docs|test|ci|chore|revert)/ || $head =~ $agent ]] ||
      fail "a release or hotfix branch only takes fixes (fix/ docs/ test/ ci/ chore/ revert/), not '$head'; new features go to develop"
    ;;
  platform/*)
    fail "platform/* branches are advanced by the release workflow only; send the change to develop (or hotfix/X.Y.Z for main)"
    ;;
  *)
    # Stacked PRs (base = another topic branch) are fine; their own head still needs a valid name.
    is_topic "$head" || fail "head branch '$head' needs a type prefix (feat/ fix/ docs/ ...)"
    ;;
esac

types='feat|fix|docs|ci|build|refactor|perf|test|chore|revert|release'
[[ $title =~ ^($types)(\([A-Za-z0-9._/,-]+\))?!?:\ [^[:space:]] ]] ||
  fail "title must follow Conventional Commits, e.g. 'feat(eval): add study export' or 'fix(rpc): ...' (types: ${types//|/, })"

if ((${#problems[@]})); then
  printf 'PR policy: %s\n' "${problems[@]}" >&2
  exit 1
fi
echo "PR policy: ok ($head -> $base)"
