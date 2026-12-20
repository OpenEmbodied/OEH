#!/usr/bin/env bash
# The evaluation gate: python/oeh-eval and python/oeh-policy against a real kernel, with every skip listed; then the plugin
# host they share (python/oeh-plugins).
#
# Why its own script and CI job: the OEH conditions run through oeh-policy, whose tests no workflow ran
# (scripts/test-policy.sh was in none), and the evaluator's suite outgrew test-python.sh's five minutes. Why the skip
# ceiling: without OpenCV the evaluator suite skipped 22 tests and the RoboTwin policy tests errored, and the run still
# looked green (2026-09-28). A skip is a test that did not run; the known ones are listed below, and one more fails.
#
#   scripts/test-eval.sh                      # needs a venv with the packages CI installs (see .github/workflows)
#   EVAL_PYTHON=/path/to/python scripts/test-eval.sh
#   OEH_TEST_FULL=1 scripts/test-eval.sh      # also the tests marked slow (the default deselects them)
#   OEH_TEST_WORKERS=0 scripts/test-eval.sh   # serially (default: 4 workers when pytest-xdist is installed)
#
# Known skips (reason printed by pytest -rs): Linux-only tests on macOS (5, need /proc); upstream checkouts not on the
# host, each enabled by its variable: OEH_TEST_ROBOTWIN_ROOT (with OEH_TEST_OPENWAM_ROOT: eval 2, policy 2),
# OEH_TEST_OPENWAM_ROOT (XPolicyLab fa431ec's OpenWAM: policy 13, eval 2), OEH_EVAL_XPOLICYLAB_ROOT (1),
# OEH_TEST_PANEL60 (1), OEH_TEST_LIBERO_PLUS_ROOT (with OEH_TEST_LIBERO_ROOT and OEH_TEST_OPENWAM_ROOT: eval 1,
# rebuilding the LIBERO-Plus panel50 from the pinned checkouts), OEH_TEST_LIBERO_ROOT (eval 1, the LIBERO panel50's
# tasks in the pinned checkout), OEH_TEST_ROBOCASA_GR1_ROOT (or OEH_TEST_OPENWAM_ROOT or OEH_TEST_ROBOSUITE_ROOT: eval
# 1, the RoboCasa GR1 adapter's vendored files against whichever pinned checkouts are set), OEH_TEST_VLABENCH_ROOT (eval
# 2, the vendored VLABench files and the panel's track index against the pinned checkout), OEH_TEST_ROBOCASA365_ROOT
# (or OEH_TEST_OPENWAM_ROOT or OEH_TEST_ROBOSUITE_RC365_ROOT: eval 1, the RoboCasa365 adapter's vendored files),
# OEH_TEST_GENMANIP_ROOT (eval 5, EBench's GenManip stand-ins against GenManip 1958e37 and its instance listing
# regenerated), OEH_TEST_GENMANIP_CLIENT_ROOT (eval 1, the client stand-in against genmanip-client 7a4b7aa) and
# OEH_TEST_EBENCH_PYTHON (with OEH_TEST_GENMANIP_CLIENT_ROOT: eval 1, a campaign through the real EBench client),
# OEH_XPL_WIRE_TEST (policy 1, the live camera through the pinned XPolicyLab codec on PYTHONPATH). Not a variable:
# the pyrualean package (policy 1, its RoboDojo locate tools on public RGB), allowed only while it is not importable.
# A set variable allows none of its skips, so a wrong path fails instead of passing quietly.
#
# Also needed: a `python3` on PATH (the fake Codex scripts and RoboDojo's summarizer run it) and, on Linux, a C
# toolchain for Rust to link (build-essential). A small machine may need CARGO_BUILD_JOBS=4 for cargo test.
set -euo pipefail
cd "$(dirname "$0")/.."
EVAL_PYTHON="${EVAL_PYTHON:-$PWD/python/oeh-sdk/.venv/bin/python}"
[ -x "$EVAL_PYTHON" ] || { echo "test-eval.sh: no python at $EVAL_PYTHON (set EVAL_PYTHON)" >&2; exit 1; }
"$EVAL_PYTHON" -c 'import cv2, h5py, numpy, PIL, pytest, websockets, yaml, scipy, tiktoken, jsonschema, msgpack, msgpack_numpy, pydantic' || {
  echo "test-eval.sh: the evaluator's test dependencies are missing (pytest pytest-asyncio numpy pillow pyyaml websockets opencv-python-headless h5py scipy tiktoken jsonschema msgpack msgpack-numpy pydantic)" >&2
  exit 1
}
cargo build -p oeh-cli --locked --features oeh-brain/tls
export OEH_TEST_KERNEL="$PWD/target/debug/oeh"
# oeh-vla: the study export (oeh_eval.study_export) writes episodes with its trajectory and OpenWAM exporters.
# oeh-backend-wallx: the WallX backend plugin (test_wallx_backend_spec loads it as a launched policy would).
# oeh-plugins: the plugin host oeh_policy and oeh_eval import (oeh_policy.plugins, oeh_eval.plugins).
export PYTHONPATH="$PWD/python/oeh-eval:$PWD/python/oeh-policy:$PWD/python/oeh-plugins:$PWD/python/oeh-sdk:$PWD/python/oeh-vla:$PWD/python/oeh-backend-wallx${PYTHONPATH:+:$PYTHONPATH}"

case "$(uname -s)" in
  Linux) proc_skips=0 ;;
  *) proc_skips=5 ;;
esac
upstream() { [ -n "${!1:-}" ] && echo 0 || echo "$2"; }
# Upstream-comparison tests each variable enables when it is set.
eval_ceiling=$((proc_skips + $(upstream OEH_TEST_ROBOTWIN_ROOT 2) + $(upstream OEH_EVAL_XPOLICYLAB_ROOT 1)
  + $(upstream OEH_TEST_PANEL60 1) + $(upstream OEH_TEST_LIBERO_PLUS_ROOT 1) + $(upstream OEH_TEST_LIBERO_ROOT 1)
  + $(upstream OEH_TEST_ROBOCASA_GR1_ROOT 1) + $(upstream OEH_TEST_VLABENCH_ROOT 2)
  + $(upstream OEH_TEST_ROBOCASA365_ROOT 1) + $(upstream OEH_TEST_GENMANIP_ROOT 5)
  + $(upstream OEH_TEST_GENMANIP_CLIENT_ROOT 1) + $(upstream OEH_TEST_EBENCH_PYTHON 1)
  + $(upstream OEH_TEST_OPENWAM_ROOT 2)))
pyrualean_skips=$("$EVAL_PYTHON" -c 'import pyrualean.hosts.robodojo_tools' 2>/dev/null && echo 0 || echo 1)
policy_ceiling=$(( $(upstream OEH_TEST_ROBOTWIN_ROOT 2) + $(upstream OEH_TEST_OPENWAM_ROOT 13)
  + $(upstream OEH_XPL_WIRE_TEST 1) + pyrualean_skips ))

# The fast set by default (what a pull request runs): tests marked `slow` (full real-kernel campaigns, multi-second
# wall-clock waits; the marker is registered in each package's pyproject.toml) are deselected. OEH_TEST_FULL=1 runs
# every test, as the run after a merge does. pytest counts a deselected test as "deselected", never as "skipped", and
# no known skip above is marked slow, so the same ceilings hold in both modes.
if [ "${OEH_TEST_FULL:-0}" = 1 ]; then
  select=()
  echo "test-eval.sh: full set (OEH_TEST_FULL=1)"
else
  select=(-m "not slow")
  echo "test-eval.sh: fast set, tests marked slow deselected (OEH_TEST_FULL=1 runs them too)"
fi
# Four pytest-xdist workers when the venv has pytest-xdist (optional; without it the suites run serially as before).
# Most of these tests wait on a real kernel or on a fake simulator's subprocesses, so four workers cut the run well
# below the CI job's eight minutes even on its two CPUs (two workers ran oeh-eval in 3.5 min and the 2.5k oeh-policy
# tests past the box). Every test has its own temp directories, sockets, ports and kernel, and neither package opens
# iceoryx2 frame streams (their service names are machine-global), so the workers share nothing. Under xdist pytest's
# summary leaves out "deselected"; it still counts skips, which is all the ceiling reads. OEH_TEST_WORKERS=0 runs
# serially; any other value goes to -n (e.g. auto).
workers=()
if [ "${OEH_TEST_WORKERS:-4}" != 0 ] && "$EVAL_PYTHON" -c 'import xdist' 2>/dev/null; then
  workers=(-n "${OEH_TEST_WORKERS:-4}")
  echo "test-eval.sh: ${OEH_TEST_WORKERS:-4} pytest-xdist workers (OEH_TEST_WORKERS=0 runs serially)"
fi

status=0
run_suite() {
  local name=$1 dir=$2 ceiling=$3 log
  log=$(mktemp -t "test-eval-$name.XXXXXX")
  echo "== $name (at most $ceiling skipped) =="
  # ${a[@]+...}: an empty array under `set -u` is an error in bash 3.2 (macOS).
  # --durations: the slowest tests, for keeping the CI job inside its time box.
  # faulthandler_timeout: a test still running after OEH_TEST_HANG_DUMP seconds (default 300) dumps every thread's stack
  # without being stopped, so a hung real-kernel test names itself before the job's time box cancels the run.
  if ! "$EVAL_PYTHON" -m pytest -q -p no:cacheprovider -rs --durations=25 -o faulthandler_timeout="${OEH_TEST_HANG_DUMP:-300}" ${select[@]+"${select[@]}"} ${workers[@]+"${workers[@]}"} "$dir" 2>&1 | tee "$log"; then
    status=1
  fi
  local skipped
  skipped=$(grep -Eo '[0-9]+ skipped' "$log" | tail -1 | grep -Eo '[0-9]+' || echo 0)
  if [ "$skipped" -gt "$ceiling" ]; then
    echo "test-eval.sh: $name skipped $skipped tests, more than the $ceiling known skips: a dependency is missing or a test lost its precondition (reasons above)" >&2
    status=1
  fi
  rm -f "$log"
}
run_suite oeh-eval python/oeh-eval/tests "$eval_ceiling"
run_suite oeh-policy python/oeh-policy/tests "$policy_ceiling"
# The plugin host both suites import: its own rules (dispatch, lifecycle and dispose, the manifest schema). No known skip.
run_suite oeh-plugins python/oeh-plugins/tests 0
[ "$status" -eq 0 ] && echo "test-eval.sh: ok" || echo "test-eval.sh: FAILED" >&2
exit "$status"
