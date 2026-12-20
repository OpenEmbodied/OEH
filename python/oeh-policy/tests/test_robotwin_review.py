"""RoboTwin's review port (oeh_policy.robotwin_review): the contract and method, the candidate taken from the released
client, the prompt set, the template, and review decisions (student, edit, eef, a hold, the fallback) end to end
through the real kernel, one native EE16 row per official call as RoboTwin's eval callback asks for them."""
from __future__ import annotations

import concurrent.futures
import copy
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from oeh_policy.evidence import validate_attempt
from oeh_policy.profiles import PLACEHOLDER
from oeh_policy.robotwin import OpenWAMBackend, RoboTwinContract, import_official_client, review_prompt_paths
from oeh_policy.robotwin_bounds import apply_pinned_bounds, derive_bounds
from oeh_policy.robotwin_hybrid import CONTROL_HZ, dual_to_ee16, endpose_to_dual
from oeh_policy.robotwin_review import PROPOSAL_FRAME, RoboTwinReviewMethod, check_review_workspace
from oeh_policy.runtime import Runtime
from oeh_policy.teacher import PROMPT_DIR, prompt_dir, prompt_identity, prompt_text, task_context

from test_review_mode import KEY, FakeTeacher, assessment, empty_fields, secret_free
from test_robotwin_hybrid import Arms, FixtureContract, endpose, hybrid_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
FIXTURES = Path(__file__).resolve().parents[2] / "oeh-eval/tests/fixtures/robotwin"
WORKSPACE = {"frame": "robotwin_world", "quaternion": "wxyz", "left_xyz_bounds": [[-1, .2], [-1, 1], [.5, 1.5]],
             "right_xyz_bounds": [[-.2, 1], [-1, 1], [.5, 1.5]], "bounds_source": "synthetic fixture"}
INSTRUCTION = "Stack the two bowls on top of each other."
needs_kernel = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")


def review_config(tmp_path, url="http://127.0.0.1:9/v1", kernel="kernel", **review):
    """A synthetic RoboTwin review configuration: the hybrid fixture's fields without the hybrid's blocks, the review
    workspace, and a Responses API teacher whose key lives in a file."""
    key = tmp_path / "secrets" / "openai.env"
    key.parent.mkdir(exist_ok=True)
    key.write_text(f"OPENAI_API_KEY={KEY}\n")
    cfg = hybrid_config(tmp_path, kernel, tmp_path / "unused-providers.yaml")
    for name in ("brain", "escalation", "primitives"):
        cfg.pop(name)
    cfg.update(mode="review", max_chunk_steps=4, decision_seconds=5, review_workspace=copy.deepcopy(WORKSPACE),
               review={"call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
                       "task": "stack_bowls_two", "control_hz": CONTROL_HZ,
                       "teacher": {"model": "synthetic-teacher", "reasoning_effort": "high", "api_key_file": str(key),
                                   "base_url": url, "request_timeout_s": 10, "max_attempts": 1, "retry_delays_s": [0],
                                   "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}},
                       **review})
    return cfg


class ReviewBackend:
    """OpenWAM on RoboTwin as review mode asks it: one whole chunk of native EE16 rows on the current observation,
    each row moving the left wrist a further 5 mm in x (gripper commands unchanged)."""

    def __init__(self):
        self.obs, self.chunks, self.instructions = None, 0, []

    def reset(self):
        pass

    def update_obs(self, obs):
        self.obs = obs

    def get_action(self):
        raise AssertionError("review mode asks the backend for whole chunks only")

    def review_chunk(self, rows):
        self.chunks += 1
        self.instructions.append(self.obs["instruction"])
        row, chunk = dual_to_ee16(endpose_to_dual(self.obs["state"])), []
        for _ in range(rows):
            row = row.copy()
            row[0] += .005
            chunk.append(row)
        return chunk


async def official_calls(runtime, contract, arms, calls):
    """RoboTwin's eval callback, ``calls`` times: one observation, one admitted EE16 row, one native step."""
    executed = []
    for _ in range(calls):
        await runtime.update_obs({"native": arms.native(), "instruction": INSTRUCTION})
        action = contract.validate_action(await runtime.next_action(), runtime.cfg["action_limits"])
        ticket = await runtime.before_action(action)
        arms.take(action)
        await runtime.after_action(ticket, action, contract.project_state(arms.native()["endpose"]), False)
        executed.append(action)
    return executed


def kinds(runtime, kind):
    return [event["payload"] for event in runtime.events if event["kind"] == kind]


# ---------------------------------------------------------------- contract, method, workspace

def test_the_review_workspace_is_robotwins_world_box_from_the_pinned_files():
    assert check_review_workspace(WORKSPACE)["left_xyz_bounds"] == WORKSPACE["left_xyz_bounds"]
    for change in ({"left_xyz_bounds": PLACEHOLDER}, {"bounds_source": f"{PLACEHOLDER}: derive"},
                   {"bounds_source": " "}, {"frame": "env_relative_world"}, {"quaternion": "xyzw"},
                   {"right_xyz_bounds": [[1, 0], [-1, 1], [.5, 1.5]]}, {"extra": True}):
        with pytest.raises(ValueError):
            check_review_workspace({**WORKSPACE, **change})
    with pytest.raises(ValueError, match="review_workspace"):
        check_review_workspace(None)


def test_the_contract_binds_review_mode_and_refuses_what_only_robodojo_or_the_hybrid_configure(tmp_path):
    contract = RoboTwinContract()
    bound = contract.check_policy(review_config(tmp_path))
    assert (contract.mode, contract.hybrid, contract.review_rows) == ("review", False, 4)
    assert bound["review"]["control_hz"] == CONTROL_HZ == 250 / 15 and bound["review"]["teacher"]["max_invalid"] == 6
    assert contract.review_cameras == ("cam_head", "cam_left_wrist", "cam_right_wrist")
    cfg = review_config(tmp_path)
    for change in ({"brain": {"provider": "codex"}}, {"escalation": {}}, {"primitives": {}},
                   {"max_chunk_steps": 0}, {"gripper_state_semantics": "measured"},
                   {"review": {**cfg["review"], "control_hz": 25}},
                   {"review": {**cfg["review"], "guard": {"enforce": True}}},
                   {"review": {**cfg["review"], "schedule": "on_stall", "on_stall": {}}},
                   {"review": {**cfg["review"], "teacher": {**cfg["review"]["teacher"], "channel": "brain"}}},
                   {"review_workspace": None}, {"review": None}):
        with pytest.raises(ValueError):
            RoboTwinContract().check_policy({**cfg, **change})
    fast = {key: value for key, value in cfg.items() if key not in {"review", "review_workspace"}}
    fast.update(mode="fast", max_chunk_steps=1)
    assert RoboTwinContract().check_policy(fast)["mode"] == "fast"
    for leftover in ("review", "review_workspace"):
        with pytest.raises(ValueError, match="only RoboTwin's review mode"):
            RoboTwinContract().check_policy({**fast, leftover: cfg[leftover]})
    leaked = copy.deepcopy(cfg)
    leaked["review"]["teacher"]["api_key_file"] = KEY
    with pytest.raises(ValueError, match="never contain a key"):
        RoboTwinContract().check_policy(leaked)


def test_review_identity_pins_the_robotwin_prompt_files(tmp_path):
    paths = review_prompt_paths()
    assert [path.name for path in paths] == ["SKILL.md", "gate_prompt.md", "teacher_context.md", "task_context.json"]
    assert paths[1] == (PROMPT_DIR / "gate_prompt.md").resolve()  # the shared gate prompt, verbatim
    assert all(path.parent == prompt_dir("robotwin").resolve() for path in paths if path.name != "gate_prompt.md")
    contract = FixtureContract()
    contract.check_policy(review_config(tmp_path))
    cfg = review_config(tmp_path)
    with pytest.raises(ValueError, match="teacher prompt file SKILL.md"):
        RoboTwinContract.check_native(contract, cfg)


def test_the_method_keeps_openwams_rows_and_bounds_only_its_own(tmp_path):
    cfg = RoboTwinContract().check_policy(review_config(tmp_path))
    method = RoboTwinReviewMethod(cfg)
    state = RoboTwinContract().project_state(endpose())
    method.seed(state)
    far = dual_to_ee16(endpose_to_dual(state))
    far[0] = 5.0  # far outside the box: OpenWAM's own row is still executed as it came (the direct condition's)
    candidate = [far, dual_to_ee16(endpose_to_dual(state))]
    ids = {"observation_id": "o", "candidate_id": "c", "reason": "aligned"}
    rows = method.rows({**ids, "mode": "student", "steps": 2}, candidate, state)
    assert [row.tobytes() for row in rows] == [row.tobytes() for row in candidate]
    assert all(row is not source for row, source in zip(rows, candidate))
    target = {arm: {"position": list(np.asarray(state[arm + "_endpose"][:3], float)),
                    "quaternion_wxyz": list(np.asarray(state[arm + "_endpose"][3:], float)),
                    "gripper_closed": False} for arm in ("left", "right")}
    target["right"]["position"][2] += .03
    eef = method.rows({**ids, "mode": "eef", "steps": 2, "target": target}, candidate, state)
    assert len(eef) == 2 and all(row.dtype == np.float32 and row.shape == (16,) for row in eef)
    np.testing.assert_allclose([row[10] for row in eef], [.92, .93], atol=1e-6)  # 2 cm per row toward +3 cm
    outside = RoboTwinContract().project_state(endpose(left=(.19, -.1, .9)))
    target["left"]["position"] = [.23, -.1, .9]  # past the box's x edge 0.2: a correction is refused
    with pytest.raises(ValueError, match="workspace"):
        method.rows({**ids, "mode": "eef", "steps": 2, "target": target}, candidate, outside)
    packet = method.packet_state(candidate, state)
    assert packet["student_proposal"]["frame"] == PROPOSAL_FRAME and packet["student_proposal"]["rows"] == 2
    assert method.packet_state([], state)["student_proposal"]["rows"] == 0
    executed = method.executed_rows(candidate, state)
    assert set(executed[0]) == {"left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"}


# ---------------------------------------------------------------- the prompt set

def test_the_prompt_set_covers_every_pinned_task_and_names_no_model():
    limits = re.findall(r"(?m)^(\w+):\s*\d+\s*$",
                        (FIXTURES / "RoboTwin/task_config/_eval_step_limit.yml").read_text(encoding="utf-8"))
    data = json.loads((prompt_dir("robotwin") / "task_context.json").read_text(encoding="utf-8"))
    assert sorted(data["notes"]) == sorted(limits) and len(limits) == 50
    assert "no_arm_return" not in data  # RoboTwin's checks never need the arms back
    context = task_context("stack_bowls_two", "robotwin")
    assert context == {"task": "stack_bowls_two", "process": data["notes"]["stack_bowls_two"]}
    text = prompt_text(None, "robotwin")
    assert text.startswith("# RoboTwin hybrid policy agent") and "this persistent agent" in " ".join(text.split())
    assert (PROMPT_DIR / "gate_prompt.md").read_text(encoding="utf-8") in text and "robodojo_execute" in text
    for path in review_prompt_paths():
        named = re.findall(r"\bGPT\b|\bgpt-|\bClaude\b|\bGemini\b|\bAstra\b|\bLuna\b|\bSol\b|\bCodex\b",
                           path.read_text(encoding="utf-8"))
        assert not named or path.name == "gate_prompt.md", (path.name, named)
    robodojo, robotwin = prompt_identity(), prompt_identity(None, "robotwin")
    assert robotwin["files"]["gate_prompt.md"] == robodojo["files"]["gate_prompt.md"]
    assert robotwin["prompt_sha256"] != robodojo["prompt_sha256"] and robotwin["tool_sha256"] == robodojo["tool_sha256"]


# ---------------------------------------------------------------- the template

def test_the_review_template_validates_once_its_bounds_come_from_the_pinned_files(tmp_path):
    template = json.loads((EXAMPLES / "robotwin-review.template.json").read_text(encoding="utf-8"))
    pinned = {"checkpoint_sha256": "a" * 64, "normalization_sha256": "b" * 64, "identity_files": {}}
    with pytest.raises(ValueError, match="pinned sources"):
        RoboTwinContract().check_policy({**template, **pinned})
    template["robotwin"]["root"] = str(FIXTURES / "RoboTwin")
    files = apply_pinned_bounds(template)
    derived = derive_bounds(FIXTURES / "RoboTwin", "stack_bowls_two", "demo_clean")
    assert template["review_workspace"]["left_xyz_bounds"] == derived["left_xyz_bounds"] and files
    contract = RoboTwinContract()
    cfg = contract.check_policy({**template, **pinned})
    assert (contract.mode, contract.review_rows, cfg["max_chunk_steps"]) == ("review", 32, 32)
    review = cfg["review"]
    official = int(re.search(r"(?m)^request_timeout:\s*(\d+)", (
        FIXTURES / "OpenWAM/benchmarks/robotwin/policy_config.yml").read_text(encoding="utf-8")).group(1))
    # The episode's first call (OpenWAM's warm-up) gets what the official client allows that request; the Model's 15 s
    # on top lets the client cut an overrun (the matrix compile refuses a sum above request_timeout).
    assert review["call_seconds"] + review["first_call_extra_seconds"] == official == 300
    assert (review["teacher"]["api"], review["teacher"]["model"], review["teacher"]["reasoning_effort"]) == (
        "codex_app_server", "gpt-6-astra", "xhigh")
    assert review["teacher"]["codex_accounts_file"] == "/workspace/oeh-campaign/codex-accounts-astra.txt"
    assert template["action_limits"] == {"native_action": "ee16", "finite": True}  # OpenWAM's rows unbounded


# ---------------------------------------------------------------- the candidate from the released client

class SyncServer:
    """OpenWAM's server as fa431ec runs it (openwam/deploy/executors/sync_executor.py): a chunk is generated only when
    the buffer is empty, one row is popped per request, and RESET empties the buffer. Each generated chunk is the
    observed EEF20 state moved 1 mm per row in x, so a row tells which observation and chunk it came from."""

    def __init__(self, rows=32):
        from websockets.sync.server import serve
        self.rows, self.buffer, self.generated, self.messages = rows, [], 0, []

        def handler(socket):
            for raw in socket:
                message = json.loads(raw)
                self.messages.append(message["type"])
                if message["type"] == "ping":
                    socket.send(json.dumps({"type": "pong"}))
                elif message["type"] == "reset":
                    self.buffer.clear()
                    socket.send(json.dumps({"type": "reset_ack"}))
                elif message["type"] == "obs":
                    if not self.buffer:
                        self.generated += 1
                        for index in range(self.rows):
                            action = list(message["state"])
                            action[0] += .001 * (index + 1)
                            self.buffer.append(action)
                    socket.send(json.dumps({"type": "action", "action": self.buffer.pop(0)}))

        self.server = serve(handler, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.socket.getsockname()[1]

    def close(self):
        self.server.shutdown()
        self.thread.join(timeout=3)


@pytest.fixture(scope="session")
def openwam_copy(tmp_path_factory):
    """The vendored OpenWAM source, copied: importing it writes bytecode beside the copy, never into the fixture."""
    target = tmp_path_factory.mktemp("openwam") / "OpenWAM"
    shutil.copytree(FIXTURES / "OpenWAM", target, ignore=shutil.ignore_patterns("__pycache__"))
    return target


@pytest.fixture
def released_client(openwam_copy):
    """The vendored released client (XPolicyLab fa431ec benchmarks/robotwin/openwam2robotwin_interface.py)."""
    pytest.importorskip("websockets")
    pytest.importorskip("cv2")
    root = str(openwam_copy)
    sys.path.insert(0, root)
    try:
        yield import_official_client(openwam_copy / "benchmarks/robotwin/openwam2robotwin_interface.py")
    finally:
        sys.path.remove(root)
        for name in [name for name in sys.modules if name == "benchmarks" or name.startswith("benchmarks.")]:
            del sys.modules[name]


def projected(arms):
    contract = RoboTwinContract()
    return contract.project_observation({"native": arms.native(), "instruction": INSTRUCTION})


def test_review_chunk_is_one_fresh_full_chunk_on_the_current_observation(released_client):
    server = SyncServer()
    try:
        official = released_client
        client = official.get_model({"port": server.port, "action_type": "ee", "send_state": True, "state_dim": 20})
        backend = OpenWAMBackend(client, official)
        arms = Arms()
        backend.update_obs(projected(arms))
        first = backend.review_chunk(32)
        assert server.generated == 1 and len(first) == 32 and server.buffer == []
        assert all(row.dtype == np.float32 and row.shape == (16,) for row in first)
        # The released conversion gives native wxyz EE16; row k moved k mm in x from the observed wrist.
        np.testing.assert_allclose([row[0] for row in first], -.3 + .001 * np.arange(1, 33), atol=1e-5)
        np.testing.assert_allclose(first[0][8:11], [.3, -.1, .9], atol=1e-5)
        backend.get_action()  # the direct path's next request: a new chunk (the buffer was empty), one row taken
        arms.pose["left_endpose"][0] = -.25
        backend.update_obs(projected(arms))
        second = backend.review_chunk(32)  # RESET empties the 31 rows left, so this chunk is fresh, on this pose
        assert server.generated == 3 and server.buffer == []
        np.testing.assert_allclose(second[0][0], -.249, atol=1e-5)
        assert server.messages.count("reset") == 2 and server.messages.count("obs") == 65
    finally:
        server.close()


# ---------------------------------------------------------------- the endpoint starts a Codex teacher early

def test_a_codex_teacher_starts_with_the_endpoint_on_robotwins_prompt_and_the_first_reset_takes_it(
        tmp_path, monkeypatch):
    from oeh_policy import codex_teacher, robotwin_entry
    started, runtimes = [], []

    def prestart(teacher, prompt):
        started.append((teacher["api"], prompt))
        future = concurrent.futures.Future()
        future.set_result(("client", {"preflight": "ok"}))
        return future

    class StubRuntime:
        def __init__(self, cfg, backend, **kwargs):
            runtimes.append(kwargs)
            self.calls = 0

        async def start(self):
            return {"started": True}

        async def close(self, reason):
            return None

    accounts = tmp_path / "codex-accounts.txt"
    cfg = review_config(tmp_path)
    cfg["review"]["teacher"] = {"api": "codex_app_server", "model": "synthetic-teacher", "reasoning_effort": "high",
                                "codex_accounts_file": str(accounts), "request_timeout_s": 10, "max_attempts": 1,
                                "retry_delays_s": [0]}
    client_path = (FIXTURES / "OpenWAM/benchmarks/robotwin/openwam2robotwin_interface.py").resolve()
    cfg["identity_files"] = {str(client_path): "fixture"}
    cfg["robotwin"] = {"openwam_root": str(FIXTURES / "OpenWAM"), "official_client_path": str(client_path)}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    sidecar = tmp_path / "events.jsonl"
    sidecar.touch()
    monkeypatch.setenv("OEH_POLICY_CONFIG", str(path))
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(sidecar))
    monkeypatch.setattr(RoboTwinContract, "check_native", lambda self, cfg: None)
    monkeypatch.setattr(codex_teacher, "prestart", prestart)
    monkeypatch.setattr(robotwin_entry, "import_official_client",
                        lambda path: SimpleNamespace(get_model=lambda args: SimpleNamespace()))
    monkeypatch.setattr(robotwin_entry, "Runtime", StubRuntime)
    endpoint = robotwin_entry.RoboTwinEndpoint({})
    try:
        assert started == [("codex_app_server", prompt_text(None, "robotwin"))]
        start = endpoint.teacher_start
        assert endpoint.reset() == {"started": True}
        assert runtimes == [{"attempt_id": None, "contract": endpoint.contract, "teacher_start": start}]
        assert endpoint.teacher_start is None  # taken: the runtime owns it from here
    finally:
        endpoint.close_episode({"reason": "test"})


# ---------------------------------------------------------------- end to end through the real kernel

@needs_kernel
async def test_robotwin_review_decisions_run_through_the_kernel_one_row_per_official_call(tmp_path):
    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 3, "reason": "aligned approach",
                **empty_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    def edit(packet, body):
        fields = empty_fields(packet)
        fields["edit"]["left"]["delta_position"] = [0, 0, .01]
        return {"request_id": packet["request_id"], "mode": "edit", "steps": 2, "reason": "lift a little higher",
                **fields, "assessment": assessment("failed")}

    def eef(packet, body):
        fields = empty_fields(packet)
        fields["target"]["right"]["position"] = [p + d for p, d in zip(packet["current_eef"]["right"]["position"],
                                                                      [0, 0, .03])]
        fields["target"]["right"]["gripper_closed"] = True
        return {"request_id": packet["request_id"], "mode": "eef", "steps": 2, "reason": "raise the right arm",
                **fields, "assessment": assessment(intent="misaligned")}

    teacher = FakeTeacher([student, edit, eef])
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"])
    backend, arms, contract = ReviewBackend(), Arms(), FixtureContract()
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await official_calls(runtime, contract, arms, 7)
    finally:
        await runtime.close()
        teacher.close()
    assert len(kinds(runtime, "teacher_packet")) == 3 and backend.chunks == 3
    assert backend.instructions == [INSTRUCTION] * 3
    proposals = kinds(runtime, "vla_full_proposal")
    # Student rows are OpenWAM's own native rows, unchanged, submitted one per official call.
    assert [row.tolist() for row in executed[:3]] == [np.float32(row).tolist() for row in proposals[0]["actions"][:3]]
    np.testing.assert_allclose([row[0] for row in executed[:3]], [-.295, -.29, -.285], atol=1e-6)
    np.testing.assert_allclose([row[2] for row in executed[3:5]], [.905, .91], atol=1e-5)  # the edit ramps +1 cm in
    np.testing.assert_allclose([row[10] for row in executed[5:7]], [.92, .93], atol=1e-5)  # eef: 2 cm per row
    assert [float(row[15]) for row in executed[5:7]] == [0.0, 0.0] and float(executed[4][15]) == 1.0
    assert len(kinds(runtime, "action_executed")) == 7 and not kinds(runtime, "review_harness_action")
    first = FakeTeacher.latest_packet(teacher.requests[0])
    assert first["task_context"] == task_context("stack_bowls_two", "robotwin")
    assert first["student_proposal"]["frame"] == PROPOSAL_FRAME and first["student_proposal"]["rows"] == 4
    assert first["max_episode_steps"] == 400 and first["instruction"] == INSTRUCTION
    assert FakeTeacher.latest_packet(teacher.requests[1])["sim_time_s"] == round(3 * 15 / 250, 2)
    # Review mode sends the benchmark's Review prompt set (18a4d4d73: the gen72 Review prompt, per benchmark).
    assert teacher.requests[0]["input"][0]["content"] == prompt_text(None, "robotwin", review=True)
    images = [part for part in teacher.requests[0]["input"][1]["content"] if part["type"] == "input_image"]
    assert len(images) == 3 and "SECRET" not in json.dumps(teacher.requests)
    assert runtime.identity["review"]["teacher_prompt"] == prompt_identity(None, "robotwin", ("left", "right"), review=True)
    secret_free(Path(cfg["output"]))
    assert validate_attempt(Path(cfg["output"]))["integrity_ok"]


@needs_kernel
async def test_a_late_robotwin_teacher_gets_a_hold_row_at_the_measured_pose(tmp_path):
    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 2, "reason": "go",
                **empty_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    teacher = FakeTeacher([student], delay=3.5)
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"])
    backend, arms, contract = ReviewBackend(), Arms(), FixtureContract()
    start = dual_to_ee16(endpose_to_dual(contract.project_state(arms.native()["endpose"])))
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await official_calls(runtime, contract, arms, 3)
    finally:
        await runtime.close()
        teacher.close()
    holds = kinds(runtime, "review_harness_action")
    assert holds and holds[0]["kind"] == "hold"
    np.testing.assert_allclose(executed[0], start, atol=1e-6)  # the robot held still for one native step
    assert any(row[0] > start[0] + .004 for row in executed[1:])  # then the teacher's student rows


@needs_kernel
async def test_robotwin_review_falls_back_to_openwams_rows_when_the_teacher_is_down(tmp_path):
    teacher = FakeTeacher([lambda packet, body: {}], status=500)
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"], call_seconds=8)
    backend, arms, contract = ReviewBackend(), Arms(), FixtureContract()
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await official_calls(runtime, contract, arms, 4)
    finally:
        await runtime.close()
        teacher.close()
    assert kinds(runtime, "review_harness_action")[-1]["kind"] == "fallback"
    proposal = kinds(runtime, "vla_full_proposal")[0]["actions"]
    assert [row.tolist() for row in executed] == [np.float32(row).tolist() for row in proposal]
    secret_free(Path(cfg["output"]))


@needs_kernel
def test_robotwin_review_through_the_official_callback_and_the_released_client(tmp_path, monkeypatch,
                                                                               released_client, openwam_copy):
    """robotwin_entry.eval and RoboTwinEndpoint in review mode over the vendored released client, a sync-executor
    server and the real kernel: the student's rows reach take_action one per callback."""
    from oeh_policy.robotwin_entry import RoboTwinEndpoint, eval as oeh_eval_callback

    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 4, "reason": "aligned",
                **empty_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    monkeypatch.setattr(RoboTwinContract, "check_native", lambda self, cfg: None)
    server, teacher = SyncServer(rows=4), FakeTeacher([student])
    client_path = (openwam_copy / "benchmarks/robotwin/openwam2robotwin_interface.py").resolve()
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"], call_seconds=8)
    cfg["output"] = str(tmp_path / "runtime")
    cfg["identity_files"] = {str(client_path): "fixture"}
    cfg["robotwin"] = {"openwam_root": str(openwam_copy), "official_client_path": str(client_path),
                       "host": "127.0.0.1", "port": server.port, "action_type": "ee", "send_state": True,
                       "state_dim": 20, "task_name": "stack_bowls_two", "task_config": "demo_clean", "seed": 0,
                       "instruction_type": "unseen"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    sidecar = tmp_path / "events.jsonl"
    sidecar.touch()
    monkeypatch.setenv("OEH_POLICY_CONFIG", str(path))
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(sidecar))
    monkeypatch.setenv("ROBOTWIN_RUN_ID", "synthetic-review")
    arms, steps = Arms(), 8
    model = RoboTwinEndpoint({key: value for key, value in cfg["robotwin"].items()
                              if key not in {"openwam_root", "official_client_path"}})

    class Env:
        task_name = "stack_bowls_two"
        _oeh_last_setup_seed = 100000
        take_action_cnt = 0
        step_lim = 400
        eval_success = False
        robot = SimpleNamespace(get_left_gripper_val=lambda: arms.pose["left_gripper"],
                                get_right_gripper_val=lambda: arms.pose["right_gripper"])

        def get_instruction(self):
            return INSTRUCTION

        def get_arm_pose(self, arm):
            return list(arms.pose[arm + "_endpose"])

        def take_action(self, action, action_type):
            assert action_type == "ee"
            arms.take(action)
            self.take_action_cnt += 1
            self.eval_success = self.take_action_cnt == steps

    env = Env()
    try:
        model.reset()
        while not env.eval_success:
            oeh_eval_callback(env, model, arms.native())
    finally:
        if not model.loop.is_closed():
            model.finish("test_cleanup")
        server.close()
        teacher.close()
    assert env.take_action_cnt == steps and server.generated == 2 and len(teacher.requests) == 2
    submitted = [json.loads(line)["payload"] for line in sidecar.read_text().splitlines()
                 if json.loads(line)["kind"] == "native_action_submitted"]
    assert len(submitted) == steps
    # Chunk k's row i moved the observed wrist (i + 1) mm in x; the follower lands on each row before the next.
    np.testing.assert_allclose([row["action"][0] for row in submitted],
                               [-.3 + .001 * (i + 1) for i in range(4)] + [-.296 + .001 * (i + 1) for i in range(4)],
                               atol=1e-5)
    evidence = tmp_path / "runtime/synthetic-review/review"
    verdict = validate_attempt(evidence, sidecar)
    assert verdict["integrity_ok"], verdict
